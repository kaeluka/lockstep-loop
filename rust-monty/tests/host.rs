//! Real-worker tests; no models or credentials. Run with MONTY_BIN and --ignored.
use lockstep_loop_monty::{CodeModeFactory, Error, HostFuture, HostLimits, Limits};
use monty_pool::PoolError;
use monty_types::ExcType;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;
fn worker() -> PathBuf {
    std::env::var_os("MONTY_BIN")
        .expect("set MONTY_BIN to trusted Monty 1.7.0")
        .into()
}
fn no_host(_: &str, _: Value) -> HostFuture {
    panic!("unexpected host call")
}
fn echo(_: &str, value: Value) -> HostFuture {
    Box::pin(async move { Ok(value) })
}
#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn configured_snapshot_and_retained_state_bounds_apply_to_real_suspensions() -> TestResult {
    let names = ["host".into()];
    let calls = Arc::new(AtomicUsize::new(0));
    let limits = Limits {
        value_bytes: 1024,
        ..Limits::default()
    };
    for (policy, error) in [
        (
            HostLimits {
                snapshot_bytes: 1024,
                ..HostLimits::default()
            },
            "snapshot bytes",
        ),
        (
            HostLimits {
                retained_state_bytes: 2 * limits.value_bytes,
                ..HostLimits::default()
            },
            "retained state bytes",
        ),
    ] {
        let factory =
            CodeModeFactory::new_with_host_limits(worker(), limits.clone(), policy).await?;
        assert_eq!(*factory.clone().host_limits(), policy);
        let count = calls.clone();
        let result = factory
            .run_with_host(
                "payload = 'x' * 4096\nhost()\nlen(payload)",
                &Value::Null,
                &names,
                move |_, args| {
                    count.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async move { Ok(args) })
                },
            )
            .await;
        assert!(
            matches!(result, Err(Error::Limit(name)) if name == error),
            "{result:?}"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "admission must precede the callback"
        );
        assert_eq!(
            factory
                .run_with_host("42", &Value::Null, &[], no_host)
                .await?,
            json!(42)
        );
        factory.close().await;
    }

    // Raising the configured dump bound is effective too, within the independent
    // transport frame bound. This same program exceeds the previous default.
    let size = HostLimits::default().snapshot_bytes + 1;
    let policy = HostLimits {
        snapshot_bytes: size + 1024 * 1024,
        ..HostLimits::default()
    };
    let factory =
        CodeModeFactory::new_with_host_limits(worker(), Limits::default(), policy).await?;
    let result = factory
        .run_with_host(
            &format!("payload = 'x' * {size}\nhost()\nlen(payload)"),
            &Value::Null,
            &names,
            echo,
        )
        .await?;
    assert_eq!(result, json!(size));
    factory.close().await;
    Ok(())
}

fn nested(factory: CodeModeFactory, depth: usize, calls: Arc<AtomicUsize>) -> HostFuture {
    Box::pin(async move {
        factory.run_with_host(
            "saved = [input]\nif input > 0:\n    saved.append(child(depth=input - 1))\nelse:\n    saved.append(0)\nsaved[0] + saved[1]",
            &json!(depth),
            &["child".into()],
            |name, args| {
                assert_eq!(name, "child");
                calls.fetch_add(1, Ordering::SeqCst);
                nested(factory.clone(), args["depth"].as_u64().unwrap() as usize, calls.clone())
            },
        ).await
    })
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn recursive_host_calls_deeper_than_four_release_workers() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    // Four independently recursive roots also exercise concurrent pool pressure.
    let results = tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(
            nested(factory.clone(), 9, calls.clone()),
            nested(factory.clone(), 8, calls.clone()),
            nested(factory.clone(), 7, calls.clone()),
            nested(factory.clone(), 6, calls.clone()),
        )
    })
    .await?;
    assert_eq!(results.0?, json!(45));
    assert_eq!(results.1?, json!(36));
    assert_eq!(results.2?, json!(28));
    assert_eq!(results.3?, json!(21));
    assert_eq!(calls.load(Ordering::SeqCst), 30);
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn state_aliases_call_stack_and_callback_once_survive_restore() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let mut received = Vec::new(); // callback may borrow invocation-local state
    let source = "import random\na = [input]\nb = a\nr = random.random()\ndef step(n):\n    a.append(n)\n    return host({'n': n})['n'] + len(a)\nx = step(4)\ny = host(n=x)['n']\nb.append(y)\n{'ok': False, 'value': a, 'same': a is b, 'random': [r, random.random()]}";
    let output = factory
        .run_with_host(source, &json!("雪"), &["host".into()], |name, args| {
            assert_eq!(name, "host");
            received.push(args.clone());
            echo(name, args)
        })
        .await?;
    assert_eq!(received, vec![json!({"n":4}), json!({"n":6})]);
    assert_eq!(output["value"], json!(["雪", 4, 6]));
    assert_eq!(output["ok"], false);
    assert_eq!(output["same"], true);
    let random = factory
        .run_pure(
            "import random\n[random.random(), random.random()]",
            &Value::Null,
        )
        .await?;
    assert_eq!(output["random"], random);
    assert!(matches!(
        factory.run_with_host("a", &Value::Null, &[], no_host).await,
        Err(Error::Python(_))
    ));
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn tuple_and_integer_key_serialization_preserves_original_vm_values_across_restore()
-> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let mut received = Vec::new();
    let result = factory.run_with_host(
        "lines = ['alpha', 'beta']\nnumbered = list(enumerate(lines, 1))\nmapping = {i: line for i, line in enumerate(lines, 1)}\nresult = host(numbered=numbered, mapping=mapping)\n{'result': result, 'tuple_still_tuple': isinstance(numbered[0], tuple), 'integer_key_still_integer': 1 in mapping, 'nested': (mapping, numbered)}",
        &Value::Null,
        &["host".into()],
        |name, value| {
            received.push(value.clone());
            echo(name, value)
        },
    ).await?;
    let normalized =
        json!({"numbered":[[1,"alpha"],[2,"beta"]],"mapping":{"1":"alpha","2":"beta"}});
    assert_eq!(received.as_slice(), std::slice::from_ref(&normalized));
    assert_eq!(
        result,
        json!({"result":normalized,"tuple_still_tuple":true,"integer_key_still_integer":true,"nested":[{"1":"alpha","2":"beta"},[[1,"alpha"],[2,"beta"]]]})
    );
    for source in [
        "host(value={1: 'integer', '1': 'string'})",
        "host(value={'nested': ( {1: 'integer', '1': 'string'}, )})",
        "host(value={True: 'boolean key'})",
        "host(value={(1, 2): 'tuple key'})",
    ] {
        let error = factory
            .run_with_host(source, &Value::Null, &["host".into()], no_host)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Python(_)), "{source}: {error:?}");
    }
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn allowlist_codec_errors_and_ambient_access() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    for names in [
        vec!["input"],
        vec!["for"],
        vec!["a-b"],
        vec!["__import__"],
        vec!["f", "f"],
    ] {
        let names = names.into_iter().map(String::from).collect::<Vec<_>>();
        assert!(matches!(
            factory
                .run_with_host("1", &Value::Null, &names, no_host)
                .await,
            Err(Error::Configuration(_))
        ));
    }
    for source in [
        "unknown()",
        "host(1)",
        "host({}, x=1)",
        "open('/etc/passwd').read()",
        "import socket",
        "import subprocess",
        "def invalid(",
        "1 / 0",
        "float('nan')",
        "2**100",
    ] {
        let result = factory
            .run_with_host(source, &Value::Null, &["host".into()], no_host)
            .await;
        assert!(
            matches!(result, Err(Error::Python(_))),
            "{source}: {result:?}"
        );
    }
    assert_eq!(
        factory
            .run_with_host(
                "try:\n    host(1)\nexcept TypeError:\n    pass\nhost(x=2)",
                &Value::Null,
                &["host".into()],
                echo
            )
            .await?,
        json!({"x":2})
    );
    assert!(matches!(
        factory
            .run_with_host("input", &json!(u64::MAX), &[], no_host)
            .await,
        Err(Error::InputValue(_))
    ));
    let names = ["host".into()];
    let result = factory
        .run_with_host(
            "try:\n    host()\nexcept Exception:\n    pass\n42",
            &Value::Null,
            &names,
            |_, _| Box::pin(async { Err(Error::Host("child failed".into())) }),
        )
        .await;
    assert!(matches!(result, Err(Error::Host(message)) if message == "child failed"));
    assert!(matches!(
        factory
            .run_with_host("host()", &Value::Null, &names, |_, _| Box::pin(async {
                Ok(json!(u64::MAX))
            }))
            .await,
        Err(Error::HostValue(_))
    ));
    assert!(matches!(
        factory
            .run_with_host("host()", &Value::Null, &names, |_, _| panic!(
                "construction panic"
            ))
            .await,
        Err(Error::HostPanic(_))
    ));
    assert!(matches!(
        factory
            .run_with_host("host()", &Value::Null, &names, |_, _| Box::pin(async {
                tokio::task::yield_now().await;
                panic!("poll panic")
            }))
            .await,
        Err(Error::HostPanic(_))
    ));
    assert_eq!(
        factory
            .run_with_host("42", &Value::Null, &[], no_host)
            .await?,
        json!(42)
    );
    factory.close().await;
    assert!(matches!(
        factory
            .run_with_host("42", &Value::Null, &[], no_host)
            .await,
        Err(Error::Closed)
    ));
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn correctable_errors_end_the_program_without_retry_and_release_owned_state() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            value_bytes: 128,
            ..Limits::default()
        },
    )
    .await?;
    let names = ["host".into()];
    let calls = Arc::new(AtomicUsize::new(0));
    for value in [json!("x".repeat(128)), {
        let mut value = Value::Null;
        for _ in 0..33 {
            value = json!([value]);
        }
        value
    }] {
        let count = calls.clone();
        let error = factory
            .run_with_host(
                "try:\n    host()\nexcept Exception:\n    pass\n42",
                &Value::Null,
                &names,
                move |_, _| {
                    count.fetch_add(1, Ordering::SeqCst);
                    let value = value.clone();
                    Box::pin(async move { Ok(value) })
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::HostValueLimit(_)), "{error:?}");
        assert!(error.is_correctable());
        assert_eq!(
            factory
                .run_with_host("host(ok=True)", &Value::Null, &names, echo)
                .await?,
            json!({"ok":true})
        );
    }
    let count = calls.clone();
    let error = factory
        .run_with_host(
            "try:\n    host()\nexcept Exception:\n    pass\n42",
            &Value::Null,
            &names,
            move |_, _| {
                count.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Err(Error::HostRequest("argument must be a string".into())) })
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::HostRequest(_)), "{error:?}");
    assert!(error.is_correctable());
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "no automatic callback retry"
    );
    assert_eq!(
        factory
            .run_with_host("host(ok=True)", &Value::Null, &names, echo)
            .await?,
        json!({"ok":true})
    );
    let error = factory
        .run_with_host("42", &json!("x".repeat(128)), &[], no_host)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InputValue(_)), "{error:?}");
    assert!(
        !error.is_correctable(),
        "programs cannot repair their preflight input"
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn suspension_abort_and_ambiguous_runtime_errors_remain_fatal_in_both_paths() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            suspensions: 1,
            ..Limits::default()
        },
    )
    .await?;
    for source in [
        "for i in range(2):\n    try:\n        unknown()\n    except NameError:\n        pass",
        "raise RuntimeError('user failure')",
        "import os\nos.getenv('HOME')",
        "import os\nos.urandom(1)",
        "import time\ntime.sleep(1)",
    ] {
        for error in [
            factory
                .run_with_host(source, &Value::Null, &[], no_host)
                .await
                .unwrap_err(),
            factory.run_pure(source, &Value::Null).await.unwrap_err(),
        ] {
            assert!(!error.is_correctable(), "{error:?}");
            match error {
                Error::Sandbox(PoolError::Runtime(exception)) => {
                    assert_eq!(exception.exc_type(), ExcType::RuntimeError);
                    // Upstream's forced AbortFeed has a traceback just like a
                    // Python-raised RuntimeError; frames cannot establish origin.
                    assert!(!exception.traceback().is_empty());
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }
    }
    assert_eq!(
        factory
            .run_with_host("42", &Value::Null, &[], no_host)
            .await?,
        json!(42)
    );
    factory.close().await;
    Ok(())
}

// An owned invocation with no spawned task: tests keep these futures suspended
// together and cancel them by dropping them, just as a parent scheduler does.
fn parked_program(
    factory: CodeModeFactory,
    calls: Arc<AtomicUsize>,
    dropped: Arc<AtomicUsize>,
) -> (HostFuture, tokio::sync::oneshot::Receiver<()>) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let run = Box::pin(async move {
        let mut tx = Some(tx);
        factory
            .run_with_host(
                "retained = 'x' * (3 * 1024 * 1024)\nhost()\nlen(retained)",
                &Value::Null,
                &["host".into()],
                |_, _| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let guard = Dropped(dropped.clone());
                    let tx = tx.take().expect("callback invoked only once");
                    Box::pin(async move {
                        let _guard = guard;
                        tx.send(()).unwrap();
                        std::future::pending().await
                    })
                },
            )
            .await
    });
    (run, rx)
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn shared_retained_state_exhausts_without_waiting_and_cancellation_releases_it() -> TestResult
{
    let limits = Limits {
        value_bytes: 1024 * 1024,
        ..Limits::default()
    };
    // Each dump contains >3 MiB plus two reserved 1 MiB JSON allowances.
    let max_admitted =
        HostLimits::default().retained_state_bytes / (3 * 1024 * 1024 + 2 * limits.value_bytes);
    let factory = CodeModeFactory::new(worker(), limits).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    for round in 0..2 {
        let mut parked = Vec::new();
        // All admitted invocations remain concurrently suspended across clones.
        for _ in 0..=max_admitted {
            let (mut run, ready) = parked_program(factory.clone(), calls.clone(), dropped.clone());
            let admitted = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::select! {
                    biased;
                    result = &mut run => {
                        assert!(matches!(result, Err(Error::Limit("retained state bytes"))), "{result:?}");
                        false
                    }
                    ready = ready => { ready.unwrap(); true }
                }
            }).await.expect("admission must not wait for a suspended parent to release capacity");
            if !admitted {
                break;
            }
            parked.push(run);
        }
        assert_eq!(parked.len(), max_admitted);
        assert!(
            parked.len() > 4,
            "suspended work is not bounded by the worker count"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            round * (max_admitted + 1) + max_admitted
        );

        // Neither tool-free execution nor legacy codemode consumes reservations.
        assert_eq!(factory.run_pure("42", &Value::Null).await?, json!(42));
        assert_eq!(
            factory.tool([])?.execute(&json!({"code": "42"})).await?,
            json!({"ok": true, "value": 42})
        );
        assert_eq!(
            factory
                .run_with_host("42", &Value::Null, &[], no_host)
                .await?,
            json!(42)
        );

        // Free just one reservation; an identically sized call must now fit.
        drop(parked.pop());
        let (mut replacement, ready) =
            parked_program(factory.clone(), calls.clone(), dropped.clone());
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut replacement => panic!("released reservation not reusable: {result:?}"),
                ready = ready => ready.unwrap(),
            }
        }).await?;
        drop(replacement);
        drop(parked);
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            (round + 1) * (max_admitted + 1)
        );
        // The second round must admit the full original population again.
    }
    assert_eq!(
        factory
            .run_with_host("host()\n42", &Value::Null, &["host".into()], echo)
            .await?,
        json!(42)
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn retained_reservations_release_on_resume_and_failures() -> TestResult {
    // One pending call fits, but two do not, even with tiny actual JSON values.
    // This tests the allowance accounting as well as release before the next call.
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            value_bytes: HostLimits::default().retained_state_bytes / 2
                - HostLimits::default().snapshot_bytes,
            ..Limits::default()
        },
    )
    .await?;
    let names = ["host".into()];
    assert_eq!(
        factory
            .run_with_host("host()\nhost()\n42", &Value::Null, &names, echo)
            .await?,
        json!(42)
    );
    for failure in 0..4 {
        let result = factory
            .run_with_host("host()", &Value::Null, &names, move |_, _| {
                if failure == 0 {
                    panic!("construction panic");
                }
                Box::pin(async move {
                    match failure {
                        1 => Err(Error::Host("child failed".into())),
                        2 => Ok(json!(u64::MAX)),
                        _ => panic!("poll panic"),
                    }
                })
            })
            .await;
        assert!(
            match failure {
                0 | 3 => matches!(result, Err(Error::HostPanic(_))),
                1 => matches!(result, Err(Error::Host(_))),
                _ => matches!(result, Err(Error::HostValue(_))),
            },
            "{result:?}"
        );
        assert_eq!(
            factory
                .run_with_host("host()\n42", &Value::Null, &names, echo)
                .await?,
            json!(42)
        );
    }
    assert!(matches!(
        factory
            .run_with_host("host()\n1/0", &Value::Null, &names, echo)
            .await,
        Err(Error::Python(_))
    ));
    assert_eq!(
        factory
            .run_with_host("host()\n42", &Value::Null, &names, echo)
            .await?,
        json!(42)
    );
    factory.close().await;
    Ok(())
}

struct Dropped(Arc<AtomicUsize>);
impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn cancellation_drops_host_future_and_suspended_state_without_poisoning_pool() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            execution_time: Duration::from_secs(5),
            ..Limits::default()
        },
    )
    .await?;
    let dropped = Arc::new(AtomicUsize::new(0));
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let names = ["host".into()];
    let mut run = Box::pin(
        factory.run_with_host("host()\n42", &Value::Null, &names, |_, _| {
            let guard = Dropped(dropped.clone());
            let tx = tx.clone();
            Box::pin(async move {
                let _guard = guard;
                tx.send(()).await.unwrap();
                std::future::pending().await
            })
        }),
    );
    tokio::select! {
        value = &mut run => panic!("completed unexpectedly: {value:?}"),
        _ = rx.recv() => {}
        _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("host never started"),
    }
    drop(run);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    // Also cancel with a worker actively running, not only while suspended.
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            factory.run_with_host("while True: pass", &Value::Null, &[], no_host)
        )
        .await
        .is_err()
    );
    let calls = Arc::new(AtomicUsize::new(0));
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), nested(factory.clone(), 6, calls)).await??,
        json!(21)
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn wall_budget_excludes_host_wait_but_accumulates_active_segments() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            wall_time: Duration::from_secs(1),
            ..Limits::default()
        },
    )
    .await?;
    assert_eq!(
        factory
            .run_with_host(
                "host()\nhost()\n42",
                &Value::Null,
                &["host".into()],
                |_, _| Box::pin(async {
                    tokio::time::sleep(Duration::from_millis(1100)).await;
                    Ok(Value::Null)
                })
            )
            .await?,
        json!(42)
    );
    factory.close().await;
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            wall_time: Duration::from_millis(300),
            execution_time: Duration::from_secs(10),
            suspensions: 10_000,
            ..Limits::default()
        },
    )
    .await?;
    let mut calls = 0;
    let result = factory
        .run_with_host(
            "for i in range(10000):\n    host()\n42",
            &Value::Null,
            &["host".into()],
            |name, args| {
                calls += 1;
                echo(name, args)
            },
        )
        .await;
    assert!(matches!(result, Err(Error::Deadline)), "{result:?}");
    assert!(calls > 1 && calls < 10_000, "{calls}");
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn limits_apply_across_restores_and_snapshot_size_is_bounded() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            source_bytes: 1024,
            value_bytes: 128,
            suspensions: 3,
            ..Limits::default()
        },
    )
    .await?;
    assert!(matches!(
        factory
            .run_with_host(&"#".repeat(1025), &Value::Null, &[], no_host)
            .await,
        Err(Error::Limit("source bytes"))
    ));
    assert!(matches!(
        factory
            .run_with_host("input", &json!("x".repeat(129)), &[], no_host)
            .await,
        Err(Error::InputValue(_))
    ));
    assert!(matches!(
        factory
            .run_with_host("host()", &Value::Null, &["host".into()], |_, _| Box::pin(
                async { Ok(json!("x".repeat(129))) }
            ))
            .await,
        Err(Error::HostValueLimit(_))
    ));
    assert!(matches!(
        factory
            .run_with_host("host(x='x'*129)", &Value::Null, &["host".into()], no_host)
            .await,
        Err(Error::Python(_))
    ));
    assert!(matches!(
        factory
            .run_with_host("host()\n'x'*129", &Value::Null, &["host".into()], echo)
            .await,
        Err(Error::Python(_))
    ));
    let mut calls = 0;
    assert!(
        factory
            .run_with_host(
                "for i in range(4):\n    host()",
                &Value::Null,
                &["host".into()],
                |name, args| {
                    calls += 1;
                    echo(name, args)
                }
            )
            .await
            .is_err()
    );
    assert_eq!(
        calls, 3,
        "restored announcement must not count twice or reset the total"
    );
    calls = 0;
    assert!(factory.run_with_host("host()\nfor i in range(4):\n    try:\n        unknown()\n    except NameError:\n        pass\nhost()", &Value::Null, &["host".into()], |name, args| { calls += 1; echo(name, args) }).await.is_err());
    assert_eq!(calls, 1, "denied name lookups count across restore");
    let source = format!(
        "retained = 'x' * {}\nhost()\nlen(retained)",
        HostLimits::default().snapshot_bytes + 1
    );
    let result = factory
        .run_with_host(&source, &Value::Null, &["host".into()], no_host)
        .await;
    assert!(
        matches!(result, Err(Error::Limit("snapshot bytes"))),
        "{result:?}"
    );
    factory.close().await;

    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            execution_time: Duration::from_millis(100),
            wall_time: Duration::from_secs(20),
            suspensions: 200,
            ..Limits::default()
        },
    )
    .await?;
    let mut calls = 0;
    let result = factory
        .run_with_host(
            "for i in range(200):\n    x = sum(j*j for j in range(20000))\n    host()\n42",
            &Value::Null,
            &["host".into()],
            |name, args| {
                calls += 1;
                echo(name, args)
            },
        )
        .await;
    assert!(
        matches!(&result, Err(Error::Sandbox(PoolError::Runtime(error))) if error.exc_type() == ExcType::TimeoutError),
        "{result:?}"
    );
    assert!(
        calls > 0 && calls < 200,
        "execution allowance must not reset: {calls}"
    );
    factory.close().await;

    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            memory_bytes: 8 * 1024 * 1024,
            ..Limits::default()
        },
    )
    .await?;
    let mut calls = 0;
    let result = factory
        .run_with_host(
            "a = 'x' * 100000\nhost()\nb = 'y' * (16 * 1024 * 1024)\nhost()",
            &Value::Null,
            &["host".into()],
            |name, args| {
                calls += 1;
                echo(name, args)
            },
        )
        .await;
    assert!(
        matches!(&result, Err(Error::Sandbox(PoolError::Runtime(error))) if error.exc_type() == ExcType::MemoryError),
        "{result:?}"
    );
    assert_eq!(calls, 1);
    factory.close().await;
    Ok(())
}
