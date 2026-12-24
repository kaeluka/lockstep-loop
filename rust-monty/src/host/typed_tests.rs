//! Real-worker accounting regressions live here to inspect the private shared
//! semaphore: successful successors alone would miss small registry/dump leaks.
use std::{sync::Arc, time::Duration};

use tokio::sync::oneshot;

use crate::{
    CodeModeFactory, Error, HostLimits, HostReference, HostValue, Limits, TypedHostFuture,
};

const VALUE: usize = 8192;
const CAPACITY: usize = 4 * VALUE;
type TestResult = Result<(), Box<dyn std::error::Error>>;

async fn factory(value: usize, capacity: usize) -> Result<CodeModeFactory, Error> {
    CodeModeFactory::new_with_host_limits(
        std::env::var_os("MONTY_BIN").expect("set trusted MONTY_BIN"),
        Limits {
            value_bytes: value,
            suspensions: 8,
            ..Limits::default()
        },
        HostLimits {
            max_processes: 1,
            retained_state_bytes: capacity,
            ..HostLimits::default()
        },
    )
    .await
}

fn assert_recovered(factory: &CodeModeFactory) {
    assert_eq!(
        factory.host_retained_state.available_permits(),
        factory.host_limits.retained_state_bytes,
        "every registry and suspension permit must be returned, not just enough for a successor"
    );
    // Also prove the entire capacity is immediately acquirable through a clone.
    let clone = factory.clone();
    let all = clone
        .host_retained_state
        .clone()
        .try_acquire_many_owned(factory.host_limits.retained_state_bytes as u32)
        .unwrap();
    drop(all);
}

async fn successor(factory: &CodeModeFactory) -> TestResult {
    assert_recovered(factory);
    let reference = HostReference::new();
    let mut calls = 0;
    let result = factory
        .run_with_typed_host(
            "r = mint()\necho(r=r)['r']",
            &[],
            &["mint".into(), "echo".into()],
            |name, args| {
                calls += 1;
                let value = if name == "mint" {
                    reference.clone().into()
                } else {
                    args
                };
                Box::pin(async move { Ok(value) })
            },
        )
        .await?;
    assert_eq!(calls, 2);
    assert_eq!(result, reference.into());
    assert_recovered(factory);
    Ok(())
}

struct Dropped(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

// First reference comes from a callback, not inputs. The second callback owns
// both the admitted registry and a dump while it is parked, with no worker held.
fn parked(
    factory: CodeModeFactory,
    dropped: Arc<std::sync::atomic::AtomicUsize>,
) -> (TypedHostFuture, oneshot::Receiver<()>, oneshot::Sender<()>) {
    let (ready_tx, ready_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let run = Box::pin(async move {
        let mut ready = Some(ready_tx);
        let mut release = Some(release_rx);
        factory
            .run_with_typed_host(
                "r = mint()\nwait(r=r)\nr",
                &[],
                &["mint".into(), "wait".into()],
                |name, _| {
                    if name == "mint" {
                        return Box::pin(async { Ok(HostReference::new().into()) });
                    }
                    let ready = ready.take().unwrap();
                    let release = release.take().unwrap();
                    let guard = Dropped(dropped.clone());
                    Box::pin(async move {
                        let _guard = guard;
                        ready.send(()).unwrap();
                        release.await.unwrap();
                        Ok(HostValue::Null)
                    })
                },
            )
            .await
    });
    (run, ready_rx, release_tx)
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn tight_capacity_concurrent_clones_recover_after_completion_drop_and_task_abort()
-> TestResult {
    let factory = factory(VALUE, CAPACITY).await?;
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for mode in 0..3 {
        let (mut run, ready, release) = parked(factory.clone(), dropped.clone());
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut run => panic!("unexpected completion: {result:?}"),
                ready = ready => ready.unwrap(),
            }
        })
        .await?;
        let available = factory.host_retained_state.available_permits();
        // One registry + two value allowances + a nonempty dump: another
        // registry cannot fit. This makes even a registry-only leak consequential.
        assert!(
            available < VALUE,
            "unexpected dump/registry accounting: {available}"
        );
        let clone = factory.clone();
        for with_input in [true, false] {
            let inputs = if with_input {
                vec![("r".into(), HostReference::new().into())]
            } else {
                vec![]
            };
            let result = tokio::time::timeout(
                Duration::from_secs(5),
                clone.run_with_typed_host("host()", &inputs, &["host".into()], |_, _| {
                    panic!("capacity must fail before dispatch")
                }),
            )
            .await?;
            assert!(
                matches!(result, Err(Error::Limit("retained state bytes"))),
                "{result:?}"
            );
            assert_eq!(factory.host_retained_state.available_permits(), available);
        }
        // The ordinary JSON channel shares the same semaphore and still has no
        // registry allowance of its own.
        let result = clone
            .run_with_host(
                "host()",
                &serde_json::Value::Null,
                &["host".into()],
                |_, _| panic!("shared capacity must fail before dispatch"),
            )
            .await;
        assert!(matches!(result, Err(Error::Limit("retained state bytes"))));
        assert_eq!(factory.host_retained_state.available_permits(), available);
        assert_eq!(
            clone
                .run_with_typed_host("42", &[], &[], |_, _| panic!("unexpected"))
                .await?,
            HostValue::from(serde_json::json!(42))
        );
        match mode {
            0 => {
                release.send(()).unwrap();
                assert!(matches!(run.await?, HostValue::Reference(_)));
            }
            1 => drop(run),
            _ => {
                let task = tokio::spawn(run);
                task.abort();
                assert!(task.await.unwrap_err().is_cancelled());
            }
        }
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), mode + 1);
        successor(&factory).await?;
    }
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn direct_calls_release_the_worker_and_recover_all_permits() -> TestResult {
    let factory = factory(VALUE, CAPACITY).await?;
    let inputs = [("foo".into(), HostReference::new().into())];
    let (tx, rx) = oneshot::channel();
    let mut tx = Some(tx);
    let mut run = Box::pin(factory.run_with_callable_host(
        "foo(1, x=2)",
        &inputs,
        &[],
        |_, _| panic!("unexpected named call"),
        |_, _, _| {
            let tx = tx.take().unwrap();
            let child = factory.clone();
            Box::pin(async move {
                // The only worker must be available to a nested invocation.
                child
                    .run_with_host("42", &serde_json::Value::Null, &[], |_, _| unreachable!())
                    .await?;
                tx.send(()).unwrap();
                std::future::pending().await
            })
        },
    ));
    tokio::select! {
        result = &mut run => panic!("unexpected completion: {result:?}"),
        ready = tokio::time::timeout(Duration::from_secs(5), rx) => ready??,
    }
    assert!(factory.host_retained_state.available_permits() < VALUE);
    drop(run);
    assert_recovered(&factory);

    let result = factory
        .run_with_callable_host(
            "foo()",
            &inputs,
            &[],
            |_, _| unreachable!(),
            |_, _, _| Box::pin(async { panic!("expected direct callback poll panic") }),
        )
        .await;
    assert!(matches!(result, Err(Error::HostPanic(_))));
    assert_recovered(&factory);

    let mut calls = 0;
    let result = factory.run_with_callable_host(
        "for i in range(10):\n    try:\n        foo()\n    except ValueError as e:\n        assert len(str(e)) == 2730",
        &inputs, &[], |_, _| unreachable!(), |_, _, _| {
            calls += 1;
            Box::pin(async { Err(Error::CallRejected("雪".repeat(VALUE))) })
        },
    ).await;
    assert!(
        matches!(result, Err(Error::Limit("suspensions")))
            || matches!(&result,
        Err(Error::Sandbox(monty_pool::PoolError::Runtime(e))) if e.exc_type() == monty_types::ExcType::RuntimeError),
        "{result:?}"
    );
    assert_eq!(calls, factory.limits.suspensions);
    successor(&factory).await?;
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn first_callback_reference_admission_is_lazy_fail_fast_and_recovers_exactly() -> TestResult {
    let factory = factory(VALUE, CAPACITY).await?;
    let mut blocker = None;
    let mut calls = 0;
    let result = factory
        .run_with_typed_host("mint()", &[], &["mint".into()], |_, _| {
            calls += 1;
            let available = factory.host_retained_state.available_permits();
            // Before the first reference, only dump + two value allowances exist.
            assert!(available > VALUE && available < 2 * VALUE);
            // Leave exactly one byte too little for the callback's first registry
            // admission. Keep this independent owner alive across result encoding.
            blocker = Some(
                factory
                    .host_retained_state
                    .clone()
                    .try_acquire_many_owned((available - VALUE + 1) as u32)
                    .unwrap(),
            );
            Box::pin(async { Ok(HostReference::new().into()) })
        })
        .await;
    assert_eq!(calls, 1);
    assert!(
        matches!(result, Err(Error::Limit("retained state bytes"))),
        "{result:?}"
    );
    let held = blocker.as_ref().unwrap().num_permits();
    assert_eq!(
        factory.host_retained_state.available_permits(),
        CAPACITY - held
    );
    drop(blocker);
    successor(&factory).await?;
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn typed_result_admission_and_panics_release_all_permits_before_and_after_minting()
-> TestResult {
    let factory = factory(VALUE, CAPACITY).await?;
    for minted in [false, true] {
        for failure in 0..6 {
            let mut calls = 0;
            let result = factory
                .run_with_typed_host(
                    if minted {
                        "r = mint()\nfail(r=r)"
                    } else {
                        "fail()"
                    },
                    &[],
                    &["mint".into(), "fail".into()],
                    |name, _| {
                        calls += 1;
                        if name == "mint" {
                            return Box::pin(async { Ok(HostReference::new().into()) });
                        }
                        if failure == 0 {
                            panic!("expected construction panic");
                        }
                        Box::pin(async move {
                            match failure {
                                1 => {
                                    tokio::task::yield_now().await;
                                    panic!("expected poll panic");
                                }
                                2 => Err(Error::Host("expected callback failure".into())),
                                3 => Ok(HostValue::from(serde_json::json!(u64::MAX))),
                                4 => Ok(HostValue::Array(vec![
                                    HostReference::new().into(),
                                    HostValue::String("x".repeat(VALUE)),
                                ])),
                                _ => {
                                    let mut value = HostReference::new().into();
                                    for _ in 0..33 {
                                        value = HostValue::Array(vec![value]);
                                    }
                                    Ok(value)
                                }
                            }
                        })
                    },
                )
                .await;
            assert_eq!(calls, if minted { 2 } else { 1 });
            assert!(
                match failure {
                    0 | 1 => matches!(result, Err(Error::HostPanic(_))),
                    2 => matches!(result, Err(Error::Host(_))),
                    3 => matches!(result, Err(Error::HostValue(_))),
                    _ => matches!(result, Err(Error::HostValueLimit(_))),
                },
                "{result:?}"
            );
            successor(&factory).await?;
        }
    }
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn registry_growth_python_failures_suspension_abort_and_active_cancellation_recover()
-> TestResult {
    // Two entries fit, three do not. Exact permit checks detect even a small
    // (256-byte) leak; successors use this same capacity, never default 64 MiB.
    let factory = factory(256, 4096).await?;
    for (source, expected_calls, expected_error) in [
        ("mint()\nmint()\nmint()", 3, "registry"),
        // Encoding fits, then registry admission inserts one new entry before
        // the next leaf exceeds the cap. The entire failed invocation must drop.
        ("mint()\nbatch()", 2, "registry"),
        ("r = mint()\n1/0", 1, "python"),
        ("r = mint()\ndef fake():\n    pass\nfake", 1, "python"),
        (
            "r = mint()\nfor i in range(10):\n    try:\n        unknown()\n    except NameError:\n        pass",
            1,
            "suspensions",
        ),
    ] {
        let mut calls = 0;
        let result = factory
            .run_with_typed_host(source, &[], &["mint".into(), "batch".into()], |name, _| {
                calls += 1;
                let value = if name == "batch" {
                    HostValue::Array(vec![
                        HostReference::new().into(),
                        HostReference::new().into(),
                    ])
                } else {
                    HostReference::new().into()
                };
                Box::pin(async move { Ok(value) })
            })
            .await;
        assert_eq!(calls, expected_calls);
        assert!(
            match expected_error {
                "registry" => matches!(result, Err(Error::Limit("host reference registry bytes"))),
                "python" => matches!(result, Err(Error::Python(_))),
                // Upstream may abort its feed before the adapter's own counter.
                _ =>
                    matches!(&result, Err(Error::Limit("suspensions")))
                        || matches!(&result,
                Err(Error::Sandbox(monty_pool::PoolError::Runtime(e))) if e.exc_type() == monty_types::ExcType::RuntimeError),
            },
            "{source}: {result:?}"
        );
        successor(&factory).await?;
    }
    let inputs = [("r".into(), HostReference::new().into())];
    let names = ["started".into()];
    let (tx, rx) = oneshot::channel();
    let mut tx = Some(tx);
    let mut run = Box::pin(factory.run_with_typed_host(
        "started(r=r)\nwhile True: pass",
        &inputs,
        &names,
        |_, _| {
            tx.take().unwrap().send(()).unwrap();
            Box::pin(async { Ok(HostValue::Null) })
        },
    ));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            result = &mut run => panic!("unexpected completion: {result:?}"),
            ready = rx => ready.unwrap(),
        }
    })
    .await?;
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut run)
            .await
            .is_err()
    );
    assert!(factory.host_retained_state.available_permits() < 4096);
    drop(run);
    successor(&factory).await?;
    factory.close().await;
    Ok(())
}
