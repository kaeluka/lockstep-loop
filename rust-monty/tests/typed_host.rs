//! Opt-in typed channel integration tests. No models or credentials.
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use lockstep_loop_monty::{
    CodeModeFactory, Error, HostLimits, HostReference, HostValue, Limits, TypedHostFuture,
};
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;
fn worker() -> PathBuf {
    std::env::var_os("MONTY_BIN")
        .expect("set trusted MONTY_BIN")
        .into()
}
fn no_host(_: &str, _: HostValue) -> TypedHostFuture {
    panic!("unexpected host call")
}
fn echo(_: &str, value: HostValue) -> TypedHostFuture {
    Box::pin(async move { Ok(value) })
}
fn object(items: impl IntoIterator<Item = (&'static str, HostValue)>) -> HostValue {
    HostValue::Object(items.into_iter().map(|(k, v)| (k.into(), v)).collect())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn nested_inputs_callbacks_minting_echo_and_semantic_identity() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let a = HostReference::new();
    let b = HostReference::new();
    let inputs = [
        ("a".into(), a.clone().into()),
        (
            "nested".into(),
            object([("items", HostValue::Array(vec![a.clone().into()]))]),
        ),
    ];
    let mut calls = 0;
    let result = factory.run_with_typed_host(
        "alias = a\nfirst = mint(original=nested['items'][0], data={-2: ('雪', 3)})\nsecond = echo({'refs': (a, first)})\nassert a == alias\nassert a == second['refs'][0]\nassert first == second['refs'][1]\nassert a != first\n{'refs': second['refs'], 7: [a == nested['items'][0], a != first]}",
        &inputs, &["mint".into(), "echo".into()], |name, args| {
            calls += 1;
            if name == "mint" {
                assert_eq!(args, object([
                    ("original", a.clone().into()),
                    ("data", HostValue::from(json!({"-2": ["雪", 3]}))),
                ]));
                let result = b.clone().into();
                Box::pin(async move { Ok(result) })
            } else {
                assert_eq!(name, "echo");
                echo(name, args)
            }
        },
    ).await?;
    assert_eq!(calls, 2);
    assert_eq!(
        result,
        object([
            (
                "refs",
                HostValue::Array(vec![a.clone().into(), b.clone().into()])
            ),
            ("7", HostValue::from(json!([true, true]))),
        ])
    );
    assert!(serde_json::to_value(&result).is_err());
    assert!(result.try_into_json().is_err());
    // Reattachment is explicit: the host may supply the same identity to a new run.
    assert_eq!(
        factory
            .run_with_typed_host("a", &inputs, &[], no_host)
            .await?,
        a.into()
    );
    // Existing ordinary JSON behavior is still separate.
    assert_eq!(
        factory
            .run_with_host("host(input)", &json!({"x": 1}), &["host".into()], |_, v| {
                Box::pin(async move { Ok(v) })
            })
            .await?,
        json!({"x": 1})
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn callable_inputs_and_results_preserve_targets_and_mixed_arguments() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let foo = HostReference::new();
    let bar = HostReference::new();
    let baz = HostReference::new();
    let mut calls = Vec::new();
    let mut named = 0;
    let result = factory
        .run_with_callable_host(
            r#"
alias = foo
assert foo(1, x=2) == 3
bar = mint({'original': alias})['items'][0]
baz = bar({-2: (foo, 4)}, '雪', nested=[bar, foo])
assert baz != foo and baz != bar
[baz(), alias({'x': 2}), bar]
"#,
            &[("foo".into(), foo.clone().into())],
            &["mint".into()],
            |name, args| {
                named += 1;
                assert_eq!(name, "mint");
                assert_eq!(args, object([("original", foo.clone().into())]));
                let result = object([("items", HostValue::Array(vec![bar.clone().into()]))]);
                Box::pin(async move { Ok(result) })
            },
            |target, args, kwargs| {
                calls.push((target, args, kwargs));
                let result = match calls.len() {
                    1 => HostValue::from(json!(3)),
                    2 => baz.clone().into(),
                    3 => foo.clone().into(),
                    4 => HostValue::Null,
                    _ => panic!("redispatched a restored call"),
                };
                Box::pin(async move { Ok(result) })
            },
        )
        .await?;
    assert_eq!(named, 1);
    assert_eq!(
        calls,
        vec![
            (
                foo.clone(),
                vec![json!(1).into()],
                BTreeMap::from([("x".into(), json!(2).into())])
            ),
            (
                bar.clone(),
                vec![
                    object([(
                        "-2",
                        HostValue::Array(vec![foo.clone().into(), json!(4).into()])
                    )]),
                    json!("雪").into()
                ],
                BTreeMap::from([(
                    "nested".into(),
                    HostValue::Array(vec![bar.clone().into(), foo.clone().into()])
                )])
            ),
            (baz, vec![], BTreeMap::new()),
            (foo.clone(), vec![json!({"x":2}).into()], BTreeMap::new()),
        ]
    );
    assert_eq!(
        result,
        HostValue::Array(vec![foo.into(), HostValue::Null, bar.into()])
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn only_direct_call_rejection_resumes_as_value_error() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let inputs = [("foo".into(), HostReference::new().into())];
    let mut calls = 0;
    let result = factory
        .run_with_callable_host(
            r#"
def invoke(f):
    trace = ['before']
    try:
        f(1)
        trace.append('unexpected')
    except ValueError as e:
        trace.append(str(e))
    trace.append(f(2))
    return trace
invoke(foo)
"#,
            &inputs,
            &[],
            no_host,
            |target, args, _| {
                calls += 1;
                assert_eq!(HostValue::from(target), inputs[0].1);
                assert_eq!(args, [HostValue::from(json!(calls))]);
                let first = calls == 1;
                Box::pin(async move {
                    if first {
                        Err(Error::CallRejected("not allowed".into()))
                    } else {
                        Ok(HostValue::Bool(true))
                    }
                })
            },
        )
        .await?;
    assert_eq!(
        result.try_into_json()?,
        json!(["before", "not allowed", true])
    );
    assert_eq!(calls, 2);
    let result = factory
        .run_with_callable_host("foo()", &inputs, &[], no_host, |_, _, _| {
            Box::pin(async { Err(Error::CallRejected("denied".into())) })
        })
        .await;
    assert!(
        matches!(result, Err(Error::Python(message)) if message.contains("ValueError: denied"))
    );
    let result = factory
        .run_with_callable_host(
            "try:\n    foo()\nexcept Exception:\n    pass",
            &inputs,
            &[],
            no_host,
            |_, _, _| Box::pin(async { Err(Error::HostRequest("fatal".into())) }),
        )
        .await;
    assert!(matches!(result, Err(Error::HostRequest(_))));
    let result = factory
        .run_with_callable_host(
            "try:\n    named()\nexcept Exception:\n    pass",
            &inputs,
            &["named".into()],
            |_, _| Box::pin(async { Err(Error::CallRejected("not a direct call".into())) }),
            |_, _, _| panic!("not a reference"),
        )
        .await;
    assert!(matches!(result, Err(Error::CallRejected(_))));
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn invalid_reference_arguments_raise_type_error_without_dispatch() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            value_bytes: 128,
            ..Limits::default()
        },
    )
    .await?;
    let source = r#"
class dict:
    pass
class function:
    def __repr__(self):
        return repr(foo)
deep = 1
for i in range(32):
    deep = [deep]
rejected = 0
for attempt in [lambda: foo(foo, x=foo), lambda: foo('a'*70, x='b'*70),
                lambda: foo(deep), lambda: foo(x=deep), lambda: foo(**{1: 2}),
                lambda: foo(x=1, **{'x': 2}),
                lambda: foo({1: 2, '1': 3}), lambda: foo(function()),
                lambda: foo(dict()), lambda: foo(x=dict()), lambda: foo(named),
                lambda: named(1, x=2)]:
    try:
        attempt()
    except TypeError:
        rejected += 1
rejected
"#;
    let result = factory
        .run_with_callable_host(
            source,
            &[("foo".into(), HostReference::new().into())],
            &["named".into()],
            no_host,
            |_, _, _| panic!("bad arguments reached callback"),
        )
        .await?;
    assert_eq!(result.try_into_json()?, json!(12));
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn strings_spoofs_functions_and_unknown_names_never_become_references() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let inputs = [("reference".into(), HostReference::new().into())];
    let source = r#"
rejected = 0
# Neither genuine reference invocation nor guessed/unknown calls are dispatched.
for attempt in [lambda: reference(), lambda: unknown(), lambda: unknown]:
    try:
        attempt()
    except NameError:
        rejected += 1
# The spelling seen in repr is ordinary data, never a lookup grant.
spelling = repr(reference)
def spoof():
    pass
class function:
    def __repr__(self):
        return spelling
for value in [spoof, function(), sink]:
    try:
        sink(value=value)
    except TypeError:
        rejected += 1
# A type-name impostor must not decode as a container, either.
class dict:
    pass
try:
    sink(dict())
except TypeError:
    rejected += 1
[rejected, isinstance(spelling, str)]
"#;
    assert_eq!(
        factory
            .run_with_typed_host(source, &inputs, &["sink".into()], no_host)
            .await?
            .try_into_json()?,
        json!([7, true])
    );
    let string = factory
        .run_with_typed_host("repr(reference)", &inputs, &[], no_host)
        .await?;
    assert!(matches!(string, HostValue::String(_)));
    // Even giving the string back as input does not turn it into a reference.
    assert_eq!(
        factory
            .run_with_typed_host("text", &[("text".into(), string.clone())], &[], no_host)
            .await?,
        string
    );
    for source in [
        "def spoof():\n    pass\nspoof",
        "sink",
        "{reference: 1}",
        "{1: reference, '1': reference}",
        "sink(value={1: reference, '1': reference})",
        "import json\njson.dumps({'nested': [reference]})",
    ] {
        assert!(
            matches!(
                factory
                    .run_with_typed_host(source, &inputs, &["sink".into()], no_host)
                    .await,
                Err(Error::Python(_))
            ),
            "{source}"
        );
    }
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn typed_value_admission_registry_growth_and_input_names_are_bounded() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            value_bytes: 256,
            ..Limits::default()
        },
    )
    .await?;
    let inputs: [(String, HostValue); 1] = [("reference".into(), HostReference::new().into())];
    for names in [
        vec![("x".into(), HostValue::Null), ("x".into(), HostValue::Null)],
        vec![("bad:name".into(), HostValue::Null)],
        vec![("class".into(), HostValue::Null)],
        vec![("host".into(), HostValue::Null)],
    ] {
        assert!(matches!(
            factory
                .run_with_typed_host("42", &names, &["host".into()], no_host)
                .await,
            Err(Error::Configuration(_))
        ));
    }
    let oversized_inputs = [
        ("a".into(), HostValue::from(json!("x".repeat(130)))),
        ("b".into(), HostValue::from(json!("x".repeat(130)))),
    ];
    assert!(matches!(
        factory
            .run_with_typed_host("42", &oversized_inputs, &[], no_host)
            .await,
        Err(Error::InputValue(_))
    ));
    let too_many = [("a".into(), HostValue::Array(vec![inputs[0].1.clone(); 3]))];
    assert!(matches!(
        factory
            .run_with_typed_host("42", &too_many, &[], no_host)
            .await,
        Err(Error::InputValue(_))
    ));
    for source in [
        "[reference] * 3",
        "x = reference\nfor i in range(33):\n    x = [x]\nx",
    ] {
        assert!(matches!(
            factory
                .run_with_typed_host(source, &inputs, &[], no_host)
                .await,
            Err(Error::Python(_))
        ));
    }
    assert!(matches!(
        factory
            .run_with_typed_host("host()", &[], &["host".into()], |_, _| Box::pin(async {
                Ok(HostValue::from(json!("x".repeat(300))))
            }))
            .await,
        Err(Error::HostValueLimit(_))
    ));
    assert!(matches!(
        factory
            .run_with_typed_host("host()", &[], &["host".into()], |_, _| Box::pin(async {
                Ok(HostValue::from(json!(u64::MAX)))
            }))
            .await,
        Err(Error::HostValue(_))
    ));
    // Each callback result individually fits. The third distinct identity exceeds
    // the run's retained registry cap even if Python discarded previous values.
    let mut calls = 0;
    assert!(matches!(
        factory
            .run_with_typed_host("host()\nhost()\nhost()", &[], &["host".into()], |_, _| {
                calls += 1;
                Box::pin(async { Ok(HostReference::new().into()) })
            })
            .await,
        Err(Error::Limit("host reference registry bytes"))
    ));
    assert_eq!(calls, 3);
    // Repeating an existing reference does not consume new registry entries.
    let reference = HostReference::new();
    assert_eq!(
        factory
            .run_with_typed_host(
                "a = host()\nb = host()\nc = host()\na == b == c",
                &[],
                &["host".into()],
                |_, _| {
                    let reference = reference.clone();
                    Box::pin(async move { Ok(reference.into()) })
                }
            )
            .await?,
        HostValue::Bool(true)
    );
    factory.close().await;
    Ok(())
}

fn nested(factory: CodeModeFactory, reference: HostReference, depth: usize) -> TypedHostFuture {
    Box::pin(async move {
        let inputs = [("reference".into(), reference.clone().into())];
        factory
            .run_with_typed_host(
                if depth == 0 {
                    "reference"
                } else {
                    "returned = child(value=reference)\nassert returned == reference\nreturned"
                },
                &inputs,
                &["child".into()],
                |name, args| {
                    assert_eq!(name, "child");
                    assert_eq!(args, object([("value", reference.clone().into())]));
                    nested(factory.clone(), reference.clone(), depth - 1)
                },
            )
            .await
    })
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn typed_nested_callbacks_release_the_only_worker_before_await() -> TestResult {
    let factory = CodeModeFactory::new_with_host_limits(
        worker(),
        Limits::default(),
        HostLimits {
            max_processes: 1,
            ..HostLimits::default()
        },
    )
    .await?;
    let reference = HostReference::new();
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        nested(factory.clone(), reference.clone(), 5),
    )
    .await??;
    assert_eq!(result, reference.into());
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
async fn cancellation_releases_registry_dump_callback_and_worker() -> TestResult {
    let factory = CodeModeFactory::new_with_host_limits(
        worker(),
        Limits {
            value_bytes: 128,
            ..Limits::default()
        },
        HostLimits {
            max_processes: 1,
            ..HostLimits::default()
        },
    )
    .await?;
    let inputs = [("r".into(), HostReference::new().into())];
    let names = ["host".into()];
    let dropped = Arc::new(AtomicUsize::new(0));
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut run = Box::pin(
        factory.run_with_typed_host("host(r=r)\nr", &inputs, &names, |_, _| {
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
        result = &mut run => panic!("unexpected completion {result:?}"),
        _ = rx.recv() => {},
        _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("callback never started"),
    }
    drop(run);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    for _ in 0..3 {
        assert_eq!(
            factory
                .run_with_typed_host("host(r=r)['r']", &inputs, &names, echo)
                .await?,
            inputs[0].1
        );
    }
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn registry_reservation_is_shared_fail_fast_and_released_on_completion() -> TestResult {
    // The registry itself exhausts the capacity, with no pending host callback.
    let factory = CodeModeFactory::new_with_host_limits(
        worker(),
        Limits {
            value_bytes: 256,
            ..Limits::default()
        },
        HostLimits {
            retained_state_bytes: 256,
            max_processes: 1,
            ..HostLimits::default()
        },
    )
    .await?;
    let inputs = [("r".into(), HostReference::new().into())];
    for _ in 0..3 {
        assert_eq!(
            factory
                .run_with_typed_host("r", &inputs, &[], no_host)
                .await?,
            inputs[0].1
        );
        assert!(matches!(
            factory
                .run_with_typed_host("host(r=r)", &inputs, &["host".into()], no_host)
                .await,
            Err(Error::Limit("retained state bytes"))
        ));
    }
    // JSON-only execution doesn't allocate a registry allowance.
    assert_eq!(
        factory
            .run_with_host("42", &Value::Null, &[], |_, _| panic!("unexpected"))
            .await?,
        json!(42)
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn dynamic_routes_and_cross_invocation_guesses_cannot_mint_references() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let original = HostReference::new();
    let spelling = factory
        .run_with_typed_host(
            "repr(reference)",
            &[("reference".into(), original.clone().into())],
            &[],
            no_host,
        )
        .await?;
    let HostValue::String(repr) = spelling else {
        panic!("expected repr string")
    };
    // Deliberately learn the exact old transport name, not merely an unlikely
    // guess. It is not secret, and the next invocation has no grant for it.
    let start = repr
        .find(":lockstep-reference:")
        .expect("native name in repr");
    let prefix_end = start + ":lockstep-reference:".len();
    let end = prefix_end
        + repr[prefix_end..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
    let guess = &repr[start..end];
    assert!(end > prefix_end);
    let source = r#"
errors = []
def probe(operation):
    try:
        operation()
        errors.append('ACCEPTED')
    except Exception as error:
        errors.append(type(error).__name__)
probe(lambda: guess())
probe(lambda: {'reference': guess}['reference']())
probe(lambda: guessed_reference_1())
probe(lambda: eval('guessed_reference_1()'))
probe(lambda: exec('guessed_reference_1()'))
probe(lambda: eval('guessed_reference_1'))
probe(lambda: eval(guess))
probe(lambda: eval(guess + '()'))
probe(lambda: exec(guess + '()'))
probe(lambda: globals()[guess])
probe(lambda: locals()[guess])
probe(lambda: getattr(reference, guess))
probe(lambda: getattr(type(reference), guess))
probe(lambda: type(reference)(guess))
probe(lambda: eval("__import__('builtins')." + guess))
probe(lambda: eval(guess, {guess: reference}))
import typing
class Annotated:
    value: guess
probe(lambda: typing.get_type_hints(Annotated))
# Dynamic routes may forward an already supplied value, never create a grant.
assert eval('alias', {'alias': reference}) == reference
assert eval('alias', {'alias': guess}) == guess
namespace = {'text': guess}
exec('alias = text', namespace)
assert namespace['alias'] == guess
assert eval('reference') == reference
assert locals()['reference'] == reference
assert eval('guess') == guess
# Even a nonidentifier dict key or dynamically installed attribute is just data.
class Bag:
    pass
bag = Bag()
setattr(bag, guess, guess)
assert getattr(bag, guess) == guess
sink(text=guess, keyed={guess: guess}, attribute=getattr(bag, guess))
[errors, reference]
"#;
    for admitted in [false, true] {
        let current = if admitted {
            original.clone()
        } else {
            HostReference::new()
        };
        let mut calls = 0;
        let inputs = [
            ("reference".into(), current.clone().into()),
            ("guess".into(), HostValue::String(guess.into())),
        ];
        let functions = ["sink".into()];
        let mut sink = |name: &str, args: HostValue| {
            calls += 1;
            assert_eq!(name, "sink");
            assert_eq!(
                args.clone().try_into_json().unwrap(),
                json!({"text": guess, "keyed": {guess: guess}, "attribute": guess})
            );
            echo(name, args)
        };
        let result = factory
            .run_with_typed_host(source, &inputs, &functions, &mut sink)
            .await?;
        let callable = factory
            .run_with_callable_host(source, &inputs, &functions, sink, |_, _, _| {
                panic!("synthetic lookup or ordinary data dispatched a reference")
            })
            .await?;
        assert_eq!(result, callable);
        assert_eq!(calls, 2);
        assert_eq!(
            result,
            HostValue::Array(vec![
                HostValue::from(json!([
                    "TypeError",
                    "TypeError",
                    "NameError",
                    "NameError",
                    "NameError",
                    "NameError",
                    "SyntaxError",
                    "SyntaxError",
                    "SyntaxError",
                    "NameError",
                    "KeyError",
                    "AttributeError",
                    "AttributeError",
                    "TypeError",
                    "SyntaxError",
                    "SyntaxError",
                    "SyntaxError"
                ])),
                current.into(),
            ])
        );
    }
    factory.close().await;
    Ok(())
}

#[test]
fn host_value_containers_remain_explicit_data() {
    let token_text = HostValue::String(":lockstep-reference:1".into());
    assert_eq!(
        token_text.try_into_json().unwrap(),
        json!(":lockstep-reference:1")
    );
    assert!(
        HostValue::Object(BTreeMap::from([("r".into(), HostReference::new().into())]))
            .try_into_json()
            .is_err()
    );
}
