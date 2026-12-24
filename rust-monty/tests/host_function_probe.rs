//! Real-worker native-function safety-gate probes; no reference codec is assumed.
use std::{path::PathBuf, time::Duration};

use monty_pool::{Pool, PoolConfig, ReplConfig, ResumeValue, TurnEvent, on_print_sync};
use monty_types::{MontyObject, unstable};

type TestResult = Result<(), Box<dyn std::error::Error>>;

async fn pool() -> Result<Pool, monty_pool::PoolError> {
    let worker = PathBuf::from(std::env::var_os("MONTY_BIN").expect("set trusted MONTY_BIN"));
    assert!(worker.is_absolute());
    let mut config = PoolConfig::subprocess(worker);
    config.min_processes = 0;
    config.max_processes = 1;
    config.max_checkouts_per_worker = Some(1);
    config.checkout_timeout = Some(Duration::from_secs(10));
    config.request_timeout = Some(Duration::from_secs(10));
    config.auto_resume = false;
    config.stream_async_calls = false;
    Pool::new(config).await
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn native_functions_preserve_distinctness_and_echo_identity_across_restore() -> TestResult {
    let pool = pool().await?;
    let config = ReplConfig::default();
    let mut session = pool.checkout(&config).await?;
    let mut print = on_print_sync(|_, _| {});
    let native = MontyObject::function(":reference:1", None);
    let event = session.feed(
        "alias = reference\nreturned = echo(reference)\n[reference is alias, reference is returned, reference == returned, reference is other, reference == other]",
        vec![
            ("reference".into(), native.clone()),
            ("other".into(), MontyObject::function(":reference:2", None)),
            ("echo".into(), MontyObject::function("echo", None)),
        ], vec![], true, &mut print,
    ).await?;
    let TurnEvent::FunctionCall {
        args,
        object_id: None,
        ..
    } = event
    else {
        panic!("{event:?}")
    };
    let before = args.args().next().unwrap().to_owned();
    assert_eq!(before, native);
    let dump = session.dump().await?;
    let _ = session.terminate().await;
    let mut session = pool.checkout(&config).await?;
    let (restored, _) = session.restore(dump, vec![], &mut print).await?;
    let Some(TurnEvent::FunctionCall {
        args,
        object_id: None,
        ..
    }) = restored
    else {
        panic!("{restored:?}")
    };
    assert_eq!(args.args().next().unwrap().to_owned(), native);
    let event = session
        .resume(ResumeValue::Return(before), &mut print)
        .await?;
    let TurnEvent::Complete(value) = event else {
        panic!("{event:?}")
    };
    assert_eq!(
        value,
        MontyObject::list([true, true, true, false, false].map(MontyObject::bool))
    );
    let _ = session.terminate().await;
    pool.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn native_function_mutation_construction_copy_and_serialization() -> TestResult {
    let pool = pool().await?;
    let mut session = pool.checkout(&ReplConfig::default()).await?;
    let mut print = on_print_sync(|_, _| {});
    let source = r#"
import copy
import json
results = []
def probe(name, operation):
    try:
        value = operation()
        results.append(name + ': accepted')
    except Exception as error:
        results.append(name + ': ' + type(error).__name__)
def mutate():
    reference.extra = 42
def rename():
    reference.__name__ = ':reference:2'
def reclass():
    reference.__class__ = int
probe('attr', mutate)
probe('setattr', lambda: setattr(reference, 'x', 1))
probe('name', lambda: reference.__name__)
probe('rename', rename)
probe('reclass', reclass)
probe('class constructor', lambda: reference.__class__(':reference:2'))
probe('type constructor', lambda: type(reference)(':reference:2'))
probe('__new__', lambda: type(reference).__new__(type(reference), ':reference:2'))
try:
    class Derived(type(reference)):
        pass
    results.append('subclass: accepted')
except Exception as error:
    results.append('subclass: ' + type(error).__name__)
assert copy.copy([reference])[0] == reference
probe('copy', lambda: copy.copy(reference))
probe('deepcopy', lambda: copy.deepcopy(reference))
probe('nested deepcopy', lambda: copy.deepcopy([reference]))
probe('json', lambda: json.dumps(reference))
probe('nested json', lambda: json.dumps([{'ref': reference}]))
results
"#;
    let event = session
        .feed(
            source,
            vec![(
                "reference".into(),
                MontyObject::function(":reference:1", None),
            )],
            vec![],
            true,
            &mut print,
        )
        .await?;
    let TurnEvent::Complete(value) = event else {
        panic!("{event:?}")
    };
    assert_eq!(
        value,
        MontyObject::list(
            [
                "attr: AttributeError",
                "setattr: AttributeError",
                "name: AttributeError",
                "rename: AttributeError",
                "reclass: AttributeError",
                "class constructor: AttributeError",
                "type constructor: TypeError",
                "__new__: TypeError",
                "subclass: TypeError",
                "copy: TypeError",
                "deepcopy: TypeError",
                "nested deepcopy: TypeError",
                "json: TypeError",
                "nested json: TypeError",
            ]
            .map(MontyObject::string)
        )
    );
    let _ = session.terminate().await;
    pool.close().await;
    Ok(())
}

/// Undefined call identifiers really do synthesize external calls; this must
/// not be mistaken for host-only provenance of arbitrary Function nodes.
#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn synthetic_identifier_calls_and_dynamic_evaluation_are_observed_directly() -> TestResult {
    let pool = pool().await?;
    for expression in [
        "guessed_reference_1()",
        "eval('guessed_reference_1()')",
        "exec('guessed_reference_1()')",
    ] {
        let mut session = pool.checkout(&ReplConfig::default()).await?;
        let mut print = on_print_sync(|_, _| {});
        let source = format!(
            "try:\n    {expression}\nexcept NameError:\n    pass\ntry:\n    guessed_reference_1\nexcept NameError:\n    pass\n42"
        );
        let event = session
            .feed(source, vec![], vec![], true, &mut print)
            .await?;
        assert!(
            matches!(&event, TurnEvent::FunctionCall { function_name, object_id: None, .. }
                if function_name == "guessed_reference_1"),
            "{expression}: {event:?}"
        );
        // Unlike callable lookup, ordinary lookup asks the host for a value.
        let event = session.resume(ResumeValue::NotFound, &mut print).await?;
        assert!(
            matches!(&event, TurnEvent::NameLookup { name, object_id: None, .. }
                if name == "guessed_reference_1"),
            "{expression}: {event:?}"
        );
        let event = session.resume_name_lookup(None, &mut print).await?;
        assert!(matches!(event, TurnEvent::Complete(value) if value == MontyObject::int(42)));
        let _ = session.terminate().await;
    }
    pool.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0"]
async fn sandbox_function_with_same_name_is_not_a_native_function_node() -> TestResult {
    let pool = pool().await?;
    let mut session = pool.checkout(&ReplConfig::default()).await?;
    let event = session
        .feed(
            "def spoof():\n    pass\n[native, spoof, native == spoof]",
            vec![("native".into(), MontyObject::function("spoof", None))],
            vec![],
            true,
            &mut on_print_sync(|_, _| {}),
        )
        .await?;
    let TurnEvent::Complete(value) = event else {
        panic!("{event:?}")
    };
    let items = value.as_ref().items().unwrap();
    assert!(
        matches!(unstable::node(items[0]), unstable::MontyNode::Function { name, .. } if name == "spoof")
    );
    assert!(matches!(
        unstable::node(items[1]),
        unstable::MontyNode::Repr(_)
    ));
    assert_eq!(items[2].as_bool(), Some(false));
    let _ = session.terminate().await;
    pool.close().await;
    Ok(())
}
