//! Safety-gate diagnostics, NOT a host-reference API or an authorization codec.
//! These tests document why Monty 1.7.0's empty host instances do not satisfy
//! immutable reference semantics. Run with the trusted MONTY_BIN and --ignored.
use std::{path::PathBuf, time::Duration};

use monty_pool::{Pool, PoolConfig, ReplConfig, ResumeValue, TurnEvent, on_print_sync};
use monty_types::{ExcType, MontyException, MontyObject, MontyUuid, unstable};

type TestResult = Result<(), Box<dyn std::error::Error>>;
const CLASS_ID: MontyUuid = MontyUuid::from_u128(1);
const INSTANCE_ID: MontyUuid = MontyUuid::from_u128(2);

fn reference(id: MontyUuid) -> MontyObject {
    MontyObject::class_instance(
        MontyObject::class_type("HostReference", CLASS_ID, true, false, []),
        id,
        [],
    )
}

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

fn assert_native_identity(value: &MontyObject, expected: MontyUuid, attr_count: usize) {
    let (graph, root) = unstable::graph_parts(value);
    let unstable::MontyNode::ClassInstance {
        class_type,
        instance_id,
        attrs,
    } = graph.node(root)
    else {
        panic!("not a native class instance: {value:?}");
    };
    assert_eq!(*instance_id, expected);
    assert_eq!(attrs.len(), attr_count);
    let unstable::MontyNode::ClassType(class) = graph.node(*class_type) else {
        panic!("not a native class");
    };
    assert!(class.host_defined);
    assert!(!class.is_dataclass);
    assert_eq!(class.id, CLASS_ID);
    assert!(class.attrs.is_empty());
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0; documents a safety-gate failure"]
async fn empty_host_instance_is_mutable_but_attrs_do_not_rewrite_native_identity() -> TestResult {
    let pool = pool().await?;
    let mut session = pool.checkout(&ReplConfig::default()).await?;
    let event = session
        .feed(
            "reference.extra = 42\nreference.instance_id = 999\nreference.__class__ = int\nassert type(reference) is reference.__class__\nreference",
            vec![("reference".into(), reference(INSTANCE_ID))],
            vec![],
            true,
            &mut on_print_sync(|_, _| {}),
        )
        .await?;
    let TurnEvent::Complete(value) = event else {
        panic!("unexpected suspension: {event:?}");
    };
    // All three assignments succeed, including guessed identity metadata.
    // The true native identity remains intact, but the object is NOT immutable.
    assert_native_identity(&value, INSTANCE_ID, 3);
    let _ = session.terminate().await;
    pool.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0; documents a safety-gate failure"]
async fn native_wire_ids_survive_restore_but_host_echo_does_not_preserve_python_identity()
-> TestResult {
    let pool = pool().await?;
    let config = ReplConfig::default();
    let mut session = pool.checkout(&config).await?;
    let mut print = on_print_sync(|_, _| {});
    let event = session
        .feed(
            "alias = reference\nreturned = echo(reference)\n[reference is alias, reference is returned, reference == other, reference == returned]",
            vec![
                ("reference".into(), reference(INSTANCE_ID)),
                ("other".into(), reference(MontyUuid::from_u128(3))),
                ("echo".into(), MontyObject::function("echo", None)),
            ],
            vec![],
            true,
            &mut print,
        )
        .await?;
    let TurnEvent::FunctionCall {
        function_name,
        args,
        object_id: None,
        ..
    } = event
    else {
        panic!("unexpected event: {event:?}");
    };
    assert_eq!(function_name, "echo");
    let original = args.args().next().unwrap().to_owned();
    assert_native_identity(&original, INSTANCE_ID, 0);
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
        panic!("unexpected restored event: {restored:?}");
    };
    let restored_arg = args.args().next().unwrap().to_owned();
    assert_native_identity(&restored_arg, INSTANCE_ID, 0);
    assert_eq!(restored_arg, original);
    let event = session
        .resume(ResumeValue::Return(original), &mut print)
        .await?;
    let TurnEvent::Complete(value) = event else {
        panic!("unexpected event: {event:?}");
    };
    // Existing aliases survive. Importing the same native reference creates a
    // different Python object. Distinct empty references nevertheless compare ==.
    assert_eq!(
        value,
        MontyObject::list([true, false, true, true].map(MontyObject::bool))
    );
    let _ = session.terminate().await;
    pool.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires native Monty 1.7.0; supplementary safety-gate probes"]
async fn constructors_subclassing_copying_and_json_probes() -> TestResult {
    let pool = pool().await?;
    let mut session = pool.checkout(&ReplConfig::default()).await?;
    let mut print = on_print_sync(|_, _| {});
    let source = r#"
import copy
import json
results = []
def probe(name, operation):
    try:
        operation()
        results.append(name + ': accepted')
    except Exception as error:
        results.append(name + ': ' + type(error).__name__)
probe('__class__()', lambda: reference.__class__())
reference_type = reference.__class__
probe('stored __class__()', lambda: reference_type())
probe('type()', lambda: type(reference)())
probe('guessed constructor ID', lambda: type(reference)(instance_id=2))
probe('__new__', lambda: type(reference).__new__(type(reference)))
try:
    class Derived(type(reference)):
        pass
    results.append('subclass: accepted')
except Exception as error:
    results.append('subclass: ' + type(error).__name__)
probe('copy', lambda: copy.copy(reference))
probe('deepcopy', lambda: copy.deepcopy(reference))
probe('json', lambda: json.dumps(reference))
probe('nested json', lambda: json.dumps({'ref': [reference]}))
results
"#;
    let mut event = session
        .feed(
            source,
            vec![("reference".into(), reference(INSTANCE_ID))],
            vec![],
            true,
            &mut print,
        )
        .await?;
    let mut denied_constructors = 0;
    let value = loop {
        event = match event {
            TurnEvent::Complete(value) => break value,
            TurnEvent::FunctionCall {
                function_name,
                object_id,
                ..
            } => {
                assert_eq!(object_id, Some(CLASS_ID));
                assert_eq!(function_name, "__call__");
                denied_constructors += 1;
                session
                    .resume(
                        ResumeValue::Error(MontyException::new(
                            ExcType::TypeError,
                            Some("host construction denied".into()),
                        )),
                        &mut print,
                    )
                    .await?
            }
            other => panic!("unexpected event: {other:?}"),
        };
    };
    eprintln!("constructor/copy/serialization probe: {value:?}");
    assert_eq!(denied_constructors, 3);
    assert_eq!(
        value,
        MontyObject::list(
            [
                "__class__(): AttributeError",
                "stored __class__(): TypeError",
                "type(): TypeError",
                "guessed constructor ID: TypeError",
                "__new__: AttributeError",
                "subclass: TypeError",
                "copy: TypeError",
                "deepcopy: TypeError",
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
