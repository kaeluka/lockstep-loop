//! Real-process integration tests: MONTY_BIN=/absolute/path/to/monty cargo test --test worker -- --ignored
use lockstep_loop::{
    Agent, AgentConfig, Completion, FunctionTool, LlmCompletion, MessageEnvelope, Request,
    RequestKind, RunOptions, Tool, ToolCall, ToolCompletion, ToolSpec,
};
use lockstep_loop_monty::{CodeModeFactory, Error, Limits};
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
        .expect("set MONTY_BIN to the trusted Monty 1.7.0 executable")
        .into()
}
fn read_tool(value: i64, calls: Arc<AtomicUsize>) -> Arc<dyn Tool<Value>> {
    Arc::new(FunctionTool::new(
        ToolSpec::new(
            "read_value",
            "Read frozen evidence, optionally scaled",
            json!({
                "type":"object", "properties":{"scale":{"type":"integer"}}, "additionalProperties":false
            }),
        ),
        move |args| {
            calls.fetch_add(1, Ordering::SeqCst);
            json!(value * args.get("scale").and_then(Value::as_i64).unwrap_or(1))
        },
    ))
}
#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn pure_programs_receive_data_without_tools_and_propagate_failures() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let clone = factory.clone();
    let value =
        json!({"ok":false,"value":[null,true,1.5],"text":"雪\n'); raise Exception('data'); #"});
    assert_eq!(
        factory.run_pure("saved = input\nsaved", &value).await?,
        value
    );
    assert!(matches!(
        factory.run_pure("saved", &Value::Null).await,
        Err(Error::Python(_))
    ));
    assert_eq!(
        factory.run_pure("sum(input)", &json!([2, 3, 5])).await?,
        json!(10)
    );
    for source in [
        "read_value()",
        "open('/etc/hosts').read()",
        "1 / 0",
        "def invalid(",
    ] {
        assert!(
            matches!(
                factory.run_pure(source, &Value::Null).await,
                Err(Error::Python(_))
            ),
            "{source}"
        );
    }
    assert!(matches!(
        factory.run_pure("input", &json!(u64::MAX)).await,
        Err(Error::InputValue(_))
    ));
    let tool = factory.tool([])?;
    factory.close().await;
    assert!(matches!(
        clone.run_pure("1", &Value::Null).await,
        Err(Error::Closed)
    ));
    assert!(matches!(
        tool.execute(&json!({"code":"1"})).await,
        Err(Error::Closed)
    ));
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn normal_python_sequences_and_integer_mappings_cross_the_json_boundary() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    for (source, expected) in [
        ("(1, (2, 3))", json!([1, [2, 3]])),
        (
            "list(enumerate(['alpha', 'beta'], 1))",
            json!([[1, "alpha"], [2, "beta"]]),
        ),
        (
            "{i: line for i, line in enumerate(['alpha', 'beta'], 1)}",
            json!({"1":"alpha","2":"beta"}),
        ),
        ("{0: (), -7: [(2, 3)]}", json!({"0":[],"-7":[[2,3]]})),
    ] {
        assert_eq!(
            factory.run_pure(source, &Value::Null).await?,
            expected,
            "{source}"
        );
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let echo: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
        ToolSpec::new(
            "echo",
            "Echo normalized JSON data",
            json!({"type":"object"}),
        ),
        move |value| {
            count.fetch_add(1, Ordering::SeqCst);
            value.clone()
        },
    ));
    let tool = factory.tool([echo])?;
    assert_eq!(
        tool.execute(&json!({"code":"echo(value=list(enumerate(['a'], 1)))"}))
            .await?["value"],
        json!({"value":[[1,"a"]]})
    );
    assert_eq!(
        tool.execute(&json!({"code":"echo({7: (2,3)})"})).await?["value"],
        json!({"7":[2,3]})
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    for source in [
        "{1: 'integer', '1': 'string'}",
        "{'1': 'string', 1: 'integer'}",
        "({'nested': {1: 'integer', '1': 'string'}},)",
        "{2**100: 'large'}",
        "{True: 'boolean key'}",
        "echo(value={1: 'integer', '1': 'string'})",
    ] {
        assert!(
            rejected(tool.execute(&json!({"code":source})).await),
            "{source}"
        );
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "bad keys must fail before callback dispatch"
    );
    factory.close().await;
    Ok(())
}

fn rejected(value: Result<Value, Error>) -> bool {
    value.is_err() || value.unwrap()["ok"] == false
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn executes_allowlisted_tools_and_preserves_fresh_session_isolation() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let tool = factory.tool([read_tool(7, calls.clone())])?;
    let result = tool.execute(&json!({"code":"x = read_value(scale=2)\ny = read_value({'scale': 3})\n{'total': x + y, 'items': [x, y]}"})).await?;
    assert_eq!(
        result,
        json!({"ok":true,"value":{"total":35,"items":[14,21]}})
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(tool.execute(&json!({"code":"x"})).await?["ok"], false);
    assert_eq!(
        tool.execute(&json!({"code":"print('discard this'); 42"}))
            .await?,
        json!({"ok":true,"value":42})
    );
    for code in [
        "read_value(scale='bad')",
        "read_value(2)",
        "read_value({'scale':2}, scale=3)",
        "read_value(unknown=2)",
    ] {
        assert_eq!(
            tool.execute(&json!({"code":code})).await?["ok"],
            false,
            "{code}"
        );
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "invalid arguments must not invoke callbacks"
    );
    let other = factory.tool([read_tool(9, calls.clone())])?;
    assert_eq!(tool.spec(), other.spec());
    assert_eq!(
        other.execute(&json!({"code":"read_value()"})).await?["value"],
        9
    );
    assert_eq!(
        tool.execute(&json!({"code":"read_value()"})).await?["value"],
        7
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn denies_ambient_capabilities_and_freezes_clock_and_prng() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let tool = factory.tool([])?;
    for code in [
        "open('/etc/passwd').read()",
        "import socket",
        "import subprocess",
        "missing_tool()",
        "import builtins\nbuiltins.hash(list[int])",
        "list[int].__hash__()",
        "type(list[int]).__hash__(list[int])",
        "from typing import ForwardRef\nForwardRef('x').__hash__()",
        "__builtins__['hash'](list[int])",
    ] {
        assert_eq!(
            tool.execute(&json!({"code":code})).await?["ok"],
            false,
            "{code}"
        );
    }
    // These denied APIs use Monty's ambiguous RuntimeError class, also used
    // for forced resource aborts. They must fail, not become correctable data.
    for code in [
        "import os\nos.getenv('HOME')",
        "import os\nos.urandom(8)",
        "import time\ntime.sleep(1)",
    ] {
        let error = tool.execute(&json!({"code":code})).await.unwrap_err();
        assert!(
            matches!(error, Error::Sandbox(monty_pool::PoolError::Runtime(ref exception))
            if exception.exc_type() == monty_types::ExcType::RuntimeError),
            "{error:?}"
        );
        assert!(!error.is_correctable());
    }
    let code = json!({"code":"import random, time\n[random.random(), random.Random().random(), time.time(), time.process_time()]"});
    let first = tool.execute(&code).await?;
    assert_eq!(first["ok"], true);
    assert_eq!(first["value"][2], 0.0);
    assert_eq!(first["value"][3], 0.0);
    assert_eq!(first, tool.execute(&code).await?);
    for code in [
        "float('nan')",
        "float('inf')",
        "2**100",
        "{1, 2}",
        "a=[]\na.append(a)\na",
    ] {
        assert!(
            rejected(tool.execute(&json!({"code":code})).await),
            "{code}"
        );
    }
    assert_eq!(tool.execute(&json!({"code":"if :"})).await?["ok"], false);
    factory.close().await;
    Ok(())
}

// Diagnostic of an upstream limitation, NOT a passing purity/security guarantee.
// Keep it visible until an upstream deterministic worker policy replaces this behavior.
#[tokio::test]
#[ignore = "documents Monty 1.7 process-dependent hashing; requires the native worker"]
async fn documents_process_hashing_is_not_made_stable_by_seeded_random() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let tool = factory.tool([])?;
    let code = json!({"code":"hash(list[int])"});
    let mut hashes = std::collections::BTreeSet::new();
    for _ in 0..4 {
        let answer = tool.execute(&code).await?;
        assert_eq!(answer["ok"], true);
        hashes.insert(answer["value"].as_i64().unwrap());
    }
    assert!(
        hashes.len() > 1,
        "upstream behavior may have changed; revisit the documented restriction"
    );
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn callbacks_can_exceed_montys_implicit_default() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let tool = factory.tool([read_tool(1, calls.clone())])?;
    let count = monty_types::DEFAULT_MAX_SUSPENSIONS + 1;
    let code = format!("total = 0\nfor i in range({count}):\n    total += read_value()\ntotal");
    assert_eq!(
        tool.execute(&json!({"code":code})).await?,
        json!({"ok":true,"value":count})
    );
    assert_eq!(calls.load(Ordering::SeqCst), count);
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn bounds_execution_memory_values_and_host_call_loops() -> TestResult {
    let limits = Limits {
        execution_time: Duration::from_millis(100),
        wall_time: Duration::from_secs(3),
        value_bytes: 128,
        source_bytes: 1024,
        ..Limits::default()
    };
    let factory = CodeModeFactory::new(worker(), limits).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let tool = factory.tool([read_tool(1, calls.clone())])?;
    assert!(
        tool.execute(&json!({"code":"while True: pass"}))
            .await
            .is_err()
    );
    assert!(rejected(tool.execute(&json!({"code":"'x' * 1024"})).await));
    assert!(
        tool.execute(&json!({"code":"#".repeat(1025)}))
            .await
            .is_err()
    );
    assert!(rejected(
        tool.execute(&json!({"code":"while True: read_value()"}))
            .await
    ));
    assert!(calls.load(Ordering::SeqCst) > 0);
    assert!(
        tool.execute(&json!({"code":"'x' * (512 * 1024 * 1024)"}))
            .await
            .is_err()
    );
    assert_eq!(tool.execute(&json!({"code":"1+1"})).await?["value"], 2);
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn cancellation_and_host_panic_do_not_poison_future_calls() -> TestResult {
    let factory = CodeModeFactory::new(
        worker(),
        Limits {
            execution_time: Duration::from_secs(5),
            ..Limits::default()
        },
    )
    .await?;
    let tool = factory.tool([])?;
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            tool.execute(&json!({"code":"while True: pass"}))
        )
        .await
        .is_err()
    );
    assert_eq!(tool.execute(&json!({"code":"42"})).await?["value"], 42);
    let bad: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
        ToolSpec::new("bad", "panic", json!({"type":"object"})),
        |_| panic!("host test panic"),
    ));
    assert!(matches!(
        factory.tool([bad])?.execute(&json!({"code":"bad()"})).await,
        Err(Error::HostPanic(_))
    ));
    assert_eq!(tool.execute(&json!({"code":"21*2"})).await?["value"], 42);
    factory.close().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the native Monty 1.7.0 worker"]
async fn loop_replays_tools_and_branches_only_on_changed_results() -> TestResult {
    let factory = CodeModeFactory::new(worker(), Limits::default()).await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let spec = factory.tool([read_tool(0, calls.clone())])?.spec();
    let agent = Agent::new(AgentConfig::new(
        vec![MessageEnvelope::user(json!("Inspect the evidence"))],
        vec![spec],
    ))?;
    let old = agent.snapshot();
    for (values, expected_llm) in [([7, 7, 9], 3), ([7, 7, 9], 0), ([7, 7, 11], 1)] {
        let mut run = agent.start(
            vec!["a".into(), "b".into(), "c".into()],
            RunOptions::default(),
        )?;
        let mut llm = 0;
        while !run.is_done() {
            match run.next_request(RequestKind::Any).unwrap() {
                Request::Llm(request) => {
                    llm += 1;
                    let answer = request
                        .messages
                        .iter()
                        .rev()
                        .find(|m| m.role == lockstep_loop::Role::Tool);
                    let completion = if let Some(answer) = answer {
                        LlmCompletion::final_answer(
                            request.request_id.clone(),
                            answer.content.clone(),
                        )
                    } else {
                        LlmCompletion {
                            request_id: request.request_id.clone(),
                            content: Value::Null,
                            tool_calls: vec![ToolCall::new(
                                "code",
                                "codemode",
                                json!({"code":"read_value() * 2"}),
                            )],
                        }
                    };
                    run.complete(Completion::Llm(completion))?;
                }
                Request::Tool(request) => {
                    let mut results = Vec::new();
                    for env in request.env_ids {
                        let index = ["a", "b", "c"].iter().position(|id| *id == env).unwrap();
                        let tool = factory.tool([read_tool(values[index], calls.clone())])?;
                        results.push((env, tool.execute(&request.tool_call.args).await?));
                    }
                    run.complete(Completion::Tool(ToolCompletion {
                        request_id: request.request_id,
                        results,
                    }))?;
                }
            }
        }
        let result = run.result()?;
        assert_eq!(llm, expected_llm);
        for (index, env) in ["a", "b", "c"].iter().enumerate() {
            assert_eq!(
                result.results[*env],
                json!({"ok":true,"value":values[index]*2})
            );
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 9);
    assert!(
        old.root().assistant.is_none(),
        "old snapshots are not mutated"
    );
    factory.close().await;
    Ok(())
}
