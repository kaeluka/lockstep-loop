use lockstep_loop::{
    AgentDescriptor, BatchLoop, BatchResult, Budget, Completion, LlmCompletion, LoopConfig,
    LoopError, RecordStore, Request, RequestKind, SubagentTool, ToolCall, ToolCompletion, ToolSpec,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec::new("read", "read-only", json!({})),
        ToolSpec::new("other", "read-only", json!({})),
    ]
}
fn config() -> LoopConfig<String> {
    LoopConfig::new(
        vec![lockstep_loop::MessageEnvelope::user("inspect".into())],
        vec!["e".into()],
        specs(),
    )
}
fn drive(
    mut loop_: BatchLoop<String>,
    implementation: impl Fn(&Value) -> String,
    provider: impl Fn() -> String,
) -> (BatchResult<String>, usize) {
    let mut llms = 0;
    while !loop_.is_done() {
        let reply = match loop_.next_request(RequestKind::Any).unwrap() {
            Request::Llm(r) => {
                llms += 1;
                Completion::Llm(if r.messages.len() == 1 {
                    LlmCompletion {
                        request_id: r.request_id,
                        content: "read".into(),
                        tool_calls: vec![ToolCall::new("r", "read", json!({}))],
                    }
                } else {
                    LlmCompletion::final_answer(r.request_id, provider())
                })
            }
            Request::Tool(r) => Completion::Tool(ToolCompletion {
                request_id: r.request_id,
                results: r
                    .env_ids
                    .into_iter()
                    .map(|e| (e, implementation(&r.tool_call.args)))
                    .collect(),
            }),
        };
        loop_.complete(reply).unwrap();
    }
    (loop_.result().unwrap(), llms)
}
fn answer() -> String {
    "answer".into()
}

#[test]
fn changed_implementation_reuses_equal_outputs_and_branches_on_different_outputs() {
    let (original, count) = drive(BatchLoop::new(config()).unwrap(), |_| "same".into(), answer);
    assert_eq!(count, 2);
    let old = original.snapshot().clone();
    let (same, count) = drive(
        BatchLoop::new(config().with_snapshot(old.clone())).unwrap(),
        |_| ["sa", "me"].concat(),
        answer,
    );
    assert_eq!(count, 0);
    assert_eq!(same.results, original.results);
    let (changed, count) = drive(
        BatchLoop::new(config().with_snapshot(same.into_snapshot())).unwrap(),
        |_| "different".into(),
        answer,
    );
    assert_eq!(count, 1);
    assert_eq!(changed.snapshot().root().observations.len(), 2);
    assert_eq!(old.root().observations.len(), 1);
    for value in ["same", "different"] {
        let (_, count) = drive(
            BatchLoop::new(config().with_snapshot(changed.snapshot().clone())).unwrap(),
            |_| value.into(),
            answer,
        );
        assert_eq!(count, 0);
    }
    let mut reordered = config().with_snapshot(old);
    reordered.tool_specs.reverse();
    assert!(matches!(
        BatchLoop::new(reordered),
        Err(LoopError::IncompatibleHistory)
    ));
}

#[test]
fn provider_policy_is_caller_owned_not_inferred() {
    let (old, _) = drive(
        BatchLoop::new(config()).unwrap(),
        |_| "same ".into(),
        answer,
    );
    let (replay, count) = drive(
        BatchLoop::new(config().with_snapshot(old.snapshot().clone())).unwrap(),
        |_| "same ".into(),
        || panic!("external provider change does not invalidate recorded turns"),
    );
    assert_eq!(count, 0);
    assert_eq!(replay.results, old.results);
    let root = replay.snapshot().root();
    let evidence: Vec<_> = root.observations[0]
        .evidence
        .iter()
        .map(|e| e.outputs[0].tool_output.as_str())
        .collect();
    assert_eq!(evidence, ["same ", "same "]);
}

#[test]
fn child_query_and_execution_reuse_structural_configuration() {
    let tool = SubagentTool::new(
        ToolSpec::new("child", "", json!({})),
        |_| {
            vec![lockstep_loop::MessageEnvelope::user(
                "child prompt".to_owned(),
            )]
        },
        |_| vec![specs()[0].clone()],
        1,
    )
    .with_subagents(vec![]);
    let mut selected: Option<AgentDescriptor<String>> = None;
    let store = RecordStore::new("child-reuse");
    let queries = Arc::new(Mutex::new(vec![]));
    for _ in 0..3 {
        let candidate = selected.clone();
        let seen = queries.clone();
        let c = LoopConfig::new(
            vec![lockstep_loop::MessageEnvelope::user("parent".to_owned())],
            vec!["e".into()],
            vec![],
        )
        .with_subagent(tool.clone())
        .with_record_store(store.clone())
        .with_agent_resolver(move |q| {
            seen.lock().unwrap().push(q.clone());
            Ok(candidate.as_ref().filter(|d| d.query() == *q).cloned())
        });
        let mut loop_ = BatchLoop::new(c).unwrap();
        let r = loop_.next_request(RequestKind::Any).unwrap();
        loop_
            .complete(Completion::Llm(LlmCompletion {
                request_id: r.request_id().into(),
                content: "delegate".into(),
                tool_calls: vec![ToolCall::new("c", "child", json!({}))],
            }))
            .unwrap();
        let mut child_llms = 0;
        while !loop_.is_done() {
            let reply = match loop_.next_request(RequestKind::Any).unwrap() {
                Request::Llm(r) => {
                    if r.messages[0].content == "parent" {
                        Completion::Llm(LlmCompletion::final_answer(
                            r.request_id,
                            r.messages.last().unwrap().content.clone(),
                        ))
                    } else {
                        child_llms += 1;
                        let calls = if r.messages.len() == 1 {
                            vec![ToolCall::new("r", "read", json!({}))]
                        } else {
                            vec![]
                        };
                        Completion::Llm(LlmCompletion {
                            request_id: r.request_id,
                            content: "child answer".into(),
                            tool_calls: calls,
                        })
                    }
                }
                Request::Tool(r) => Completion::Tool(ToolCompletion {
                    request_id: r.request_id,
                    results: vec![("e".into(), "same".into())],
                }),
            };
            loop_.complete(reply).unwrap();
        }
        assert_eq!(child_llms, if selected.is_none() { 2 } else { 0 });
        let result = loop_.result().unwrap();
        let update = &result.child_updates()[0];
        assert_eq!(update.base, selected);
        selected = Some(update.snapshot().descriptor.clone());
    }
    let queries = queries.lock().unwrap();
    assert_eq!(queries[0], queries[1]);
    assert_eq!(queries[1], queries[2]);
}

#[test]
fn child_structural_identity_and_fresh_budget() {
    let tool = SubagentTool::new(
        ToolSpec::new("child", "", json!({})),
        |_| vec![lockstep_loop::MessageEnvelope::user("child".to_owned())],
        |_| vec![],
        1,
    )
    .with_subagents(vec![]);
    let mut loop_ = BatchLoop::new(config().with_subagent(tool.clone())).unwrap();
    let r = loop_.next_request(RequestKind::Any).unwrap();
    loop_
        .complete(Completion::Llm(LlmCompletion::final_answer(
            r.request_id(),
            "done".into(),
        )))
        .unwrap();
    let mut replay = BatchLoop::new(
        config()
            .with_subagent(tool.clone())
            .with_snapshot(loop_.snapshot()),
    )
    .unwrap();
    assert!(replay.is_done());
    let mut fresh = BatchLoop::new(
        config()
            .with_subagent(tool)
            .with_budget(Budget::new(1, |_| "stop".into())),
    )
    .unwrap();
    assert!(fresh.snapshot().root().assistant.is_none());
    let request = fresh.next_request(RequestKind::Any).unwrap();
    fresh
        .complete(Completion::Llm(LlmCompletion::final_answer(
            request.request_id(),
            "done".into(),
        )))
        .unwrap();
    assert_eq!(
        fresh
            .result()
            .unwrap()
            .snapshot()
            .root()
            .assistant
            .as_ref()
            .unwrap()
            .content,
        "done"
    );
}
