use lockstep_loop::{
    Agent, AgentConfig, AgentRun, AgentRuntime, Budget, Completion, HistoryNode, LlmCompletion,
    LoopError, MessageEnvelope, Request, RequestKind, Role, RunOptions, SubagentTool,
    ToolBatchCompletion, ToolCall, ToolCompletion, ToolRequest, ToolSpec,
};
use serde_json::{Value, json};

type Run = AgentRun<Value, String>;
fn code_spec() -> ToolSpec {
    ToolSpec::new("code", "execute code", json!({"type":"object"}))
}
fn agent() -> Agent<Value, String> {
    Agent::with_comparison_key(
        AgentConfig::new(
            vec![MessageEnvelope::user(json!("task"))],
            vec![code_spec()],
        ),
        Value::to_string,
    )
    .unwrap()
}
fn start(agent: &Agent<Value, String>, envs: &[&str]) -> Run {
    agent
        .start(
            envs.iter().map(|s| s.to_string()).collect(),
            RunOptions::default(),
        )
        .unwrap()
}
fn propose(run: &mut Run, names: &[&str]) {
    let Request::Llm(request) = run.next_request(RequestKind::Llm).unwrap() else {
        panic!()
    };
    run.complete(Completion::Llm(LlmCompletion {
        request_id: request.request_id,
        content: Value::Null,
        tool_calls: names
            .iter()
            .enumerate()
            .map(|(i, name)| ToolCall {
                id: format!("call-{i}"),
                name: name.to_string(),
                args: json!({}),
            })
            .collect(),
    }))
    .unwrap();
}
fn requests(run: &mut Run) -> Vec<ToolRequest> {
    let mut result = Vec::new();
    while let Some(Request::Tool(request)) = run.next_request(RequestKind::Tool) {
        result.push(request);
    }
    result
}
fn completions(requests: &[ToolRequest]) -> Vec<ToolCompletion<Value>> {
    requests
        .iter()
        .map(|r| ToolCompletion {
            request_id: r.request_id.clone(),
            results: r
                .env_ids
                .iter()
                .map(|env| (env.clone(), json!({"observed":r.tool_call.id})))
                .collect(),
        })
        .collect()
}
fn finish(run: &mut Run, requests: &[ToolRequest], values: &[(&str, Value)]) {
    run.complete_tool_batch(ToolBatchCompletion {
        completions: completions(requests),
        finished: values
            .iter()
            .map(|(env, value)| (env.to_string(), value.clone()))
            .collect(),
    })
    .unwrap();
}

#[test]
fn actual_finish_is_done_without_an_assistant_answer_and_replays_every_call() {
    let agent = agent();
    let before = agent.snapshot();
    let mut run = agent
        .start(
            vec!["a".into()],
            RunOptions {
                feedback: None,
                budget: Some(Budget::new(1, |_| json!("budget"))),
            },
        )
        .unwrap();
    propose(&mut run, &["code", "code"]);
    let pending = requests(&mut run);
    assert_eq!(pending.len(), 2);
    assert!(!run.is_done());
    finish(&mut run, &pending, &[("a", json!({"answer":7}))]);
    assert!(run.is_done());
    assert_eq!(run.outstanding_count(), 0);
    assert_eq!(run.result().unwrap().results["a"], json!({"answer":7}));
    let saved = run.snapshot();
    assert!(before.root().assistant.is_none());
    let conversation = saved.conversations().next().unwrap();
    assert!(conversation.is_complete());
    assert_eq!(
        conversation.get_final_output_asset(),
        Some(&json!({"answer":7}))
    );
    assert!(conversation.get_last_answer_asset().is_none());
    assert_eq!(
        conversation
            .messages()
            .iter()
            .map(|m| m.role)
            .collect::<Vec<_>>(),
        vec![Role::User, Role::Assistant, Role::Tool, Role::Tool]
    );
    let mut replay = start(&agent, &["b"]);
    assert!(replay.next_request(RequestKind::Llm).is_none());
    let pending = requests(&mut replay);
    assert_eq!(pending.len(), 2);
    finish(&mut replay, &pending, &[("b", json!({"answer":7}))]);
    assert!(replay.is_done());
    assert_eq!(replay.result().unwrap().results["b"], json!({"answer":7}));
    assert_eq!(saved.root().observations[0].evidence.len(), 1);
    assert_eq!(agent.snapshot().root().observations[0].evidence.len(), 2);
}

#[test]
fn ordinary_returns_continue_and_finish_disposition_is_reobserved() {
    let agent = agent();
    let mut run = start(&agent, &["a"]);
    propose(&mut run, &["code"]);
    let pending = requests(&mut run);
    finish(&mut run, &pending, &[("a", json!(7))]);
    let mut replay = start(&agent, &["a"]);
    let pending = requests(&mut replay);
    replay
        .complete(Completion::Tool(completions(&pending).remove(0)))
        .unwrap();
    assert!(!replay.is_done());
    let Request::Llm(request) = replay.next_request(RequestKind::Llm).unwrap() else {
        panic!()
    };
    assert_eq!(request.messages.last().unwrap().role, Role::Tool);
    replay
        .complete(Completion::Llm(LlmCompletion::final_answer(
            request.request_id,
            json!("continued"),
        )))
        .unwrap();
    assert_eq!(replay.result().unwrap().results["a"], json!("continued"));
    assert_eq!(agent.snapshot().root().observations.len(), 2);
    let mut again = start(&agent, &["a"]);
    let pending = requests(&mut again);
    finish(&mut again, &pending, &[("a", json!(8))]);
    assert!(again.is_done());
    assert_eq!(again.result().unwrap().results["a"], json!(8));
    assert_eq!(agent.snapshot().root().observations.len(), 3);
}

#[test]
fn feedback_replays_whole_batch_then_appends_user_context_and_can_finish_again() {
    let agent = agent();
    let mut initial = start(&agent, &["a"]);
    propose(&mut initial, &["code", "code"]);
    let pending = requests(&mut initial);
    finish(&mut initial, &pending, &[("a", json!(7))]);
    let old = agent.snapshot();
    for (feedback, previous, revised) in [("fix it", 7, 8), ("one more", 8, 9)] {
        let mut run = agent
            .start(
                vec!["a".into()],
                RunOptions {
                    feedback: Some(json!(feedback)),
                    budget: None,
                },
            )
            .unwrap();
        let pending = requests(&mut run);
        assert_eq!(pending.len(), 2);
        finish(&mut run, &pending, &[("a", json!(7))]);
        if previous == 8 {
            let pending = requests(&mut run);
            assert_eq!(pending.len(), 1);
            finish(&mut run, &pending, &[("a", json!(8))]);
        }
        let Request::Llm(request) = run.next_request(RequestKind::Llm).unwrap() else {
            panic!()
        };
        assert_eq!(request.messages.last().unwrap().content, json!(feedback));
        assert_eq!(request.messages.last().unwrap().role, Role::User);
        assert!(
            request
                .messages
                .iter()
                .all(|m| m.role != Role::Assistant || !m.tool_calls.is_empty())
        );
        run.complete(Completion::Llm(LlmCompletion {
            request_id: request.request_id,
            content: Value::Null,
            tool_calls: vec![ToolCall {
                id: "revised".into(),
                name: "code".into(),
                args: json!({}),
            }],
        }))
        .unwrap();
        let pending = requests(&mut run);
        finish(&mut run, &pending, &[("a", json!(revised))]);
        assert_eq!(run.result().unwrap().results["a"], json!(revised));
    }
    assert!(
        old.conversations()
            .next()
            .unwrap()
            .node()
            .user_continuations
            .is_empty()
    );
    let mut inherited = start(&agent, &["new-env"]);
    for value in [7, 8, 9] {
        let pending = requests(&mut inherited);
        assert!(!pending.is_empty());
        finish(&mut inherited, &pending, &[("new-env", json!(value))]);
    }
    assert!(inherited.is_done());
    assert_eq!(inherited.result().unwrap().results["new-env"], json!(9));
}

#[test]
fn feedback_misses_changed_observations_value_or_completion_mode_without_publication() {
    let agent = agent();
    let mut initial = start(&agent, &["a"]);
    propose(&mut initial, &["code"]);
    let pending = requests(&mut initial);
    finish(&mut initial, &pending, &[("a", json!(7))]);
    let root = agent.snapshot().descriptor.root;
    for mode in 0..3 {
        let mut run = agent
            .start(
                vec!["a".into()],
                RunOptions {
                    feedback: Some(json!("fix")),
                    budget: None,
                },
            )
            .unwrap();
        let pending = requests(&mut run);
        let mut outputs = completions(&pending);
        if mode == 0 {
            outputs[0].results[0].1 = json!("changed");
        }
        let finished = match mode {
            2 => vec![],
            1 => vec![("a".into(), json!(8))],
            _ => vec![("a".into(), json!(7))],
        };
        assert_eq!(
            run.complete_tool_batch(ToolBatchCompletion {
                completions: outputs,
                finished
            }),
            Err(LoopError::FeedbackResolutionMiss)
        );
        assert!(run.is_done());
        assert!(run.result().is_err());
        assert_eq!(agent.snapshot().descriptor.root, root);
        assert_eq!(run.snapshot().descriptor.root, root);
    }
}

#[test]
fn malformed_batches_are_atomic_and_null_is_a_real_finish() {
    let agent = agent();
    let mut run = start(&agent, &["a", "b"]);
    propose(&mut run, &["code", "code"]);
    let pending = requests(&mut run);
    let original = run.snapshot().descriptor.root;
    let outputs = completions(&pending);
    let bad_batches = vec![
        ToolBatchCompletion {
            completions: vec![],
            finished: vec![],
        },
        ToolBatchCompletion {
            completions: vec![outputs[0].clone()],
            finished: vec![("a".into(), Value::Null)],
        },
        ToolBatchCompletion {
            completions: vec![outputs[0].clone(), outputs[0].clone()],
            finished: vec![],
        },
        ToolBatchCompletion {
            completions: outputs.clone(),
            finished: vec![("alien".into(), Value::Null)],
        },
        ToolBatchCompletion {
            completions: outputs.clone(),
            finished: vec![("a".into(), json!(1)), ("a".into(), json!(2))],
        },
        ToolBatchCompletion {
            completions: vec![
                ToolCompletion {
                    request_id: outputs[0].request_id.clone(),
                    results: vec![("a".into(), json!(0))],
                },
                outputs[1].clone(),
            ],
            finished: vec![],
        },
    ];
    for batch in bad_batches {
        assert!(run.complete_tool_batch(batch).is_err());
        assert_eq!(run.outstanding_count(), 2);
        assert_eq!(run.snapshot().descriptor.root, original);
    }
    finish(
        &mut run,
        &pending,
        &[("a", Value::Null), ("b", Value::Null)],
    );
    assert_eq!(run.result().unwrap().results["a"], Value::Null);
    let snapshot = run.snapshot();
    let endpoint = snapshot.conversations().next().unwrap().node().clone();
    let bytes = serde_json::to_vec(&endpoint).unwrap();
    let decoded: HistoryNode<Value> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded.tool_finish.unwrap().value, Value::Null);
    let legacy: HistoryNode<Value> = serde_json::from_value(json!({"assistant":null,"env_ids":[],"observations":[],"subagents":[],"user_continuations":[]})).unwrap();
    assert!(legacy.tool_finish.is_none());
}

#[test]
fn one_environment_can_finish_while_another_continues() {
    let agent = agent();
    let mut run = start(&agent, &["a", "b"]);
    propose(&mut run, &["code"]);
    let pending = requests(&mut run);
    finish(&mut run, &pending, &[("a", json!(7))]);
    assert!(!run.is_done());
    let Request::Llm(request) = run.next_request(RequestKind::Llm).unwrap() else {
        panic!()
    };
    assert_eq!(request.env_ids, vec!["b"]);
    run.complete(Completion::Llm(LlmCompletion::final_answer(
        request.request_id,
        json!(9),
    )))
    .unwrap();
    let result = run.result().unwrap();
    assert_eq!(result.results["a"], json!(7));
    assert_eq!(result.results["b"], json!(9));
    assert_eq!(result.classes.len(), 2);
}

#[test]
fn coarse_equivalence_preserves_actual_terminal_values_in_results_and_evidence() {
    let agent = Agent::with_comparison_key(
        AgentConfig::new(
            vec![MessageEnvelope::user(json!("task"))],
            vec![code_spec()],
        ),
        |_| "same".into(),
    )
    .unwrap();
    let mut run = start(&agent, &["a", "b"]);
    propose(&mut run, &["code"]);
    let pending = requests(&mut run);
    finish(&mut run, &pending, &[("a", json!(7)), ("b", json!(8))]);
    let result = run.result().unwrap();
    assert_eq!(result.classes.len(), 1);
    assert_eq!(result.results["a"], json!(7));
    assert_eq!(result.results["b"], json!(8));
    assert_eq!(
        result.snapshot.root().observations[0].evidence[1]
            .tool_finish
            .as_ref()
            .unwrap()
            .value,
        json!(8)
    );
    let mut replay = start(&agent, &["c"]);
    let pending = requests(&mut replay);
    finish(&mut replay, &pending, &[("c", json!(9))]);
    assert_eq!(replay.result().unwrap().results["c"], json!(9));
    let snapshot = agent.snapshot();
    assert_eq!(
        snapshot
            .conversations()
            .next()
            .unwrap()
            .get_final_output_asset(),
        Some(&json!(7))
    );
}

#[test]
fn already_completed_siblings_count_but_unfinished_children_cannot_be_bypassed() {
    let child = SubagentTool::new(
        ToolSpec::new("child", "child", json!({})),
        |_| vec![MessageEnvelope::user(json!("child"))],
        |_| vec![code_spec()],
        1,
    );
    let agent = Agent::with_comparison_key(
        AgentConfig::new(
            vec![MessageEnvelope::user(json!("task"))],
            vec![code_spec()],
        )
        .with_subagents(vec![child]),
        Value::to_string,
    )
    .unwrap();
    let mut run = start(&agent, &["a"]);
    propose(&mut run, &["child", "code"]);
    let parent_tools = requests(&mut run);
    assert_eq!(parent_tools.len(), 1);
    assert!(
        run.complete_tool_batch(ToolBatchCompletion {
            completions: completions(&parent_tools),
            finished: vec![("a".into(), json!(9))]
        })
        .is_err()
    );
    propose(&mut run, &["code"]);
    let child_tools = requests(&mut run);
    assert_eq!(child_tools.len(), 1);
    finish(&mut run, &child_tools, &[("a", json!(7))]);
    finish(&mut run, &parent_tools, &[("a", json!(9))]);
    let result = run.result().unwrap();
    assert_eq!(result.results["a"], json!(9));
    let snapshot = result.snapshot;
    assert_eq!(
        snapshot
            .child(&snapshot.root().subagents[0])
            .conversations()
            .next()
            .unwrap()
            .get_final_output_asset(),
        Some(&json!(7))
    );
}

#[test]
fn mismatching_observation_does_not_load_its_unselected_terminal_record() {
    let agent = agent();
    let mut first = start(&agent, &["a"]);
    propose(&mut first, &["code"]);
    let pending = requests(&mut first);
    finish(&mut first, &pending, &[("a", json!(1))]);
    let mut second = start(&agent, &["b"]);
    let pending = requests(&mut second);
    let mut different = completions(&pending);
    different[0].results[0].1 = json!("different");
    second
        .complete_tool_batch(ToolBatchCompletion {
            completions: different,
            finished: vec![("b".into(), json!(2))],
        })
        .unwrap();
    let snapshot = second.snapshot();
    let unused = snapshot.root().observations[0].continuation.clone();
    let records = snapshot
        .records_since(None)
        .collect::<std::collections::BTreeMap<_, _>>();
    let store = lockstep_loop::RecordStore::with_loader("lazy", move |reference| {
        assert_ne!(
            reference, &unused,
            "unmatched observation must not resolve its continuation"
        );
        records[reference].clone()
    });
    let restored = Agent::from_snapshot_by(
        lockstep_loop::AgentSnapshot {
            descriptor: snapshot.descriptor.clone(),
            store,
        },
        AgentRuntime::default(),
        Value::to_string,
    )
    .unwrap();
    let mut replay = start(&restored, &["b"]);
    let pending = requests(&mut replay);
    let mut different = completions(&pending);
    different[0].results[0].1 = json!("different");
    replay
        .complete_tool_batch(ToolBatchCompletion {
            completions: different,
            finished: vec![("b".into(), json!(2))],
        })
        .unwrap();
    assert_eq!(replay.result().unwrap().results["b"], json!(2));
}

#[test]
fn batches_cannot_mix_refined_branches_and_can_finish_after_an_ordinary_sibling() {
    let agent = agent();
    let mut run = start(&agent, &["a", "b"]);
    propose(&mut run, &["code"]);
    let pending = requests(&mut run);
    let mut separate = completions(&pending).remove(0);
    separate.results[0].1 = json!("a");
    separate.results[1].1 = json!("b");
    run.complete(Completion::Tool(separate)).unwrap();
    propose(&mut run, &["code", "code"]);
    propose(&mut run, &["code", "code"]);
    let pending = requests(&mut run);
    assert_eq!(pending.len(), 4);
    let foreign = vec![pending[0].clone(), pending[2].clone()];
    assert!(
        run.complete_tool_batch(ToolBatchCompletion {
            completions: completions(&foreign),
            finished: vec![],
        })
        .is_err()
    );
    assert_eq!(run.outstanding_count(), 4);
    for group in pending.chunks(2) {
        let env = group[0].env_ids[0].clone();
        run.complete(Completion::Tool(completions(&group[..1]).remove(0)))
            .unwrap();
        finish(&mut run, &group[1..], &[(&env, json!(env))]);
    }
    let result = run.result().unwrap();
    assert_eq!(result.results["a"], json!("a"));
    assert_eq!(result.results["b"], json!("b"));
}

#[test]
fn immutable_record_roundtrip_can_resume_feedback_without_synthetic_messages() {
    let agent = agent();
    let mut run = start(&agent, &["a"]);
    propose(&mut run, &["code"]);
    let pending = requests(&mut run);
    finish(&mut run, &pending, &[("a", json!({"actual":"asset"}))]);
    let snapshot = run.snapshot();
    let records = snapshot
        .records_since(None)
        .map(|(r, n)| (r, serde_json::to_vec(n.as_ref()).unwrap()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let store = lockstep_loop::RecordStore::with_loader("restored", move |r| {
        std::sync::Arc::new(serde_json::from_slice::<HistoryNode<Value>>(&records[r]).unwrap())
    });
    let restored = Agent::from_snapshot_by(
        lockstep_loop::AgentSnapshot {
            descriptor: snapshot.descriptor.clone(),
            store,
        },
        AgentRuntime::default(),
        Value::to_string,
    )
    .unwrap();
    let mut run = restored
        .start(
            vec!["a".into()],
            RunOptions {
                feedback: Some(Value::Null),
                budget: None,
            },
        )
        .unwrap();
    let pending = requests(&mut run);
    finish(&mut run, &pending, &[("a", json!({"actual":"asset"}))]);
    let Request::Llm(request) = run.next_request(RequestKind::Llm).unwrap() else {
        panic!()
    };
    assert_eq!(request.messages.last().unwrap().content, Value::Null);
    assert_eq!(request.messages.last().unwrap().role, Role::User);
}
