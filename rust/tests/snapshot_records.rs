use lockstep_loop::{
    Agent, AgentConfig, AgentDescriptor, AgentRun, AgentRuntime, AgentSnapshot, ChildAgentRun,
    Completion, EnvObservation, HistoryNode, LlmCompletion, MessageEnvelope, NodeRef, Observation,
    OutputRecord, RecordStore, Request, RequestKind, RunOptions, SubagentRecord, SubagentTool,
    ToolCall, ToolCompletion, ToolSpec, UserContinuation,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Barrier, Mutex};

fn descriptor<P>(root: NodeRef) -> AgentDescriptor<P> {
    AgentDescriptor {
        initial_messages: vec![],
        tools: vec![],
        root,
        subagents: vec![],
    }
}

fn snapshot<P>(store: &RecordStore<P>, root: NodeRef) -> AgentSnapshot<P> {
    AgentSnapshot {
        descriptor: descriptor(root),
        store: store.clone(),
    }
}

fn links<P>(references: &[NodeRef]) -> HistoryNode<P> {
    HistoryNode {
        observations: references
            .iter()
            .map(|r| Observation {
                representative: vec![],
                evidence: vec![],
                continuation: r.clone(),
            })
            .collect(),
        ..HistoryNode::default()
    }
}

fn refs<P>(value: &AgentSnapshot<P>, base: Option<&AgentSnapshot<P>>) -> BTreeSet<NodeRef> {
    value.records_since(base).map(|(r, _)| r).collect()
}

#[test]
fn full_export_reachable_only_deduplicated_and_retryable() {
    let store = RecordStore::<String>::new("full");
    let orphan = store.put(HistoryNode::default());
    let leaf = store.put(HistoryNode::default());
    let middle = store.put(links(std::slice::from_ref(&leaf)));
    let root = store.put(links(&[leaf.clone(), middle.clone(), leaf.clone()]));
    let value = snapshot(&store, root.clone());
    let expected = BTreeSet::from([root, middle, leaf]);
    assert_eq!(refs(&value, None), expected);
    assert_eq!(refs(&value, None), expected);
    assert!(!refs(&value, None).contains(&orphan));
    assert_eq!(store.records().len(), 4);
    for (r, node) in value.records_since(None) {
        assert!(Arc::ptr_eq(&node, &store.load(&r)));
    }
}

#[test]
fn equal_roots_need_no_loads_even_across_independent_stores_and_configuration() {
    let root = NodeRef {
        namespace: "durable".into(),
        index: 7,
    };
    let old = snapshot(
        &RecordStore::<String>::with_loader("old", |_| panic!("no loads")),
        root.clone(),
    );
    let mut new = snapshot(
        &RecordStore::with_loader("new", |_| panic!("no loads")),
        root,
    );
    new.descriptor.initial_messages = vec![MessageEnvelope::system("different config".into())];
    assert_eq!(new.records_since(Some(&old)).count(), 0);
    assert_eq!(old.records_since(Some(&new)).count(), 0);
}

#[test]
fn delta_indexes_base_but_prunes_shared_subtrees_in_new_store() {
    let store = RecordStore::<String>::new("tree");
    let stable_leaf = store.put(HistoryNode::default());
    let stable = store.put(links(std::slice::from_ref(&stable_leaf)));
    let before_leaf = store.put(HistoryNode::default());
    let before = store.put(links(&[stable.clone(), before_leaf.clone()]));
    let after_leaf = store.put(HistoryNode::default());
    let after = store.put(links(&[stable, after_leaf.clone()]));
    let old_value = snapshot(&store, before);
    let old_records: BTreeMap<_, _> = old_value.records_since(None).collect();
    let new_records = BTreeMap::from([
        (after.clone(), store.load(&after)),
        (after_leaf.clone(), store.load(&after_leaf)),
    ]);
    let old_loads = Arc::new(Mutex::new(Vec::new()));
    let observed = old_loads.clone();
    let old = AgentSnapshot {
        descriptor: old_value.descriptor,
        store: RecordStore::with_loader("cold-old", move |r| {
            observed.lock().unwrap().push(r.clone());
            old_records[r].clone()
        }),
    };
    let new_loads = Arc::new(Mutex::new(Vec::new()));
    let observed = new_loads.clone();
    let new = snapshot(
        &RecordStore::with_loader("cold-new", move |r| {
            observed.lock().unwrap().push(r.clone());
            new_records
                .get(r)
                .expect("new traversal must not load base records")
                .clone()
        }),
        after.clone(),
    );
    let delta = new.records_since(Some(&old));
    assert!(old_loads.lock().unwrap().is_empty());
    assert!(new_loads.lock().unwrap().is_empty());
    assert_eq!(
        delta.map(|(r, _)| r).collect::<BTreeSet<_>>(),
        BTreeSet::from([after, after_leaf])
    );
    assert_eq!(old_loads.lock().unwrap().len(), 4); // explicit base-index cost
    assert_eq!(new_loads.lock().unwrap().len(), 2);
    assert!(!refs(&new, Some(&old)).contains(&before_leaf));
}

#[test]
fn moved_edges_descendant_roots_and_sibling_snapshots_use_address_membership() {
    let store = RecordStore::<String>::new("moved");
    let a = store.put(HistoryNode::default());
    let b = store.put(HistoryNode::default());
    let shared = store.put(links(&[a.clone(), b.clone()]));
    let old = snapshot(&store, store.put(links(std::slice::from_ref(&shared))));
    // A descendant of a previously shared subtree moves to a new edge position.
    let moved_root = store.put(links(&[b.clone(), shared.clone(), a.clone()]));
    let moved = snapshot(&store, moved_root.clone());
    assert_eq!(refs(&moved, Some(&old)), BTreeSet::from([moved_root]));
    let descendant = snapshot(&store, b);
    assert!(refs(&descendant, Some(&old)).is_empty());
    assert_eq!(
        refs(&old, Some(&moved)),
        BTreeSet::from([old.descriptor.root.clone()])
    );
    let reordered_root = store.put(links(&[a, shared]));
    let reordered = snapshot(&store, reordered_root.clone());
    assert_eq!(
        refs(&reordered, Some(&moved)),
        BTreeSet::from([reordered_root])
    );
}

#[test]
fn child_provenance_and_user_edges_are_part_of_the_reachable_graph() {
    let store = RecordStore::<Option<String>>::new("children");
    let answer = store.put(HistoryNode {
        assistant: Some(MessageEnvelope::assistant(None, vec![])),
        ..HistoryNode::default()
    });
    let base = store.put(HistoryNode::default());
    let current = store.put(links(std::slice::from_ref(&answer)));
    let prior_result = store.put(links(std::slice::from_ref(&base)));
    let feedback = store.put(HistoryNode::default());
    let root = store.put(HistoryNode {
        subagents: vec![SubagentRecord {
            call_id: "child".into(),
            snapshot: descriptor(current.clone()),
            runs: vec![
                Arc::new(ChildAgentRun {
                    env_ids: vec!["env".into()],
                    base: Some(descriptor(base.clone())),
                    snapshot: descriptor(prior_result.clone()),
                }),
                Arc::new(ChildAgentRun {
                    env_ids: vec!["env".into()],
                    base: Some(descriptor(prior_result.clone())),
                    snapshot: descriptor(current.clone()),
                }),
            ],
        }],
        user_continuations: vec![UserContinuation {
            message: MessageEnvelope::user(None),
            continuation: feedback.clone(),
            resolved_env_id: None,
        }],
        observations: vec![Observation {
            representative: vec![OutputRecord { tool_output: None }],
            evidence: vec![EnvObservation {
                env_id: "env".into(),
                tool_finish: None,
                outputs: vec![OutputRecord {
                    tool_output: Some("actual".into()),
                }],
            }],
            continuation: answer.clone(),
        }],
        ..HistoryNode::default()
    });
    let value = snapshot(&store, root.clone());
    assert_eq!(
        refs(&value, None),
        BTreeSet::from([
            root.clone(),
            answer.clone(),
            base.clone(),
            current.clone(),
            prior_result.clone(),
            feedback.clone()
        ])
    );
    let old = snapshot(&store, prior_result);
    let delta: BTreeMap<_, _> = value.records_since(Some(&old)).collect();
    assert_eq!(
        delta.keys().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from([root.clone(), answer.clone(), current, feedback])
    );
    assert!(delta[&answer].assistant.as_ref().unwrap().content.is_none());
    assert_eq!(
        delta[&root].observations[0].evidence[0].outputs[0]
            .tool_output
            .as_deref(),
        Some("actual")
    );
}

#[test]
fn deep_export_needs_no_payload_clone_equality_or_debug() {
    struct Opaque(u64);
    let store = RecordStore::<Opaque>::new("deep");
    let mut root = store.put(HistoryNode {
        assistant: Some(MessageEnvelope::assistant(Opaque(42), vec![])),
        ..HistoryNode::default()
    });
    let leaf = root.clone();
    let mut base = snapshot(&store, root.clone());
    for i in 0..10_000 {
        root = store.put(links(&[root]));
        if i == 8_999 {
            base = snapshot(&store, root.clone());
        }
    }
    let new = snapshot(&store, root);
    assert_eq!(new.records_since(None).count(), 10_001);
    assert_eq!(new.records_since(Some(&base)).count(), 1_000);
    assert_eq!(store.load(&leaf).assistant.as_ref().unwrap().content.0, 42);
}

#[test]
fn concurrent_forks_export_only_their_captured_revisions() {
    let store = RecordStore::<String>::new("concurrent");
    let base = snapshot(&store, store.put(HistoryNode::default()));
    let barrier = Barrier::new(3);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..2 {
            let store = store.clone();
            let base = &base;
            let barrier = &barrier;
            workers.push(scope.spawn(move || {
                let leaf = store.put(HistoryNode::default());
                let root = store.put(links(&[base.descriptor.root.clone(), leaf.clone()]));
                let captured = snapshot(&store, root.clone());
                barrier.wait();
                for _ in 0..64 {
                    store.put(HistoryNode::default());
                }
                let expected = BTreeSet::from([root, leaf]);
                for _ in 0..3 {
                    assert_eq!(refs(&captured, Some(base)), expected);
                }
                expected
            }));
        }
        barrier.wait();
        assert_eq!(base.records_since(None).count(), 1);
        let left = workers.remove(0).join().unwrap();
        let right = workers.remove(0).join().unwrap();
        assert!(left.is_disjoint(&right));
    });
}

#[test]
fn actual_overlapping_runs_and_orphans_are_excluded() {
    let store = RecordStore::new("runs");
    let agent = Agent::new(
        AgentConfig::new(vec![MessageEnvelope::user("task".to_owned())], vec![])
            .with_record_store(store.clone()),
    )
    .unwrap();
    let base = agent.snapshot();
    let mut left = agent
        .start(vec!["left".into()], RunOptions::default())
        .unwrap();
    let mut right = agent
        .start(vec!["right".into()], RunOptions::default())
        .unwrap();
    answer(&mut left, "left");
    let captured_left = left.snapshot();
    answer(&mut right, "right");
    let captured_right = right.snapshot();
    let orphan = store.put(HistoryNode::default());
    assert_eq!(
        refs(&captured_left, Some(&base)),
        BTreeSet::from([captured_left.descriptor.root.clone()])
    );
    assert_eq!(
        refs(&captured_right, Some(&base)),
        BTreeSet::from([captured_right.descriptor.root.clone()])
    );
    assert!(!refs(&captured_left, None).contains(&orphan));
    assert_eq!(base.records_since(None).count(), 1);
}

fn answer(run: &mut AgentRun<String>, text: &str) {
    let request = run.next_request(RequestKind::Llm).unwrap();
    run.complete(Completion::Llm(LlmCompletion::final_answer(
        request.request_id(),
        text.into(),
    )))
    .unwrap();
}

fn serve(run: &mut AgentRun<String>, output: &str) -> usize {
    let mut model_calls = 0;
    while !run.is_done() {
        match run.next_request(RequestKind::Any).expect("work") {
            Request::Llm(request) => {
                model_calls += 1;
                run.complete(Completion::Llm(if request.messages.len() == 1 {
                    LlmCompletion {
                        request_id: request.request_id,
                        content: "read".into(),
                        tool_calls: vec![ToolCall::new("read", "read", json!({}))],
                    }
                } else {
                    LlmCompletion::final_answer(request.request_id, "done".into())
                }))
                .unwrap();
            }
            Request::Tool(request) => {
                let results = request
                    .env_ids
                    .into_iter()
                    .map(|env| (env, output.into()))
                    .collect();
                run.complete(Completion::Tool(ToolCompletion {
                    request_id: request.request_id,
                    results,
                }))
                .unwrap();
            }
        }
    }
    model_calls
}

#[test]
fn persist_delta_then_restore_and_replay_using_independent_lazy_stores() {
    let agent = Agent::new(AgentConfig::new(
        vec![MessageEnvelope::user("task".to_owned())],
        vec![ToolSpec::new("read", "", json!({}))],
    ))
    .unwrap();
    let mut run = agent
        .start(vec!["old".into()], RunOptions::default())
        .unwrap();
    assert_eq!(serve(&mut run, "same"), 2);
    let base = run.snapshot();
    let mut durable: BTreeMap<_, _> = base
        .records_since(None)
        .map(|(r, node)| (r, serde_json::to_vec(node.as_ref()).unwrap()))
        .collect();
    let base_bytes = durable.clone();
    let cold = AgentSnapshot {
        descriptor: serde_json::from_slice(&serde_json::to_vec(&base.descriptor).unwrap()).unwrap(),
        store: RecordStore::with_loader("loaded-base", move |r| {
            Arc::new(serde_json::from_slice(&base_bytes[r]).unwrap())
        }),
    };
    let restored = Agent::from_snapshot(cold.clone(), AgentRuntime::default()).unwrap();
    let mut changed = restored
        .start(vec!["new".into()], RunOptions::default())
        .unwrap();
    assert_eq!(serve(&mut changed, "changed"), 1);
    let current = changed.snapshot();
    let old_refs: BTreeSet<_> = durable.keys().cloned().collect();
    let delta: Vec<_> = current.records_since(Some(&base)).collect();
    assert!(delta.iter().all(|(r, _)| !old_refs.contains(r)));
    assert!(delta.len() < current.records_since(None).count());
    for (r, node) in delta {
        durable.insert(r, serde_json::to_vec(node.as_ref()).unwrap());
    }
    let final_descriptor =
        serde_json::from_slice(&serde_json::to_vec(&current.descriptor).unwrap()).unwrap();
    let final_store = RecordStore::with_loader("loaded-final", move |r| {
        Arc::new(serde_json::from_slice(&durable[r]).unwrap())
    });
    let final_agent = Agent::from_snapshot(
        AgentSnapshot {
            descriptor: final_descriptor,
            store: final_store,
        },
        AgentRuntime::default(),
    )
    .unwrap();
    for output in ["same", "changed"] {
        let mut replay = final_agent
            .start(vec![output.into()], RunOptions::default())
            .unwrap();
        assert_eq!(serve(&mut replay, output), 0);
    }
    assert_eq!(base.root().observations.len(), 1);
}

#[test]
fn open_and_completed_child_capture_exports_only_reachable_records() {
    let agent = Agent::new(
        AgentConfig::new(vec![MessageEnvelope::user("parent".to_owned())], vec![]).with_subagents(
            vec![SubagentTool::new(
                ToolSpec::new("child", "", json!({})),
                |_| vec![MessageEnvelope::user("child".into())],
                |_| vec![],
                1,
            )],
        ),
    )
    .unwrap();
    let mut run = agent
        .start(vec!["env".into()], RunOptions::default())
        .unwrap();
    let before = run.snapshot();
    let request = run.next_request(RequestKind::Llm).unwrap();
    run.complete(Completion::Llm(LlmCompletion {
        request_id: request.request_id().into(),
        content: "call child".into(),
        tool_calls: vec![ToolCall::new("c", "child", json!({}))],
    }))
    .unwrap();
    let open = run.snapshot();
    let mut durable: BTreeMap<_, _> = before.records_since(None).collect();
    durable.extend(open.records_since(Some(&before)));
    assert!(
        open.root()
            .subagents
            .iter()
            .all(|c| durable.contains_key(&c.snapshot.root))
    );
    answer(&mut run, "child answer");
    answer(&mut run, "parent answer");
    let complete = run.snapshot();
    let all = refs(&complete, None);
    let old = refs(&open, None);
    assert_eq!(
        refs(&complete, Some(&open)),
        all.difference(&old).cloned().collect()
    );
    durable.extend(complete.records_since(Some(&open)));
    assert!(all.iter().all(|r| durable.contains_key(r)));
    assert!(complete.store.records().len() > all.len());
}

#[test]
fn store_local_inspection_excludes_loads_and_preserves_allocator_identity() {
    let source = RecordStore::<String>::new("source");
    let historical = source.put(HistoryNode::default());
    let loaded = source.load(&historical);
    let store = RecordStore::with_loader("writer", move |r| source.load(r));
    assert!(store.records().is_empty());
    assert!(Arc::ptr_eq(&store.load(&historical), &loaded));
    assert!(store.records().is_empty());
    let clone = store.clone();
    let first = store.put(HistoryNode::default());
    let second = clone.put(HistoryNode::default());
    assert_eq!((first.index, second.index), (0, 1));
    assert_eq!(store.records(), clone.records());
    assert!(!store.records().contains_key(&historical));
}

#[test]
fn missing_record_is_not_silently_omitted() {
    let missing = NodeRef {
        namespace: "missing".into(),
        index: 1,
    };
    let value = snapshot(&RecordStore::<String>::new("reader"), missing);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| value
            .records_since(None)
            .count()))
        .is_err()
    );
}
