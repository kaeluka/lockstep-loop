//! Immutable AgentSnapshot values, contextual Conversation views, and shallow history records.
//! Payload clones must have immutable value semantics. No core storage I/O.

use crate::{LoopError, MessageEnvelope, Role, ToolCall, ToolSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

/// An exact storage address, NOT a conversation/session identity or content hash.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeRef {
    pub namespace: String,
    pub index: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputRecord<P> {
    pub tool_output: P,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvObservation<P> {
    pub env_id: String,
    pub outputs: Vec<OutputRecord<P>>,
    /// Actual host-declared terminal value, independent of representative substitution.
    #[serde(default = "Option::default", skip_serializing_if = "Option::is_none")]
    pub tool_finish: Option<ToolFinish<P>>,
}

/// Explicit completion of a tool turn. The wrapper distinguishes a null payload
/// from absence and is not an assistant message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolFinish<P> {
    pub value: P,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation<P> {
    pub representative: Vec<OutputRecord<P>>,
    pub evidence: Vec<EnvObservation<P>>,
    pub continuation: NodeRef,
}

/// Shared-path continuation followed by every environment reaching this endpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UserContinuation<P> {
    pub message: MessageEnvelope<P>,
    pub continuation: NodeRef,
    /// Resolution provenance only, NOT an inheritance/selection predicate.
    pub resolved_env_id: Option<String>,
}

/// Structural subagent configuration, without caller version keys.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubagentContract {
    pub spec: ToolSpec,
    pub max_depth: usize,
    /// None means bounded self-recursion; Some is the explicit child allowlist.
    pub subagents: Option<Vec<SubagentContract>>,
}

/// AgentQuery: child structural configuration, without parent/invocation/environment IDs.
/// External provider/grouping policy isolation is caller-owned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentQuery<P> {
    pub initial_messages: Vec<MessageEnvelope<P>>,
    pub tools: Vec<ToolSpec>,
    pub subagents: Vec<SubagentContract>,
}

type Resolver<P> =
    dyn Fn(&AgentQuery<P>) -> Result<Option<AgentDescriptor<P>>, LoopError> + Send + Sync;

/// AgentResolver: caller-owned snapshot revision selection, using the RecordStore loader.
pub struct AgentResolver<P> {
    pub(crate) resolve: Arc<Resolver<P>>,
    pub(crate) initial_messages_eq: crate::InitialMessagesEq<P>,
}
impl<P: PartialEq> AgentResolver<P> {
    pub fn new(
        resolve: impl Fn(&AgentQuery<P>) -> Result<Option<AgentDescriptor<P>>, LoopError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            resolve: Arc::new(resolve),
            initial_messages_eq: PartialEq::eq,
        }
    }
}
impl<P> Clone for AgentResolver<P> {
    fn clone(&self) -> Self {
        Self {
            resolve: self.resolve.clone(),
            initial_messages_eq: self.initial_messages_eq,
        }
    }
}
impl<P> fmt::Debug for AgentResolver<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AgentResolver { .. }")
    }
}

/// AgentDescriptor: small persistence envelope; publish AFTER its referenced records.
/// Attach a RecordStore to reconstruct a snapshot without eager loading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentDescriptor<P> {
    pub initial_messages: Vec<MessageEnvelope<P>>,
    pub tools: Vec<ToolSpec>,
    pub root: NodeRef,
    pub subagents: Vec<SubagentContract>,
}

/// SubagentRecord: parent-call provenance, not the complete child snapshot itself.
/// Use AgentSnapshot::child to inspect the child snapshot and its conversations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubagentRecord<P> {
    pub call_id: String,
    pub snapshot: AgentDescriptor<P>,
    #[serde(default = "Vec::new")]
    pub runs: Vec<Arc<ChildAgentRun<P>>>,
}

/// ChildAgentRun: one invocation's environments, selected base and resulting revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildAgentRun<P> {
    pub env_ids: Vec<String>,
    pub base: Option<AgentDescriptor<P>>,
    pub snapshot: AgentDescriptor<P>,
}

/// ChildAgentUpdate: one completed invocation, not a merged cache or conversation ID.
#[derive(Clone, Debug, PartialEq)]
pub struct ChildAgentUpdate<P> {
    pub request_prefix: String,
    pub branch_id: String,
    pub depth: usize,
    pub tool_call: ToolCall,
    pub env_ids: Vec<String>,
    pub base: Option<AgentDescriptor<P>>,
    pub snapshot: AgentSnapshot<P>,
}

/// Shared prefix or historical endpoint; a Conversation also needs snapshot/path context.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryNode<P> {
    pub assistant: Option<MessageEnvelope<P>>,
    /// Representative terminal value following a fully observed tool turn.
    #[serde(default = "Option::default", skip_serializing_if = "Option::is_none")]
    pub tool_finish: Option<ToolFinish<P>>,
    pub env_ids: Vec<String>,
    pub observations: Vec<Observation<P>>,
    pub subagents: Vec<SubagentRecord<P>>,
    pub user_continuations: Vec<UserContinuation<P>>,
}

impl<P> Default for HistoryNode<P> {
    fn default() -> Self {
        Self {
            assistant: None,
            tool_finish: None,
            env_ids: Vec::new(),
            observations: Vec::new(),
            subagents: Vec::new(),
            user_continuations: Vec::new(),
        }
    }
}

impl<P> HistoryNode<P> {
    /// Every referenced history, including child invocation bases and results.
    fn references(&self) -> impl DoubleEndedIterator<Item = &NodeRef> {
        self.observations
            .iter()
            .map(|edge| &edge.continuation)
            .chain(
                self.user_continuations
                    .iter()
                    .map(|edge| &edge.continuation),
            )
            .chain(self.subagents.iter().flat_map(|child| {
                std::iter::once(&child.snapshot.root).chain(child.runs.iter().flat_map(|run| {
                    run.base
                        .iter()
                        .map(|base| &base.root)
                        .chain(std::iter::once(&run.snapshot.root))
                }))
            }))
    }
}

type Loader<P> = dyn Fn(&NodeRef) -> Arc<HistoryNode<P>> + Send + Sync;
struct Records<P> {
    writes: BTreeMap<NodeRef, Arc<HistoryNode<P>>>,
    cache: BTreeMap<NodeRef, Arc<HistoryNode<P>>>,
}

/// Append-only writes plus an optional lazy caller loader; no backend or GC.
/// Allocate a fresh namespace for EVERY durable writer. The loader must resolve
/// valid immutable records and must not re-enter the store. Loader panics/missing
/// records are fatal infrastructure failures, not recoverable completion errors.
pub struct RecordStore<P> {
    namespace: String,
    records: Arc<Mutex<Records<P>>>,
    loader: Option<Arc<Loader<P>>>,
}
impl<P> Clone for RecordStore<P> {
    fn clone(&self) -> Self {
        Self {
            namespace: self.namespace.clone(),
            records: self.records.clone(),
            loader: self.loader.clone(),
        }
    }
}
impl<P> fmt::Debug for RecordStore<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordStore")
            .field("namespace", &self.namespace)
            .finish_non_exhaustive()
    }
}
impl<P> Default for RecordStore<P> {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        // Convenience for process-local use. Durable callers supply their own
        // globally unique namespace via new/with_loader, not this local counter.
        Self::new(format!(
            "memory-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }
}
impl<P> RecordStore<P> {
    pub fn new(namespace: impl Into<String>) -> Self {
        let namespace = namespace.into();
        assert!(!namespace.is_empty(), "record namespace must be non-empty");
        Self {
            namespace,
            records: Arc::new(Mutex::new(Records {
                writes: BTreeMap::new(),
                cache: BTreeMap::new(),
            })),
            loader: None,
        }
    }
    pub fn with_loader(
        namespace: impl Into<String>,
        loader: impl Fn(&NodeRef) -> Arc<HistoryNode<P>> + Send + Sync + 'static,
    ) -> Self {
        let mut store = Self::new(namespace);
        store.loader = Some(Arc::new(loader));
        store
    }
    pub(crate) fn same_store(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.records, &other.records)
    }
    pub fn put(&self, node: HistoryNode<P>) -> NodeRef {
        let mut records = self.records.lock().expect("record store poisoned");
        let reference = NodeRef {
            namespace: self.namespace.clone(),
            index: records.writes.len() as u64,
        };
        assert!(
            !records.cache.contains_key(&reference),
            "writer namespace collides with loaded records"
        );
        records.writes.insert(reference.clone(), Arc::new(node));
        reference
    }
    pub fn load(&self, reference: &NodeRef) -> Arc<HistoryNode<P>> {
        let mut records = self.records.lock().expect("record store poisoned");
        if let Some(node) = records
            .writes
            .get(reference)
            .or_else(|| records.cache.get(reference))
        {
            return node.clone();
        }
        assert_ne!(
            reference.namespace, self.namespace,
            "writer namespace reused for existing or missing records"
        );
        let node = self
            .loader
            .as_ref()
            .expect("no loader for referenced record")(reference);
        records.cache.insert(reference.clone(), node.clone());
        node
    }
    /// Inspect all local writes, including orphans and unrelated executions.
    /// Loaded records are excluded. Use [`AgentSnapshot::records_since`] to export
    /// a complete snapshot or a snapshot-relative persistence delta.
    pub fn records(&self) -> BTreeMap<NodeRef, Arc<HistoryNode<P>>> {
        self.records
            .lock()
            .expect("record store poisoned")
            .writes
            .clone()
    }
}

/// Immutable initial messages, structural configuration and accumulated history trie.
/// Persist the descriptor and records, not mutable Agent/AgentRun handles or views.
/// Owned clones are independent values; shared records and payloads stay immutable.
#[derive(Clone, Debug)]
pub struct AgentSnapshot<P> {
    pub descriptor: AgentDescriptor<P>,
    pub store: RecordStore<P>,
}
impl<P: PartialEq> PartialEq for AgentSnapshot<P> {
    fn eq(&self, other: &Self) -> bool {
        self.descriptor == other.descriptor
    }
}
#[derive(Clone, Copy)]
pub(crate) enum PathStep {
    Observation(usize),
    User(usize),
}

impl<P> AgentSnapshot<P> {
    pub fn initial_messages(&self) -> &[MessageEnvelope<P>] {
        &self.descriptor.initial_messages
    }
    pub fn root(&self) -> Arc<HistoryNode<P>> {
        self.load(&self.descriptor.root)
    }
    pub fn load(&self, reference: &NodeRef) -> Arc<HistoryNode<P>> {
        self.store.load(reference)
    }
    /// Export exactly the reachable records absent from a previously persisted snapshot.
    ///
    /// `None` exports the complete reachable graph. `Some(base)` assumes every
    /// record reachable from `base` is already durable in the destination. Both
    /// snapshots may use independent lazy stores; identity is the exact NodeRef,
    /// never payload equality, writer state, or edge position. Unrelated writes,
    /// orphans, and intermediate path copies are excluded. No payload is cloned.
    ///
    /// Traversal includes child snapshots and every invocation base/result. It is
    /// iterative, deduplicated, and lazy until iteration starts. Equal roots return
    /// no records without loading either graph. Otherwise the first iteration
    /// indexes the entire base graph, then the new traversal stops at known base
    /// references without loading them through the new store. This exact set
    /// difference handles moved/reordered DAG sharing, but is NOT O(changed-path)
    /// work: it takes O(V_base + E_base + V_delta + E_delta) traversal work and
    /// O(V_base + V_delta + frontier) auxiliary space (plus store load/cache costs).
    /// A cold base therefore loads its unchanged branches too. No index or cursor
    /// is shared between exporters.
    ///
    /// Capture the snapshot first; persist all yielded records before publishing
    /// its descriptor. Iteration order is not a durability order. Retain `base`
    /// until persistence succeeds; retry with a new iterator and idempotent writes.
    /// Concurrent executions can export independently against the same base, with
    /// no merging or change to the agent's last-completion-wins publication policy.
    /// Loader failures keep the RecordStore infrastructure-failure contract.
    ///
    /// ```
    /// use lockstep_loop::{AgentDescriptor, AgentSnapshot, HistoryNode, RecordStore};
    /// let store = RecordStore::<String>::new("snapshot-export-example");
    /// let snapshot = AgentSnapshot {
    ///     descriptor: AgentDescriptor {
    ///         initial_messages: vec![lockstep_loop::MessageEnvelope::user("task".into())],
    ///         tools: vec![], subagents: vec![], root: store.put(HistoryNode::default()),
    ///     },
    ///     store,
    /// };
    /// assert_eq!(snapshot.records_since(None).count(), 1);
    /// assert_eq!(snapshot.records_since(Some(&snapshot)).count(), 0);
    /// ```
    pub fn records_since<'a>(
        &'a self,
        base: Option<&'a Self>,
    ) -> impl Iterator<Item = (NodeRef, Arc<HistoryNode<P>>)> + 'a {
        let unchanged = base.is_some_and(|base| base.descriptor.root == self.descriptor.root);
        let mut pending = if unchanged {
            Vec::new()
        } else {
            vec![self.descriptor.root.clone()]
        };
        let mut base = if unchanged { None } else { base };
        let mut known = HashSet::new();
        std::iter::from_fn(move || {
            if let Some(base) = base.take() {
                let mut previous = vec![base.descriptor.root.clone()];
                while let Some(reference) = previous.pop() {
                    if known.insert(reference.clone()) {
                        let node = base.load(&reference);
                        previous.extend(node.references().rev().cloned());
                    }
                }
            }
            while let Some(reference) = pending.pop() {
                // The same set both excludes durable records and deduplicates the delta.
                if known.insert(reference.clone()) {
                    let node = self.load(&reference);
                    pending.extend(node.references().rev().cloned());
                    return Some((reference, node));
                }
            }
            None
        })
    }

    /// Lazy leaf inspection. Child agents are separate tries; use child(entry)
    /// to inspect them. This never executes tools or creates records.
    pub fn conversations(&self) -> Conversations<'_, P> {
        Conversations {
            snapshot: self,
            stack: vec![(self.descriptor.root.clone(), 0, None)],
            path: vec![],
        }
    }
    pub(crate) fn node(&self, path: &[PathStep]) -> Arc<HistoryNode<P>> {
        let mut node = self.root();
        for step in path {
            let reference = match step {
                PathStep::Observation(i) => &node.observations[*i].continuation,
                PathStep::User(i) => &node.user_continuations[*i].continuation,
            };
            node = self.load(reference);
        }
        node
    }
}
impl<P: Clone> AgentDescriptor<P> {
    pub fn query(&self) -> AgentQuery<P> {
        AgentQuery {
            initial_messages: self.initial_messages.clone(),
            tools: self.tools.clone(),
            subagents: self.subagents.clone(),
        }
    }
}

impl<P: Clone> AgentSnapshot<P> {
    pub fn child(&self, entry: &SubagentRecord<P>) -> AgentSnapshot<P> {
        AgentSnapshot {
            descriptor: entry.agent_descriptor().clone(),
            store: self.store.clone(),
        }
    }
    pub(crate) fn replace_node(&mut self, path: &[PathStep], node: HistoryNode<P>) {
        let mut ancestors = Vec::new();
        let mut parent = self.root();
        for step in path {
            let reference = match step {
                PathStep::Observation(i) => &parent.observations[*i].continuation,
                PathStep::User(i) => &parent.user_continuations[*i].continuation,
            };
            let next = self.load(reference);
            ancestors.push((parent, *step));
            parent = next;
        }
        let mut reference = self.store.put(node);
        for (ancestor, step) in ancestors.into_iter().rev() {
            let mut node = ancestor.as_ref().clone();
            match step {
                PathStep::Observation(i) => node.observations[i].continuation = reference,
                PathStep::User(i) => node.user_continuations[i].continuation = reference,
            }
            reference = self.store.put(node);
        }
        self.descriptor.root = reference;
    }
}

impl<P> SubagentRecord<P> {
    pub fn agent_descriptor(&self) -> &AgentDescriptor<P> {
        &self.snapshot
    }
}
impl<P> ChildAgentRun<P> {
    pub fn agent_descriptor(&self) -> &AgentDescriptor<P> {
        &self.snapshot
    }
}
impl<P> ChildAgentUpdate<P> {
    pub fn snapshot(&self) -> &AgentSnapshot<P> {
        &self.snapshot
    }
    pub fn into_snapshot(self) -> AgentSnapshot<P> {
        self.snapshot
    }
}

struct ConversationStep<P> {
    node: Arc<HistoryNode<P>>,
    via: Option<PathStep>,
}
impl<P> Clone for ConversationStep<P> {
    fn clone(&self) -> Self {
        Self {
            node: self.node.clone(),
            via: self.via,
        }
    }
}

/// Read-only conversation path anchored in a snapshot. Not an asset wrapper:
/// callers choose assets via the answer or final-tool-input accessors.
/// No IDs, serialization or resume operation; feedback uses snapshot/environment replay.
pub struct Conversation<'a, P> {
    snapshot: &'a AgentSnapshot<P>,
    path: Vec<ConversationStep<P>>,
}

/// Lazy depth-first inspection of one snapshot's leaves. Paths copy only record
/// references once per yielded view; no payload cloning or eager subtree loading.
pub struct Conversations<'a, P> {
    snapshot: &'a AgentSnapshot<P>,
    stack: Vec<(NodeRef, usize, Option<PathStep>)>,
    path: Vec<ConversationStep<P>>,
}
impl<'a, P> Iterator for Conversations<'a, P> {
    type Item = Conversation<'a, P>;
    fn next(&mut self) -> Option<Self::Item> {
        while let Some((reference, depth, via)) = self.stack.pop() {
            self.path.truncate(depth);
            let node = self.snapshot.load(&reference);
            self.path.push(ConversationStep {
                node: node.clone(),
                via,
            });
            if node.observations.is_empty() && node.user_continuations.is_empty() {
                return Some(Conversation {
                    snapshot: self.snapshot,
                    path: self.path.clone(),
                });
            }
            for (i, edge) in node.user_continuations.iter().enumerate().rev() {
                self.stack.push((
                    edge.continuation.clone(),
                    depth + 1,
                    Some(PathStep::User(i)),
                ));
            }
            for (i, edge) in node.observations.iter().enumerate().rev() {
                self.stack.push((
                    edge.continuation.clone(),
                    depth + 1,
                    Some(PathStep::Observation(i)),
                ));
            }
        }
        None
    }
}
impl<P> Conversation<'_, P> {
    pub fn snapshot(&self) -> &AgentSnapshot<P> {
        self.snapshot
    }
    pub fn node(&self) -> &HistoryNode<P> {
        &self.path.last().expect("asset has a path").node
    }
    /// Shared prefix through leaf, including child-snapshot provenance records.
    pub fn nodes(&self) -> Vec<&HistoryNode<P>> {
        self.path.iter().map(|step| step.node.as_ref()).collect()
    }
    /// Selected checkpoints, with both representative and actual per-env evidence.
    pub fn observations(&self) -> Vec<&Observation<P>> {
        self.path
            .iter()
            .enumerate()
            .filter_map(|(i, step)| match step.via {
                Some(PathStep::Observation(edge)) => {
                    Some(&self.path[i - 1].node.observations[edge])
                }
                _ => None,
            })
            .collect()
    }
    pub fn is_complete(&self) -> bool {
        self.node().tool_finish.is_some()
            || self
                .node()
                .assistant
                .as_ref()
                .is_some_and(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
    }
    /// Latest actual completion, either a model answer or an explicit tool-turn
    /// finish. Tool finishes expose their historical representative here; exact
    /// per-environment values remain in observation evidence and run results.
    pub fn get_final_output_asset(&self) -> Option<&P> {
        for step in self.path.iter().rev() {
            if let Some(finish) = &step.node.tool_finish {
                return Some(&finish.value);
            }
            if let Some(message) = &step.node.assistant
                && message.role == Role::Assistant
                && message.tool_calls.is_empty()
            {
                return Some(&message.content);
            }
        }
        self.snapshot
            .descriptor
            .initial_messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
            .map(|m| &m.content)
    }
    /// Latest no-tool model response, including initial messages and ancestors
    /// before open feedback work.
    pub fn last_answer(&self) -> Option<&MessageEnvelope<P>> {
        self.path
            .iter()
            .rev()
            .filter_map(|step| step.node.assistant.as_ref())
            .chain(self.snapshot.descriptor.initial_messages.iter().rev())
            .find(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
    }
    pub fn has_answer(&self) -> bool {
        self.last_answer().is_some()
    }
    /// None means no model answer yet; Some(&None) is a real null optional message.
    pub fn get_last_answer_asset(&self) -> Option<&P> {
        self.last_answer().map(|m| &m.content)
    }
    /// Latest input to the named tool, scanning turns and calls in reverse order.
    /// This does not execute a tool or make a tool call terminal. Missing is None;
    /// an actual JSON null input is Some(&Value::Null).
    pub fn get_final_tool_input_asset(&self, tool_name: &str) -> Option<&serde_json::Value> {
        self.path
            .iter()
            .rev()
            .filter_map(|step| step.node.assistant.as_ref())
            .chain(self.snapshot.descriptor.initial_messages.iter().rev())
            .filter(|message| message.role == Role::Assistant)
            .flat_map(|message| message.tool_calls.iter().rev())
            .find(|call| call.name == tool_name)
            .map(|call| &call.args)
    }
    /// Known path memberships, not a global/latest environment partition. The
    /// latest observation bounds membership; later node visits add evidence.
    /// Feedback provenance is never an environment gate. Repeated exact evidence
    /// remains available in observations/nodes; partial in-flight tuples are not recorded.
    pub fn env_ids(&self) -> Vec<String> {
        let mut visits = Vec::new();
        let mut evidence = Vec::new();
        for (i, step) in self.path.iter().enumerate().rev() {
            visits.push(&step.node.env_ids);
            if let Some(PathStep::Observation(edge)) = step.via {
                evidence.extend(
                    self.path[i - 1].node.observations[edge]
                        .evidence
                        .iter()
                        .map(|e| e.env_id.as_str()),
                );
                break;
            }
        }
        let mut seen = HashSet::new();
        evidence
            .into_iter()
            .chain(
                visits
                    .into_iter()
                    .rev()
                    .flat_map(|v| v.iter().map(String::as_str)),
            )
            .filter(|env| seen.insert(*env))
            .map(str::to_owned)
            .collect()
    }
}
impl<P: Clone> Conversation<'_, P> {
    /// The model-visible conversation, using historical representatives.
    pub fn messages(&self) -> Vec<MessageEnvelope<P>> {
        let mut messages = self.snapshot.descriptor.initial_messages.clone();
        for (i, step) in self.path.iter().enumerate() {
            match step.via {
                Some(PathStep::Observation(edge)) => {
                    let parent = &self.path[i - 1].node;
                    let calls = &parent
                        .assistant
                        .as_ref()
                        .expect("observation follows assistant")
                        .tool_calls;
                    let outputs = &parent.observations[edge].representative;
                    assert_eq!(calls.len(), outputs.len(), "malformed observation tuple");
                    for (call, output) in calls.iter().zip(outputs) {
                        messages.push(MessageEnvelope::tool(
                            output.tool_output.clone(),
                            call.id.clone(),
                        ));
                    }
                }
                Some(PathStep::User(edge)) => messages.push(
                    self.path[i - 1].node.user_continuations[edge]
                        .message
                        .clone(),
                ),
                None => {}
            }
            if let Some(message) = &step.node.assistant {
                messages.push(message.clone());
            }
        }
        messages
    }
}
