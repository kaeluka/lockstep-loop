# History, replay, and feedback reference

[Visual guide](concepts.md) · [Documentation](README.md) · [Repository](../README.md)

This reference describes the current APIs and their
[domain model](../AGENTS.md#domain-concepts-and-operations). `Conversation` is a
snapshot-backed path view; an asset is a value extracted from that conversation.

## Storage responsibilities

The library owns the stored history's structure and semantics: immutable records,
exact references, snapshot structure, and traversal/loading requirements. It
exposes records and resolves references through caller-provided loaders, keeping
replay logic inside the library.

The caller owns persistence infrastructure—filesystem, cloud blob storage,
database—and payload codecs, durable record writes, and descriptor publication.
Storage hooks may perform I/O; core code implements no backend I/O. Python's
direct snapshot pickle is a convenient bundling/serialization path, not a
filesystem backend. Rust and Python also expose shallow records for caller-owned
lazy or incremental persistence.

## Agent and run lifecycle

`Agent` is the primary mutable handle: a current immutable `AgentSnapshot` plus
caller-owned runtime callbacks. `AgentRun` is a mutable wrapper around immutable
history and transient request/completion builders. Python uses
`Agent(initial_messages=..., tool_specs=..., ...).start(environments, feedback=..., budget=...)`;
Rust uses `Agent::new(AgentConfig::new(initial_messages, specs))?.start(environments, options)`.
Initial input is a nonempty ordered sequence of `MessageEnvelope` values, including
system/user messages or caller-supplied assistant/tool context. Roles and call
metadata belong to the envelope; content remains opaque to the core.
`Agent.from_snapshot` / `Agent::from_snapshot` restores an independent handle from
snapshot initial messages/specifications and explicitly supplied runtime
dependencies, without repeating configuration or eagerly loading records.

Every start captures the **current** head. The run independently extends that root.
At successful completion it automatically publishes its final snapshot to its
owner **exactly once**. This includes cached final-only starts, cached nested
rollup and immediate budget exhaustion. Calling `result()` or `snapshot()` is not
required; inspecting an old completed run cannot republish it.

> **Warning:** Overlapping runs start from the agent state available when each run
> begins. Their histories are not merged. The last run to complete replaces the
> agent's current state, potentially excluding experience from other runs. Retain
> each run's snapshot to preserve independent results, or finish each run before
> starting the next to accumulate experience sequentially.

No active-run restriction, queue, lifetime lock or automatic merging exists.
Python serializes advancement of each run; Rust uses `&mut self` and caller-chosen
synchronization. Head capture/replacement uses a short lock; callbacks run outside
it. Rust runs retain a shared head, not an exclusive lifetime borrow of Agent.
Rust mutable handles deliberately do not implement Clone. In both languages,
from_snapshot creates an independent head sharing only immutable records/store.

Invalid completions remain correctable and cannot publish completion. Terminal
resolution failures and abandoned runs never replace the owner's head. A successful
budget-limited run publishes real history, not its result fallback.
`run.snapshot()` exposes immutable validated historical facts during execution,
not pending requests or an in-flight crash recovery protocol. Request IDs are
run-local; the caller must retain the originating run when routing responses.

## Immutable recorded history and incremental replay

Recording is unconditional in all runs, children and convenience drivers. There
is no recording flag. Tools must be pure/read-only over stable environments and
have identical specifications across environments. Environment identities stay
outside model-visible message contents, arguments, schemas and outputs.

Recorded assistant turns are reused and their tools are re-executed. The complete,
ordered tuple of outputs determines continuation, regardless of completion order.
Only unseen continuations request fresh LLM work. Every tool checkpoint is
recorded, including turns that did not split. Classes refine, never merge within
an execution. Equal final answers do not merge previously distinct paths.

The one history model serves both replay and inspection/persistence:

- `AgentSnapshot` pairs `AgentDescriptor` (ordered initial envelopes, ordered
  tools, nested configuration and root reference) with a `RecordStore`.
- `HistoryNode` retains the full assistant message, calls/arguments and environment
  visits. In Rust, `tool_finish` can mark an explicit host-completed tool turn;
  otherwise no assistant means an open continuation, not a fabricated answer.
- `Observation` retains representative `OutputRecord(tool_output=...)` tuples,
  exact per-environment `EnvObservation` evidence and a continuation `NodeRef`.
- `UserContinuation` records full feedback messages and shallow successor addresses.
- `SubagentRecord` retains call provenance and child snapshot descriptors;
  `ChildAgentRun` retains each invocation's environment set, base and resulting
  descriptor. Their `snapshot` fields are descriptors, not mutable handles.
- `BatchResult.snapshot` is the final immutable snapshot. `child_updates` contains
  `ChildAgentUpdate` records whose `snapshot` fields are complete child snapshots.
  Flat `classes` (`EnvClass`) and `results` describe this execution. There is no
  second partition tree or `BatchResult.tree`; accumulated history membership is
  not the current execution's grouping.

Python frozen dataclasses/tuples and Rust shared immutable Arc records implement
path-copying updates. Previously captured roots and untouched edges stay valid.
Rust owned snapshot/descriptor clones can be edited into different values, but
never mutate records reachable from other captures. Payload ownership remains an
explicit contract, not a consequence of frozen wrappers or Arc.

`AgentSnapshot.conversations()` lazily inspects structural leaves as snapshot-backed
`Conversation` paths. It neither executes work nor invents asset identities. Views
remain anchored across later head publications. Conversation accessors select the
latest model answer or named final-tool input as caller-chosen asset values. See
[conversation inspection](agent-assets.md#inspecting-conversations) and
[asset extraction](agent-assets.md#extracting-assets).

### Rust tool-turn completion

Rust's `AgentRun::complete_tool_batch(ToolBatchCompletion { completions, finished })`
(and `BatchLoop` equivalent) atomically accepts the remaining real observations of
one tool turn and optional per-environment final values. It cannot bypass unfinished
siblings. Continuing environments and finished environments refine separately;
terminal values use the same caller-supplied equivalence policy as observations.

The observation successor has `HistoryNode.tool_finish: Option<ToolFinish<P>>`,
where `ToolFinish { value }` distinguishes an actual null value from absence. It
has no fabricated assistant message. `EnvObservation.tool_finish` stores actual
per-environment terminal values; the endpoint holds the historical representative.
The current run's results retain actual terminal values even when equivalence
permits different values to share the endpoint. Both optional fields default to
absence when decoding older Rust records and are omitted when absent.

All final-turn tools execute again on replay. A change between finish and continue,
or a non-equivalent final value, selects a different observation continuation even
when ordinary tool observations match. Feedback resolves a completed tool endpoint
by this same replay, then appends a user edge and continues. Conversation
`is_complete()` recognises these endpoints; `get_final_output_asset()` returns the
latest model answer or tool-finish representative, while `get_last_answer_asset()`
continues to mean an actual model answer. Python does not yet support these fields
or operations; do not treat Rust histories with tool finishes as Python-compatible.

### Specialized tools and independently reusable child histories

Python Agent takes `subagents=[...]`; Rust `AgentConfig`/`AgentRuntime` contain
subagent definitions. Each `SubagentTool` supplies an advertised spec, deterministic
`build_initial_messages(args)` and child spec factory. The initial-message factory
returns a nonempty ordered sequence of envelopes, including system messages when
wanted. Schemas are advertisements, not built-in argument validation; validate in
the factory (Rust `try_new` supports fallible factories). Empty child sequences
are rejected during preparation without consuming a fresh parent request. There
is no provider adapter, fuzzy content normalization, or callback registry.

Children inherit the parent's environments. Their traces can diverge without
splitting parents when their folded answers agree. Ordinary and subagent calls
can coexist, complete independently, and nest within configured depth limits.
A definition's empty child allowlist makes a leaf; None preserves bounded
self-recursion, not access to all parent siblings. Nested depths are clamped to
the remaining allowance. Known unavailable reserved names are omitted/rejected,
not sent to ordinary execution. Duplicate/conflicting registrations are rejected;
matching redundant spec advertisements are allowed. Serial local-tool drivers
reject actual callable/subagent name collisions even if specs match.

`agent_resolver` receives `AgentQuery(initial_messages, tools, subagents)` and returns a
chosen `AgentDescriptor` or None (Rust wraps this in Result). Queries have no parent,
invocation, environment, grouping-mode or function identity. The core verifies
full structural equality; an incompatible hit is an error, not a silent miss.
Changed parent initial messages can therefore reuse independently selected children.
The resolver selects metadata; the shared RecordStore must resolve every selected
address. Returning a descriptor does not import a foreign store.

Recorded parent invocations pin their child revision and bypass external lookup.
Only new invocations consult the resolver. A selected child can contain feedback;
its continuation and tools replay normally. Cache pointer updates do not rewrite
completed parents or propagate changed child answers automatically. Strict parent
feedback resolution never manufactures missing provenance from an external hit.

`child_updates` exposes every completed child invocation, including descendants
once their containing invocation completes. Each carries its snapshot, selected
base descriptor, original call, environments, branch/depth and run-local request
prefix. These are provenance, not cache keys or endpoint shortcuts. Concurrent
hits on one base produce independent forks and updates. Unlike the root Agent's
explicit last-completion-wins publication, there is **no automatic external child
cache publication**: the caller selects future revisions. Parent provenance keeps
old roots. `snapshot.child(entry)` attaches the same record resolver for inspection.
An independent child descriptor needs no parent descriptor to replay.

Restoration requires matching runtime subagent definitions, but never serialized
callbacks. Actual child initial-message/spec factory outputs are checked on entry.

### Compatibility and ownership

No manual contract/version/namespace key is used for reasoning compatibility.
The complete ordered initial-envelope sequence—including roles, contents, tool
calls and tool-call IDs—must match, along with ordered specs and nested subagent
specs/allowlists/depth. Reordering, adding, removing, or changing an initial
message is a structural change. Empty initialization is rejected on construction,
restoration, and child entry. Pure tool implementations can change: equal
observations reuse; different observations branch. Provider/adapter settings and grouping semantics are external
policy. Callers choose compatible snapshots and isolate external caches as needed.

Default grouping is identity. The **current** comparison function is applied to
both fresh raw tuples and historical representatives. Default/custom identity
works in both directions. A stricter function can miss even if the output exists
in past evidence: matching uses the representative, not any historical sample.
A coarser function chooses the **first matching edge in stored order**. It does not
merge or rewrite edges. Replay preserves representative conversation context and
appends full exact new evidence. Neither hashes, debug strings, callback identity
nor default/custom mode replace equality verification.

Python message contents, schemas and tool arguments are borrowed immutable values,
including their reachable contents and aliases. Tool arguments need not be
mappings: a caller-defined structured input can include a real null value. The
caller interprets and validates it against the advertised tool contract; the core
does not impose an object-only schema. Rust Clone must preserve immutable value
semantics; shared interior mutability must not change recorded facts.
The caller owns copying/codecs for provider objects. Key functions must accept
historical outputs, be deterministic, and use stable equality/hashing.

### Python snapshot dump

`print(snapshot.format())` explicitly dumps the descriptor and all reachable history
records, including feedback, full observation evidence and child base/result revisions.
`format(width=100)` returns a string using Python's `pprint`; it does not print or
require pickleable payloads. Opaque payloads use their normal Python representations,
without an imposed depth/length limit. The dump may be large or contain sensitive
provider/tool content. It loads lazy records, but does not change history or include
unrelated store records, pending requests or other transient execution state.
`repr(snapshot)` stays lightweight and never loads records. Use Conversation views
for path-oriented inspection rather than a record-level dump.

### Direct Python snapshot pickle

Python supports `pickle.dump(agent.snapshot(), file)` and
`Agent.from_snapshot(pickle.load(file), ...runtime dependencies...)` directly.
The bundle is self-contained for the complete reachable history: every observation
and feedback branch, nested children, and all invocation base/result descriptors.
An iterative address walk deduplicates shared records without recursively walking
conversation paths. Full payloads and sharing are preserved; hashes/debug strings
are not identities. Unrelated runs and orphan writes in a shared store are omitted.

This export **eagerly loads the entire reachable graph** via the existing caller
loader, not just the last replay path. It never serializes that loader, store locks
or runtime Agent/AgentRun state. Loading creates a fresh writer namespace while
keeping original references readable from the bundle, so independently loaded
forks can extend and coexist. Re-pickling after extension includes both bundled
and new reachable records, without an external backend. Captured roots and records
are not mutated; cache warming is allowed. Missing/corrupt-record or payload-pickle
errors surface rather than producing a partial/lossy bundle.

**Only load trusted pickle data.** Generic payloads, arguments and schemas must be
pickleable; their own nesting/codec limits still apply. Executable subagent factories,
resolvers and comparison functions must be reattached as needed. This is history
persistence, not callback persistence or crash recovery. Caller code owns file I/O
and atomic publication. See the [Python example](../python/examples/snapshot_pickle.py).
Rust retains caller-owned descriptor/record Serde transport; no direct snapshot
serialization framework is added there.

### Individually addressable records and lazy persistence

For large, lazy or incremental storage, the existing lower-level API remains
available in both languages. The core performs no filesystem, database or network
persistence I/O:

1. Allocate a fresh writer namespace in the caller's storage domain. Exact
   `NodeRef(namespace, index)` addresses are monotonic per writer, not content hashes
   or public conversation identities. Python defaults to UUIDs; Rust defaults are
   process-local, so durable Rust writers must explicitly reserve namespaces.
2. Capture the snapshot **first**. In Rust, enumerate
   `snapshot.records_since(base.as_ref())`: with no base, export the full reachable
   graph; otherwise every base-reachable record must already be durable here.
   Python retains `snapshot.store.records()` for local-write export; historical
   records loaded from elsewhere must already be durable or separately imported.
   Persist records using caller-owned codecs and insert-only semantics. Reject
   conflicting collisions instead of overwriting records; identical retries may
   succeed. Retain old records, including child roots and independent snapshots.
3. Only after records are durable, publish `snapshot.descriptor` atomically using
   the caller's storage protocol. Failures can leave orphan records.
4. Decode a descriptor and attach a fresh writable RecordStore with a lazy
   `load(NodeRef)` callback. Construct `AgentSnapshot`, then `Agent.from_snapshot`
   with runtime callbacks. Neither construction traverses nodes. The core, not the
   caller, implements path traversal, observation matching and nested replay.
5. In Rust, export against the previously persisted snapshot, publish the new
   descriptor, and advance the base only after success. In Python, save new local
   writes before publishing the descriptor. Shared/cloned stores share an
   allocator/cache; independent stores must reserve unique writer namespaces.

Records are shallow: successors are addresses, not recursively encoded nodes.
Existing tests round-trip 256 tool turns over two paths with default JSON limits,
then load only the selected 257 nodes. Conversation traversal is iterative and does not
load child tries unless explicitly inspected. Payload codecs still need to support
the payload's own nesting/size. Rust descriptors/records derive Serde when supported
by P; the advanced Python example pickles trusted records individually, never live
handles. Rust export yields records individually rather than eagerly building a
bundle, though indexing a nonidentical base visits its entire graph as described below.

Loaders are synchronous, non-reentrant and expected to resolve valid records.
Missing/corrupt records and loader failures are infrastructure failures; restart
from a saved descriptor with a healthy loader. Arbitrary imported graphs are not
fully validated. There is no cross-language/version wire guarantee or legacy
migration layer. Stores retain writes and cached loads, with no GC/eviction.
Deep path copying may cause quadratic write volume; observation lookup is linear.

#### Snapshot-relative record export (Rust)

Rust exports `AgentSnapshot::records_since(Option<&AgentSnapshot<P>>)` as an
iterator of `(NodeRef, Arc<HistoryNode<P>>)`, with no `P: Clone`, equality, or debug
bound. Python does not yet expose this API.

No base exports exactly the reachable graph. A base exports the exact difference
between the new and old reachable address sets. Traversal includes observation
and user edges, child descriptors, and every child invocation's base/result.
Shared DAG records are deduplicated iteratively. The graphs can live in independent
stores/writers; no writer identity, payload equality, or positional correspondence
is assumed. A record moved under another edge is still recognized as already
present. Orphans, superseded path copies, and unrelated runs' writes are excluded.

**Cost and laziness:** creating an iterator loads nothing. Matching roots return
no records without loading either graph. Otherwise the first iteration indexes
all base-reachable addresses, then the new traversal stops at those references
without loading their descendants through the new store. This base scan is needed
by this implementation for exact membership even when child histories are moved
or reused elsewhere. It is not a changed-path-only diff: traversal work is
O(V_base + E_base + V_delta + E_delta), auxiliary memory is
O(V_base + V_delta + frontier), and store caching/load costs are additional. In
particular, a cold base loads unchanged branches too. No persistent reachability
index or shared mutable export cursor is maintained.

Each invocation has private traversal state and exports a fixed captured revision.
Concurrent appenders cannot add unrelated records to it. Retry by recreating the
iterator with the same base; reads do not consume records. A partially persisted
export is not a published snapshot: make **all** records durable before publishing
the descriptor, regardless of yield order. Advance the caller's persisted base
only after success. Multiple exporters may upload a shared record more than once;
use idempotent writes. Publishing the latest root remains an explicit caller policy,
not snapshot merging or a change to the Agent's last-completion-wins semantics.

`RecordStore.records()` remains local-write inspection, including orphans and
excluding loaded records. It is not the Rust snapshot export API. Python retains
local-record export and full reachable-graph pickle, not snapshot-relative deltas.
No backend I/O, GC, wire-version compatibility, or in-flight crash recovery is
added. See the runnable [Rust](../rust/examples/history_replay.rs) example.

### Feedback: shared-path inheritance in the new snapshot

Use `agent.start([environment], feedback=Feedback(content))` in Python, or Rust
`start(environments, RunOptions { feedback: Some(content), budget: ... })`.
Exactly one stable environment locates the target; it does not scope the change.

1. Replay tools and recorded reasoning to an existing completed endpoint, including
   nested child tools. No fresh LLM work manufactures a target.
2. Preserve the old assistant answer, append one user message and open a continuation.
3. Resume normal LLM/tool work. The revised answer may equal the old answer.
4. Publish the revised snapshot on successful completion. A new explicit feedback
   operation resolves the latest endpoint and appends again, even for identical text.

Everyone reaching that path in the new snapshot inherits feedback; unrelated paths
and old snapshots remain unchanged. `resolved_env_id` is provenance only, never
an inheritance predicate. Use transferable investigative instructions rather than
unqualified assertions true only for one environment, or keep a separate fork.
There is no feedback rewriting/classification or alternate scope mode.

Feedback presence is explicit: Python `Feedback(None)` and Rust `Some(None)` for
optional P are real null messages. Multiple competing user successors or malformed
user edges are rejected on traversal rather than implicitly merged.
An unseen/unfulfilled target, including an open previous feedback continuation,
fails explicitly. Ordinary replay can extend open paths without new feedback.

A root failure may raise/return Err from start; later errors surface from
completion or terminal state. When a terminal failure status is stored,
`done`/`is_done()` becomes true, queued/pending work is logically cancelled, and
`error`/`result()` expose the stored error, not a partial result. Such failed runs
never publish to their owners. Not every raised exception stores a terminal
failure: Python can roll back callback errors and detected child compatibility
mismatches during replay, leaving the advancing completion correctable as described
below. Invalid completions likewise leave pending work recoverable. Callers own
stopping/ignoring executor work. Feedback is once per live operation, not crash-safe
exactly-once persistence.

### Transactional child preparation and callback failures

Both engines prepare all child initial messages, materialized specs and constructors before
fulfilling a fresh assistant turn or issuing its ordinary tool requests. Prepared
children are used directly, without rerunning factories at commit.

Python journals only touched builders/entries across completions, nested routing,
parent rollup and replay. It does not clone siblings or historical message lists.
Callback exceptions restore pending requests, roots, queues/routes and counters.
A detected child structural mismatch during replay can also raise a recoverable
`ValueError`: the advancing completion is rolled back and remains pending. Correct
the inputs/callbacks to produce compatible child configuration, then retry. The
mismatched history is rejected—not accepted or silently treated as compatible.
`test_last_tool_completion_prepares_replayed_children_before_consumption` in the
[Python transactional suite](../python/tests/test_transactional_transitions.py)
explicitly covers this compatibility retry. Only stored terminal failure statuses
commit cancellation and bar publication; a rolled-back attempt does not publish,
but a corrected investigation can later complete successfully.

Reentrant snapshot inspection sees only the pre-transition committed root;
reentrant advancement is rejected. AgentRun settles cached children inside the
completion journal before publishing. Polling can also advance cached work.
Structural cost tests guard against unrelated traversal on serving hot paths.

Rust fallible fresh preparation returns structured errors and leaves requests
correctable. Errors while replaying already-recorded turns are terminal; valid
earlier tool evidence may remain in the run snapshot. Rust does not implement
Python's undo journal or callback panic recovery: discard runs after arbitrary
panics. Rust run snapshot inspection may assemble active-child roots and allocate
path-copy records, while still preserving old facts and never publishing the owner.
Conversation traversal itself is read-only and does not clone message contents.

Neither language rolls back caller side effects, warmed caches or unreachable
append-only allocations. Only committed immutable roots define historical facts.

### Other limits

Budgets limit accepted assistant turns per branch, including reused turns. Tools
for an accepted turn finish before the next step is checked. Exhaustion returns a
run fallback, not a synthetic assistant record. Later runs can resume the real
checkpoint; smaller replay budgets never truncate stored facts. Child fallbacks
are actual parent tool outputs while child histories stay at real checkpoints.
Budget exhaustion during strict feedback resolution fails without publication.
Initial envelopes do not consume accepted-turn budget. An accessor may find an
answer in initial assistant context, but budget completion is not an accepted
terminal response and cannot authorize a user continuation.

Partial tuples and pending queues are not persisted. Replay restarts tools; this
is completed/validated-history reuse, **not crash recovery**. Python's fallback is
a string sentinel; Rust requires a caller-supplied exhaustion function. Rust Agent
replay requires P: PartialEq; the one-shot custom driver still accepts opaque Clone
payloads without equality. See [Python](../python/README.md) and [Rust](../rust/README.md)
for exact signatures and executable examples.

No UI, DAG scheduling, feedback routing, environment remapping, single-flight,
automatic history merging or designated result-tool publication is implemented.
`get_last_answer_asset()` selects the latest no-tool assistant content;
`get_final_tool_input_asset(name)` selects recorded arguments of the latest
matching call, including a pending accepted call. Both can inspect initial
assistant context. These are read-only accessors, not tool-termination or
publication policies. Python raises `LookupError` for absence, while real `None`
remains a value; Rust uses `Option` to distinguish absence from null content.
Changed child values do not automatically update completed parents; dependency
push updates remain [future work](https://github.com/kaeluka/lockstep-loop/issues/1).
