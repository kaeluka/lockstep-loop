# Design intent

lockstep-loop is a provider-neutral partition-refinement state machine with Python
and Rust implementations. The caller owns meaning and execution; the library owns
conversation structure, refinement, and transparent reuse.

## Responsibility boundaries

The caller defines messages, stable environments, tool implementations and
specifications. It executes model and tool requests,
adapts provider protocols, chooses compatible history for external policy changes,
and decides which conversation-derived values are assets.

The library treats message contents as opaque. It tracks environment handles,
coordinates requests and completions, refines groups from complete ordered tool
results, and maintains an immutable history trie. It reuses recorded model
responses, re-executes their tools through the caller, and requests fresh model
work only where the selected continuation lacks a response.

The library preserves exact evidence and provenance. Equal tool results share
reasoning; the caller decides which environments and histories may share work.
Environment attribution is not a cross-environment isolation guarantee.

Storage is shared responsibility: the library owns the history's structure and
semantics—immutable records, references, snapshots, and traversal. The caller owns
how and where those records are persisted: filesystem, cloud blob storage,
database, codecs, and durable publication. The library exposes records and loads
references through caller-provided hooks; it implements replay, but no backend
I/O. Model clients, execution infrastructure, and storage backends stay outside
the core.

## Domain concepts and operations

### Environment

An environment is a caller-owned reference or handle identifying a stable
execution context—for example, an `owner/repo@commit` string, not the repository
itself.

- All environments expose identical tool specifications.
- Tools are read-only, with stable observations during an investigation.
- The library tracks and routes the handle; it is not exposed to the model.

**Operation:** the caller executes a tool call using the environment handle and
returns its output. The library does not perform this execution.

### Tool call

A tool call is an assistant's request to invoke a named tool with specific
arguments.

- It contains a call ID, tool name, and arguments—not an environment handle.
- The same call is executed against every environment in the current refinement
  group. The library tracks and routes the environment handles; the model never
  sees them.
- The call ID correlates outputs with the call; it does not identify an execution
  environment.

**Operation:** the library requests execution of the call against every environment
in the current refinement group. The caller performs execution and returns the
per-environment outputs; the library accepts the completion.

### Refinement group

A refinement group is a set of environments sharing one conversation path during
an investigation.

- Initially, all supplied environments belong to one group.
- Every tool call is executed against every environment in the group.
- After all calls in a turn complete, each environment has an ordered tuple of
  outputs. Tuple order follows tool-call order, not completion order.
- Environments with equal tuples stay together; differing tuples split the
  group.
- Groups never merge during an investigation, even if their final answers agree.

**Operation:** refine a group into one or more groups by equality of turn tool
results.

### Turn tool results

Turn tool results are the complete, ordered tuple of tool outputs produced by one
environment for one assistant turn.

- Outputs follow tool-call order, regardless of completion order.
- Partial results are not yet turn tool results.
- Exact outputs are preserved with their environment attribution.

**Operation:** assemble turn tool results once every tool call in the turn has
returned an output for that environment.

### Shared turn tool results

A refinement group shares a continuation when its complete, ordered tool-result
tuples are equal. Replay compares fresh tuples with the stored tuple for each
continuation. Hashes may accelerate comparison but never replace equality checks.

The shared conversation uses one environment's complete tuple as its representative.
The current implementation selects the first environment in a new group; replay
retains the recorded tuple. Each environment's actual results remain recorded as
evidence, without requiring separate physical storage.

Tools and subagents can expose structured findings to their callers. A child's
investigation may split on differing evidence while returning equal findings that
keep its parent grouped. Semantic abstraction belongs in those tools and
subagents; the library compares their returned values.

### Message

A message is an opaque, immutable, caller-defined value.

- The library stores and passes messages without interpreting their contents.
- The only content-dependent operation is value equality. The library compares
  values without interpreting their contents.
- No textual format, modality, or internal structure is assumed. A message may
  contain text, images, audio, video, or structured multimodal content.
- Opacity to the library is a domain guarantee, not merely an implementation detail.
- The caller must preserve immutable value semantics for messages, tool arguments,
  and schemas, including nested values and aliases. Frozen wrappers alone do not
  provide this guarantee; cloning must not permit later mutation of recorded facts.

### Model response

A model response contains a message and zero or more ordered tool calls.
It is shared by a refinement group and preserved in history.

**Operation: take an assistant turn.** Obtain a model response for the group's
current conversation—reuse a recorded response when available, otherwise request
fresh model work. The response then determines whether to execute tools or finish
the group.

### Conversation

A conversation is an ordered exchange along one history path.

- Begins with one or more initial messages—for example, a fixed system message
  followed by one or several user messages.
- Continues through model responses, tool outputs, and user follow-ups.
- Message contents remain opaque to the library.

**Operation:** extend the conversation without changing its existing prefix.

### History trie

A history trie is the accumulated collection of recorded conversations and their
tool-result evidence, sharing common prefixes. It is a domain concept as well as
an efficient representation of many similar conversations. A conversation is one
path through the history trie, exposed as an ordered exchange; it does not require
independent storage.

- Records every tool-result checkpoint, including turns that do not split a
  refinement group.
- Shares common prefixes and preserves previously explored paths.
- Enables transparent reuse when investigating new environments.
- Uses one immutable record model for execution history, inspection, and
  persistence. Extending a trie never mutates captured roots or records.
- Preserves full model messages, tool calls/arguments, and outputs in extensible
  records, not just hashes.
- References identify exact records; hash/debug-string collisions must not
  conflate records or invalidate older snapshots.
- Actual tool outputs retain their environment attribution. Equal observations
  can share conversations across environments; per-environment evidence does not
  imply environment-isolated conversations.

**User-facing operation:** inspect recorded conversations and evidence. Users
submit environments for investigation; replay and history extension are internal
mechanisms, not separate modes users must select.

### Agent

An agent combines one or more initial messages, available tool specifications,
and its current history.

**User-facing operation: investigate environments.** Supply environment handles.
The library uses the agent's history transparently, requesting model work only
where needed and tool execution to determine each environment's path. A successful
investigation updates the agent's history and returns results for the supplied
environments.

The caller executes model and tool requests; the agent coordinates them.

Agents also carry opaque, immutable runtime metadata (for example an agent-file
manifest). Every work request exposes its originating agent's metadata. Children
use their own metadata, never implicitly inheriting their parent's. The core does
not interpret it, expose it to the model, compare it for history compatibility,
or persist it in snapshots/records. Restoration reattaches current metadata
explicitly. Model selection and model-specific cache isolation remain host policy.
See [runtime metadata](docs/runtime-metadata.md) for Python and Rust APIs.

History reuse requires equal initial messages, ordered tool specifications, and
nested subagent specifications, allowlists, and depth limits. Actual child initial
messages and specifications are checked on entry. Independent child lookup uses
the child's structural configuration, not parent or environment identity.
Do not introduce manual contract/version/namespace keys for reasoning reuse.
Changed pure tool implementations reuse reasoning when their results match and
branch when they differ. Provider/adapter policy and cache isolation remain
caller-owned, not inferred from structural compatibility.

#### Investigate environments (operation)

Investigating environments is an operation on an agent, not a separate domain
entity. Executing the operation:

- Captures the agent's current history at the start.
- Tracks refinement groups and outstanding model/tool requests.
- Transparently reuses recorded reasoning and adds new paths as needed.
- Produces results for the supplied environments.
- Publishes its resulting snapshot automatically and exactly once on successful
  completion, including immediate cached or budget-limited completion. Inspecting
  an old execution never republishes it.
- Failed or abandoned executions never replace the agent's current snapshot.
- Overlapping executions are allowed: **LAST COMPLETION WINS WITHOUT MERGING**.
  No queues or lifetime locks are required; retain independent snapshots to keep
  results excluded by a later publication.
- Budgets limit accepted model responses per refinement group, including reused
  responses. Exhaustion returns a fallback, never a fabricated model answer;
  preserve the real checkpoint so a later investigation can continue.
- Every execution, including child investigations and convenience drivers, records
  a snapshot. Child invocation provenance anchors snapshots, never mutable agents.

**User-facing operations:** start an investigation, obtain work requests, submit
completions, and retrieve results.

The current code's run handle represents the operation's temporary execution
state. Pending requests, refinement groups, and collected results do not require
an additional core domain entity.

### Work request

A work request describes work the investigation needs the caller to perform.

- A model request asks for a model response for a refinement group's conversation,
  using the available tool specifications.
- A tool request asks for one tool call to be executed against every environment
  in its refinement group.
- Each request carries an identifier to correlate the returned completion.
- Environment handles are available to the caller for routing, never exposed to
  the model.
- Independent tool requests may complete in any order; refinement waits for
  complete turn tool results.

**User-facing operations:** obtain pending work requests from an investigation,
perform the requested work, and submit the results back to the library as
completions associated with their request identifiers.

### Completion

A completion is the caller's submission of results for a work request.

- Identifies the request it fulfills.
- Contains either a model response or the requested per-environment tool outputs.
- Must satisfy the request's structural requirements before being accepted.
- Invalid submissions leave the request pending and correctable.
- An accepted completion fulfills the request exactly once; retries or corrections
  must not overwrite fulfilled historical facts.

**User-facing operation:** submit a completion to advance the investigation.

Rust also supports an explicit caller-computed terminal outcome via
`complete_tool_batch(ToolBatchCompletion { completions, finished })`. This settles
all remaining tool requests of one turn atomically, never bypasses unfinished
siblings, and supplies actual per-environment final values without manufacturing
an assistant response. Finish/continue disposition and terminal payload participate
in refinement and replay. Every tool still executes on replay; exact terminal
values remain in evidence and results. An explicit terminal history endpoint is a
valid target for ordinary user feedback. This is currently Rust-only, not Python
parity, and does not add provider/execution/storage policy to the core.

### Snapshot

A snapshot captures an agent's initial messages, tool specifications, and history
at a particular revision.

- Remains unchanged as later investigations extend the agent's history.
- Contains recorded facts, not outstanding requests or partially collected results.
- Does not include executable callbacks or model/tool execution infrastructure.
- Can serve as the starting point for an independent agent.
- Snapshot capture and restoration support caller-provided lazy stores/loaders
  symmetrically. Restore structural configuration from the snapshot and attach
  runtime behavior explicitly, without making the caller implement replay.
- Conversation views and child provenance anchor snapshots, not mutable agents.
- Rust incremental persistence is snapshot-relative: `records_since(base)` exports
  reachable records absent from a previously persisted snapshot, not a writer's
  allocation log. Concurrent exports keep independent traversal state. Persist
  all records before publishing the descriptor; advance the base only on success.
  Exact-reference graph traversal includes child invocation bases/results and
  excludes unrelated writes. The current implementation indexes a nonidentical
  base graph before pruning the new traversal; see the reference for load costs.
- Python supports direct trusted pickle of the reachable history as a convenience;
  both languages retain immutable descriptor/record APIs for lazy or incremental
  persistence. See the persistence reference for codecs and format limitations.

**User-facing operations:** capture a snapshot, inspect it, persist it using
caller-owned storage, and restore an agent from it with runtime behavior
explicitly reattached.

Restoring a snapshot reuses recorded history; it does not resume an interrupted
investigation's pending work.

### Asset

An asset is the value the caller cares about, derived from a conversation.

The library provides conversation accessors for common ways to obtain that value:

- `get_last_answer_asset()` retrieves the latest model answer.
- `get_final_tool_input_asset(tool_name: str)` retrieves the input delivered through the
  named final-answer tool, such as a typed `submitFinalAnswer` tool. The answer is
  the tool input, not its output.

The caller determines which value constitutes the asset. Derivation can be
expressed as a function from conversation to asset; this does not require a
library-managed projection callback or a separate asset wrapper. The conversation
provides the source material and provenance. A conversation may not yet contain
the answer or final-tool input the caller wants.

**User-facing operation:** access the desired value from a recorded conversation.

`Conversation` is the snapshot-anchored path view; there is no separate asset
wrapper. Both accessors include caller-supplied initial assistant context and
recorded responses, including earlier answers before an open follow-up. The
final-tool accessor selects the latest matching call input in conversation/call
order, even before that tool completes; it neither executes the call nor makes it
terminal. Missing values raise `LookupError` in Python and return `None` in Rust;
actual null values remain distinguishable. Inspecting an initial answer does not
make a budget-limited investigation a completed model answer.

## Scope and development

The domain definitions describe the design; language-specific APIs and remaining
limitations are documented explicitly. Keep canonical names without deprecated
aliases or legacy migration scaffolding. Leave room for continuing conversations and downstream use
of assets, but do not add DAG scheduling, dependency updates, feedback routing,
asset-publication machinery, or a UI as part of this work.

Preserve request/completion behavior and regression coverage when changing the
implementation. Document deliberate limitations, especially nested agents, lazy
loading, compatibility policy, and Python/Rust differences.

- [History and persistence reference](docs/history-reference.md): current APIs,
  record publication/loading, Python pickle, child histories, and limitations.
- [Verification](docs/verification.md#required-regression-coverage): required
  behavioral coverage and implementation evidence.

### Optional Monty adapter

`rust-monty/` is a separate Rust 1.98 workspace using Monty 1.7.0. It supplies a
`CodeModeFactory` that captures an explicit allowlist of environment-bound
`Tool<serde_json::Value>` implementations and returns an advertised `ToolSpec` plus
a fallible async `execute` method. It is caller-side execution infrastructure, not
a core state-machine dependency or a new history node kind. Keep the core crate
and its toolchain independent. The synchronous/infallible convenience tool trait
is not implemented, so transport failures need not become recorded observations.

Each execution starts fresh in a separate worker process. Only captured tools are
exposed; no mounts, ambient host access, persistent REPL or interpreter snapshots
are used. Clock/PRNG settings are fixed, but Monty 1.7.0 still exposes process-dependent
hashing/identity (for example `hash(list[int])`). The adapter is experimental and
requires deterministic programs: it does not enforce stable observations for
arbitrary model-generated Python. Do not advertise injected-name blacklists as a
purity boundary; annotation evaluation, exception cleanup, and native methods can
bypass them. A real-worker diagnostic reproduces hash variation across processes.
Budgets cover sandbox memory/execution, value/source sizes, and wall time.
Do not count interpreter suspensions as operations. Callers decide which operations
to budget; synchronous native callbacks remain trusted and cannot be forcibly preempted.
Ordinary Python errors are typed JSON observations; infrastructure failures propagate.
All intermediate host reads stay inside the tool unless its returned value exposes
them: replay/refinement happens at the complete code-tool result, not each inner read.
Native `SubagentTool` execution is not bridged into Python in this slice.

`rust-monty/examples/codemode.rs` runs a full investigation with generated Python
calling allowlisted tools over frozen synthetic source files. Default mode uses a
scripted model with real sandbox execution and asserts 2/0/1 fresh requests for
initial/identical/changed evidence. Explicit `--live` uses an example-local
OpenRouter client (`AGENT_API_KEY` or the existing key file, `AGENT_MODEL` override),
with no silent fallback; requests can cost money. It prints code/tool results and
counters, keeps history only in memory, and uses native terminal assistant text.
`examples/sandbox.rs` retains the simpler direct-tool demonstration. Neither example
changes the core crate's dependencies or grants ambient filesystem access.

Test this optional workspace separately (see `rust-monty/README.md`), including its
explicitly ignored real-worker tests with an absolute `MONTY_BIN`. Core tests do
not cover it. Do not claim tested sandbox capabilities from a codec-only test run.

Development commands:
- Python: `cd python && uv run pytest && uv run mypy src && uv run ruff check .`
- Rust: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo fmt --all --check`
