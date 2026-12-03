# lockstep-loop-monty

> **Experimental: sandboxing is not proof of replay purity.** Monty 1.7.0 exposes
> process-dependent hashes (for example `hash(list[int])`) even with a fixed clock
> and seeded PRNG. Arbitrary model-generated Python is therefore **not guaranteed**
> to satisfy lockstep's stable-tool contract. Use only programs whose outputs and
> host calls depend deterministically on their inputs/evidence. The real-worker
> suite includes a diagnostic that reproduces this limitation; see below.

An **optional Rust code-mode adapter**: wrap an explicit list of ordinary,
environment-bound `lockstep_loop::Tool<serde_json::Value>` implementations and
advertise one `codemode({code: string})` tool. Python can call those tools, loop,
filter, and aggregate without sending every intermediate value to the model.

The core `lockstep-loop` engine is unchanged and does not depend on Monty. This
crate is an independent workspace because Monty **1.7.0 requires Rust 1.98**;
the parent workspace can keep using its existing toolchain. A local
`rust-toolchain.toml` selects 1.98.0 only when working in this directory.
There is no Python binding or agent-framework integration in this first slice.

## Usage

Supply a **trusted, explicitly selected absolute path** to the Monty 1.7.0
worker executable. Do not let model arguments or untrusted PATH entries select it.
For example, install the native worker with:

```sh
rustup toolchain install 1.98.0 --profile minimal --component clippy,rustfmt
cargo +1.98.0 install monty-runtime --version '=1.7.0' --locked \
  --no-default-features --root /your/worker/install
export MONTY_BIN=/your/worker/install/bin/monty
```

No CPython installation is needed to run that binary.

```rust,no_run
use std::sync::Arc;
use lockstep_loop::{FunctionTool, Tool, ToolSpec};
use lockstep_loop_monty::{CodeModeFactory, Limits};
use serde_json::{Value, json};

# async fn example(worker: &str) -> Result<(), Box<dyn std::error::Error>> {
let factory = CodeModeFactory::new(worker, Limits::default()).await?;
let frozen_ratings = vec![4, 7, 9];
let read: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
    ToolSpec::new("read_ratings", "Read the current environment's ratings",
        json!({"type":"object", "additionalProperties":false})),
    move |_| json!(frozen_ratings),
));
let codemode = factory.tool([read])?;
let spec = codemode.spec(); // Advertise this in AgentConfig's tool specs.
let observation = codemode.execute(&json!({"code":
    "ratings = read_ratings()\n{'passing': sum(1 for x in ratings if x >= 5)}"
})).await?;
assert_eq!(observation, json!({"ok":true,"value":{"passing":2}}));
factory.close().await;
# Ok(()) }
```

For a lockstep `Request::Tool`, execute the corresponding environment-bound
`CodeModeTool` once per `request.env_ids` entry, then submit those JSON results in
`ToolCompletion`. The environment handle stays in the host; Python cannot select
another environment. See `tests/worker.rs` for a full replay/refinement driver.

The factory returns a spec plus a **fallible async executor**, not an implementation
of the core's synchronous/infallible `Tool<Value>` convenience trait. Propagate
infrastructure `Err`s to your driver; do not turn worker crashes into cached facts.
`SubagentTool` is not an ordinary callable and is not accepted by this factory.

### Tool-free programs

`factory.run_pure(source, &input).await` injects JSON data as the Python global
`input` into a fresh worker, without any host functions or ambient capabilities.
Its JSON-compatible last expression is returned directly; Python errors and
unsupported results are `Err`, not successful error-valued observations. Input is
transferred through the bounded JSON codec, never interpolated into source. All
existing limits and the determinism caveat below still apply. A returned dict
containing `ok`/`value` keys is ordinary data, not a control envelope.

This is execution infrastructure for tool-free transformations, not a new lockstep
agent/history abstraction. The higher-level framework supplies typed contracts,
scheduling, and provenance. `close()` prevents future executions through every
clone and closes the shared pool; call it after in-flight executions finish.

### Async host-callback programs

```rust,no_run
use lockstep_loop_monty::{CodeModeFactory, Error, HostFuture};
use serde_json::{Value, json};

# async fn example(factory: &CodeModeFactory) -> Result<(), Error> {
let result = factory.run_with_host(
    "answer = child(question=input['question'])\nanswer['value']",
    &json!({"question": "What is 6 * 7?"}),
    &["child".into()],
    |name, arguments| -> HostFuture {
        // The name is borrowed only for this call; own anything the future needs.
        let name = name.to_owned();
        Box::pin(async move {
            // Await an application agent here, using arguments as its input.
            assert_eq!(name, "child");
            assert!(arguments["question"].is_string());
            Ok(json!({"value": 42}))
        })
    },
).await?;
assert_eq!(result, json!(42));
# Ok(()) }
```

Exact API:

```rust,ignore
pub type HostFuture = Pin<Box<dyn Future<Output = Result<Value, Error>> + Send + 'static>>;
pub async fn run_with_host(
    &self,
    source: &str,
    input: &Value,
    functions: &[String],
    host: impl FnMut(&str, Value) -> HostFuture + Send,
) -> Result<Value, Error>;
```

`Value` is `serde_json::Value`. The callback itself may borrow invocation-local
state; each returned future must own its captures (`'static`). Python uses ordinary
function calls, **not Python `await`**; the Rust driver asynchronously awaits the
callback. Functions use the same kwargs/single-dict codec as codemode. Names must
be unique ASCII identifiers beginning with a letter, excluding Python keywords
and reserved `input`. Only the explicit allowlist is dispatched; there are no
implicit orchestration functions, mounts, or OS handlers. The host validates its
own argument schemas. Invalid argument shapes raise catchable Python `TypeError`
without calling the host. Callback errors, host construction/poll panics, invalid
host results and infrastructure errors terminate the program with `Err`, not a
catchable Python call. Unhandled Python errors and unsupported final values also
return `Err`. Success is raw JSON, including ordinary dicts with `ok`/`value` keys,
never a tool-result envelope.

`Error::is_correctable()` identifies three typed failures that a caller may expose
to its model as feedback for a **newly authored program**:

- `Python`: syntax/runtime errors and invalid Python-to-JSON arguments/results.
- `HostRequest`: an explicitly caller-identified request-validation error. Use
  ordinary `Host` for unforeseen native failures, not this variant.
- `HostValueLimit`: a successful callback's JSON result exceeded encoded byte or
  nesting-depth admission. The model may narrow its request; limits are not relaxed.

Classification comes from error variants and codec budget checks, never diagnostic
string matching. Unsupported native results remain `HostValue`, and preflight
`InputValue`, configuration, worker transport, memory/time ceilings and shared
retained-state failures remain fatal. Monty 1.7 represents protocol/frame failures
and forced suspension-budget aborts as `RuntimeError`, sometimes with Python frames,
without a reliable public origin discriminator. This ambiguous exception class
therefore remains fatal, **including Python-raised `RuntimeError`**; ordinary
`NameError`, `SyntaxError`, `TypeError`, `ValueError`, etc. remain correctable.
A caller must also preserve its owned child failure scopes. This API neither retries/resumes failed programs nor rolls back
already executed host calls; fresh model work must obey the caller's normal budget.

Before every valid host callback, the driver dumps the **current trusted VM**,
reserves retained-state capacity, then terminates/releases its checkout **before
even constructing the host future**.
After that future succeeds, it checks out a fresh worker, restores that exact
suspension and resumes it once with the result. It does not feed the source again,
redispatch the restored call, or retry on failure. Python locals, aliases, call
stack and PRNG state survive. This permits recursive Python-agent calls deeper
than the configured worker capacity without holding workers while awaiting children.

Dumps are private, invocation-local scheduling state, never returned, accepted
from callers, persisted, or replayed across environments. Dropping the invocation
drops its dump and owned host future and discards any active checkout. No callback
or execution tasks are detached. Host code remains trusted: cancellation cannot
preempt a blocking Rust poll or undo host effects. The caller supplies any host
wait timeout, recursion/agent budgets and aggregate concurrency/memory bounds;
there is no timeout while awaiting a child.

Factory clones share an encoded retained-state reservation budget configured by
`HostLimits::retained_state_bytes` (default **64 MiB**), used only by `run_with_host`.
Each pending callback
reserves `dump.len() + 2 * Limits::value_bytes`: the actual encoded dump and one
full allowance each for the retained comparison arguments and callback result.
Reservations are acquired atomically **without waiting**, before host dispatch;
exhaustion or arithmetic overflow returns `Error::Limit("retained state bytes")`.
Waiting for a suspended parent to free capacity could deadlock recursive calls.
The owned reservation remains held during the callback, result validation, checkout
and restore/resume, then releases via RAII on resume, error, panic or cancellation.
Independent factories have independent budgets.

This is an encoded-state admission bound, **not an exact heap or OS memory bound**.
It does not account for callback-owned state (including the dispatched argument
copy), JSON/VM object representation overhead, source/configuration or transient
transport/codec allocations. In particular, a dump is received and size-checked
before reservation admission, and a trusted callback may allocate an oversized
result before the codec rejects it. Applications still need broader resource
controls for host callbacks and aggregate process memory.

Interpreter limits use `Limits`; worker capacity and temporary suspended-state limits
use `HostLimits`.
`CodeModeFactory::new(worker, limits)` supplies `HostLimits::default()`. To choose
another policy, use `CodeModeFactory::new_with_host_limits(worker, limits, host_limits)`;
`factory.host_limits()` exposes the immutable policy. Clones share both policy and
capacity. All host limits must be nonzero, and retained capacity must fit the
semaphore representation (the smaller of `u32::MAX` and Tokio's `MAX_PERMITS`).
Snapshot and capacity bounds are independent: a policy may deliberately allow fewer
than the largest possible suspension, which then fails admission without dispatch.

```rust,no_run
use lockstep_loop_monty::{CodeModeFactory, Error, HostLimits, Limits};
# async fn configure(worker: &std::path::Path) -> Result<(), Error> {
let policy = HostLimits {
    max_processes: 2,
    snapshot_bytes: 2 * 1024 * 1024,
    retained_state_bytes: 16 * 1024 * 1024,
};
let factory = CodeModeFactory::new_with_host_limits(worker, Limits::default(), policy).await?;
assert_eq!(*factory.host_limits(), policy);
factory.close().await;
# Ok(()) }
```

Defaults and semantics:

| Resource | `run_with_host` default / semantics |
| --- | --- |
| Worker processes | 4 (`HostLimits::max_processes`), shared across clones; created lazily with no minimum idle workers |
| Worker memory | 64 MiB, retained as a ceiling across restores |
| Source | 64 KiB |
| Each input/argument/result/final JSON value | 256 KiB compact encoded JSON; depth 32, signed i64 integers, finite floats |
| Suspensions | 100 across the entire invocation, including denied calls/name lookups; restored announcements do not count again |
| Python stack | 100 frames |
| VM execution | 2 seconds cumulative active interpreter execution, preserved by Monty dumps (the existing pool uses the active wall clock, not CPU-only accounting) |
| Active wall time | 10 seconds cumulatively across validation, checkout, execution, codec, dump, termination and restore; excludes callback construction/polling/waiting, including child-agent time |
| Retained VM dump | **4 MiB** (`HostLimits::snapshot_bytes`); oversize dumps fail before host dispatch |
| Factory-wide retained state | **64 MiB** (`HostLimits::retained_state_bytes`), shared across clones; dump bytes + two configured JSON-value allowances per pending callback; fail-fast admission |
| Worker-frame decode allocation | 8 MiB, in addition to Monty's transport frame bounds; not a bound on all host allocations |

A new checkout does not replenish any invocation limit. Existing codemode and
`run_pure` behavior is unchanged, including their whole-invocation wall deadlines.
The nondeterminism caveat below applies to restored programs too: do not use
process-dependent hashing/identity as evidence.

### Python interface and result contract

- Each supplied tool is a Python global function with the same name. Names must be
  ASCII identifiers beginning with a letter, not Python keywords or `codemode`.
- Use keyword arguments (`read(file="src/lib.rs", start_line=1, end_line=20)`) or
  one dictionary (`read({"file": "src/lib.rs", ...})`). Positional field ordering
  is not inferred. Mixed styles are rejected.
- Arguments are checked against each supplied JSON schema **before** calling Rust.
  Invalid arguments raise a Python `TypeError`; the script can catch it.
- The last expression is the result. `print()` output is discarded.
- Values serialize to JSON null, bool, signed-i64 integers, finite floats, strings,
  arrays and objects, capped at depth 32. Python lists and tuples become arrays;
  dictionary string keys stay strings and signed-i64 integer keys become decimal
  strings. This applies recursively to observations, final values and dictionaries
  inside tool arguments. For example, `list(enumerate(['a'], 1))` becomes `[[1,"a"]]`
  and `{1: 'a'}` becomes `{"1":"a"}`. The VM's original tuples/keys are not mutated.
- Colliding converted keys (such as `{1: 'a', '1': 'b'}`) fail instead of overwriting
  data. Keyword argument names must still be strings. Other key types, unsupported
  objects, cycles, nonfinite numbers and out-of-range integers are rejected rather
  than coerced through arbitrary `str()`/`repr()`. Input arriving from JSON remains
  lists and string-key dictionaries. Type authenticity and encoded byte/depth
  bounds apply before a value is exposed to its host consumer.
- Successful execution returns `{ "ok": true, "value": ... }`. Ordinary Python
  exceptions and invalid result types return bounded `{ "ok": false, "error":
  "...", "truncated": false }` observations that a model can use to revise code.
  Error-message truncation is explicit. Memory/time failures, transport failures,
  host panics, and unsupported/oversized host results propagate as `Err`.
- The advertised description includes the actual ordered inner tool specs and
  limits. Changing the allowlist or argument schemas changes structural
  compatibility. Rust callback identity/source is not a cache key.

## Isolation, resources, and replay

Every invocation starts a **fresh interpreter session in a fresh worker process**,
never an in-process VM, persistent REPL, or state from another invocation.
Only `run_with_host` restores its own transient VM dumps while scheduling host
callbacks, as described above; codemode and `run_pure` do not restore dumps.
The pool is shared (up to `HostLimits::max_processes`, default four workers), but sessions and environment bindings are
not. No filesystem mounts, host imports, environment-variable access, network,
process spawning, or arbitrary host-object methods are exposed. OS calls are
denied. Clocks are fixed at Unix epoch in UTC; random initialization is seeded
with zero; the process clock is zero; host sleeps are denied.

These controls do **not** cover all Python nondeterminism. In Monty 1.7.0, hashing
some typing objects uses process-seeded `AHasher`; randomized JSON string caching
can also affect observable object identity. Consequently `hash`, `id`, `is` on
ordinary objects, or computations/control flow derived from process-specific
identity/hashing are not suitable for replayable programs. Use value equality,
not identity, for evidence comparisons. Denying just the `hash` global is not a
reliable fix: supported exception cleanup, annotation evaluation, and generated
dataclass methods can bypass such a restriction. This adapter does not advertise
a partial blacklist as a security/purity boundary. A worker with deterministic
semantics, or a reliably enforced narrower language subset, is needed before
claiming arbitrary generated programs obey the stable-observation contract.

The diagnostic `documents_process_hashing_is_not_made_stable_by_seeded_random`
executes the same program in four fresh workers and confirms different hash
results. This is a **known limitation**, not evidence of deterministic execution.
Exact lockstep comparison will branch on those differences; it cannot turn an
unstable observation into a stable one, and strict feedback resolution can fail.

Defaults: 64 MiB worker memory, 64 KiB source, 256 KiB encoded JSON values, 100
suspensions, 100 stack frames, two seconds of VM execution, and a ten-second whole
invocation wall deadline. The host decoder has an additional 8 MiB allocation
budget per worker frame. The pool has finite checkout/request deadlines. These
are separate from lockstep's assistant-turn budget. Denied calls and unresolved
names consume suspension allowance too.

**Host Rust callbacks are still trusted application code.** They must be bounded,
read-only, and return stable observations. Codemode callbacks execute synchronously;
`run_with_host` callbacks are asynchronously awaited. Deadlines cannot preempt a
stuck synchronous callback/future poll, undo its effects, or prevent the callback
itself from allocating too much memory. Worker isolation does not sandbox your callbacks.
Monty supplies a language-level capability boundary and process crash isolation,
not an OS/container security policy. Use stronger deployment isolation where needed.

Normal completion/errors terminate the worker. Cancelling/dropping an execution
requests termination through Monty's checkout drop; it does not synchronously
confirm physical process exit. `close()` should be called after work is drained.
There are no automatic invocation retries.

On lockstep replay, the **whole script reruns against the current frozen
context**, calling the captured tools again. Only its returned observation is a
lockstep checkpoint: inner host calls are not separate library observations,
subagents, or independently cached steps. Equal aggregates can intentionally
hide differences in intermediate evidence. Include needed evidence in the result
or implement application-owned auditing if that is insufficient.

## Example programs

The repository has `rust/examples/` and `python/examples/` for the core APIs.
This optional workspace has its own `examples/` directory so Monty does not become
a dependency of the core Rust examples.

- **`examples/codemode.rs`**: a complete lockstep investigation over a tiny frozen
  synthetic codebase. The outer model sees only `codemode`; Python sees the
  allowlisted `list_files()` and `read_file(path=...)` functions. It counts TODO
  lines in Rust files and returns only the counts. The CLI prints the outer JSON
  call, sandbox result, answer, model-call count, code executions, and inner host
  calls for initial, identical, and changed evidence. No real repository files are
  exposed, and history is reused in memory during the program, not persisted.
- **`examples/prompt_probe.rs`**: a **paid** tool-documentation compatibility probe.
  Reads the unchanged `EVIDENCE_PROMPT` and `PENDING_JUDGMENT` constants from a
  supplied `agent-framework/examples/research.rs` source file. Only codemode is
  advertised; tool documentation explains Python calls and submission syntax.
  It checks actual reads, typed submissions, and the pending prompt's prohibition
  on observations, with at most eight model calls per case. It stops at a validated
  submission callback after the Python program succeeds. This is **not** the full
  framework runtime: termination integration, native child provenance, and durable
  replay are deliberately not claimed by this probe. It reuses the example-local
  provider and credential configuration below. For example:
  `AGENT_MODEL=openai/gpt-4.1-mini cargo run --example prompt_probe -- ../../agent-framework/examples/research.rs`.
  Initial live probes exposed JavaScript/namespace confusion in Mini and repetitive
  syntax errors in Nano. Clearer tool documentation enabled Mini and DeepSeek to
  complete both original prompts; Nano still failed the evidence case in the
  subsequent probe. These are small compatibility checks, not reliability benchmarks.
- **`examples/sandbox.rs`**: the smaller direct-tool ratings example, without a
  loop or model, useful for checking the worker installation.

```sh
export MONTY_BIN=/absolute/path/to/monty
cargo run --example codemode                  # Scripted model + real sandbox; no credentials
cargo run --example codemode -- --live        # Real OpenRouter model; paid API requests
cargo run --example sandbox -- "$MONTY_BIN"   # Direct sandbox/tool example
```

The default scripted model asserts **2 / 0 / 1** fresh model requests across the
three evaluations. Each executes the code once and invokes three host callbacks.
`--live` instead asks a real model to write the Python and summarize the returned
counts. It uses `AGENT_API_KEY`, or `~/secret/lockstep-loop.openrouter.key` if that
variable is absent; the endpoint is fixed to OpenRouter. `AGENT_MODEL` defaults to
`deepseek/deepseek-v4.1-flash`. There is no silent live/offline fallback. The
example-local provider uses a five-minute request timeout and no automatic retries;
only its requests incur model usage. Live request counts and answer quality can vary.
The loop budget is 20 accepted assistant turns per evaluation, including replay.
Unlike agent-framework, this native loop demo finishes with ordinary assistant text;
there is no designated `final_answer` tool.

## Verify

From this directory:

```sh
cargo test                       # codec/config tests; no worker needed
cargo clippy --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
MONTY_BIN=/absolute/path/to/monty cargo test --test worker --test host -- --ignored
cargo test --example codemode
cargo test --example prompt_probe         # Unit tests only; no API requests
MONTY_BIN=/absolute/path/to/monty cargo test --example codemode -- --ignored
cargo run --example codemode -- /absolute/path/to/monty
```

Real-worker tests are explicitly ignored in the default suite, not silently
skipped. They cover permissions, argument validation, fresh state, deterministic
clock/random configuration, resources, cancellation, host panic, environment
isolation, and `3 / 0 / 1` fresh model requests across fresh/replayed/changed evidence.
`tests/host.rs` additionally covers concurrent nested calls beyond pool capacity,
state/alias/stack/PRNG preservation and callback-once behavior, failures and panics,
cancellation, host-wait exclusion, cumulative active/VM time, suspension/memory
limits across restores, bounded dumps, shared retained-state exhaustion without
waiting, and reservation release on resume/failure/cancellation. They use model
stand-ins and make no
paid model requests. Passing those selected
programs does not establish purity for arbitrary Python; the separately named
process-hashing diagnostic intentionally demonstrates the current limitation.
