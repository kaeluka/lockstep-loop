# Typed host values and opaque references

## Public API

```rust,ignore
pub struct HostReference(/* private process-local identity */);
impl HostReference {
    pub fn new() -> Self;
}

pub enum HostValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<HostValue>),
    Object(std::collections::BTreeMap<String, HostValue>),
    Reference(HostReference),
}

pub type TypedHostFuture = Pin<Box<dyn Future<Output = Result<HostValue, Error>> + Send + 'static>>;
pub async fn run_with_typed_host(
    &self,
    source: &str,
    inputs: &[(String, HostValue)],
    functions: &[String],
    host: impl FnMut(&str, HostValue) -> TypedHostFuture + Send,
) -> Result<HostValue, Error>;

pub async fn run_with_callable_host(
    &self,
    source: &str,
    inputs: &[(String, HostValue)],
    functions: &[String],
    host: impl FnMut(&str, HostValue) -> TypedHostFuture + Send,
    call: impl FnMut(HostReference, Vec<HostValue>, std::collections::BTreeMap<String, HostValue>)
        -> TypedHostFuture + Send,
) -> Result<HostValue, Error>;
```

`HostReference` implements `Clone`, `Eq`, `Ord`, `Hash`, `Debug`, and `Default`
(fresh identity). It has no raw-ID constructor or deserializer. `HostValue`
implements `Clone`, `Debug`, `PartialEq`, `From<serde_json::Value>`, and
`From<HostReference>`. `HostValue::try_into_json(self)` returns ordinary JSON only
when no reference occurs anywhere inside. Both types implement `Serialize`, but
serializing a reference always returns an error, including when nested in a
container. This is not a tagged JSON format. JSON-looking strings or dictionaries
are ordinary data and cannot resolve to references.

Number admission is unchanged: signed-i64 integers and finite floats. Lists and
tuples become `Array`; dict string keys remain strings and signed-i64 keys become
collision-checked decimal strings. Reference-valued keys, other unsupported types,
cycles, fake builtin classes, and ambiguous converted keys are rejected. Named
functions use kwargs or one positional dict; positional field ordering is not inferred.

Only `run_with_callable_host` enables direct calls on references. For `foo(1, x=2)`,
`call` receives the original identity, `[1]` and `{"x": 2}` as typed values.
Zero or more positional arguments can accompany keywords. A positional dict
stays positional. Keyword keys must be unique strings; unlike nested dict keys,
integers are never converted. The host chooses which calls to authorize.
References returned by either callback may themselves be called.

`Error::CallRejected(message)` **from `call` only** resumes the pending call with
Python `ValueError`. Use a script-safe message: Python receives its UTF-8 prefix
up to `value_bytes` bytes. An uncaught rejection becomes `Error::Python` like any
other uncaught `ValueError`. All other callback errors (including `CallRejected`
from `host`) propagate as-is; no retry or Python exception injection occurs.

There is no implicit `input` global. Input and function names must be distinct
ASCII Python identifiers starting with a letter, excluding keywords. The caller
supplies references as explicit named input leaves or successful callback result
leaves. The callback may borrow invocation state; its future owns its captures.
Final values can contain references. For example, callers can associate state in a
`HashMap<HostReference, ApplicationResource>` and match `HostValue::Reference` in
host arguments. The adapter does not store resources, interpret authority, revoke
grants, infer policies, or serialize references into lockstep history.

References are process-local runtime values, not durable identifiers. A registry
holds every reference admitted during that invocation until it ends, even if the
Python variable was dropped. Registry membership means transport identity is live
in that invocation, **not** that application authorization remains valid. The
caller still validates authorization/liveness when using associated resources.
A reference may be supplied explicitly to another invocation by trusted Rust code.
No global lookup permits a Python program to acquire references from other runs.

## Representation and authenticity

A reference crosses upstream Monty's frame transport as a native synchronous
`MontyObject::function`. It is not a user-defined Python proxy. The adapter does
not patch the VM, expose dumps, or reimplement frames or Python execution.

Each reference has a unique, host-issued process-local identity. The private
transport name is `:lockstep-reference:<counter>`; the counter cannot wrap (minting
panics on exhaustion). This name is **not a secret**. It may appear in Python repr
or errors. Name text alone is never a grant: no string-to-reference conversion is
provided. The name is deliberately not a legal Python identifier.

The decoder checks the actual `MontyNode::Function` discriminant, `is_async=false`,
`docstring=None`, and an exact entry in the invocation-local registry. It does not
use `type_name()`, `repr`, or Python attributes as authenticity checks. Sandbox
`def`/lambda functions export as `Repr`, builtins have a different node kind, and
user classes cannot impersonate the function node by their name or repr. The
shared codec also retains its original type-preserving structural witnesses for
containers and dictionary keys.

This name restriction is essential: Monty 1.7.0's `load_global_callable` synthesizes
external-function objects for undefined **identifier** calls. Checking only the
native function node plus a registry of identifier-like names would not establish
host-only origin. Here those synthesized names cannot equal a registry name. All
name/attribute lookup requests are answered with absence. Unknown calls are
denied. The ordinary named-function allowlist
never includes transport names. `run_with_typed_host` denies reference calls.

In callable mode the adapter accepts only a native `FunctionCall` event with
no receiver (`object_id: None`) and an exact transport name in this invocation's
registry for direct dispatch. Monty reports the function name, not a callee node,
on this event, so the nonidentifier restriction above is essential. The adapter
never parses an ID, looks up a Python string, or injects proxy code. Restore must
re-announce the same call ID, receiver-less name, route, target identity and
decoded arguments before delivery of either a result or a rejection.

Among genuine references, Python equality is semantic identity: clones/echoes of
the same host reference compare equal; distinct references compare unequal.
Arbitrary Python objects may define their own equality methods, so a Python
boolean comparison is not an authenticity check. The host must inspect the
decoded `HostValue::Reference`, not trust a script's claim of equality. Python `is` across
re-materialization is not an API guarantee. The pinned Monty implementation does
intern live external functions by `(name, is_async)` and rebuilds this index on
restore; the real-worker probe observes `is` preservation as well. Identity-derived
hashes/IDs are not stable replay evidence. The existing arbitrary-Python purity
caveat still applies, and reference minting/application reuse policy belongs to
the host.

## Budgets and scheduling

All three host entrypoints use the same `run_with_channel` worker/suspension loop.
There is no typed-only scheduler. Source/execution/memory budgets,
cumulative active wall time, dump bounds, cancellation, panic handling,
restore-announcement checking and release-before-callback behavior are shared.
Host round trips are not a budget unit. Callers choose which operations to count.

- Ordinary data retains its compact JSON byte weight and depth limit of 32.
- Each reference occurrence is a scalar with **96 admission bytes**. This includes
  room for its bounded native name and metadata; it is not JSON serialization.
- All named inputs share **one** `value_bytes` budget as a conceptual dict,
  including key names, separators and one level of container depth.
- Each call, callback result, and final value gets its own value budget. For a
  direct call, charge the positional array and keyword object together, including
  both containers' delimiters, separators and keys. Each starts at depth zero.
- The invocation registry retains at most `value_bytes / 96` distinct references.
  Repeated occurrences of the same reference do not allocate another entry.
- On first reference admission, the registry atomically reserves a full
  `value_bytes` from the factory-wide `HostLimits::retained_state_bytes` capacity.
  It holds that reservation until completion, error, panic or cancellation. JSON
  programs and reference-free typed programs do not reserve registry capacity.
- Each suspension still separately reserves `dump.len() + 2 * value_bytes` until
  resume or drop. Registry capacity is additional, not borrowed from the current
  dump's reservation. Admission never waits, including when returning new
  references from a callback, so recursive calls cannot deadlock on retained
  state. They can fail immediately when capacity is exhausted.

These are admission weights, not exact heap/OS bounds. BTreeMap/VM overhead,
callback-owned state, named-input views, and transient codec/transport allocations
are not exact byte-accounted. Host code can allocate oversized values before
returning them; bounded encoding rejects them before worker checkout/import.

Invalid inputs return `InputValue`. Invalid Python arguments raise catchable
`TypeError` without host dispatch; unsupported final values return `Python`.
Unsupported callback values return `HostValue`, and per-value byte/depth overflow
returns `HostValueLimit`. Registry growth overflow returns fatal
`Limit("host reference registry bytes")`; shared capacity exhaustion returns fatal
`Limit("retained state bytes")`. None automatically retries a callback or program.

## Evidence and limits of the claim

Run from `rust-monty/` with an absolute trusted Monty 1.7.0 worker:

```sh
export MONTY_BIN=/Users/kaeluka/code/agent-framework/target/debug/agent
"$MONTY_BIN" --version
cargo test
cargo test --lib --test host_function_probe --test typed_host --test host --test worker -- --ignored
cargo clippy --all-targets -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
```

Native-function probes verify:

- `setattr`, attribute assignment, `__name__` access/reassignment and `__class__`
  assignment fail with `AttributeError`;
- `reference.__class__(...)` fails with `AttributeError`, and `type(reference)(...)`
  fails with `TypeError`; the tested native function `__new__` call and subclassing
  also fail with `TypeError`;
- `copy.copy`, `copy.deepcopy`, nested deep copying, and direct/nested `json.dumps`
  fail with `TypeError`; shallow-copying a container preserves its reference leaf;
- a sandbox function with the same spelling is a different native boundary node
  and is unequal to the external function;
- distinct external functions remain unequal, while a host echo through a real
  dump/worker termination/restore preserves semantic equality (and observed `is`);
- undefined identifier calls, including through `eval` and `exec`, actually yield
  a native external `FunctionCall` without a preceding name lookup. A subsequent
  ordinary read of that identifier yields `NameLookup`; denying both lets the
  script catch `NameError`. This is a direct VM probe, not just a source inference.

Channel tests cover typed nested inputs/arguments/results, callback-issued values,
strings and repr impostors, ordinary host-function rejection as references,
unknown calls/lookups and reference calls, normalization/collisions, size/depth and
registry growth, named-input admission, cancellation, retained capacity release,
and nested callbacks deeper than a one-worker pool. Codec/registry unit tests
add exact byte boundaries, native-node authenticity, wrong async/docstring shape,
unknown registry identities, fake builtin classes, serialization rejection and
shared lazy reservation ownership. Existing JSON host/worker regression tests run
unchanged against the shared code.

### Focused authenticity and retained-state regressions

`tests/typed_host.rs::dynamic_routes_and_cross_invocation_guesses_cannot_mint_references`
learns the **exact** transport name from a previous invocation's repr, then tests
it in a fresh invocation both without and with explicit host reattachment. Direct
and dynamic synthetic identifier calls are denied. Parsing the nonidentifier name
with `eval`/`exec` (including an explicit namespace) and annotation evaluation via
`typing.get_type_hints` raises `SyntaxError`. `globals()` is unavailable;
`locals()[name]`, native attribute lookup and native type construction do not
produce a reference. Explicit namespace forwarding of existing references still
works. Strings in namespaces, dictionary keys/values and dynamically assigned
attributes stay ordinary data at the host boundary. Neither the negative routes
nor calling the exact name as a string dispatches a reference callback, even in
callable mode. Separate tests exercise genuine inputs, aliases, named and direct
callback results, mixed arguments, rejection at the original call site, and
cancellation and retained-state accounting with a one-worker pool.

The ignored real-worker tests in `src/host/typed_tests.rs` intentionally access the
private semaphore; run them with `cargo test --lib -- --ignored`. They use **32 KiB
and 4 KiB** capacities, not default-64-MiB successors, and assert every permit is
returned before reacquiring the entire capacity and running a reference-bearing
successor on the same factory. Thus even a one-byte permit leak fails a test.
They cover:

- callback-first reference issuance, with lazy registry admission failing exactly
  one byte short while the suspension reservation is still held;
- one-worker concurrent clones sharing registry/dump capacity, with typed and
  JSON contenders failing before host dispatch while a callback is parked;
- normal completion, dropped futures, Tokio task abort, cancellation during active
  resume, Python/final-value failures and repeated denied calls;
- callback construction/poll panics and callback errors, both before and after the
  first reference, plus unsupported, oversized and over-deep callback results;
- registry growth overflow after individually admissible callback results, with
  exact permit recovery and no automatic callback retry.

These tests passed with the supplied `agent` worker (its `--version` reports
`agent 0.1.0`, not a Monty version; the selected binary statically links Monty 1.7).
No adapter defect or incompatible API change was required by this validation.
The earlier `host_reference_probe` tests remain diagnostics of the **unselected
host-class representation**, not evidence for the native-function identity path.

Relevant pinned upstream implementation:

- `src/types/ext_function.rs`: immutable native name/async flag, identity equality.
- `src/heap/mod.rs`: `get_ext_function`, weak-cache identity and restore rebuilding.
- `src/object_bridge.rs`: native `ExtFunction` export/import, other functions' repr
  fallback; the actual native node is distinguishable from a sandbox definition.
- `src/bytecode/vm/mod.rs`: `load_global_callable` and synthesized undefined calls.

This is evidence for the pinned VM and narrowly defined channel, **not a full
proof of sandbox security**. It relies on upstream VM/transport correctness and
on no Python operation creating an external function with an arbitrary nonidentifier
name. Review and rerun these tests on a Monty upgrade. Malicious trusted Rust host
code, corrupted worker processes, unsafe memory access, and application policy
mistakes are outside this adapter's boundary.
