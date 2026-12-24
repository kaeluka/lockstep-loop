# Earlier native host-class candidate: not selected

This records the initial probe of empty native host-class instances in Monty
1.7.0, **not** the status of the whole adapter. The implemented
[typed channel](host-references.md) uses native external-function values instead.

The initial contract required immutable objects and Python identity through
host calls and worker dump/restore. The revised contract requires semantic host
identity/equality, not Python `is` across boundary re-materialization. Cosmetic
attribute mutation did **not** alter native identity and is not evidence of
forgery. Distinct empty host instances nevertheless compared equal, so this
candidate was not selected. Authorization policy remains caller/framework-owned.

## Reproduction

From `rust-monty/`:

```sh
MONTY_BIN=/Users/kaeluka/code/agent-framework/target/debug/agent \
  cargo test --test host_reference_probe -- --ignored --nocapture
```

`tests/host_reference_probe.rs` uses upstream `monty-pool` frame transport and
`monty-types` 1.7.0, with actual subprocess workers. These are **diagnostics of the
host-class candidate**, not passing tests of the implemented reference channel. They intentionally
assert the observed limitations. No provider or paid model calls are involved.
The fixtures use known binary `MontyUuid` values for native class/instance IDs;
these are not Python authority tokens or a proposed public API.

## Observed results

Each injected object starts with `host_defined=true`, `is_dataclass=false`, and
empty class and instance attribute collections.

- **Mutable:** `reference.extra = 42`, `reference.instance_id = 999`, and
  `reference.__class__ = int` all succeed. The exported native instance has all
  three attributes. Its true instance ID, host-origin flag, and class ID remain
  unchanged; `reference.__class__` still reads the true type. This is not an
  observed native-ID forgery, but the object is not immutable.
- **Dump/restore preserves existing identity:** the exact native class/instance
  IDs and attributes survive suspension, dump, termination, and restoration in a
  new worker. An existing Python alias still satisfies `reference is alias`.
- **Host return does not preserve Python object identity:** echoing the exact
  native object from that suspension back into the restored VM gives
  `False` for `reference is returned`.
  The diagnostic separately checks the wire identity before and after restore;
  it does not conflate wire-ID preservation with Python object identity.
- **Equality conflates distinct empty instances:** two objects with the same
  host class and different host-issued native instance IDs compare `== True`.
  The echoed object also compares equal. Native host-instance equality uses
  class plus attributes, not the native instance ID.
- Direct `reference.__class__()` raises `AttributeError`. Calling a stored
  `reference.__class__`, calling `type(reference)()`, and passing a guessed
  `instance_id=2` to that constructor all suspend to a host method call
  (`__call__`, the native class ID). The diagnostic explicitly denies those
  requests with `TypeError`; these constructions are **not automatically denied
  by the VM**.
- `type(reference).__new__(type(reference))` raises `AttributeError`;
  subclassing the native host type raises `TypeError`.
- `copy.copy` and `copy.deepcopy` raise `TypeError`.
- Ordinary Python `json.dumps` rejects both the reference and a nested
  dictionary/list containing it with `TypeError`.

These focused probes do not prove comprehensive non-forgeability, nor do they
show native-ID forgery. They only characterize this candidate. The implemented
native-function codec uses native-node checks and a live registry, never class
names or repr as authority.

## Upstream source evidence

In the crates.io `monty-1.7.0` source:

- `src/types/host_class.rs`, `HostClass::py_set_attr`: stores arbitrary attributes
  on the sandbox copy; the type's documentation explicitly says this is mutable.
- The same file, `HostClass::py_eq_impl`: compares class IDs and attribute
  dictionaries, ignoring native instance IDs.
- `src/object_bridge.rs`, inbound `MontyNode::ClassInstance` handling: resolves
  existing **sandbox** instances by boundary UUID, but the host-class branch
  constructs a new `HostClass` and allocates a new heap object. It does not intern
  returned host instances by their host-issued instance IDs.

The original implementation attempt stopped at this gate. After the contract
was clarified to require semantic identity rather than cosmetic immutability or
Python `is`, a separate native-function probe succeeded and the typed channel was
implemented on that foundation. Boundary rejection of mutated host-class
attributes would not fix the distinct-instance equality behavior recorded here.
