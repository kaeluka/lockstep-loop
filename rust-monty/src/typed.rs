//! Opaque native references. No authority policy, raw-ID constructor or JSON decoder.
use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use monty_types::{
    MontyObject, ObjectRef,
    unstable::{self, MontyNode},
};
use serde::{Serialize, Serializer, ser::Error as _};
use serde_json::{Number, Value};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::Error;

// Names are deliberately NOT Python identifiers. Monty synthesizes external
// functions for unresolved callable identifiers; it must not synthesize these.
// This is an identity namespace, not a secret or a bearer string token.
const PREFIX: &str = ":lockstep-reference:";
static NEXT_REFERENCE: AtomicU64 = AtomicU64::new(1);
/// Admission weight per reference occurrence AND per retained registry entry.
/// Includes the bounded transport name (at most prefix + 20 decimal digits).
pub(crate) const REFERENCE_BYTES: usize = 96;

/// A host-minted, process-local identity. Clone preserves identity; `new` does not.
/// Associate application state/authority in your own map keyed by this value.
/// No JSON serialization, deserialization, raw-ID construction, or persistence.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostReference(u64);

impl HostReference {
    /// Mint a fresh identity. Supplying it as an input or successful callback
    /// result admits it to that invocation; authorization remains caller-owned.
    pub fn new() -> Self {
        Self(
            NEXT_REFERENCE
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("host reference identity space exhausted"),
        )
    }

    fn name(&self) -> String {
        format!("{PREFIX}{}", self.0)
    }

    pub(crate) fn object(&self) -> MontyObject {
        MontyObject::function(self.name(), None)
    }
}

impl Default for HostReference {
    fn default() -> Self {
        Self::new()
    }
}
impl fmt::Debug for HostReference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HostReference(<opaque>)")
    }
}
impl Serialize for HostReference {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(S::Error::custom(
            "host references are not ordinary serializable data",
        ))
    }
}

/// JSON-compatible data with explicit opaque reference leaves. Serialization
/// succeeds only when no reference occurs anywhere in the value. Numbers are
/// validated as signed-i64 integers or finite floats at the sandbox boundary.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum HostValue {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<HostValue>),
    Object(BTreeMap<String, HostValue>),
    Reference(HostReference),
}

impl HostValue {
    /// Convert ordinary data to JSON; reject references at any nesting depth.
    /// This host-side convenience has no admission budget; sandbox boundaries do.
    pub fn try_into_json(self) -> Result<Value, serde_json::Error> {
        serde_json::to_value(self)
    }
}
impl From<Value> for HostValue {
    fn from(value: Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(v) => Self::Bool(v),
            Value::Number(v) => Self::Number(v),
            Value::String(v) => Self::String(v),
            Value::Array(v) => Self::Array(v.into_iter().map(Self::from).collect()),
            Value::Object(v) => {
                Self::Object(v.into_iter().map(|(k, v)| (k, Self::from(v))).collect())
            }
        }
    }
}
impl From<HostReference> for HostValue {
    fn from(value: HostReference) -> Self {
        Self::Reference(value)
    }
}

pub(crate) struct ReferenceRegistry {
    entries: BTreeMap<String, HostReference>,
    max_bytes: usize,
    capacity: Arc<Semaphore>,
    // Lazily reserve a full value allowance on first reference admission. Kept
    // until the invocation ends, in addition to dump/argument/result reservations.
    reservation: Option<OwnedSemaphorePermit>,
}
impl ReferenceRegistry {
    pub(crate) fn new(max_bytes: usize, capacity: Arc<Semaphore>) -> Self {
        Self {
            entries: BTreeMap::new(),
            max_bytes,
            capacity,
            reservation: None,
        }
    }

    /// Called only AFTER bounded encoding; traversal is then bounded to depth 32.
    pub(crate) fn register_bounded(&mut self, value: &HostValue) -> Result<(), Error> {
        match value {
            HostValue::Reference(reference) => {
                let name = reference.name();
                if !self.entries.contains_key(&name) {
                    if self.entries.len() >= self.max_bytes / REFERENCE_BYTES {
                        return Err(Error::Limit("host reference registry bytes"));
                    }
                    if self.reservation.is_none() {
                        let amount = u32::try_from(self.max_bytes)
                            .map_err(|_| Error::Limit("retained state bytes"))?;
                        self.reservation = Some(
                            self.capacity
                                .clone()
                                .try_acquire_many_owned(amount)
                                .map_err(|_| Error::Limit("retained state bytes"))?,
                        );
                    }
                    self.entries.insert(name, reference.clone());
                }
            }
            HostValue::Array(items) => {
                for item in items {
                    self.register_bounded(item)?;
                }
            }
            HostValue::Object(items) => {
                for item in items.values() {
                    self.register_bounded(item)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Only for a native, receiver-less FunctionCall event. Monty can synthesize
    /// unresolved identifier calls, but never our nonidentifier transport names.
    pub(crate) fn resolve_call(&self, function_name: &str) -> Option<HostReference> {
        self.entries.get(function_name).cloned()
    }

    pub(crate) fn resolve(&self, value: ObjectRef<'_>) -> Option<HostReference> {
        // Never consult type_name, repr, a Python attribute, or an ordinary string.
        // The native discriminant distinguishes external functions from sandbox
        // defs/lambdas (Repr), builtin functions, and classes named "function".
        let MontyNode::Function {
            name,
            docstring: None,
            is_async: false,
        } = unstable::node(value)
        else {
            return None;
        };
        self.entries.get(name).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_identity_and_ordinary_serialization() {
        let a = HostReference::new();
        assert_eq!(a, a.clone());
        assert_ne!(a, HostReference::new());
        assert!(serde_json::to_value(&a).is_err());
        let nested = HostValue::Array(vec![HostValue::Object(BTreeMap::from([(
            "ref".into(),
            a.into(),
        )]))]);
        assert!(serde_json::to_value(&nested).is_err());
        assert!(nested.try_into_json().is_err());
        let json = serde_json::json!({"x": [null, true, 1, "ref"]});
        assert_eq!(HostValue::from(json.clone()).try_into_json().unwrap(), json);
    }

    #[test]
    fn registry_reservations_are_lazy_shared_and_drop_owned() {
        let capacity = Arc::new(Semaphore::new(192));
        let value = HostValue::from(HostReference::new());
        let mut first = ReferenceRegistry::new(192, capacity.clone());
        let mut second = ReferenceRegistry::new(192, capacity.clone());
        assert_eq!(capacity.available_permits(), 192);
        first.register_bounded(&value).unwrap();
        first.register_bounded(&value).unwrap();
        assert_eq!(capacity.available_permits(), 0);
        assert!(matches!(
            second.register_bounded(&value),
            Err(Error::Limit("retained state bytes"))
        ));
        first
            .register_bounded(&HostReference::new().into())
            .unwrap();
        assert!(matches!(
            first.register_bounded(&HostReference::new().into()),
            Err(Error::Limit("host reference registry bytes"))
        ));
        drop(first);
        assert_eq!(capacity.available_permits(), 192);
        second.register_bounded(&value).unwrap();
        drop(second);
        assert_eq!(capacity.available_permits(), 192);
    }

    #[test]
    fn registry_requires_exact_native_function_and_live_admission() {
        let a = HostReference::new();
        let mut registry = ReferenceRegistry::new(1024, Arc::new(Semaphore::new(1024)));
        assert!(registry.resolve(a.object().as_ref()).is_none());
        assert_eq!(registry.resolve_call(&a.name()), None);
        registry
            .register_bounded(&HostValue::from(a.clone()))
            .unwrap();
        assert_eq!(registry.resolve(a.object().as_ref()), Some(a.clone()));
        assert_eq!(registry.resolve_call(&a.name()), Some(a.clone()));
        assert_eq!(registry.resolve_call(&HostReference::new().name()), None);
        assert_eq!(registry.resolve_call("guessed_reference_1"), None);
        for fake in [
            MontyObject::string(a.name()),
            MontyObject::repr(format!("<function '{}' external>", a.name())),
            MontyObject::async_function(a.name(), None),
            MontyObject::function(a.name(), Some("spoof".into())),
            HostReference::new().object(),
            MontyObject::class_instance(
                MontyObject::class_type(
                    "function",
                    monty_types::MontyUuid::from_u128(1),
                    false,
                    false,
                    [],
                ),
                monty_types::MontyUuid::from_u128(2),
                [],
            ),
        ] {
            assert!(registry.resolve(fake.as_ref()).is_none());
        }
        assert!(!crate::python_name(&a.name()));
        assert!(a.name().starts_with(':')); // Not even an unrestricted Python identifier.
        assert!(HostReference(u64::MAX).name().len() < REFERENCE_BYTES);
    }
}
