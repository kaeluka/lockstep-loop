//! Size-bounded JSON at the Monty boundary.
//!
//! Python tuples serialize as arrays and signed-i64 dictionary integer keys as
//! decimal strings. Ambiguous converted keys and unsupported values are rejected.
//!
//! Depth counts nested containers (at most 32); scalar leaves add no depth.
//! Byte limits count compact serde_json encoding, including escaping and UTF-8.
//! Monty's public `items`/`pairs` accessors allocate shallow vectors: that part of
//! traversal cannot be bounded before allocation with the stable 1.7.0 API.

use std::{
    collections::BTreeMap,
    io::{self, Write},
};

use crate::typed::{HostValue, REFERENCE_BYTES, ReferenceRegistry};

use monty_types::{CallArgs, MontyObject, ObjectRef};
use serde::Serialize;
use serde_json::{Number, Value};

const MAX_DEPTH: usize = 32;
const TOO_LARGE: &str = "encoded JSON exceeds byte limit";
const TOO_DEEP: &str = "JSON exceeds nesting limit of 32 (or contains a cycle)";
const UNSUPPORTED: &str = "Python value is not JSON serializable";

/// Counts bytes without ever allocating an encoded JSON buffer.
struct Budget {
    remaining: usize,
    // Typed provenance for an encoding failure; never infer its class from text.
    limit_exceeded: bool,
}

impl Budget {
    fn new(remaining: usize) -> Self {
        Self {
            remaining,
            limit_exceeded: false,
        }
    }

    fn take(&mut self, bytes: usize) -> Result<(), String> {
        if let Some(remaining) = self.remaining.checked_sub(bytes) {
            self.remaining = remaining;
            Ok(())
        } else {
            self.limit_exceeded = true;
            Err(TOO_LARGE.to_owned())
        }
    }

    fn encoded(&mut self, value: &impl Serialize) -> Result<(), String> {
        serde_json::to_writer(self, value).map_err(|_| TOO_LARGE.to_owned())
    }

    fn string(&mut self, value: &str) -> Result<(), String> {
        // Reject large unescaped inputs before the serializer scans them.
        if value.len() > self.remaining {
            self.limit_exceeded = true;
            return Err(TOO_LARGE.to_owned());
        }
        self.encoded(&value)
    }

    fn container(&mut self, depth: usize) -> Result<(), String> {
        if depth >= MAX_DEPTH {
            self.limit_exceeded = true;
            return Err(TOO_DEEP.to_owned());
        }
        self.take(2) // brackets or braces
    }

    fn separator(&mut self, index: usize) -> Result<(), String> {
        self.take(usize::from(index != 0))
    }
}

impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.take(bytes.len())
            .map_err(|_| io::Error::other(TOO_LARGE))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Separates data-volume limits from unsupported native values without parsing
/// diagnostic strings. Input callers can retain the legacy string diagnostic.
pub(crate) enum EncodingError {
    Limit(String),
    Unsupported(String),
}

pub(crate) fn from_json(value: &Value, max_bytes: usize) -> Result<MontyObject, String> {
    from_json_classified(value, max_bytes).map_err(|error| match error {
        EncodingError::Limit(message) | EncodingError::Unsupported(message) => message,
    })
}

pub(crate) fn from_json_classified(
    value: &Value,
    max_bytes: usize,
) -> Result<MontyObject, EncodingError> {
    let mut budget = Budget::new(max_bytes);
    encode(value, &mut budget, 0).map_err(|message| {
        if budget.limit_exceeded {
            EncodingError::Limit(message)
        } else {
            EncodingError::Unsupported(message)
        }
    })
}

fn encode(value: &Value, budget: &mut Budget, depth: usize) -> Result<MontyObject, String> {
    match value {
        Value::Null => {
            budget.take(4)?;
            Ok(MontyObject::none())
        }
        Value::Bool(value) => {
            budget.take(if *value { 4 } else { 5 })?;
            Ok(MontyObject::bool(*value))
        }
        Value::Number(value) => {
            let object = if let Some(value) = value.as_i64() {
                MontyObject::int(value)
            } else if value.is_f64() {
                let value = value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| "JSON float must be finite".to_owned())?;
                MontyObject::float(value)
            } else {
                return Err("JSON integer is outside signed i64 range".to_owned());
            };
            budget.encoded(value)?;
            Ok(object)
        }
        Value::String(value) => {
            budget.string(value)?;
            Ok(MontyObject::string(value.clone()))
        }
        Value::Array(values) => {
            budget.container(depth)?;
            let mut items = Vec::new();
            for (index, value) in values.iter().enumerate() {
                budget.separator(index)?;
                items.push(encode(value, budget, depth + 1)?);
            }
            Ok(MontyObject::list(items))
        }
        Value::Object(values) => {
            budget.container(depth)?;
            let mut pairs = Vec::new();
            for (index, (key, value)) in values.iter().enumerate() {
                budget.separator(index)?;
                budget.string(key)?;
                budget.take(1)?; // colon
                let value = encode(value, budget, depth + 1)?;
                pairs.push((MontyObject::string(key.clone()), value));
            }
            Ok(MontyObject::dict(pairs))
        }
    }
}

pub(crate) fn to_json(value: ObjectRef<'_>, max_bytes: usize) -> Result<Value, String> {
    checked(value, &mut Budget::new(max_bytes), 0, None)?
        .try_into_json()
        .map_err(|_| UNSUPPORTED.to_owned())
}

pub(crate) fn to_host(
    value: ObjectRef<'_>,
    max_bytes: usize,
    registry: &ReferenceRegistry,
) -> Result<HostValue, String> {
    checked(value, &mut Budget::new(max_bytes), 0, Some(registry))
}

pub(crate) fn from_host_classified(
    value: &HostValue,
    max_bytes: usize,
) -> Result<MontyObject, EncodingError> {
    let mut budget = Budget::new(max_bytes);
    encode_host(value, &mut budget, 0).map_err(|message| {
        if budget.limit_exceeded {
            EncodingError::Limit(message)
        } else {
            EncodingError::Unsupported(message)
        }
    })
}

pub(crate) fn host_inputs(
    inputs: &[(&str, &HostValue)],
    max_bytes: usize,
) -> Result<Vec<(String, MontyObject)>, String> {
    let mut budget = Budget::new(max_bytes);
    budget.container(0)?;
    let mut values = Vec::new();
    for (index, (name, value)) in inputs.iter().enumerate() {
        budget.separator(index)?;
        budget.string(name)?;
        budget.take(1)?;
        values.push(((*name).to_owned(), encode_host(value, &mut budget, 1)?));
    }
    Ok(values)
}

fn encode_host(
    value: &HostValue,
    budget: &mut Budget,
    depth: usize,
) -> Result<MontyObject, String> {
    match value {
        HostValue::Null => encode(&Value::Null, budget, depth),
        HostValue::Bool(v) => encode(&Value::Bool(*v), budget, depth),
        HostValue::Number(v) => encode(&Value::Number(v.clone()), budget, depth),
        HostValue::String(v) => {
            budget.string(v)?;
            Ok(MontyObject::string(v.clone()))
        }
        HostValue::Reference(reference) => {
            budget.take(REFERENCE_BYTES)?;
            Ok(reference.object())
        }
        HostValue::Array(items) => {
            budget.container(depth)?;
            let mut values = Vec::new();
            for (index, item) in items.iter().enumerate() {
                budget.separator(index)?;
                values.push(encode_host(item, budget, depth + 1)?);
            }
            Ok(MontyObject::list(values))
        }
        HostValue::Object(items) => {
            budget.container(depth)?;
            let mut pairs = Vec::new();
            for (index, (key, value)) in items.iter().enumerate() {
                budget.separator(index)?;
                budget.string(key)?;
                budget.take(1)?;
                pairs.push((
                    MontyObject::string(key.clone()),
                    encode_host(value, budget, depth + 1)?,
                ));
            }
            Ok(MontyObject::dict(pairs))
        }
    }
}

fn checked(
    value: ObjectRef<'_>,
    budget: &mut Budget,
    depth: usize,
    registry: Option<&ReferenceRegistry>,
) -> Result<HostValue, String> {
    let (json, witness) = decode(value, budget, depth, registry)?;
    // type_name() is not a type discriminator: a class instance can be named
    // "dict" (and pairs() also exposes class attributes). Compare with a witness
    // retaining the ORIGINAL Python container/key types and dictionary order,
    // even when their JSON representation differs (tuple/array, integer/string
    // key). Equality is Monty's structural equality, not Python __eq__. This
    // rejects class instances masquerading as supported builtins. The witness
    // traversal has the same byte/depth admission as the normalized JSON value.
    if value != witness.as_ref() {
        return Err(UNSUPPORTED.to_owned());
    }
    Ok(json)
}

fn decode(
    value: ObjectRef<'_>,
    budget: &mut Budget,
    depth: usize,
    registry: Option<&ReferenceRegistry>,
) -> Result<(HostValue, MontyObject), String> {
    if let Some(reference) = registry.and_then(|registry| registry.resolve(value)) {
        budget.take(REFERENCE_BYTES)?;
        let witness = reference.object();
        return Ok((HostValue::Reference(reference), witness));
    }
    match value.type_name() {
        "NoneType" => {
            budget.take(4)?;
            Ok((HostValue::Null, MontyObject::none()))
        }
        "bool" => {
            let value = value.as_bool().ok_or_else(|| UNSUPPORTED.to_owned())?;
            budget.take(if value { 4 } else { 5 })?;
            Ok((HostValue::Bool(value), MontyObject::bool(value)))
        }
        "int" => {
            // Do not fall back to as_float(): it also coerces oversized ints.
            let value = value
                .as_int()
                .ok_or_else(|| "Python integer is outside signed i64 range".to_owned())?;
            let number = Number::from(value);
            budget.encoded(&number)?;
            Ok((HostValue::Number(number), MontyObject::int(value)))
        }
        "float" => {
            let value = value.as_float().ok_or_else(|| UNSUPPORTED.to_owned())?;
            let number =
                Number::from_f64(value).ok_or_else(|| "Python float must be finite".to_owned())?;
            budget.encoded(&number)?;
            Ok((HostValue::Number(number), MontyObject::float(value)))
        }
        "str" => {
            let value = value.as_str().ok_or_else(|| UNSUPPORTED.to_owned())?;
            budget.string(value)?;
            Ok((
                HostValue::String(value.to_owned()),
                MontyObject::string(value),
            ))
        }
        "list" | "tuple" => {
            budget.container(depth)?;
            let values = value.items().ok_or_else(|| UNSUPPORTED.to_owned())?;
            let mut json = Vec::new();
            let mut witness = Vec::new();
            for (index, value) in values.into_iter().enumerate() {
                budget.separator(index)?;
                let (value, exact) = decode(value, budget, depth + 1, registry)?;
                json.push(value);
                witness.push(exact);
            }
            let witness = if value.type_name() == "tuple" {
                MontyObject::tuple(witness)
            } else {
                MontyObject::list(witness)
            };
            Ok((HostValue::Array(json), witness))
        }
        "dict" => {
            budget.container(depth)?;
            let pairs = value.pairs().ok_or_else(|| UNSUPPORTED.to_owned())?;
            let (items, witness) = decode_pairs(pairs, budget, depth, true, registry)?;
            Ok((HostValue::Object(items), witness))
        }
        // Includes cycle placeholders, sets, bytes, Decimal, paths,
        // classes, functions and repr-only values. Actual back edges, if ever
        // exposed, terminate at the depth bound; never use repr/to_owned here.
        _ => Err(UNSUPPORTED.to_owned()),
    }
}

/// `depth` is the enclosing object's depth; its braces have already been charged.
fn decode_pairs<'a>(
    pairs: impl IntoIterator<Item = (ObjectRef<'a>, ObjectRef<'a>)>,
    budget: &mut Budget,
    depth: usize,
    allow_integer_keys: bool,
    registry: Option<&ReferenceRegistry>,
) -> Result<(BTreeMap<String, HostValue>, MontyObject), String> {
    let mut json = BTreeMap::new();
    let mut witness = Vec::new();
    for (index, (key, value)) in pairs.into_iter().enumerate() {
        budget.separator(index)?;
        let (key, original_key) = match key.type_name() {
            "str" => {
                let key = key.as_str().ok_or_else(|| UNSUPPORTED.to_owned())?;
                budget.string(key)?;
                (key.to_owned(), MontyObject::string(key))
            }
            "int" if allow_integer_keys => {
                let integer = key.as_int().ok_or_else(|| {
                    "Python dictionary integer key is outside signed i64 range".to_owned()
                })?;
                // Formatting an i64 is bounded independently of untrusted input.
                let key = integer.to_string();
                budget.string(&key)?;
                (key, MontyObject::int(integer))
            }
            _ if allow_integer_keys => {
                return Err(
                    "Python dictionary keys must be strings or signed-i64 integers".to_owned(),
                );
            }
            _ => return Err("Python keyword argument names must be strings".to_owned()),
        };
        budget.take(1)?;
        if json.contains_key(&key) {
            return Err("duplicate JSON object key after conversion".to_owned());
        }
        let (value, exact) = decode(value, budget, depth + 1, registry)?;
        json.insert(key, value);
        witness.push((original_key, exact));
    }
    Ok((json, MontyObject::dict(witness)))
}

fn keywords(
    args: &CallArgs,
    budget: &mut Budget,
    registry: Option<&ReferenceRegistry>,
) -> Result<BTreeMap<String, HostValue>, String> {
    budget.container(0)?;
    let (items, witness) = decode_pairs(args.kwargs(), budget, 0, false, registry)?;
    // A call has no ObjectRef for the whole mapping. Check the original keys
    // and values against the type-preserving witness individually.
    let exact = witness
        .as_ref()
        .pairs()
        .ok_or_else(|| UNSUPPORTED.to_owned())?;
    for ((key, value), (exact_key, exact_value)) in args.kwargs().zip(exact) {
        if key != exact_key || value != exact_value {
            return Err(UNSUPPORTED.to_owned());
        }
    }
    Ok(items)
}

#[derive(Clone, PartialEq)]
pub(crate) struct ReferenceArguments {
    pub positional: Vec<HostValue>,
    pub keywords: BTreeMap<String, HostValue>,
}

pub(crate) fn reference_arguments(
    args: &CallArgs,
    max_bytes: usize,
    registry: &ReferenceRegistry,
) -> Result<ReferenceArguments, String> {
    // One admission allowance for the positional array AND keyword object.
    let mut budget = Budget::new(max_bytes);
    budget.container(0)?;
    let mut positional = Vec::new();
    for (index, value) in args.args().enumerate() {
        budget.separator(index)?;
        positional.push(checked(value, &mut budget, 1, Some(registry))?);
    }
    Ok(ReferenceArguments {
        positional,
        keywords: keywords(args, &mut budget, Some(registry))?,
    })
}

pub(crate) fn arguments(args: &CallArgs, max_bytes: usize) -> Result<Value, String> {
    arguments_inner(args, max_bytes, None)?
        .try_into_json()
        .map_err(|_| UNSUPPORTED.to_owned())
}

pub(crate) fn host_arguments(
    args: &CallArgs,
    max_bytes: usize,
    registry: &ReferenceRegistry,
) -> Result<HostValue, String> {
    arguments_inner(args, max_bytes, Some(registry))
}

fn arguments_inner(
    args: &CallArgs,
    max_bytes: usize,
    registry: Option<&ReferenceRegistry>,
) -> Result<HostValue, String> {
    let mut positional = args.args();
    match (positional.len(), args.kwargs().len()) {
        (0, _) => keywords(args, &mut Budget::new(max_bytes), registry).map(HostValue::Object),
        (1, 0) => {
            let value = positional.next().ok_or_else(|| UNSUPPORTED.to_owned())?;
            if value.type_name() != "dict" {
                return Err("positional argument must be a JSON dictionary".to_owned());
            }
            checked(value, &mut Budget::new(max_bytes), 0, registry)
        }
        _ => Err(
            "expected keyword arguments or exactly one positional dictionary, not both".to_owned(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn typed_reference_codec_normalization_exact_weight_and_json_rejection() {
        use crate::HostReference;
        use std::sync::Arc;
        use tokio::sync::Semaphore;
        let reference = HostReference::new();
        let mut registry = ReferenceRegistry::new(1024, Arc::new(Semaphore::new(1024)));
        registry
            .register_bounded(&reference.clone().into())
            .unwrap();
        let native = MontyObject::dict([(
            MontyObject::int(-2),
            MontyObject::tuple([reference.object()]),
        )]);
        let expected = HostValue::Object(BTreeMap::from([(
            "-2".into(),
            HostValue::Array(vec![reference.clone().into()]),
        )]));
        let weight =
            serde_json::to_vec(&json!({"-2": [null]})).unwrap().len() - 4 + REFERENCE_BYTES;
        assert_eq!(
            to_host(native.as_ref(), weight, &registry).unwrap(),
            expected
        );
        assert!(to_host(native.as_ref(), weight - 1, &registry).is_err());
        assert!(from_host_classified(&expected, weight).is_ok());
        assert!(matches!(
            from_host_classified(&expected, weight - 1),
            Err(EncodingError::Limit(_))
        ));
        assert!(to_json(native.as_ref(), usize::MAX).is_err());
        assert!(to_json(reference.object().as_ref(), usize::MAX).is_err());
        let positional = CallArgs::from(vec![native.clone()]);
        assert_eq!(
            host_arguments(&positional, weight, &registry).unwrap(),
            expected
        );
        assert!(arguments(&positional, usize::MAX).is_err());
        let mut keyword = CallArgs::default();
        keyword.push_kwarg("x", native);
        assert!(host_arguments(&keyword, weight + 6, &registry).is_ok());
        assert!(host_arguments(&keyword, weight + 5, &registry).is_err());
    }

    #[test]
    fn direct_call_arguments_share_one_budget_and_require_unique_string_keywords() {
        use crate::HostReference;
        use std::sync::Arc;
        use tokio::sync::Semaphore;
        let reference = HostReference::new();
        let mut registry = ReferenceRegistry::new(1024, Arc::new(Semaphore::new(1024)));
        let mut args = CallArgs::from(vec![reference.object(), MontyObject::int(1)]);
        args.push_kwarg("x", MontyObject::string("雪\n"));
        assert!(reference_arguments(&args, usize::MAX, &registry).is_err());
        registry
            .register_bounded(&reference.clone().into())
            .unwrap();
        let weight = REFERENCE_BYTES + "[,1]".len() + r#"{"x":"雪\n"}"#.len();
        let decoded = reference_arguments(&args, weight, &registry).unwrap();
        assert_eq!(decoded.positional, [reference.into(), json!(1).into()]);
        assert_eq!(decoded.keywords["x"], HostValue::String("雪\n".into()));
        assert!(reference_arguments(&args, weight - 1, &registry).is_err());
        args.push_kwarg("x", MontyObject::none());
        assert!(reference_arguments(&args, usize::MAX, &registry).is_err());
        let bad_key = CallArgs::from((vec![], vec![(MontyObject::int(1), MontyObject::none())]));
        assert!(reference_arguments(&bad_key, usize::MAX, &registry).is_err());
    }

    #[test]
    fn typed_codec_checks_collisions_authenticity_and_depth() {
        use crate::HostReference;
        use std::sync::Arc;
        use tokio::sync::Semaphore;
        let reference = HostReference::new();
        let mut registry = ReferenceRegistry::new(1024, Arc::new(Semaphore::new(1024)));
        registry
            .register_bounded(&reference.clone().into())
            .unwrap();
        let collision = MontyObject::dict([
            (MontyObject::int(1), reference.object()),
            (MontyObject::string("1"), reference.object()),
        ]);
        assert!(to_host(collision.as_ref(), usize::MAX, &registry).is_err());
        let bad_key = MontyObject::dict([(reference.object(), MontyObject::none())]);
        assert!(to_host(bad_key.as_ref(), usize::MAX, &registry).is_err());
        for name in ["dict", "list", "tuple", "str", "function"] {
            let class = MontyObject::class_type(
                name,
                monty_types::MontyUuid::from_u128(1),
                false,
                false,
                [],
            );
            let fake = MontyObject::class_instance(
                class,
                monty_types::MontyUuid::from_u128(2),
                [(MontyObject::string("x"), reference.object())],
            );
            assert!(to_host(fake.as_ref(), usize::MAX, &registry).is_err());
            assert!(to_host(MontyObject::list([fake]).as_ref(), usize::MAX, &registry).is_err());
        }
        let mut value = HostValue::from(reference.clone());
        let mut native = reference.object();
        for _ in 0..MAX_DEPTH {
            value = HostValue::Array(vec![value]);
            native = MontyObject::tuple([native]);
        }
        assert!(from_host_classified(&value, usize::MAX).is_ok());
        assert_eq!(
            to_host(native.as_ref(), usize::MAX, &registry).unwrap(),
            value
        );
        assert!(matches!(
            from_host_classified(&HostValue::Array(vec![value]), usize::MAX),
            Err(EncodingError::Limit(_))
        ));
        assert!(to_host(MontyObject::tuple([native]).as_ref(), usize::MAX, &registry).is_err());
    }

    #[test]
    fn exact_json_round_trip_and_byte_boundaries() {
        let values = [
            Value::Null,
            json!(true),
            json!(false),
            json!(i64::MIN),
            json!(i64::MAX),
            json!(-0.0),
            json!(1.25),
            json!(1e100),
            json!("\"\\\n\u{0000}é🦀"),
            json!([]),
            json!({}),
            json!({"z": [null, true, -42, 2.5], "a\n": {"é": "🦀"}}),
        ];
        for value in values {
            let bytes = serde_json::to_vec(&value).unwrap().len();
            let object = from_json(&value, bytes).unwrap();
            assert_eq!(to_json(object.as_ref(), bytes).unwrap(), value);
            assert!(from_json(&value, bytes - 1).is_err());
            assert!(to_json(object.as_ref(), bytes - 1).is_err());
        }
    }

    #[test]
    fn rejects_out_of_range_integers_without_float_coercion() {
        for value in [json!(i64::MAX as u64 + 1), json!(u64::MAX)] {
            assert!(from_json(&value, usize::MAX).is_err());
        }
        for text in ["9223372036854775808", "-9223372036854775809"] {
            let value = MontyObject::bigint(text.parse().unwrap());
            assert!(to_json(value.as_ref(), usize::MAX).is_err());
        }
        for integer in [i64::MIN, 0, i64::MAX] {
            let value = MontyObject::bigint(integer.to_string().parse().unwrap());
            assert_eq!(to_json(value.as_ref(), 64).unwrap(), json!(integer));
        }
    }

    #[test]
    fn tuples_and_integer_keys_normalize_recursively_with_exact_byte_budgets() {
        let python = MontyObject::tuple([
            MontyObject::dict([
                (
                    MontyObject::int(-2),
                    MontyObject::tuple([MontyObject::string("雪\n"), MontyObject::int(3)]),
                ),
                (
                    MontyObject::string("plain"),
                    MontyObject::list([MontyObject::tuple([])]),
                ),
            ]),
            MontyObject::tuple([MontyObject::bool(true), MontyObject::none()]),
        ]);
        let expected = json!([{"-2":["雪\n",3],"plain":[[]]},[true,null]]);
        let bytes = serde_json::to_vec(&expected).unwrap().len();
        assert_eq!(to_json(python.as_ref(), bytes).unwrap(), expected);
        assert!(to_json(python.as_ref(), bytes - 1).is_err());
        assert_eq!(
            python.type_name(),
            "tuple",
            "conversion must not mutate Python values"
        );
        let decoded_back = from_json(&expected, bytes).unwrap();
        assert_eq!(
            decoded_back.type_name(),
            "list",
            "JSON input has JSON-native types"
        );
        assert_eq!(to_json(decoded_back.as_ref(), bytes).unwrap(), expected);

        for number in [i64::MIN, 0, i64::MAX] {
            let python = MontyObject::dict([(MontyObject::int(number), MontyObject::none())]);
            let expected = json!({number.to_string():null});
            let bytes = serde_json::to_vec(&expected).unwrap().len();
            assert_eq!(to_json(python.as_ref(), bytes).unwrap(), expected);
            assert!(to_json(python.as_ref(), bytes - 1).is_err());
        }
        let distinct = MontyObject::dict([
            (MontyObject::int(1), MontyObject::int(2)),
            (MontyObject::string("01"), MontyObject::int(3)),
        ]);
        assert_eq!(
            to_json(distinct.as_ref(), 128).unwrap(),
            json!({"1":2,"01":3})
        );
    }

    #[test]
    fn converted_key_collisions_are_rejected_in_either_order_and_when_nested() {
        for number in [i64::MIN, 0, 1, i64::MAX] {
            for reverse in [false, true] {
                let mut pairs = vec![
                    (MontyObject::int(number), MontyObject::string("integer")),
                    (
                        MontyObject::string(number.to_string()),
                        MontyObject::string("string"),
                    ),
                ];
                if reverse {
                    pairs.reverse();
                }
                let python = MontyObject::dict(pairs);
                assert!(
                    to_json(python.as_ref(), 1024)
                        .unwrap_err()
                        .contains("duplicate JSON object key")
                );
                let nested = MontyObject::tuple([python.clone()]);
                assert!(
                    to_json(nested.as_ref(), 1024)
                        .unwrap_err()
                        .contains("duplicate JSON object key")
                );
                let positional = CallArgs::from(vec![python.clone()]);
                assert!(
                    arguments(&positional, 1024)
                        .unwrap_err()
                        .contains("duplicate JSON object key")
                );
                let mut keywords = CallArgs::new();
                keywords.push_kwarg("value", python);
                assert!(
                    arguments(&keywords, 1024)
                        .unwrap_err()
                        .contains("duplicate JSON object key")
                );
            }
        }
        for integer in ["9223372036854775808", "-9223372036854775809"] {
            let python = MontyObject::dict([(
                MontyObject::bigint(integer.parse().unwrap()),
                MontyObject::none(),
            )]);
            assert!(
                to_json(python.as_ref(), 1024)
                    .unwrap_err()
                    .contains("outside signed i64 range")
            );
        }
    }

    #[test]
    fn argument_values_use_the_same_normalization_without_converting_keyword_names() {
        let nested = MontyObject::dict([(
            MontyObject::int(7),
            MontyObject::tuple([MontyObject::int(1), MontyObject::string("x")]),
        )]);
        let mut keywords = CallArgs::new();
        keywords.push_kwarg("value", nested.clone());
        let positional = CallArgs::from(vec![MontyObject::dict([(
            MontyObject::string("value"),
            nested,
        )])]);
        let expected = json!({"value":{"7":[1,"x"]}});
        let bytes = serde_json::to_vec(&expected).unwrap().len();
        for arguments_value in [keywords, positional] {
            assert_eq!(arguments(&arguments_value, bytes).unwrap(), expected);
            assert!(arguments(&arguments_value, bytes - 1).is_err());
        }
        let malformed_keywords =
            CallArgs::from((vec![], vec![(MontyObject::int(7), MontyObject::int(1))]));
        assert!(
            arguments(&malformed_keywords, 1024)
                .unwrap_err()
                .contains("keyword argument names must be strings")
        );
        let integer_dict_argument = CallArgs::from(vec![MontyObject::dict([(
            MontyObject::int(7),
            MontyObject::tuple([MontyObject::int(1)]),
        )])]);
        assert_eq!(
            arguments(&integer_dict_argument, 1024).unwrap(),
            json!({"7":[1]})
        );
    }

    #[test]
    fn tuples_obey_depth_and_large_container_limits() {
        let mut value = MontyObject::none();
        for depth in 1..=MAX_DEPTH + 1 {
            value = if depth % 2 == 0 {
                MontyObject::dict([(MontyObject::int(0), value)])
            } else {
                MontyObject::tuple([value])
            };
            assert_eq!(to_json(value.as_ref(), 1024).is_ok(), depth <= MAX_DEPTH);
        }
        let oversized = MontyObject::tuple((0..1000).map(|_| MontyObject::int(0)));
        assert!(to_json(oversized.as_ref(), 16).is_err());
        let cyclic = MontyObject::tuple([MontyObject::cycle("(...)")]);
        assert!(to_json(cyclic.as_ref(), 1024).is_err());
    }

    #[test]
    fn rejects_non_json_python_values() {
        let values = [
            MontyObject::float(f64::NAN),
            MontyObject::float(f64::INFINITY),
            MontyObject::float(f64::NEG_INFINITY),
            MontyObject::set([MontyObject::int(1)]),
            MontyObject::frozenset([]),
            MontyObject::bytes(b"abc".to_vec()),
            MontyObject::decimal("1.0"),
            MontyObject::complex(1.0, 0.0),
            MontyObject::path("a"),
            MontyObject::ellipsis(),
            MontyObject::not_implemented(),
            MontyObject::repr("{}"),
            MontyObject::cycle("[...]"),
            MontyObject::list([MontyObject::cycle("[...]")]),
            MontyObject::function("f", None),
            MontyObject::dict([(MontyObject::bool(true), MontyObject::none())]),
            MontyObject::dict([(MontyObject::float(1.0), MontyObject::none())]),
            MontyObject::dict([(MontyObject::none(), MontyObject::none())]),
            MontyObject::dict([(MontyObject::tuple([]), MontyObject::none())]),
        ];
        for value in values {
            assert!(
                to_json(value.as_ref(), 1024).is_err(),
                "{}",
                value.type_name()
            );
        }
    }

    #[test]
    fn class_names_cannot_impersonate_json_types() {
        use monty_types::MontyUuid;

        for name in [
            "NoneType", "bool", "int", "float", "str", "list", "tuple", "dict",
        ] {
            let class = MontyObject::class_type(name, MontyUuid::from_u128(1), false, false, []);
            let instance = MontyObject::class_instance(
                class,
                MontyUuid::from_u128(2),
                [(MontyObject::string("x"), MontyObject::int(1))],
            );
            assert!(to_json(instance.as_ref(), 1024).is_err());
            let nested = MontyObject::list([instance.clone()]);
            assert!(to_json(nested.as_ref(), 1024).is_err());
            let positional = CallArgs::from(vec![instance.clone()]);
            assert!(arguments(&positional, 1024).is_err());
            let tuple = MontyObject::tuple([instance.clone()]);
            assert!(to_json(tuple.as_ref(), 1024).is_err());
            let key = MontyObject::dict([(instance.clone(), MontyObject::int(1))]);
            assert!(to_json(key.as_ref(), 1024).is_err());
            let mut keywords = CallArgs::new();
            keywords.push_kwarg("value", instance);
            assert!(arguments(&keywords, 1024).is_err());
        }
    }

    #[test]
    fn dictionary_order_is_preserved_for_validation_and_duplicates_rejected() {
        let value = MontyObject::dict([
            (MontyObject::string("z"), MontyObject::int(1)),
            (MontyObject::string("a"), MontyObject::int(2)),
        ]);
        assert_eq!(
            to_json(value.as_ref(), 13).unwrap(),
            json!({"a": 2, "z": 1})
        );
        let duplicate = MontyObject::dict([
            (MontyObject::string("a"), MontyObject::int(1)),
            (MontyObject::string("a"), MontyObject::int(2)),
        ]);
        assert!(to_json(duplicate.as_ref(), 1024).is_err());
    }

    #[test]
    fn container_depth_is_limited_in_both_directions() {
        let mut json = Value::Null;
        let mut python = MontyObject::none();
        for depth in 1..=MAX_DEPTH + 1 {
            // Exercise both container kinds and scalar leaves at the boundary.
            if depth % 2 == 0 {
                json = json!({"x": json});
                python = MontyObject::dict([(MontyObject::string("x"), python)]);
            } else {
                json = Value::Array(vec![json]);
                python = MontyObject::list([python]);
            }
            assert_eq!(from_json(&json, 1024).is_ok(), depth <= MAX_DEPTH);
            assert_eq!(to_json(python.as_ref(), 1024).is_ok(), depth <= MAX_DEPTH);
        }
    }

    #[test]
    fn rejects_large_values_with_small_budgets() {
        let json = json!(["x".repeat(100_000)]);
        let python = MontyObject::list([MontyObject::string("x".repeat(100_000))]);
        assert!(from_json(&json, 16).is_err());
        assert!(to_json(python.as_ref(), 16).is_err());
        let json = Value::Array(vec![json!(0); 1000]);
        let python = MontyObject::list((0..1000).map(|_| MontyObject::int(0)));
        assert!(from_json(&json, 16).is_err());
        assert!(to_json(python.as_ref(), 16).is_err());
        assert!(from_json(&json!([]), 0).is_err());
        assert!(to_json(MontyObject::none().as_ref(), 0).is_err());
    }

    #[test]
    fn accepts_keywords_or_one_dict_and_counts_the_whole_object() {
        let mut keywords = CallArgs::new();
        keywords.push_kwarg("x", MontyObject::list([MontyObject::bool(true)]));
        let positional = CallArgs::from(vec![MontyObject::dict([(
            MontyObject::string("x"),
            MontyObject::list([MontyObject::bool(true)]),
        )])]);
        for args in [keywords, positional] {
            assert_eq!(arguments(&args, 12).unwrap(), json!({"x": [true]}));
            assert!(arguments(&args, 11).is_err());
        }
        assert_eq!(arguments(&CallArgs::new(), 2).unwrap(), json!({}));
        assert!(arguments(&CallArgs::new(), 1).is_err());
    }

    #[test]
    fn rejects_invalid_argument_shapes_and_values() {
        let mut mixed = CallArgs::from(vec![MontyObject::dict([])]);
        mixed.push_kwarg("x", MontyObject::none());
        let mut invalid = CallArgs::new();
        invalid.push_kwarg("x", MontyObject::set([]));
        let mut duplicate = CallArgs::new();
        duplicate.push_kwarg("x", MontyObject::int(1));
        duplicate.push_kwarg("x", MontyObject::int(2));
        for args in [
            mixed,
            invalid,
            duplicate,
            CallArgs::from(vec![MontyObject::int(1)]),
            CallArgs::from(vec![MontyObject::dict([]), MontyObject::dict([])]),
            CallArgs::from(vec![MontyObject::list([])]),
            CallArgs::from((vec![], vec![(MontyObject::int(1), MontyObject::none())])),
        ] {
            assert!(arguments(&args, 1024).is_err());
        }
    }
}
