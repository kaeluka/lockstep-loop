//! Strict, size-bounded JSON at the Monty boundary.
//!
//! Depth counts nested containers (at most 32); scalar leaves add no depth.
//! Byte limits count compact serde_json encoding, including escaping and UTF-8.
//! Monty's public `items`/`pairs` accessors allocate shallow vectors: that part of
//! traversal cannot be bounded before allocation with the stable 1.7.0 API.

use std::io::{self, Write};

use monty_types::{CallArgs, MontyObject, ObjectRef};
use serde::Serialize;
use serde_json::{Map, Number, Value};

const MAX_DEPTH: usize = 32;
const TOO_LARGE: &str = "encoded JSON exceeds byte limit";
const TOO_DEEP: &str = "JSON exceeds nesting limit of 32 (or contains a cycle)";
const UNSUPPORTED: &str = "Python value is not an exact JSON value";

/// Counts bytes without ever allocating an encoded JSON buffer.
struct Budget {
    remaining: usize,
}

impl Budget {
    fn take(&mut self, bytes: usize) -> Result<(), String> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .ok_or_else(|| TOO_LARGE.to_owned())?;
        Ok(())
    }

    fn encoded(&mut self, value: &impl Serialize) -> Result<(), String> {
        serde_json::to_writer(self, value).map_err(|_| TOO_LARGE.to_owned())
    }

    fn string(&mut self, value: &str) -> Result<(), String> {
        // Reject large unescaped inputs before the serializer scans them.
        if value.len() > self.remaining {
            return Err(TOO_LARGE.to_owned());
        }
        self.encoded(&value)
    }

    fn container(&mut self, depth: usize) -> Result<(), String> {
        if depth >= MAX_DEPTH {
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

pub(crate) fn from_json(value: &Value, max_bytes: usize) -> Result<MontyObject, String> {
    encode(
        value,
        &mut Budget {
            remaining: max_bytes,
        },
        0,
    )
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
    checked(
        value,
        &mut Budget {
            remaining: max_bytes,
        },
        0,
    )
}

fn checked(value: ObjectRef<'_>, budget: &mut Budget, depth: usize) -> Result<Value, String> {
    let (json, witness) = decode(value, budget, depth)?;
    // type_name() is not a type discriminator: a class instance can be named
    // "dict" (and pairs() also exposes class attributes). Compare with an exact
    // JSON-shaped Monty value, preserving dictionary insertion order. Equality
    // here is Monty's structural equality, not execution of Python __eq__.
    // The witness is bounded by the same byte/depth budget as the JSON result.
    if value != witness.as_ref() {
        return Err(UNSUPPORTED.to_owned());
    }
    Ok(json)
}

fn decode(
    value: ObjectRef<'_>,
    budget: &mut Budget,
    depth: usize,
) -> Result<(Value, MontyObject), String> {
    match value.type_name() {
        "NoneType" => {
            budget.take(4)?;
            Ok((Value::Null, MontyObject::none()))
        }
        "bool" => {
            let value = value.as_bool().ok_or_else(|| UNSUPPORTED.to_owned())?;
            budget.take(if value { 4 } else { 5 })?;
            Ok((Value::Bool(value), MontyObject::bool(value)))
        }
        "int" => {
            // Do not fall back to as_float(): it also coerces oversized ints.
            let value = value
                .as_int()
                .ok_or_else(|| "Python integer is outside signed i64 range".to_owned())?;
            let number = Number::from(value);
            budget.encoded(&number)?;
            Ok((Value::Number(number), MontyObject::int(value)))
        }
        "float" => {
            let value = value.as_float().ok_or_else(|| UNSUPPORTED.to_owned())?;
            let number =
                Number::from_f64(value).ok_or_else(|| "Python float must be finite".to_owned())?;
            budget.encoded(&number)?;
            Ok((Value::Number(number), MontyObject::float(value)))
        }
        "str" => {
            let value = value.as_str().ok_or_else(|| UNSUPPORTED.to_owned())?;
            budget.string(value)?;
            Ok((Value::String(value.to_owned()), MontyObject::string(value)))
        }
        "list" => {
            budget.container(depth)?;
            let values = value.items().ok_or_else(|| UNSUPPORTED.to_owned())?;
            let mut json = Vec::new();
            let mut witness = Vec::new();
            for (index, value) in values.into_iter().enumerate() {
                budget.separator(index)?;
                let (value, exact) = decode(value, budget, depth + 1)?;
                json.push(value);
                witness.push(exact);
            }
            Ok((Value::Array(json), MontyObject::list(witness)))
        }
        "dict" => {
            budget.container(depth)?;
            let pairs = value.pairs().ok_or_else(|| UNSUPPORTED.to_owned())?;
            decode_pairs(pairs, budget, depth)
        }
        // Includes cycle placeholders, tuples, sets, bytes, Decimal, paths,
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
) -> Result<(Value, MontyObject), String> {
    let mut json = Map::new();
    let mut witness = Vec::new();
    for (index, (key, value)) in pairs.into_iter().enumerate() {
        budget.separator(index)?;
        let key = key
            .as_str()
            .ok_or_else(|| "JSON object keys must be strings".to_owned())?;
        budget.string(key)?;
        budget.take(1)?;
        if json.contains_key(key) {
            return Err("duplicate JSON object key".to_owned());
        }
        let (value, exact) = decode(value, budget, depth + 1)?;
        json.insert(key.to_owned(), value);
        witness.push((MontyObject::string(key), exact));
    }
    Ok((Value::Object(json), MontyObject::dict(witness)))
}

pub(crate) fn arguments(args: &CallArgs, max_bytes: usize) -> Result<Value, String> {
    let mut positional = args.args();
    let keywords = args.kwargs();
    match (positional.len(), keywords.len()) {
        (0, _) => {
            let mut budget = Budget {
                remaining: max_bytes,
            };
            budget.container(0)?;
            let (json, witness) = decode_pairs(keywords, &mut budget, 0)?;
            // Check each original value against the JSON-only witness; a call
            // itself has no ObjectRef with which to compare the whole mapping.
            let exact = witness
                .as_ref()
                .pairs()
                .ok_or_else(|| UNSUPPORTED.to_owned())?;
            for ((key, value), (exact_key, exact_value)) in args.kwargs().zip(exact) {
                if key != exact_key || value != exact_value {
                    return Err(UNSUPPORTED.to_owned());
                }
            }
            Ok(json)
        }
        (1, 0) => {
            let value = positional.next().ok_or_else(|| UNSUPPORTED.to_owned())?;
            if value.type_name() != "dict" {
                return Err("positional argument must be a JSON dictionary".to_owned());
            }
            to_json(value, max_bytes)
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
    fn rejects_non_json_python_values() {
        let values = [
            MontyObject::float(f64::NAN),
            MontyObject::float(f64::INFINITY),
            MontyObject::float(f64::NEG_INFINITY),
            MontyObject::tuple([MontyObject::int(1)]),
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
            MontyObject::dict([(MontyObject::int(1), MontyObject::none())]),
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

        for name in ["NoneType", "bool", "int", "float", "str", "list", "dict"] {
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
        invalid.push_kwarg("x", MontyObject::tuple([]));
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
