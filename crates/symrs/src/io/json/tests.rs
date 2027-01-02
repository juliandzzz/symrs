use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{CancellationToken, Cancelled, with_cancellation};

use super::{Json, JsonCodec, JsonError};

#[test]
fn canonical_utf8_escapes_keys_and_preserves_numbers() {
    let source = r#"  { "β": [true, false, null, {}, [], -0, 0.125E+400],
        "a\n": "\u0000\u001f\b\f\n\r\t\/\\\"\uD83D\ude00é" } "#;
    let expected =
        r#"{"a\n":"\u0000\u001f\b\f\n\r\t/\\\"😀é","β":[true,false,null,{},[],-0,0.125E+400]}"#;
    let tree = Json::parse(source).unwrap();
    assert_eq!(tree.stringify().unwrap(), expected);
    assert_eq!(Json::parse(expected).unwrap(), tree.clone());
    let controls = (0u8..=31).map(char::from).collect::<String>();
    round_trip(controls);
}

#[test]
fn reject_malformed_text_and_duplicate_decoded_keys() {
    for text in [
        "",
        "  ",
        "nul",
        "true false",
        "null\u{00a0}",
        "\u{feff}null",
        "[",
        "[1,]",
        "[,]",
        "[true false]",
        "[0}",
        "{abc:null}",
        r#"{"x" 1}"#,
        r#"{"x":1,}"#,
        r#"{"x":null,"\u0078":0}"#,
        r#""\x10""#,
        r#""\u+000""#,
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\ud800\u1234""#,
        r#""\u0é00""#,
        "\"raw\nnewline\"",
        "\"eof",
    ] {
        assert!(Json::parse(text).is_err(), "accepted {text:?}");
    }
}

#[test]
fn reject_malformed_numbers_at_both_boundaries() {
    for text in [
        "+1", "-", "01", "-00", "1.", ".5", "1e", "1e+", "1e--1", "NaN", "inf", "1_0", "0,0",
    ] {
        assert!(Json::parse(text).is_err(), "accepted {text:?}");
        let value = Json::Number(text.into());
        assert!(value.stringify().is_err());
        assert!(BigInt::from_json_value(&value).is_err());
        assert!(f64::from_json_value(&value).is_err());
    }
}

#[test]
fn schema_requires_the_exact_set_in_any_order() {
    let record = Json::object([("b", true.to_json_value()), ("a", Json::String("α".into()))]);
    let [b, a] = record.fields(["b", "a"]).unwrap();
    assert_eq!(a.as_str().unwrap(), "α");
    assert!(bool::from_json_value(b).unwrap());
    assert!(record.fields(["b"]).is_err());
    assert!(record.fields(["b", "c"]).is_err());
    assert!(record.fields(["b", "b"]).is_err());
    assert!(Json::Null.fields([]).is_err());
}

#[test]
fn exact_scalars_and_product_types() {
    let n = BigInt::from(10).pow(300) + BigInt::from(1);
    let q = BigRational::new(-n.clone(), 3.into());
    assert_eq!(q.to_json_value().stringify().unwrap(), format!("[-{n},3]"));
    round_trip(vec![Some((q, false, "x".to_owned())), None]);
    round_trip(((u32::MAX, usize::MAX), i32::MIN, (i64::MIN, u64::MAX)));
    for text in [
        "[2,4]", "[0,2]", "[1,-1]", "[1,0]", "[-0,1]", "[1.0,2]", "[0]", "[1,2,3]",
    ] {
        assert!(
            BigRational::from_json_value(&Json::parse(text).unwrap()).is_err(),
            "{text}"
        );
    }
    assert!(u32::from_json_value(&u64::MAX.to_json_value()).is_err());
    assert!(Vec::<bool>::from_json_value(&Json::parse("[false,0]").unwrap()).is_err());
}

#[test]
fn float_round_trip_preserves_signed_zero_and_rejects_nonfinite() {
    for x in [-0.0, f64::MAX, f64::from_bits(1), -0.07] {
        let text = x.to_json_value().stringify().unwrap();
        let read = f64::from_json_value(&Json::parse(&text).unwrap()).unwrap();
        assert_eq!(read.to_bits(), x.to_bits());
    }
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(x.to_json_value().stringify().is_err());
    }
    assert!(f64::from_json_value(&Json::parse("1e309").unwrap()).is_err());
}

#[test]
fn deep_mixed_tree_and_partial_error_cleanup_are_iterative() {
    let text = format!("{}null{}", "[{\"k\":".repeat(10_000), "}]".repeat(10_000));
    let tree = Json::parse(&text).unwrap();
    assert_eq!(tree.stringify().unwrap(), text);
    assert_eq!(tree, tree.clone());
    assert!(!format!("{tree:?}").is_empty());
    drop(tree);
    assert!(Json::parse(&format!("[{text},]")).is_err());
}

#[test]
fn cancellation_is_distinct_from_malformed_json() {
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        let error = JsonError::Cancelled(Cancelled::requested());
        assert_eq!(Json::parse("null"), Err(error));
        assert_eq!(Json::Null.stringify(), Err(error));
    });
}

fn round_trip<T: JsonCodec + std::fmt::Debug + Eq>(value: T) {
    let encoded = value.to_json_value().stringify().unwrap();
    let tree = Json::parse(&encoded).unwrap();
    assert_eq!(T::from_json_value(&tree).unwrap(), value);
}
