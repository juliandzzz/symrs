use std::collections::BTreeMap;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use symrs_algebra::{Polynomial, polynomial::Monomial, rational::univariate::UniPolynomial};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};
use symrs_distributed::wire::codecs::{
    MAX_INTEGER_BYTES, MAX_VALUE_DEPTH, MAX_VALUE_ITEMS, bigint_codec, bigrational_codec,
    expr_codec, f64_codec, option_codec, pair_codec, polynomial_codec, result_codec, string_codec,
    symbol_codec, unipolynomial_codec, vec_codec,
};
use symrs_distributed::wire::{
    Codec, MAX_PAYLOAD, WireError, WireWriter, decode_frame, encode_frame,
};
use symrs_distributed::{DistError, Result};

#[test]
fn ordered_maps_have_typed_keys_and_reject_duplicate_and_unordered_entries() {
    use symrs_distributed::wire::WireCodec;
    type Map = BTreeMap<u64, u64>;
    let values = Map::from([(1, 0), (u64::MAX, 17)]);
    assert_roundtrip(Map::CODEC, values.clone());
    let bytes = Map::CODEC.encode(&values).unwrap();
    assert!(BTreeMap::<u64, f64>::CODEC.decode(&bytes).is_err());
    let (kind, body) = decode_frame(&bytes, None).unwrap();
    for last_key in [0u64, 1] {
        let mut invalid = body.to_vec();
        // Two schema tags, entry count, first key/value, then second key.
        invalid[22..30].copy_from_slice(&last_key.to_le_bytes());
        let frame = encode_frame(kind, &invalid).unwrap();
        assert!(matches!(
            wire_error(Map::CODEC.decode(&frame)),
            WireError::InvalidValue(_)
        ));
    }
}

#[test]
fn prelude_codec_composes_without_selecting_named_constructors() {
    use symrs_distributed::prelude::*;
    type Item = Option<(String, Vec<BigInt>)>;
    const CANONICAL: Codec<Item> = Item::CODEC;
    let value = Some((String::from("x"), vec![BigInt::from(-31)]));
    let bytes = CANONICAL.encode(&value).unwrap();
    assert_eq!(
        bytes,
        option_codec::<(String, Vec<BigInt>)>()
            .encode(&value)
            .unwrap()
    );
    assert_eq!(CANONICAL.decode(&bytes).unwrap(), value);
}

#[test]
fn custom_codec_remains_const_constructible_through_scheduler() {
    const EMPTY: symrs_distributed::scheduler::Codec<()> = Codec::new(
        |_| Ok(Vec::new()),
        |bytes| {
            if bytes.is_empty() {
                Ok(())
            } else {
                Err(WireError::Trailing.into())
            }
        },
    );
    assert!(EMPTY.encode(&()).unwrap().is_empty());
    EMPTY.decode(&[]).unwrap();
    assert_eq!(wire_error(EMPTY.decode(&[0])), WireError::Trailing);
}

#[test]
fn scalars_round_trip_exact_values_and_have_stable_bytes() {
    let big = (BigInt::from(1) << 531usize) + BigInt::from(0x2301u16);
    for integer in [big.clone(), -big.clone(), BigInt::from(0)] {
        assert_roundtrip(bigint_codec(), integer);
    }
    assert_roundtrip(
        bigrational_codec(),
        BigRational::new(-big, BigInt::from(29969)),
    );
    assert_roundtrip(bigrational_codec(), rational(0, 1));
    let name = format!("ns::ℤ{}α", char::from(0));
    assert_roundtrip(symbol_codec(), Symbol::new(&name));
    assert_roundtrip(symbol_codec(), Symbol::new(""));
    assert_roundtrip(string_codec(), name);
    for bits in [
        0,
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        0x7ff8_0000_0000_0042,
    ] {
        let codec = f64_codec();
        let bytes = codec.encode(&f64::from_bits(bits)).unwrap();
        assert_eq!(codec.decode(&bytes).unwrap().to_bits(), bits);
    }
    let bytes = bigint_codec().encode(&BigInt::from(-0x2301)).unwrap();
    assert_eq!(&bytes[..4], b"SYMR");
    assert_eq!(&bytes[4..8], &[1, 0, 0, 6]);
    let (_, body) = decode_frame(&bytes, Some(0x600)).unwrap();
    assert_eq!(body, &[2, 2, 0, 0, 0, 0x01, 0x23]);
}

#[test]
fn structural_expression_round_trip_preserves_every_node_and_guard() {
    let x = Expr::symbol("ns::ℤα");
    let y = Expr::symbol("y");
    let integer_power = Expr::pow(x.clone(), -4).unwrap();
    let rational_power = Expr::pow_rational(y.clone(), rational(1, 2)).unwrap();
    let guarded_function = Expr::arctanh(y.clone());
    let stripped_function = guarded_function.without_conditions();
    let sum = Expr::add([integer_power.clone(), rational_power.clone()]);
    let product = Expr::mul([Expr::from(3), x.clone(), guarded_function.clone()]);
    let nested_guard = Expr::mul([Expr::from(2), integer_power.without_conditions()]);
    assert!(nested_guard.domain_conditions().is_empty());
    assert!(
        nested_guard
            .children()
            .iter()
            .any(|child| !child.domain_conditions().is_empty())
    );
    let guarded_atom = Expr::from(-5)
        .with_domain_condition(DomainCondition::NonZero(x.clone()))
        .with_domain_condition(DomainCondition::predicate(
            "ns::predicateβ",
            [
                integer_power.clone(),
                Expr::symbol("β"),
                rational_power.clone(),
            ],
        ));
    let ordered_function = Expr::apply("ns::fλ", [y, x.clone(), x.clone(), guarded_atom.clone()]);
    let huge_power = Expr::pow(Expr::from(2), BigInt::from(u32::MAX) + 1u32).unwrap();
    assert!(matches!(sum.view(), ExprView::Add(_)));
    assert!(matches!(product.view(), ExprView::Mul(_)));
    assert!(!guarded_function.domain_conditions().is_empty());
    assert!(stripped_function.domain_conditions().is_empty());
    assert!(matches!(huge_power.view(), ExprView::Pow { .. }));
    let values = vec![
        Expr::from(rational(-5, 23)),
        x,
        sum,
        product,
        nested_guard,
        integer_power,
        rational_power,
        guarded_function,
        stripped_function,
        Expr::exact_constant(ExactConstant::Pi),
        guarded_atom,
        ordered_function,
        huge_power,
    ];
    for value in &values {
        assert_roundtrip(expr_codec(), value.clone());
    }
    assert_roundtrip(vec_codec::<Expr>(), values);
}

#[test]
fn polynomials_preserve_the_ring_and_exact_coefficients() {
    let variables = vec![Symbol::new("unused"), Symbol::new("x"), Symbol::new("ξ")];
    let terms = BTreeMap::from([
        (Monomial(Box::new([0, 0, 0])), rational(1, 7)),
        (Monomial(Box::new([0, 1, 2])), rational(-19, 9)),
        (Monomial(Box::new([0, u32::MAX, 0])), rational(2, 5)),
    ]);
    assert_roundtrip(
        polynomial_codec(),
        Polynomial {
            variables: variables.clone(),
            terms,
        },
    );
    let zero = Polynomial {
        variables,
        terms: BTreeMap::new(),
    };
    assert_ne!(zero, Polynomial::zero());
    assert_roundtrip(polynomial_codec(), zero);
    assert_roundtrip(polynomial_codec(), Polynomial::one());
    assert_roundtrip(unipolynomial_codec(), UniPolynomial::zero());
    assert_roundtrip(
        unipolynomial_codec(),
        UniPolynomial::from_coefficients([rational(-2, 5), rational(0, 1), rational(13, 6)]),
    );
}

#[test]
fn combinators_round_trip_both_branches_and_validate_absent_types() {
    type Value = Option<(Symbol, std::result::Result<BigInt, String>)>;
    assert_roundtrip(
        vec_codec::<Value>(),
        vec![
            None,
            Some((Symbol::new("a"), Ok(BigInt::from(2)))),
            Some((Symbol::new("β"), Err("a message".into()))),
        ],
    );
    assert_roundtrip(
        pair_codec::<String, BigRational>(),
        ("text".into(), rational(1, 2)),
    );
    assert_roundtrip(option_codec::<String>(), Some("a".into()));
    assert_roundtrip(result_codec::<String, Symbol>(), Err(Symbol::new("error")));
    let floats = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_0042)];
    let codec = vec_codec::<f64>();
    let decoded = codec.decode(&codec.encode(&floats).unwrap()).unwrap();
    assert!(
        decoded
            .iter()
            .zip(&floats)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let empty = vec_codec::<Option<String>>().encode(&vec![]).unwrap();
    let absent = option_codec::<String>().encode(&None).unwrap();
    let success = result_codec::<BigInt, String>()
        .encode(&Ok(BigInt::from(2)))
        .unwrap();
    for error in [
        wire_error(vec_codec::<Option<Symbol>>().decode(&empty)),
        wire_error(option_codec::<Symbol>().decode(&absent)),
        wire_error(result_codec::<BigInt, Symbol>().decode(&success)),
    ] {
        assert!(matches!(error, WireError::ValueType { .. }));
    }
}

#[test]
fn invalid_frames_and_malicious_lengths_are_rejected() {
    let codec = string_codec();
    let valid = codec.encode(&"test".into()).unwrap();
    for len in 0..valid.len() {
        assert_eq!(
            wire_error(codec.decode(&valid[..len])),
            WireError::Truncated
        );
    }
    assert!(matches!(
        wire_error(symbol_codec().decode(&valid)),
        WireError::Kind { .. }
    ));
    let mut invalid = valid.clone();
    invalid[4] = 2;
    assert_eq!(wire_error(codec.decode(&invalid)), WireError::Version(2));
    let mut invalid = valid.clone();
    invalid[8..12].copy_from_slice(&u32::try_from(MAX_PAYLOAD + 1).unwrap().to_le_bytes());
    assert_eq!(wire_error(codec.decode(&invalid)), WireError::Limit);
    let mut invalid = valid;
    *invalid.last_mut().unwrap() ^= 1;
    assert_eq!(wire_error(codec.decode(&invalid)), WireError::Checksum);
    let frame = encode_frame(0x60b, &[0, 0, 0, 0, 8]).unwrap();
    assert_eq!(wire_error(codec.decode(&frame)), WireError::Trailing);
    assert_eq!(
        wire_error(codec.encode(&"x".repeat(MAX_PAYLOAD))),
        WireError::Limit
    );
    let frame = encode_frame(0x60b, &u32::MAX.to_le_bytes()).unwrap();
    assert_eq!(wire_error(codec.decode(&frame)), WireError::Truncated);
    let float_vec = vec_codec::<f64>();
    let frame = encode_frame(0x606, &[10, 255, 255, 255, 255]).unwrap();
    assert_eq!(wire_error(float_vec.decode(&frame)), WireError::ValueItems);
    let frame = encode_frame(0x606, &[10, 2, 0, 0, 0]).unwrap();
    assert_eq!(wire_error(float_vec.decode(&frame)), WireError::Truncated);
    let mut over_budget = WireWriter::new(0x606);
    for schema_id in [6, 7, 10] {
        over_budget.put_u8(schema_id).unwrap();
    }
    over_budget.put_u32(1).unwrap();
    over_budget
        .put_u32(u32::try_from(MAX_VALUE_ITEMS).unwrap())
        .unwrap();
    assert_eq!(
        wire_error(vec_codec::<Vec<Option<f64>>>().decode(&over_budget.finish())),
        WireError::ValueItems
    );

    let nested = vec![vec![None; MAX_VALUE_ITEMS]];
    assert_eq!(
        wire_error(vec_codec::<Vec<Option<f64>>>().encode(&nested)),
        WireError::ValueItems
    );
}

#[test]
fn expression_depth_is_bounded_on_both_sides() {
    let chain = |depth| (0..depth).fold(Expr::symbol("x"), |expr, _| Expr::apply("f", [expr]));
    assert_roundtrip(expr_codec(), chain(MAX_VALUE_DEPTH));
    assert_eq!(
        wire_error(expr_codec().encode(&chain(MAX_VALUE_DEPTH + 1))),
        WireError::ValueDepth
    );
    let mut out = WireWriter::new(0x603);
    for _ in 0..=MAX_VALUE_DEPTH {
        out.put_u8(6).unwrap();
        out.put_bytes(b"f").unwrap();
        out.put_u32(1).unwrap();
    }
    append_symbol_expr(&mut out, b"x");
    for _ in 0..=MAX_VALUE_DEPTH {
        out.put_u32(0).unwrap();
    }
    assert_eq!(
        wire_error(expr_codec().decode(&out.finish())),
        WireError::ValueDepth
    );
}

#[test]
fn malformed_scalars_are_not_silently_normalized() {
    let make_int = |tag, bytes: &[u8]| {
        let mut out = WireWriter::new(0x600);
        out.put_u8(tag).unwrap();
        out.put_bytes(bytes).unwrap();
        out.finish()
    };
    for invalid in [
        make_int(3, &[1]),
        make_int(2, &[]),
        make_int(0, &[1]),
        make_int(1, &[1, 0]),
    ] {
        assert!(matches!(
            wire_error(bigint_codec().decode(&invalid)),
            WireError::InvalidValue(_)
        ));
    }
    let over = vec![1; MAX_INTEGER_BYTES + 1];
    assert_eq!(
        wire_error(bigint_codec().decode(&make_int(1, &over))),
        WireError::IntegerLimit
    );
    assert_eq!(
        wire_error(bigint_codec().encode(&BigInt::from_bytes_le(Sign::Plus, &over))),
        WireError::IntegerLimit,
    );
    for (n, d) in [(2, 4), (0, 3), (3, 0), (3, -1)] {
        let mut out = WireWriter::new(0x601);
        append_small_int(&mut out, n);
        append_small_int(&mut out, d);
        assert!(matches!(
            wire_error(bigrational_codec().decode(&out.finish())),
            WireError::InvalidValue(_)
        ));
        let raw = BigRational::new_raw(BigInt::from(n), BigInt::from(d));
        assert!(matches!(
            wire_error(bigrational_codec().encode(&raw)),
            WireError::InvalidValue(_)
        ));
    }
    for error in [
        wire_error(string_codec().decode(&encode_frame(0x60b, &[1, 0, 0, 0, 0xff]).unwrap())),
        wire_error(option_codec::<String>().decode(&encode_frame(0x607, &[11, 2]).unwrap())),
        wire_error(
            result_codec::<f64, String>().decode(&encode_frame(0x609, &[10, 11, 2]).unwrap()),
        ),
    ] {
        assert!(matches!(error, WireError::InvalidValue(_)));
    }
}

#[test]
fn malformed_structures_are_not_silently_normalized() {
    let mut out = WireWriter::new(0x603);
    out.put_u8(2).unwrap();
    out.put_u32(2).unwrap();
    append_symbol_expr(&mut out, b"y");
    append_symbol_expr(&mut out, b"x");
    out.put_u32(0).unwrap();
    assert!(matches!(
        wire_error(expr_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));
    let mut out = WireWriter::new(0x603);
    out.put_u8(1).unwrap();
    out.put_bytes(b"x").unwrap();
    out.put_u32(2).unwrap();
    for _ in 0..2 {
        out.put_u8(0).unwrap();
        append_symbol_expr(&mut out, b"y");
    }
    assert!(matches!(
        wire_error(expr_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));

    let mut out = WireWriter::new(0x603);
    out.put_u8(5).unwrap();
    out.put_u8(0).unwrap();
    append_small_int(&mut out, -1);
    append_small_int(&mut out, 1);
    out.put_u32(0).unwrap();
    append_small_int(&mut out, 1);
    append_small_int(&mut out, 2);
    out.put_u32(0).unwrap();
    assert!(matches!(
        wire_error(expr_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));

    let mut out = WireWriter::new(0x603);
    out.put_u8(1).unwrap();
    out.put_bytes(b"x").unwrap();
    out.put_u32(1).unwrap();
    out.put_u8(0).unwrap();
    out.put_u8(1).unwrap();
    out.put_bytes(b"y").unwrap();
    out.put_u32(1).unwrap();
    out.put_u8(0).unwrap();
    append_symbol_expr(&mut out, b"z");
    assert!(matches!(
        wire_error(expr_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));

    let mut out = WireWriter::new(0x604);
    out.put_u32(0).unwrap();
    out.put_u32(2).unwrap();
    for n in [2, 3] {
        append_small_int(&mut out, n);
        append_small_int(&mut out, 1);
    }
    assert!(matches!(
        wire_error(polynomial_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));
    let mut out = WireWriter::new(0x605);
    out.put_u32(1).unwrap();
    append_small_int(&mut out, 0);
    append_small_int(&mut out, 1);
    assert!(matches!(
        wire_error(unipolynomial_codec().decode(&out.finish())),
        WireError::InvalidValue(_)
    ));
}

#[test]
fn large_rational_guards_decode_on_a_small_stack() {
    let (mut a, mut b) = (BigInt::from(1), BigInt::from(1));
    for _ in 0..4095 {
        (a, b) = (b.clone(), a + b);
    }
    let c = &a + &b;
    let d = &b + &c;
    // The even-indexed Fibonacci convergents a/b and c/d are in strictly
    // increasing order and share a long continued-fraction prefix.
    let mut out = WireWriter::new(0x603);
    out.put_u8(1).unwrap();
    out.put_bytes(b"x").unwrap();
    out.put_u32(2).unwrap();
    for (numerator, denominator) in [(&a, &b), (&c, &d)] {
        out.put_u8(0).unwrap(); // NonZero guard
        out.put_u8(0).unwrap(); // Rational expression
        for integer in [numerator, denominator] {
            out.put_u8(1).unwrap();
            out.put_bytes(&integer.magnitude().to_bytes_le()).unwrap();
        }
        out.put_u32(0).unwrap();
    }
    let frame = out.finish();
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            let codec = expr_codec();
            let expr = codec.decode(&frame).unwrap();
            let [
                DomainCondition::NonZero(lower),
                DomainCondition::NonZero(upper),
            ] = expr.domain_conditions()
            else {
                panic!("expected two nonzero guards");
            };
            assert_ne!(lower, upper);
            assert_eq!(codec.encode(&expr).unwrap(), frame);
            let hasher = BuildHasherDefault::<DefaultHasher>::new();
            assert_eq!(
                hasher.hash_one(expr),
                hasher.hash_one(codec.decode(&frame).unwrap()),
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

fn assert_roundtrip<T: std::fmt::Debug + PartialEq>(codec: Codec<T>, value: T) {
    let bytes = codec.encode(&value).unwrap();
    let decoded = codec.decode(&bytes).unwrap();
    assert_eq!(decoded, value);
    assert_eq!(codec.encode(&decoded).unwrap(), bytes);
}

fn wire_error<T>(result: Result<T>) -> WireError {
    match result {
        Err(DistError::Wire(error)) => error,
        Err(other) => panic!("expected a wire error, got {other}"),
        Ok(_) => panic!("expected a wire error, got success"),
    }
}

fn rational(numer: i32, denom: i32) -> BigRational {
    BigRational::new(BigInt::from(numer), BigInt::from(denom))
}

fn append_small_int(out: &mut WireWriter, value: i8) {
    let sign = match value.cmp(&0) {
        std::cmp::Ordering::Less => 2,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    out.put_u8(sign).unwrap();
    if value == 0 {
        out.put_bytes(&[]).unwrap();
    } else {
        out.put_bytes(&[value.unsigned_abs()]).unwrap();
    }
}

fn append_symbol_expr(out: &mut WireWriter, name: &[u8]) {
    out.put_u8(1).unwrap();
    out.put_bytes(name).unwrap();
    out.put_u32(0).unwrap();
}
