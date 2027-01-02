//! Byte compatibility, trust boundary and dictionary scaling regressions.

use super::*;
use num_rational::BigRational;
use symrs_algebra::polynomial::Monomial;
use symrs_core::{DomainCondition, ExprStructure, FunctionSymbol};

#[test]
fn frozen_v1_frames() {
    assert_eq!(frame::crc32(b"123456789").unwrap(), 0xcbf4_3926);
    let x = Expr::symbol("x");
    let first = [
        83, 89, 77, 83, 1, 0, 1, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 120, 2, 1, 0,
        0, 150, 114, 44, 54,
    ];
    let second = [
        83, 89, 77, 83, 1, 0, 1, 0, 150, 114, 44, 54, 1, 0, 0, 0, 0, 0, 0, 0, 1, 213, 235, 165, 103,
    ];
    let zero = [
        83, 89, 77, 83, 1, 0, 2, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 172, 123, 101,
        174,
    ];
    let null = [
        83, 89, 77, 83, 1, 0, 3, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 4, 110, 117, 108,
        108, 8, 227, 27, 211,
    ];
    let mut enc = StreamEncoder::new();
    let mut dec = StreamDecoder::new();
    for expected in [first.as_slice(), second.as_slice()] {
        assert_eq!(enc.encode_expr(&x).unwrap(), expected);
        assert_eq!(dec.decode_expr(expected).unwrap(), x);
    }
    assert_eq!(
        StreamEncoder::new()
            .encode_polynomial(&Polynomial::zero())
            .unwrap(),
        zero
    );
    assert_eq!(StreamEncoder::new().encode_json("null").unwrap(), null);
}

#[test]
fn guarded_nodes_round_trip_with_dag_identity() {
    let x = Expr::symbol("θ");
    let p = Expr::pow(x.clone(), -3).unwrap();
    let q = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
    let sum = Expr::add([p.clone(), Expr::mul([q, Expr::rational(-7, 9).unwrap()])]);
    let guarded =
        sum.with_domain_condition(DomainCondition::predicate("claim::valid", [x.clone()]));
    let mut enc = StreamEncoder::new();
    let mut dec = StreamDecoder::new();
    for value in [
        guarded.clone(),
        guarded.without_conditions(),
        p.without_conditions(),
    ] {
        let bytes = enc.encode_expr(&value).unwrap();
        assert_eq!(dec.decode_expr(&bytes).unwrap(), value);
    }
    let first = Expr::apply("f", [x.clone()]);
    let pair = Expr::apply("pair", [first.clone(), Expr::apply("f", [x])]);
    let child = dec.decode_expr(&enc.encode_expr(&first).unwrap()).unwrap();
    let restored = dec.decode_expr(&enc.encode_expr(&pair).unwrap()).unwrap();
    for arg in restored.children() {
        assert!(child.shares_value_node(arg));
    }
    assert_eq!(enc.stats(), dec.stats());
}

#[test]
fn shared_fanout_scales_with_dag_not_tree_size() {
    for depth in [32, 512, 8192] {
        let mut value = Expr::symbol("seed");
        for _ in 0..depth {
            value = Expr::from_structure(
                ExprStructure::Function {
                    function: FunctionSymbol::new("branch"),
                    args: vec![value.clone(), value],
                },
                vec![],
            )
            .unwrap();
        }
        let mut enc = StreamEncoder::new();
        let mut dec = StreamDecoder::new();
        let bytes = enc.encode_expr(&value).unwrap();
        let decoded = dec.decode_expr(&bytes).unwrap();
        assert_eq!(decoded.subexprs().count(), depth + 1);
        assert_eq!(enc.stats().nodes, depth + 3);
        assert!(bytes.len() <= 10 * depth + 64);
        let repeated = enc.encode_expr(&value).unwrap();
        assert!(repeated.len() <= 27);
        eprintln!(
            "SYMS expr depth={depth} first={} repeat={} bytes",
            bytes.len(),
            repeated.len()
        );
        assert!(
            dec.decode_expr(&repeated)
                .unwrap()
                .shares_value_node(&decoded)
        );
        assert_eq!(enc.stats(), dec.stats());
    }
}

fn sparse_poly(n: u32) -> Polynomial {
    let variables = ["theta", "unused", "x"].map(Symbol::new).to_vec();
    let terms = (0..n)
        .map(|i| {
            (
                Monomial(Box::new([i, 0, u32::MAX - i])),
                BigRational::new((i + 1).into(), 97.into()),
            )
        })
        .collect();
    Polynomial { variables, terms }
}

#[test]
fn sparse_series_reuses_terms_variables_and_roots() {
    for n in [256, 1024, 4096] {
        let mut enc = StreamEncoder::new();
        let mut dec = StreamDecoder::new();
        let x = Expr::symbol("x");
        assert_eq!(dec.decode_expr(&enc.encode_expr(&x).unwrap()).unwrap(), x);
        let base = sparse_poly(n);
        let first = enc.encode_polynomial(&base).unwrap();
        assert_eq!(dec.decode_polynomial(&first).unwrap(), base);
        assert_eq!(dec.stats().symbols, 3);
        let next = sparse_poly(n + 1);
        let update = enc.encode_polynomial(&next).unwrap();
        assert_eq!(dec.decode_polynomial(&update).unwrap(), next);
        assert!(update.len() * 4 < first.len());
        let again = enc.encode_polynomial(&base).unwrap();
        assert!(again.len() <= 27);
        eprintln!(
            "SYMS polynomial terms={n} first={} add_one={} repeat={} bytes",
            first.len(),
            update.len(),
            again.len()
        );
        assert_eq!(dec.decode_polynomial(&again).unwrap(), base);
        assert_eq!(enc.stats(), dec.stats());
    }
}

#[test]
fn rejected_operations_are_atomic_and_retryable() {
    let mut enc = StreamEncoder::new();
    let mut dec = StreamDecoder::new();
    let seed = Expr::symbol("x");
    let first = enc.encode_expr(&seed).unwrap();
    let before = enc.stats();
    let mut malformed = sparse_poly(2);
    *malformed.terms.last_entry().unwrap().get_mut() = BigRational::new_raw(1.into(), 0.into());
    assert!(enc.encode_polynomial(&malformed).is_err());
    assert_eq!(enc.stats(), before);
    let second = enc.encode_polynomial(&sparse_poly(1)).unwrap();
    assert_eq!(dec.decode_polynomial(&second), Err(StreamError::History));
    for i in 0..first.len() {
        assert!(dec.decode_expr(&first[..i]).is_err());
        let mut corrupt = first.clone();
        corrupt[i] ^= 1;
        assert!(dec.decode_expr(&corrupt).is_err());
    }
    assert!(dec.decode_expr(&[first.as_slice(), &[0]].concat()).is_err());
    assert_eq!(dec.decode_polynomial(&first), Err(StreamError::Kind));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            dec.decode_expr(&first),
            Err(StreamError::Cancelled(_))
        ));
        assert!(matches!(
            enc.encode_expr(&seed),
            Err(StreamError::Cancelled(_))
        ));
    });
    assert_eq!(dec.stats(), StreamStats::default());
    assert_eq!(dec.decode_expr(&first).unwrap(), seed);
    assert_eq!(dec.decode_expr(&first), Err(StreamError::History));
    assert_eq!(dec.stats(), before);
    assert_eq!(dec.decode_polynomial(&second).unwrap(), sparse_poly(1));
}

fn envelope(kind: u16, body: &[u8]) -> Vec<u8> {
    let mut bytes = b"SYMS\x01\x00".to_vec();
    bytes.extend_from_slice(&kind.to_le_bytes());
    bytes.extend_from_slice(&[0; 4]);
    bytes.extend_from_slice(&(body.len() as u64).to_le_bytes());
    bytes.extend_from_slice(body);
    bytes.extend_from_slice(&frame::crc32(&bytes).unwrap().to_le_bytes());
    bytes
}

#[test]
fn checksummed_noncanonical_definitions_do_not_pollute_dictionary() {
    let mut dec = StreamDecoder::new();
    let bodies: &[&[u8]] = &[
        &[128, 0],                                                    // overlong root
        &[255; 11],                                                   // overflowing root
        &[1, 0, 0, 1, 120, 2, 1, 1, 0],                               // self edge
        &[1, 0, 0, 1, 255, 2, 1, 0, 0],                               // invalid UTF-8
        &[1, 0, 0, 1, 120, 0, 0, 1, 120],                             // duplicate definition
        &[0, 1, 0, 4, 1, 1, 1, 1, 0, 0, 1, 120],                      // unused name
        &[0, 1, 0, 4, 1, 2, 1, 4],                                    // unreduced ratio
        &[0, 1, 0, 4, 1, 1, 1, 0],                                    // zero denominator
        &[0, 1, 0, 5, 2, 1, 0, 1, 1],                                 // sign extension
        &[0, 3, 0, 0],                                                // empty sum
        &[0, 255, 0, 0],                                              // invalid tag
        &[2, 0, 0, 1, 120, 0, 0, 1, 121, 7, 2, 1, 0, 0],              // out of order
        &[2, 0, 0, 1, 120, 2, 1, 0, 0, 5, 1, 1, 1, 1],                // trivial power
        &[3, 0, 0, 1, 120, 2, 1, 0, 0, 8, 1, 1, 0, 2, 3, 0, 2, 2, 0], // duplicate guard
    ];
    for body in bodies {
        assert!(dec.decode_expr(&envelope(1, body)).is_err(), "{body:?}");
        assert_eq!(dec.stats(), StreamStats::default());
    }
    for body in [
        &[1, 0, 0, 1, 120, 11, 2, 0, 0, 0][..],
        &[1, 10, 0, 4, 1, 0, 1, 1, 11, 1, 0, 0],
        &[1, 10, 0, 5, 1, 1, 1, 1, 1, 11, 1, 0, 0],
    ] {
        assert!(dec.decode_polynomial(&envelope(2, body)).is_err());
        assert_eq!(dec.stats(), StreamStats::default());
    }
    let good = StreamEncoder::new()
        .encode_expr(&Expr::symbol("x"))
        .unwrap();
    assert_eq!(dec.decode_expr(&good).unwrap(), Expr::symbol("x"));
}

#[test]
fn json_length_and_schema_are_checked_before_commit() {
    let source = r#"{"a":[null,true,-12.5],"b":[null,true,-12.5],"c":"x\nλ"}"#;
    let mut enc = StreamEncoder::new();
    assert!(enc.encode_json("[ ]").is_err());
    let frame = enc.encode_json(source).unwrap();
    let mut dec = StreamDecoder::new().with_max_json_bytes(source.len() - 1);
    assert_eq!(
        dec.decode_json_with(&frame, |_| Ok(())),
        Err(StreamError::Capacity)
    );
    let mut dec = dec.with_max_json_bytes(source.len());
    assert!(
        dec.decode_json_with::<()>(&frame, |_| Err(StreamError::Invalid("schema")))
            .is_err()
    );
    assert_eq!(dec.stats(), StreamStats::default());
    assert_eq!(
        dec.decode_json_with(&frame, |s| Ok(s.to_owned())).unwrap(),
        source
    );
    assert_eq!(dec.stats(), enc.stats());
}
