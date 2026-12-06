use symrs_core::Expr;

use crate::lattice::wick::{WickField, WickIndex, WickMonomial, WickOperator};

use super::*;

const JSON: &str = r#"{
    "correlators": [{"source":"pi", "sink":"pi", "samples":[[0,1.5,-0.25],[3,5e-324,-0.0]]}],
    "schema": "symrs.lattice.exchange/1",
    "operators": [{"id":"pi", "momentum":[0,-1,2],
        "interpolator":{"twice_spin":0,"parity":-1,"derivatives":1},
        "fields":[{"vertex":"src", "color":"fixed:1", "spin":"dummy:s", "site":" x & < \u03c0 ", "flavor":"u", "barred":false},
                  {"vertex":"src", "color":"free:c:out", "spin":"dummy:s", "site":"x\uD834\uDD1E", "flavor":"u", "barred":true}]}]
}"#;

#[test]
fn portable_interchange_retains_complex_samples_and_ordered_wick_word() {
    let data = parse_exchange_json(JSON).unwrap();
    let op = &data.operators()[0];
    assert_eq!(op.momentum(), [0, -1, 2]);
    assert_eq!(op.interpolator().unwrap().dimension(), 3);
    assert_eq!(op.interpolator().unwrap().parity(), -1);
    let word = op.to_wick().unwrap();
    let fields = word.terms()[0].fields();
    assert_eq!(fields[0].site().as_ref(), " x & < π ");
    assert_eq!(fields[1].site().as_ref(), "x𝄞");
    assert!(fields[1].barred());
    assert_eq!(fields[1].color(), &WickIndex::free("c:out"));
    assert_eq!(
        ExchangeOperator::from_wick("pi".into(), op.momentum(), op.interpolator(), &word).unwrap(),
        *op
    );
    let xml = write_exchange_xml(&data).unwrap();
    assert!(xml.contains("<site> x &amp; &lt; π </site>"));
    let reloaded = parse_exchange_xml(&xml).unwrap();
    assert_eq!(reloaded, data);
    let again = parse_exchange_json(&write_exchange_json(&reloaded).unwrap()).unwrap();
    assert_eq!(again, data);
    let samples = again.correlators()[0].samples();
    assert_eq!(
        samples[0],
        CorrelatorSample {
            time: 0,
            real: 1.5,
            imag: -0.25
        }
    );
    assert_eq!(samples[1].real.to_bits(), 1);
    assert_eq!(samples[1].imag.to_bits(), (-0.0f64).to_bits());
}

#[test]
fn portable_input_fails_closed() {
    let invalid = [
        JSON.replace("exchange/1", "exchange/2"),
        JSON.replace(r#""id":"pi""#, r#""id":"pi","id":"pi""#),
        JSON.replace(r#""sink":"pi""#, r#""sink":"missing""#),
        JSON.replace("[3,5e-324", "[0,5e-324"),
        JSON.replace("-0.25", "1e309"),
        JSON.replace("-0.25", "0.25e+"),
        JSON.replace("-0.25", "01"),
        JSON.replace("-0.25", "NaN"),
        JSON.replace(r"\uD834\uDD1E", r"\uD834"),
    ];
    for text in invalid {
        assert!(parse_exchange_json(&text).is_err(), "{text}");
    }
    let xml = write_exchange_xml(&parse_exchange_json(JSON).unwrap()).unwrap();
    for text in [
        xml.replace(r#"version="1""#, r#"version="2""#),
        xml.replace("</id>", "</id><Unknown/>"),
        xml.replace("</operator>", "</operator><operator><id>pi</id><momentum><p>0</p><p>0</p><p>0</p></momentum></operator>"),
        format!(r#"<!DOCTYPE latticeExchange SYSTEM "file:///blocked">{xml}"#),
    ] { assert!(parse_exchange_xml(&text).is_err(), "{text}"); }
    assert_eq!(
        parse_exchange_json(&format!("{}0{}", "[".repeat(32), "]".repeat(32))),
        Err(ExchangeError::Limit("JSON depth"))
    );
    let huge = " ".repeat(MAX_EXCHANGE_BYTES + 1);
    assert_eq!(
        parse_exchange_json(&huge),
        Err(ExchangeError::Limit("document bytes"))
    );
    assert_eq!(
        parse_exchange_xml(&huge),
        Err(ExchangeError::Limit("document bytes"))
    );
}

#[test]
fn unsupported_wick_operators_are_not_rewritten() {
    let f = WickField::new(
        "u",
        "x",
        WickIndex::Fixed(0),
        WickIndex::Fixed(1),
        false,
        "v",
    )
    .unwrap();
    let term = WickMonomial::new(Expr::integer(2), vec![f], Vec::new()).unwrap();
    let op = WickOperator::new(vec![term]).unwrap();
    assert!(ExchangeOperator::from_wick("pi".into(), [0; 3], None, &op).is_err());
    let descriptor = ExchangeOperator::new("pi".into(), [0; 3], None, None).unwrap();
    assert!(descriptor.to_wick().is_err());
    let identity =
        ExchangeOperator::new("identity".into(), [0; 3], None, Some(Vec::new())).unwrap();
    assert!(identity.to_wick().unwrap().terms()[0].fields().is_empty());
}
