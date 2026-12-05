//! Exact JSON codec for particle models.
//!
//! The document layout is stable and human-readable: a model object with
//! `name`, `particles`, and `vertices`; particles and vertices are structured
//! objects with fixed field order. Expressions use explicit tagged objects
//! (`rational`, `symbol`, `add`, `mul`, `pow`, `rational_pow`, `function`) and
//! carry their own domain conditions (`non_zero`, `predicate`).
//!
//! The parser accepts strict JSON only (no comments, trailing commas,
//! duplicate keys, or trailing data). Missing, unknown, or mistyped fields
//! are rejected with a JSON-path diagnostic; expressions are rebuilt through
//! the canonical `symrs-core` constructors, so equivalent spellings decode to
//! the same model and re-encoding is deterministic.

mod parser;
mod schema;
mod value;

use super::{Model, ModelError};

use self::parser::parse_document;
use self::schema::{ModelDocument, decode_model_document, model_to_json_value};
use self::value::write_json_value;

impl Model {
    /// Serializes this model as deterministic, pretty-printed JSON.
    pub fn to_json(&self) -> String {
        let mut output = String::new();
        write_json_value(
            &model_to_json_value(&self.name, &self.particles, &self.vertices),
            0,
            &mut output,
        );
        output.push('\n');
        output
    }

    /// Parses a model document. Syntax and schema errors are reported as
    /// [`ModelError::Json`]; equivalent non-canonical expressions (for
    /// example an unreduced rational or an integer power of one) are
    /// normalized to their canonical `symrs-core` form. Physical validation
    /// errors are returned unchanged from [`Model::new`].
    pub fn from_json(source: &str) -> Result<Self, ModelError> {
        let document = parse_document(source).map_err(ModelError::Json)?;
        let ModelDocument {
            name,
            particles,
            vertices,
        } = decode_model_document(&document)?;
        Model::new(name, particles, vertices)
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use symrs_core::{DomainCondition, ExactConstant, Expr};

    use crate::model::{
        ColorRepresentation, InteractionVertex, Model, ModelError, Particle, Spin, Statistics,
    };

    use super::parser::parse_document;
    use super::schema::{decode_expr, expr_to_json_value};
    use super::value::{JsonValue, write_json_value};

    fn write_document(value: &JsonValue) -> String {
        let mut text = String::new();
        write_json_value(value, 0, &mut text);
        text
    }

    fn roundtrip_expr(expr: &Expr) -> Expr {
        let text = write_document(&expr_to_json_value(expr));
        let document = parse_document(&text).expect("encoded expression is valid JSON");
        let decoded = decode_expr(&document, "$").expect("encoded expression decodes");
        assert_eq!(
            &decoded, expr,
            "expression changed across roundtrip:\n{text}"
        );
        decoded
    }

    fn scalar_model(mass: Expr) -> Model {
        let momentum = Expr::symbol("k");
        let denominator = Expr::add([
            Expr::apply("dot", [momentum.clone(), momentum]),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(mass.clone(), 2).expect("square"),
            ]),
        ]);
        Model::new(
            "Toy",
            vec![Particle {
                name: "a".to_owned(),
                anti_name: "a".to_owned(),
                pdg: 0,
                spin: Spin::Scalar,
                statistics: Statistics::Boson,
                color: ColorRepresentation::Singlet,
                mass,
                propagator_numerator: Expr::integer(1),
                propagator_denominator: denominator,
            }],
            vec![InteractionVertex {
                particles: vec!["a".to_owned(); 3],
                coupling: Expr::symbol("g"),
                lorentz_factor: Expr::integer(1),
                color_factor: Expr::integer(1),
            }],
        )
        .expect("toy model is valid")
    }

    fn sample_expressions() -> Vec<Expr> {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let weird_name = Expr::symbol("weird \"name\" \\ with\ncontrols \u{0007} and \u{1f600}");
        let huge = Expr::rational(
            BigInt::from_str("123456789012345678901234567890123456789").expect("digits"),
            BigInt::from_str("98765432109876543210987654321").expect("digits"),
        )
        .expect("nonzero denominator");
        let guarded_symbol = x.clone().with_conditions([
            DomainCondition::NonZero(Expr::symbol("guard")),
            DomainCondition::predicate("symrs::test::inside", [x.clone(), Expr::integer(2)]),
        ]);
        let nested_guard = x.clone().with_domain_condition(DomainCondition::NonZero(
            y.clone()
                .with_domain_condition(DomainCondition::NonZero(Expr::symbol("z"))),
        ));
        let log_abs = Expr::log_abs(x.clone());
        let rational_pow = Expr::pow_rational(
            x.clone(),
            BigRational::new(BigInt::from(2), BigInt::from(3)),
        )
        .expect("valid rational power");
        let negative_rational_pow = Expr::pow_rational(
            x.clone(),
            BigRational::new(BigInt::from(-1), BigInt::from(2)),
        )
        .expect("valid rational power");
        let inner_condition = Expr::apply(
            "f",
            [x.clone()
                .with_domain_condition(DomainCondition::NonZero(y.clone()))],
        );
        let guarded_power = Expr::pow(log_abs.clone(), 2).expect("valid power");
        let sum = Expr::add([
            x.clone(),
            y.clone(),
            Expr::integer(3),
            Expr::pow(x.clone(), 2).expect("valid power"),
        ]);
        let product = Expr::mul([
            Expr::integer(2),
            x.clone(),
            y.clone(),
            Expr::pow(x.clone(), -1).expect("nonzero guard"),
        ]);
        let guarded_rational_pow = Expr::pow_rational(
            log_abs.clone(),
            BigRational::new(BigInt::from(2), BigInt::from(3)),
        )
        .expect("valid rational power");
        let guarded_sum = Expr::add([log_abs.clone(), Expr::arctanh(x.clone())]);
        let guarded_product = Expr::mul([
            log_abs.clone(),
            Expr::pow(x.clone(), -1).expect("nonzero guard"),
        ]);
        vec![
            Expr::integer(0),
            Expr::exact_constant(ExactConstant::Pi),
            Expr::integer(-7),
            Expr::rational(-3, 4).expect("nonzero denominator"),
            huge,
            x.clone(),
            weird_name,
            guarded_symbol,
            nested_guard,
            sum,
            product,
            Expr::pow(x.clone(), 0).expect("symbolic zero power"),
            Expr::pow(x.clone(), 3).expect("valid power"),
            Expr::pow(x.clone(), -2).expect("nonzero guard"),
            rational_pow,
            negative_rational_pow,
            Expr::apply("Sin", [x.clone()]),
            Expr::arctanh(x.clone()),
            Expr::arccoth(y.clone()),
            log_abs.clone(),
            Expr::apply("f", [log_abs]),
            inner_condition,
            guarded_power,
            guarded_rational_pow,
            guarded_sum,
            guarded_product,
        ]
    }

    fn model_with_mass(mass: &str) -> String {
        format!(
            concat!(
                "{{\"name\":\"toy\",\"particles\":[{{\"name\":\"a\",\"anti_name\":\"a\",",
                "\"pdg\":0,\"spin\":\"scalar\",\"statistics\":\"boson\",",
                "\"color\":\"singlet\",\"mass\":{},\"propagator_numerator\":",
                "{{\"kind\":\"rational\",\"num\":\"1\",\"den\":\"1\"}},",
                "\"propagator_denominator\":{{\"kind\":\"rational\",\"num\":\"1\",\"den\":\"1\"}}}}",
                "],\"vertices\":[]}}"
            ),
            mass
        )
    }

    fn assert_json_error(source: &str) {
        match Model::from_json(source) {
            Err(ModelError::Json(message)) => assert!(!message.is_empty()),
            other => panic!("expected JSON error for {source:?}, got {other:?}"),
        }
    }

    #[test]
    fn every_expression_view_and_domain_condition_roundtrips() {
        for expr in sample_expressions() {
            roundtrip_expr(&expr);
        }
    }

    #[test]
    fn model_roundtrip_is_exact_and_deterministic() {
        let masses = [
            Expr::integer(0),
            Expr::symbol("m"),
            Expr::pow_rational(
                Expr::symbol("m"),
                BigRational::new(BigInt::from(1), BigInt::from(2)),
            )
            .expect("valid rational power"),
        ];
        for mass in masses {
            let model = scalar_model(mass);
            let text = model.to_json();
            assert_eq!(text, model.to_json());
            let decoded = Model::from_json(&text)
                .unwrap_or_else(|error| panic!("decoding failed: {error}\n{text}"));
            assert_eq!(decoded, model);
            assert_eq!(decoded.to_json(), text);
        }
    }

    #[test]
    fn escaped_names_roundtrip_without_loss() {
        let name = "a\"\\\n\u{0007}\u{1f600}".to_owned();
        let model = Model::new(
            "quotes \" backslash \\ newline\n control \u{0007} emoji \u{1f600}",
            vec![Particle {
                name: name.clone(),
                anti_name: name,
                pdg: 0,
                spin: Spin::Scalar,
                statistics: Statistics::Boson,
                color: ColorRepresentation::Singlet,
                mass: Expr::integer(0),
                propagator_numerator: Expr::integer(1),
                propagator_denominator: Expr::integer(1),
            }],
            Vec::new(),
        )
        .expect("self-conjugate scalar is valid");
        let text = model.to_json();
        assert!(text.contains("\\\""));
        assert!(text.contains("\\\\"));
        assert!(text.contains("\\n"));
        assert!(text.contains("\\u0007"));
        assert!(text.contains('\u{1f600}'));
        let decoded = Model::from_json(&text).expect("escaped JSON decodes");
        assert_eq!(decoded, model);
        assert_eq!(decoded.to_json(), text);
    }

    #[test]
    fn strict_parser_rejects_malformed_documents() {
        let cases = [
            "",
            "   ",
            "null",
            "[]",
            "{}",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[]} +",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[],}",
            "{\"name\":\"x\",\"name\":\"y\",\"particles\":[],\"vertices\":[]}",
            "{\"name\":\"x\" \"particles\":[],\"vertices\":[]}",
            "{\"name\":\"x\",\"particles\":[],}",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[]",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[],\"extra\":0}",
            "{\"name\":\"x\",\"particles\":{},\"vertices\":[]}",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[]} // comment",
            "\u{feff}{\"name\":\"x\",\"particles\":[],\"vertices\":[]}",
            "{\"name\":\"x\\q\",\"particles\":[],\"vertices\":[]}",
            r#"{"name":"x\uD800","particles":[],"vertices":[]}"#,
            r#"{"name":"x\uDC00","particles":[],"vertices":[]}"#,
            "{\"name\":01,\"particles\":[],\"vertices\":[]}",
            "{\"name\":\"x\",\"particles\":[],\"vertices\":[]}{}",
        ];
        for source in cases {
            assert_json_error(source);
        }
    }

    #[test]
    fn schema_errors_report_the_offending_path() {
        let canonical = model_with_mass(r#"{"kind":"rational","num":"1","den":"1"}"#);
        let cases = [
            canonical.replace(
                ",\"propagator_denominator\":{\"kind\":\"rational\",\"num\":\"1\",\"den\":\"1\"}",
                "",
            ),
            canonical.replace("\"pdg\":0", "\"pdg\":1.5"),
            canonical.replace("\"spin\":\"scalar\"", "\"spin\":\"pseudoscalar\""),
            canonical.replace("\"color\":\"singlet\"", "\"color\":\"octet\""),
            canonical.replace(
                "\"mass\":{\"kind\":\"rational\",\"num\":\"1\",\"den\":\"1\"}",
                "\"mass\":{\"kind\":\"mystery\"}",
            ),
            canonical.replace("\"particles\":[", "\"particles\":[[],"),
            canonical.replace("\"vertices\":[]", "\"vertices\":[],\"extra\":1"),
        ];
        for source in cases {
            match Model::from_json(&source) {
                Err(ModelError::Json(message)) => {
                    assert!(message.contains("$."), "missing path: {message}");
                }
                other => panic!("expected JSON error, got {other:?}"),
            }
        }
    }

    #[test]
    fn equivalent_non_canonical_expressions_are_normalized() {
        let cases = [
            (
                r#"{"kind":"pow","base":{"kind":"symbol","name":"x"},"exponent":"1"}"#,
                Expr::symbol("x"),
            ),
            (
                r#"{"kind":"rational","num":"2","den":"4"}"#,
                Expr::rational(1, 2).expect("valid rational"),
            ),
            (
                r#"{"kind":"symbol","name":"x","conditions":[]}"#,
                Expr::symbol("x"),
            ),
            (
                r#"{"kind":"add","terms":[{"kind":"symbol","name":"x"},{"kind":"rational","num":"1","den":"1"}]}"#,
                Expr::add([Expr::symbol("x"), Expr::integer(1)]),
            ),
            (
                r#"{"kind":"function","name":"ArcTanh","args":[{"kind":"symbol","name":"x"}]}"#,
                Expr::arctanh(Expr::symbol("x")),
            ),
        ];
        for (mass, expected) in cases {
            let source = model_with_mass(mass);
            let model = Model::from_json(&source).unwrap_or_else(|error| panic!("{mass}: {error}"));
            assert_eq!(model.particles()[0].mass, expected, "mass {mass}");
        }
    }

    #[test]
    fn invalid_expressions_are_rejected() {
        let masses = [
            r#"{"kind":"rational","num":"1","den":"0"}"#,
            r#"{"kind":"pow","base":{"kind":"rational","num":"0","den":"1"},"exponent":"-1"}"#,
            r#"{"kind":"bogus"}"#,
            r#"{"kind":"symbol","name":"x","conditions":[{"kind":"mystery"}]}"#,
        ];
        for mass in masses {
            let source = model_with_mass(mass);
            match Model::from_json(&source) {
                Err(ModelError::Json(message)) => {
                    assert!(message.contains("$."), "missing path: {message}");
                }
                other => panic!("expected rejection for {mass}, got {other:?}"),
            }
        }
    }

    #[test]
    fn explicit_canonical_conditions_are_accepted() {
        let mass = concat!(
            "{\"kind\":\"symbol\",\"name\":\"x\",\"conditions\":[",
            "{\"kind\":\"non_zero\",\"expr\":{\"kind\":\"symbol\",\"name\":\"y\"}}]}"
        );
        let source = model_with_mass(mass);
        let model = Model::from_json(&source).expect("canonical guarded expression decodes");
        assert_eq!(
            model.particles()[0].mass,
            Expr::symbol("x").with_domain_condition(DomainCondition::NonZero(Expr::symbol("y")))
        );
    }
}
