use crate::{DomainCondition, Expr, ExprError};
use num_rational::BigRational;

use super::*;

#[test]
fn pretty_parse_roundtrip_preserves_nested_values_and_guards() {
    let theta = Expr::symbol("θ");
    let inner = Expr::pow(theta.clone(), -2).expect("nonzero symbolic power");
    let nested = Expr::apply(
        "odd function",
        [
            Expr::add([Expr::rational(7, 9).expect("rational"), inner]),
            Expr::arctanh(Expr::symbol("δ")),
        ],
    )
    .with_domain_condition(DomainCondition::predicate(
        "client::admissible",
        [theta.clone()],
    ));
    let text = pretty_expr(&nested).expect("within default limits");
    let parsed = parse_expr(&text).expect("valid pretty syntax");
    assert_eq!(serialize_expr(&parsed), serialize_expr(&nested), "{text}");
    assert_eq!(parsed, nested);
    assert_eq!(
        deserialize_expr(&serialize_expr(&nested).unwrap()),
        Ok(nested)
    );
    assert!(text.contains("θ"));
    assert!(text.contains("pred(\"client::admissible\""));
}

#[test]
fn stable_versioned_fixture_preserves_power_guard_and_unicode() {
    let expression = Expr::pow(Expr::symbol("θ"), -2).expect("symbolic inverse square");
    let serialized = serialize_expr(&expression).expect("within default limits");
    assert_eq!(serialized, "symrs-expr-v1:P(S(\"θ\"){},-2){NZ(S(\"θ\"){})}");
    assert_eq!(deserialize_expr(&serialized), Ok(expression));
    assert_eq!(
        serialize_expr(&deserialize_expr(&serialized).unwrap()),
        Ok(serialized)
    );
    assert_eq!(
        serialize_expr(&Expr::apply("f", [Expr::symbol("x")])),
        Ok("symrs-expr-v1:F(\"f\",[S(\"x\"){}]){}".to_owned())
    );
}

#[test]
fn pretty_arithmetic_notation_is_deterministic_and_exact() {
    let x = Expr::symbol("x");
    let expression = Expr::add([
        Expr::rational(2, 3).expect("rational"),
        Expr::pow(x.clone(), 2).expect("positive power"),
    ]);
    let notation = pretty_expr(&expression).expect("within default limits");
    assert_eq!(notation, "2/3+x^2");
    assert_eq!(parse_expr(&notation), Ok(expression));
}

#[test]
fn rational_power_notation_and_serialization_round_trip_exactly() {
    let x = Expr::symbol("x");
    let power = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into()))
        .expect("symbolic real square root");
    let notation = pretty_expr(&power).expect("within default limits");
    assert!(notation.contains("rational_power(x,1/2)"));
    assert_eq!(parse_expr(&notation), Ok(power.clone()));

    let serialized = serialize_expr(&power).expect("within default limits");
    assert!(serialized.contains("RP("));
    assert_eq!(deserialize_expr(&serialized), Ok(power));

    let general_real_power = Expr::apply("real_power", [x.clone(), Expr::symbol("y")]);
    let general_notation = pretty_expr(&general_real_power).expect("within default limits");
    assert_eq!(general_notation, "real_power(x,y)");
    assert_eq!(parse_expr(&general_notation), Ok(general_real_power));

    let reserved_function = Expr::apply("rational_power", [x, Expr::symbol("y")]);
    let reserved_notation = pretty_expr(&reserved_function).expect("within default limits");
    assert_eq!(reserved_notation, "\"rational_power\"(x,y)");
    assert_eq!(parse_expr(&reserved_notation), Ok(reserved_function));
}

#[test]
fn lowercase_inverse_names_parse_as_active_principal_real_branches() {
    let x = Expr::symbol("x");
    let aliases = [
        ("arcsin", "ArcSin"),
        ("arccos", "ArcCos"),
        ("arctan", "ArcTan"),
        ("arccot", "ArcCot"),
        ("arcsec", "ArcSec"),
        ("arccsc", "ArcCsc"),
        ("arcsinh", "ArcSinh"),
        ("arccosh", "ArcCosh"),
        ("arctanh", "ArcTanh"),
        ("arccoth", "ArcCoth"),
        ("arcsech", "ArcSech"),
        ("arccsch", "ArcCsch"),
    ];

    for (alias, active_head) in aliases {
        let parsed = parse_expr(&format!("{alias}(x)"))
            .unwrap_or_else(|error| panic!("parse {alias}(x): {error}"));
        let expected = crate::math::rubi_function(active_head, vec![x.clone()])
            .unwrap_or_else(|error| panic!("construct {active_head}: {error}"));
        assert_eq!(parsed, expected, "{alias}");
        assert_eq!(
            parse_expr(&pretty_expr(&parsed).expect("print inverse alias")),
            Ok(parsed),
            "{alias} pretty roundtrip"
        );
    }

    assert_eq!(
        parse_expr("\"arctan\"(x)"),
        Ok(Expr::apply("arctan", [x.clone()])),
        "quoted lowercase function names stay symbolic"
    );
    assert_eq!(
        parse_expr("ArcSin(x)"),
        Ok(Expr::apply("ArcSin", [x.clone()])),
        "case-sensitive Rubi heads stay symbolic in surface syntax"
    );
    assert_eq!(
        parse_expr("arcsin(x,y)"),
        Ok(Expr::apply("arcsin", [x, Expr::symbol("y")])),
        "wrong inverse arity remains a symbolic function"
    );
}

#[test]
fn serialized_rational_power_rejects_zero_denominator() {
    assert_eq!(
        deserialize_expr("symrs-expr-v1:RP(S(\"x\"){},1,0){}"),
        Err(ExprIoError::Expression(ExprError::ZeroDenominator))
    );
}

#[test]
fn serialization_preserves_structural_distinctions() {
    let symbol = Expr::symbol("f");
    let nullary_function = Expr::apply("f", []);
    let guarded = symbol.with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
    assert_ne!(symbol, nullary_function);
    assert_ne!(symbol, guarded);
    for expression in [symbol, nullary_function, guarded] {
        let roundtrip = deserialize_expr(&serialize_expr(&expression).unwrap()).unwrap();
        assert_eq!(roundtrip, expression);
    }
}

#[test]
fn arbitrary_names_are_escaped_and_parseable() {
    let expression = Expr::apply("guard", [Expr::symbol("a\nβ")]);
    let text = pretty_expr(&expression).unwrap();
    assert_eq!(text, "\"guard\"(\"a\\nβ\")");
    assert_eq!(parse_expr(&text).unwrap(), expression);
    let serialized = serialize_expr(&expression).unwrap();
    assert_eq!(deserialize_expr(&serialized).unwrap(), expression);
}

#[test]
fn malformed_unknown_and_noncanonical_inputs_are_rejected() {
    assert!(matches!(
        parse_expr("f("),
        Err(ExprIoError::InvalidSyntax { .. })
    ));
    assert!(matches!(
        parse_expr("1/0"),
        Err(ExprIoError::Expression(ExprError::ZeroDenominator))
    ));
    assert_eq!(
        deserialize_expr("symrs-expr-v2:S(\"x\"){}"),
        Err(ExprIoError::UnsupportedVersion)
    );
    assert_eq!(
        deserialize_expr("symrs-expr-v1: S(\"x\"){}"),
        Err(ExprIoError::NonCanonicalSerialization)
    );
    assert_eq!(
        deserialize_expr("symrs-expr-v1:A[S(\"x\"){},S(\"x\"){}]{}"),
        Err(ExprIoError::NonCanonicalSerialization)
    );
}

#[test]
fn untrusted_input_limits_cover_bytes_depth_nodes_strings_and_integers() {
    let defaults = ExprIoLimits::default();
    let serialized = serialize_expr(&Expr::apply("f", [Expr::symbol("x")])).unwrap();
    let limits = ExprIoLimits {
        max_bytes: 3,
        ..defaults
    };
    assert_eq!(
        parse_expr_with_limits("long", limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::InputBytes,
            limit: 3
        })
    );
    assert!(matches!(
        deserialize_expr_with_limits(&serialized, limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::InputBytes,
            ..
        })
    ));
    let limits = ExprIoLimits {
        max_depth: 2,
        ..defaults
    };
    assert!(matches!(
        parse_expr_with_limits("(((x)))", limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::Depth,
            ..
        })
    ));
    let limits = ExprIoLimits {
        max_depth: 1,
        ..defaults
    };
    assert!(matches!(
        deserialize_expr_with_limits(&serialized, limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::Depth,
            ..
        })
    ));
    let limits = ExprIoLimits {
        max_nodes: 1,
        ..defaults
    };
    assert!(matches!(
        parse_expr_with_limits("f(x)", limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::Nodes,
            ..
        })
    ));
    assert!(matches!(
        deserialize_expr_with_limits(&serialized, limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::Nodes,
            ..
        })
    ));
    let limits = ExprIoLimits {
        max_string_bytes: 2,
        ..defaults
    };
    assert!(matches!(
        parse_expr_with_limits("\"long name\"", limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::StringBytes,
            ..
        })
    ));
    let limits = ExprIoLimits {
        max_integer_digits: 2,
        ..defaults
    };
    assert!(matches!(
        parse_expr_with_limits("123", limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::IntegerDigits,
            ..
        })
    ));
}

#[test]
fn numeric_power_and_printed_output_limits_are_checked() {
    assert!(matches!(
        parse_expr("2^65"),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::NumericPowerExponent,
            ..
        })
    ));
    let expression = Expr::apply("function_with_a_long_name", [Expr::symbol("x")]);
    let limits = ExprIoLimits {
        max_bytes: 5,
        ..ExprIoLimits::default()
    };
    assert!(matches!(
        pretty_expr_with_limits(&expression, limits),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::OutputBytes,
            ..
        })
    ));
}

#[test]
fn mathematica_mode_preserves_opaque_and_real_power_nodes() {
    let negative = Expr::integer(-2);
    let third = BigRational::new(1.into(), 3.into());
    let real = Expr::pow_rational(negative.clone(), third).unwrap();
    assert_eq!(parse_mathematica(&to_mathematica(&real)), Ok(real));
    let half = Expr::rational(1, 2).unwrap();
    let opaque = Expr::apply("Power", [negative, half]);
    assert_eq!(parse_mathematica("(-2)^(1/2)"), Ok(opaque.clone()));
    assert_eq!(parse_mathematica(&to_mathematica(&opaque)), Ok(opaque));
}

#[test]
fn mathematica_rubi_special_heads_round_trip_without_evaluation() {
    let symbols = ["a", "b", "c", "d", "e", "f"];
    for (head, arity) in [
        ("ProductLog", 1),
        ("ProductLog", 2),
        ("AppellF1", 6),
        ("ExpIntegralE", 2),
        ("Hypergeometric2F1", 4),
        ("EllipticF", 2),
        ("EllipticE", 1),
        ("EllipticE", 2),
        ("EllipticPi", 2),
        ("EllipticPi", 3),
        ("PolyLog", 2),
        ("SinIntegral", 1),
        ("CosIntegral", 1),
        ("SinhIntegral", 1),
        ("CoshIntegral", 1),
        ("ExpIntegralEi", 1),
        ("LogIntegral", 1),
        ("FresnelS", 1),
        ("FresnelC", 1),
        ("Erf", 1),
        ("Erf", 2),
        ("Erfi", 1),
        ("Gamma", 1),
        ("Gamma", 2),
        ("Gamma", 3),
        ("LogGamma", 1),
        ("PolyGamma", 1),
        ("PolyGamma", 2),
        ("Zeta", 1),
        ("Zeta", 2),
    ] {
        let names = &symbols[..arity];
        let internal = match (head, arity) {
            ("EllipticF", 2) => "symrs::math::EllipticFParameter",
            ("EllipticE", 2) => "symrs::math::EllipticEParameter",
            ("EllipticPi", 3) => "symrs::math::EllipticPiParameter",
            _ => head,
        };
        let expression = Expr::apply(internal, names.iter().copied().map(Expr::symbol));
        let input = format!("{head}[{}]", names.join(", "));

        assert_eq!(parse_mathematica(&input), Ok(expression.clone()), "{input}");
        assert_eq!(to_mathematica(&expression), input);
    }
}

#[test]
fn mathematica_inverse_aliases_normalize_only_application_heads_at_known_arities() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    for (alias, head) in [
        ("arccot", "ArcCot"),
        ("arcsec", "ArcSec"),
        ("arccsc", "ArcCsc"),
        ("arccoth", "ArcCoth"),
        ("arcsech", "ArcSech"),
        ("arccsch", "ArcCsch"),
    ] {
        let canonical = Expr::apply(head, [x.clone()]);
        let opaque = Expr::apply(alias, [x.clone()]);
        let unknown_arity = Expr::apply(alias, [x.clone(), y.clone()]);
        let alias_text = format!("{alias}[x]");
        let canonical_text = format!("{head}[x]");
        let opaque_text = format!(r#"CAS`Apply["{alias}", x]"#);
        let unknown_arity_text = format!("{alias}[x, y]");

        assert_eq!(parse_mathematica(&alias_text), Ok(canonical.clone()));
        assert_eq!(to_mathematica(&canonical), canonical_text);
        assert_eq!(parse_mathematica(&opaque_text), Ok(opaque.clone()));
        assert_eq!(to_mathematica(&opaque), opaque_text);
        assert_eq!(
            parse_mathematica(&unknown_arity_text),
            Ok(unknown_arity.clone())
        );
        assert_eq!(to_mathematica(&unknown_arity), unknown_arity_text);
        assert_eq!(parse_mathematica(alias), Ok(Expr::symbol(alias)));
    }
}
