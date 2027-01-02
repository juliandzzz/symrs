use num_rational::BigRational;
use symrs::io::ExprIoResource;
use symrs::{
    DomainCondition, ExactConstant, Expr, ExprIoError, FormatOptions, ParseMode, ParseOptions,
    format_expr, parse_expr, parse_expr_with, to_mathematica, to_mathml,
};

const MATHEMATICA: ParseOptions = ParseOptions::mathematica();

#[test]
fn namespaced_products_have_canonical_mathematica_spelling() {
    let expression = parse_expr_with("Cos[test`x] (test`a + test`b)^2", MATHEMATICA).unwrap();
    let sum = Expr::add([Expr::symbol("test::a"), Expr::symbol("test::b")]);
    let expected = Expr::mul([
        Expr::apply("cos", [Expr::symbol("test::x")]),
        Expr::pow(sum, 2).unwrap(),
    ]);
    assert_eq!(expression, expected);
    let output = to_mathematica(&expression);
    assert_eq!(output, "Cos[test`x]*(test`a + test`b)^2");
    assert_eq!(parse_expr_with(&output, MATHEMATICA), Ok(expected));
    assert_roundtrip("p`q`f[p`q`x, test`y]");
}

#[test]
fn parse_modes_keep_the_standard_api_unchanged() {
    let expression = parse_expr("cos(x)*y^2").unwrap();
    assert_eq!(
        parse_expr_with(
            "cos(x)*y^2",
            ParseOptions::default().with_mode(ParseMode::Standard)
        ),
        Ok(expression.clone())
    );
    assert_eq!(
        symrs::math::parse_expr_with(
            "Cos[x] y^2",
            symrs::math::ParseOptions::new().with_mode(symrs::math::ParseMode::Mathematica)
        ),
        Ok(expression)
    );
    for input in ["Cos[x]", "2 x", "1.4*^-4", "x^y", "pkg`x"] {
        assert!(parse_expr(input).is_err(), "{input}");
        assert!(parse_expr_with(input, MATHEMATICA).is_ok(), "{input}");
    }
    assert_eq!(
        symrs::math::format_expr(&Expr::integer(2), &symrs::math::FormatOptions::new()),
        "2"
    );
    assert_eq!(symrs::math::to_mathematica(&Expr::integer(2)), "2");
    assert_eq!(
        symrs::math::to_mathml(&Expr::integer(2)),
        "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mn>2</mn></math>"
    );
    assert_eq!(
        symrs::math::parse_expr_with("2", MATHEMATICA),
        Ok(Expr::integer(2))
    );
}

#[test]
fn native_and_symbolic_mathematica_heads_round_trip() {
    let x = Expr::symbol("x");
    for (external, internal) in [
        ("Cos", "cos"),
        ("Sin", "sin"),
        ("Tan", "tan"),
        ("Exp", "exp"),
        ("Log", "log"),
        ("Sqrt", "sqrt"),
        ("ArcSin", "ArcSin"),
        ("ArcCos", "ArcCos"),
        ("ArcTan", "ArcTan"),
        ("Sinh", "sinh"),
        ("Cosh", "cosh"),
        ("Tanh", "tanh"),
        ("Gamma", "Gamma"),
        ("Erf", "Erf"),
        ("Zeta", "Zeta"),
    ] {
        let input = format!("{external}[x]");
        let expression = Expr::apply(internal, [x.clone()]);
        assert_eq!(
            parse_expr_with(&input, MATHEMATICA),
            Ok(expression.clone()),
            "{input}"
        );
        assert_eq!(to_mathematica(&expression), input);
    }
    for input in [
        "f[]",
        "f[x, y]",
        "Log[2, x]",
        "ArcTan[x, y]",
        "PolyGamma[n, x]",
        "BesselJ[n, x]",
    ] {
        assert_eq!(to_mathematica(&assert_roundtrip(input)), input);
    }
    for constant in [
        ExactConstant::Pi,
        ExactConstant::EulerNumber,
        ExactConstant::ImaginaryUnit,
    ] {
        assert_eq!(
            assert_roundtrip(constant.name()),
            Expr::exact_constant(constant)
        );
    }
}

#[test]
fn mathematica_curried_derivative_round_trips_as_one_named_head() {
    let expression = Expr::apply(
        "Derivative",
        [
            Expr::symbol("n"),
            Expr::symbol("test::f"),
            Expr::symbol("x"),
        ],
    );
    assert_eq!(
        parse_expr_with("Derivative[n][test`f][x]", MATHEMATICA),
        Ok(expression.clone())
    );
    assert_eq!(to_mathematica(&expression), "Derivative[n][test`f][x]");
    assert_eq!(
        parse_expr_with("Derivative[0][test`f][x]", MATHEMATICA),
        Ok(Expr::apply("test::f", [Expr::symbol("x")]))
    );
    for input in [
        "Derivative[1, 2][f][x]",
        "Derivative[1][f, g][x]",
        "Derivative[1][f]",
        "Derivative[1][f[x]][x]",
        "Derivative[1][f][x, y]",
    ] {
        assert!(parse_expr_with(input, MATHEMATICA).is_err(), "{input}");
    }
}

#[test]
fn implicit_products_have_the_same_precedence_as_explicit_products() {
    for (implicit, explicit) in [
        ("2 x", "2*x"),
        ("2x^2", "2*x^2"),
        ("(x+1)(x-1)", "(x+1)*(x-1)"),
        ("f[x]g[y]", "f[x]*g[y]"),
        ("Cos[x] (a+b)^2", "Cos[x]*(a+b)^2"),
        ("(x + 1)2", "(x + 1)*2"),
        ("x 2", "x*2"),
        ("-2 (x-1)", "(-2)*(x-1)"),
        ("1/2 x^2", "(1/2)*x^2"),
    ] {
        assert_eq!(
            assert_roundtrip(implicit),
            assert_roundtrip(explicit),
            "{implicit}"
        );
    }
}

#[test]
fn powers_and_unary_signs_follow_mathematica_precedence() {
    assert_eq!(
        parse_expr_with("2^3^2", MATHEMATICA),
        Ok(Expr::integer(512))
    );
    assert_eq!(parse_expr_with("-2^2", MATHEMATICA), Ok(Expr::integer(-4)));
    assert_eq!(parse_expr_with("(-2)^2", MATHEMATICA), Ok(Expr::integer(4)));
    assert_eq!(
        parse_expr_with("2^-3", MATHEMATICA),
        Expr::rational(1, 8).map_err(Into::into)
    );
    assert_eq!(
        parse_expr_with("x^2^3", MATHEMATICA),
        parse_expr_with("x^8", MATHEMATICA)
    );
    for input in [
        "(x^y)^z",
        "x^y^z",
        "x^(y+z)",
        "(2/3)^x",
        "(-2)^x",
        "x^-y^z",
        "x^(1/2)",
        "(-2)^(1/2)",
        "-x^-2",
        "x/y",
        "1/(x + 1)",
    ] {
        assert_roundtrip(input);
    }
    assert_ne!(
        parse_expr_with("(x^y)^z", MATHEMATICA),
        parse_expr_with("x^y^z", MATHEMATICA)
    );
}

#[test]
fn decimal_and_scientific_notation_preserve_exact_values() {
    for (input, numerator, denominator) in [
        ("1.4*^-4", 7, 50_000),
        ("1.4e-4", 7, 50_000),
        ("1.4E-4", 7, 50_000),
        ("+.5", 1, 2),
        ("-.125", -1, 8),
        ("1.", 1, 1),
        ("12.5*^+2", 1250, 1),
        ("2/4", 1, 2),
        ("2/3/4", 1, 6),
        ("1/-2", -1, 2),
        ("1.25/2.5", 1, 2),
    ] {
        assert_eq!(
            assert_roundtrip(input),
            Expr::rational(numerator, denominator).unwrap(),
            "{input}"
        );
    }
    assert_eq!(
        parse_expr_with("2 E + I", MATHEMATICA),
        parse_expr_with("2*E + I", MATHEMATICA)
    );
}

#[test]
fn default_parser_options_limit_untrusted_input_in_both_grammars() {
    for options in [ParseOptions::default(), MATHEMATICA] {
        assert!(matches!(
            parse_expr_with("2^65", options),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::NumericPowerExponent,
                limit: 64,
            })
        ));
    }
}

#[test]
fn invalid_mathematica_input_is_bounded_and_rejected() {
    for input in [
        "", "Cos[", "f[x,]", "f[,x]", "f[x,,y]", "f[x)", "f[x] ]", "x^", "(x+1", "test`",
        "test``x", "1.2.3", "1*^-", "x + +", "1/0",
    ] {
        assert!(parse_expr_with(input, MATHEMATICA).is_err(), "{input}");
    }
    assert!(matches!(
        parse_expr_with("1e9223372036854775807", MATHEMATICA),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::IntegerDigits,
            ..
        })
    ));
    assert!(matches!(
        parse_expr_with("2^10000000", MATHEMATICA),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::NumericPowerExponent,
            ..
        })
    ));
    assert!(matches!(
        parse_expr_with("4^(10000001/2)", MATHEMATICA),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::NumericPowerExponent,
            ..
        })
    ));
    let deep_power = "x^".repeat(300) + "x";
    assert!(matches!(
        parse_expr_with(&deep_power, MATHEMATICA),
        Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::Depth,
            ..
        })
    ));
}

#[test]
fn cas_extensions_preserve_nonnative_names_and_explicit_restrictions() {
    let x = Expr::symbol("test::x");
    let expression = Expr::apply(
        "test::odd\" name",
        [
            Expr::symbol("Pi"),
            Expr::symbol("a`b"),
            Expr::apply("Sin", [x.clone()]),
            Expr::symbol("x\n\u{0}"),
        ],
    )
    .with_conditions([
        DomainCondition::NonZero(x.clone()),
        DomainCondition::predicate("test::admissible", [x]),
    ]);
    let output = to_mathematica(&expression);
    assert!(output.starts_with("CAS`Guard["), "{output}");
    assert_eq!(parse_expr_with(&output, MATHEMATICA), Ok(expression));
    let canceled = assert_roundtrip("x/x");
    assert_eq!(
        canceled.domain_conditions(),
        &[DomainCondition::NonZero(Expr::symbol("x"))]
    );
}

#[test]
fn format_options_control_namespaces_and_product_operator() {
    let expr = parse_expr_with("2 test`a`x test`f[test`y]", MATHEMATICA).unwrap();
    assert_eq!(
        format_expr(&expr, &FormatOptions::default()),
        "2*test::a::x*test::f(test::y)"
    );
    let options = FormatOptions::new()
        .show_namespaces(false)
        .multiplication_operator("·");
    assert_eq!(format_expr(&expr, &options), "2·x·f(y)");
    let options = options.show_namespaces(true).multiplication_operator(" ");
    assert_eq!(
        format_expr(&expr, &options),
        "2 test::a::x test::f(test::y)"
    );
}

#[test]
fn format_options_control_superscripts_and_digit_grouping() {
    let options = FormatOptions::new()
        .num_exp_as_superscript(true)
        .number_thousands_separator(Some('_'));
    let expr = parse_expr_with("128378127123 x^-2 y^3 z^1024", MATHEMATICA).unwrap();
    assert_eq!(
        format_expr(&expr, &options),
        "128_378_127_123*x⁻²*y³*z^1_024"
    );
    assert_eq!(
        format_expr(
            &parse_expr_with("-1234567/123456", MATHEMATICA).unwrap(),
            &options
        ),
        "-1_234_567/123_456"
    );
    assert_eq!(
        format_expr(
            &parse_expr_with("(x + y)^12", MATHEMATICA).unwrap(),
            &options
        ),
        "(x + y)¹²"
    );
    assert_eq!(
        format_expr(
            &Expr::pow_rational(Expr::symbol("x"), BigRational::new(1.into(), 2.into())).unwrap(),
            &options
        ),
        "x^(1/2)"
    );
}

#[test]
fn mathml_emits_balanced_presentation_elements_with_mathml_namespace() {
    let expr = parse_expr_with("1/2 + x*(y+1)^2 + Sqrt[z] + f[Pi, I]", MATHEMATICA).unwrap();
    let ml = to_mathml(&expr);
    assert_eq!(
        ml,
        concat!(
            "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mrow>",
            "<mfrac><mn>1</mn><mn>2</mn></mfrac><mo>+</mo>",
            "<mrow><mi>x</mi><mo>×</mo><msup><mrow><mo>(</mo><mrow>",
            "<mn>1</mn><mo>+</mo><mi>y</mi></mrow><mo>)</mo></mrow><mn>2</mn></msup></mrow>",
            "<mo>+</mo><mrow><mi>f</mi><mo>⁡</mo><mo>(</mo><mi>π</mi><mo>,</mo><mi>i</mi><mo>)</mo></mrow>",
            "<mo>+</mo><msqrt><mi>z</mi></msqrt></mrow></math>",
        )
    );
    assert!(
        to_mathml(&parse_expr_with("x/y", MATHEMATICA).unwrap())
            .contains("<mfrac><mrow><mi>x</mi></mrow><mrow><mi>y</mi></mrow></mfrac>")
    );
    assert!(
        to_mathml(&parse_expr_with("z^(1/2)", MATHEMATICA).unwrap())
            .contains("<msqrt><mi>z</mi></msqrt>")
    );
}

#[test]
fn mathml_escapes_text_and_replaces_characters_forbidden_by_xml() {
    let expr = Expr::apply("f<&>\"'", [Expr::symbol("x<&>\"'\u{0}\u{ffff}")]);
    assert_eq!(
        to_mathml(&expr),
        concat!(
            "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mrow>",
            "<mi>f&lt;&amp;&gt;&quot;&apos;</mi><mo>⁡</mo><mo>(</mo>",
            "<mi>x&lt;&amp;&gt;&quot;&apos;��</mi><mo>)</mo></mrow></math>",
        )
    );
}

#[test]
fn mixed_mathematica_precedence_and_guards_round_trip_in_nested_expressions() {
    assert_roundtrip("x^(1/2)*x^(1/3)*y");
    assert_roundtrip("z + x^(1/2)*x^(1/3)*y");
    let values = [
        "x",
        "y^-2",
        "x^(1/2)",
        "ArcTanh[x]",
        "2/3",
        "(x+y)^-1",
        "2E + I",
        "f[]",
        "x/x",
    ];
    for a in values {
        for b in values {
            for input in [
                format!("({a}) ({b})"),
                format!("({a}) - ({b})"),
                format!("({a})^({b})"),
                format!("f[({a})+({b}), {a}]"),
            ] {
                assert_roundtrip(&input);
            }
        }
    }
}

fn assert_roundtrip(input: &str) -> Expr {
    let expression =
        parse_expr_with(input, MATHEMATICA).unwrap_or_else(|error| panic!("{input}: {error}"));
    let output = to_mathematica(&expression);
    assert_eq!(
        parse_expr_with(&output, MATHEMATICA),
        Ok(expression.clone()),
        "{input} → {output}"
    );
    expression
}
