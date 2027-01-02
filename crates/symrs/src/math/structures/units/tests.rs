use super::*;
use crate::{DomainCondition, Expr, pi};

fn unit(symbol: &str, dimension: Dimension, numerator: i64, denominator: i64) -> Unit {
    Unit::new(symbol, dimension, numerator, denominator).expect("test unit should be valid")
}

fn length_unit(symbol: &str, numerator: i64, denominator: i64) -> Unit {
    unit(
        symbol,
        Dimension::base(BaseDimension::Length),
        numerator,
        denominator,
    )
}

#[test]
fn dimensions_use_exact_seven_component_integer_vectors() {
    let length = Dimension::base(BaseDimension::Length);
    let time = Dimension::base(BaseDimension::Time);
    let velocity = length.checked_sub(time).expect("small exponents fit");

    assert_eq!(velocity.exponents(), [1, 0, -1, 0, 0, 0, 0]);
    assert_eq!(velocity.exponent(BaseDimension::Length), 1);
    assert_eq!(velocity.exponent(BaseDimension::Time), -1);
    assert_eq!(
        Dimension::dimensionless().exponents(),
        [0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(Dimension::new([1, 0, -1, 0, 0, 0, 0]), velocity);
}

#[test]
fn exact_conversion_roundtrips_and_rejects_incompatible_dimensions() {
    let meter = length_unit("m", 1, 1);
    let kilometer = length_unit("km", 1_000, 1);
    let centimeter = length_unit("cm", 1, 100);
    let seconds = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
    let distance = Quantity::from_unit(
        Expr::rational(7, 3).expect("nonzero denominator"),
        &kilometer,
    );

    assert_eq!(
        distance.in_unit(&meter),
        Ok(Expr::rational(7_000, 3).expect("nonzero denominator"))
    );
    let metres = distance.in_unit(&meter).expect("compatible dimensions");
    let roundtrip = Quantity::from_unit(metres, &meter);
    assert_eq!(
        roundtrip.in_unit(&kilometer),
        Ok(Expr::rational(7, 3).expect("nonzero denominator"))
    );
    let one_and_a_half_metres =
        Quantity::from_unit(Expr::rational(3, 2).expect("nonzero denominator"), &meter);
    assert_eq!(
        one_and_a_half_metres.in_unit(&centimeter),
        Ok(Expr::integer(150))
    );
    assert!(matches!(
        distance.in_unit(&seconds),
        Err(UnitError::IncompatibleDimensions { .. })
    ));
}

#[test]
fn mixed_units_add_and_subtract_in_canonical_si() {
    let meter = length_unit("m", 1, 1);
    let kilometer = length_unit("km", 1_000, 1);
    let one_kilometer = Quantity::from_unit(Expr::integer(1), &kilometer);
    let five_hundred_metres = Quantity::from_unit(Expr::integer(500), &meter);

    let sum = one_kilometer
        .add(&five_hundred_metres)
        .expect("both quantities have length dimension");
    let difference = one_kilometer
        .subtract(&five_hundred_metres)
        .expect("both quantities have length dimension");

    assert_eq!(
        sum.in_unit(&kilometer),
        Ok(Expr::rational(3, 2).expect("nonzero denominator"))
    );
    assert_eq!(difference.in_unit(&meter), Ok(Expr::integer(500)));
}

#[test]
fn multiplication_division_and_integer_powers_transform_dimensions() {
    let meter = length_unit("m", 1, 1);
    let second = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
    let one_meter = Quantity::from_unit(Expr::integer(1), &meter);
    let two_seconds = Quantity::from_unit(Expr::integer(2), &second);
    let speed = one_meter
        .divide(&two_seconds)
        .expect("denominator is nonzero");
    let speed_unit = unit(
        "m/s",
        Dimension::base(BaseDimension::Length)
            .checked_sub(Dimension::base(BaseDimension::Time))
            .expect("small exponents fit"),
        1,
        1,
    );

    assert_eq!(speed.dimension(), speed_unit.dimension());
    assert_eq!(
        speed.in_unit(&speed_unit),
        Ok(Expr::rational(1, 2).expect("nonzero denominator"))
    );
    assert_eq!(
        one_meter
            .multiply(&one_meter)
            .expect("small dimensions fit")
            .dimension()
            .exponents(),
        [2, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        one_meter
            .pow_integer(-2)
            .expect("small dimensions fit")
            .dimension()
            .exponents(),
        [-2, 0, 0, 0, 0, 0, 0]
    );
}

#[test]
fn invalid_sums_and_dimensionless_functions_are_typed() {
    let meter = length_unit("m", 1, 1);
    let second = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
    let distance = Quantity::from_unit(Expr::integer(1), &meter);
    let duration = Quantity::from_unit(Expr::integer(1), &second);
    let dimensionless = Quantity::from_si(Expr::symbol("x"), Dimension::dimensionless());

    assert!(matches!(
        distance.add(&duration),
        Err(UnitError::IncompatibleDimensions { .. })
    ));
    assert!(matches!(
        distance.sin(),
        Err(UnitError::IncompatibleDimensions { .. })
    ));
    assert_eq!(
        dimensionless
            .sin()
            .expect("dimensionless argument")
            .dimension(),
        Dimension::dimensionless()
    );
    assert_eq!(
        dimensionless
            .cos()
            .expect("dimensionless argument")
            .dimension(),
        Dimension::dimensionless()
    );
    assert_eq!(
        dimensionless
            .exp()
            .expect("dimensionless argument")
            .dimension(),
        Dimension::dimensionless()
    );
}

#[test]
fn unit_scales_and_exponent_arithmetic_reject_invalid_values_exactly() {
    let length = Dimension::base(BaseDimension::Length);
    assert_eq!(
        Unit::new("zero", length, 0, 1),
        Err(UnitError::InvalidScale)
    );
    assert_eq!(
        Unit::new("negative", length, -1, 1),
        Err(UnitError::InvalidScale)
    );
    assert_eq!(
        Unit::new("zero-denominator", length, 1, 0),
        Err(UnitError::InvalidScale)
    );
    let maximal = Dimension::new([i32::MAX, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        maximal.checked_add(length),
        Err(DimensionError::ExponentOverflow)
    );
    assert_eq!(
        Dimension::new([i32::MIN, 0, 0, 0, 0, 0, 0]).checked_scale(-1),
        Err(DimensionError::ExponentOverflow)
    );
}

#[test]
fn division_preserves_symbolic_nonzero_conditions() {
    let dimensionless = Dimension::dimensionless();
    let numerator = Quantity::from_si(Expr::integer(1), dimensionless);
    let denominator = Quantity::from_si(Expr::symbol("x"), dimensionless);

    let quotient = numerator
        .divide(&denominator)
        .expect("symbolic division is represented with a guard");
    assert!(
        quotient
            .si_value()
            .domain_conditions()
            .contains(&DomainCondition::NonZero(Expr::symbol("x")))
    );
}

const L: Dimension = Dimension::base(BaseDimension::Length);
const T: Dimension = Dimension::base(BaseDimension::Time);
const ONE: Dimension = Dimension::dimensionless();

fn q(p: i64, d: i64) -> BigRational {
    BigRational::new(p.into(), d.into())
}

#[test]
fn fractional_and_named_powers_are_canonical_and_do_not_alias_si() {
    let info = Dimension::custom("Information");
    let name = Dimension::custom("Length");
    assert_ne!(name, L);
    let root = info.checked_add(L).unwrap().checked_pow(&q(2, 3)).unwrap();
    assert_eq!(root.exponent(BaseDimension::Time), 0);
    assert_eq!(root.custom_exponents()["Information"], q(2, 3));
    assert_eq!(root.rational_exponents()[0], q(2, 3));
    assert_eq!(root.checked_pow(&q(3, 2)).unwrap().checked_sub(info), Ok(L));
    assert_eq!(root.checked_sub(root), Ok(ONE));
    assert_eq!(root.checked_pow(&q(0, 1)), Ok(ONE));
    let quantity = Quantity::from_si(Expr::integer(9), L.checked_scale(2).unwrap());
    assert_eq!(
        quantity.pow_rational(q(1, 2)).unwrap(),
        Quantity::from_si(Expr::integer(3), L)
    );
}

#[test]
fn degrees_are_exact_symbolic_radians_and_require_a_positive_scale() {
    let degree = Unit::from_expr(
        "deg",
        ONE,
        Expr::mul([pi(), Expr::rational(1, 180).unwrap()]),
    )
    .unwrap();
    let half_turn = Quantity::from_unit(Expr::integer(180), &degree);
    assert_eq!(half_turn.si_value(), &pi());
    assert_eq!(
        half_turn.in_unit(&degree).unwrap().without_conditions(),
        Expr::integer(180)
    );
    assert_eq!(
        Unit::from_expr("bad", ONE, Expr::mul([Expr::integer(-1), pi()])),
        Err(UnitError::InvalidScale)
    );
    assert_eq!(
        Unit::from_expr("unknown", ONE, Expr::symbol("u")),
        Err(UnitError::InvalidScale)
    );
}

#[test]
fn unify_across_sums_rational_powers_and_equations() {
    let mut env = DimensionEnv::new();
    env.insert("t", T);
    env.insert("x", L);
    let [a, b, x, t] = ["a", "b", "x", "t"].map(Expr::symbol);
    let left = Expr::add([
        Expr::mul([a, Expr::pow(t, 2).unwrap()]),
        Expr::pow_rational(b, q(1, 2)).unwrap(),
    ]);
    let result = check_equation(&left, &x, &env).unwrap();
    assert_eq!(result.resolved(), Ok(L));
    assert_eq!(
        result.inferred["a"].resolved(),
        Some(Dimension::new([1, 0, -2, 0, 0, 0, 0]))
    );
    assert_eq!(
        result.inferred["b"].resolved(),
        Some(L.checked_scale(2).unwrap())
    );
    assert_eq!(
        check_equation(&x, &Expr::integer(0), &env)
            .unwrap()
            .resolved(),
        Ok(L)
    );
    assert_eq!(
        infer_dimension(&Expr::apply("Eq", [left, x]), &env)
            .unwrap()
            .resolved(),
        Ok(ONE)
    );
    assert!(env.get("a").is_none());
}

#[test]
fn free_parameters_and_explicit_aliases_are_not_dimensionless_defaults() {
    let mut env = DimensionEnv::new();
    env.insert_unknown("a", "u");
    env.insert_unknown("b", "u");
    env.insert("x", L);
    let [a, b, c, x] = ["a", "b", "c", "x"].map(Expr::symbol);
    let free = infer_dimension(&Expr::add([a, b]), &env).unwrap();
    assert_eq!(free.resolved(), Err(AnalysisError::Underdetermined));
    assert_eq!(free.dimension.parameters["u"], q(1, 1));
    let result = check_equation(&Expr::mul([Expr::symbol("a"), c]), &x, &env).unwrap();
    assert_eq!(result.inferred["c"].constant, L);
    assert_eq!(result.inferred["c"].parameters["u"], q(-1, 1));
}

#[test]
fn transcendental_diagnostics_point_to_the_innermost_invalid_operand() {
    let mut env = DimensionEnv::new();
    env.insert("x", L);
    env.insert("t", T);
    let bad = Expr::mul([Expr::symbol("x"), Expr::symbol("t")]);
    for head in ["sin", "Cos", "log", "exp", "ArcTan", "sinh"] {
        let tree = Expr::apply("sqrt", [Expr::apply(head, [bad.clone()])]);
        let Err(AnalysisError::Mismatch(details)) = infer_dimension(&tree, &env) else {
            panic!("accepted {tree}")
        };
        assert_eq!(details.expression, bad);
        assert_eq!(details.expected.resolved(), Some(ONE));
        assert_eq!(details.actual.resolved(), Some(L.checked_add(T).unwrap()));
    }
    let phase = Expr::mul([Expr::symbol("w"), Expr::symbol("t")]);
    let result = infer_dimension(&Expr::apply("sin", [phase]), &env).unwrap();
    assert_eq!(
        result.inferred["w"].resolved(),
        Some(T.checked_scale(-1).unwrap())
    );
}

#[test]
fn derivative_conventions_definite_integrals_and_roots() {
    let mut env = DimensionEnv::new();
    env.insert("v", L.checked_sub(T).unwrap());
    env.insert("t", T);
    env.insert("x", L);
    let [v, t, x] = ["v", "t", "x"].map(Expr::symbol);
    for args in [
        [Expr::integer(2), x.clone(), t.clone()],
        [x.clone(), t.clone(), Expr::integer(2)],
    ] {
        let d = infer_dimension(&Expr::apply("Derivative", args), &env).unwrap();
        assert_eq!(d.resolved(), Ok(Dimension::new([1, 0, -2, 0, 0, 0, 0])));
    }
    let integral = Expr::apply(
        "Integral",
        [v.clone(), t.clone(), Expr::integer(0), t.clone()],
    );
    assert_eq!(infer_dimension(&integral, &env).unwrap().resolved(), Ok(L));
    let invalid = Expr::apply("Integral", [v, t, Expr::integer(0), x.clone()]);
    assert!(matches!(
        infer_dimension(&invalid, &env),
        Err(AnalysisError::Mismatch(_))
    ));
    let root = Expr::apply("Root", [x, Expr::integer(3)]);
    assert_eq!(
        infer_dimension(&root, &env).unwrap().resolved(),
        L.checked_pow(&q(1, 3)).map_err(Into::into)
    );
}

#[test]
fn shared_deep_dag_is_checked_once_per_node_and_can_be_cancelled() {
    let mut env = DimensionEnv::new();
    env.insert("x", L);
    let mut node = Expr::symbol("x");
    for n in 1usize..=2048 {
        node = Expr::apply("pair", [node.clone(), node]);
        if n.is_power_of_two() {
            let result = infer_dimension(&node, &env).unwrap();
            assert_eq!(result.dimension.parameters["pair"], q(1, 1));
        }
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let stopped = symrs_core::with_cancellation(&token, || infer_dimension(&node, &env));
    assert!(matches!(stopped, Err(AnalysisError::Cancelled(_))));
}
