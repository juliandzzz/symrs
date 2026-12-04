use super::*;
use symrs_core::Expr;

fn polynomial(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}

fn radicand(variable: &Symbol, a: i64, b: i64, c: i64) -> Polynomial {
    let x = Expr::symbol(variable.name());
    polynomial(Expr::add([
        Expr::mul([Expr::integer(a), Expr::pow(x.clone(), 2).unwrap()]),
        Expr::mul([Expr::integer(b), x]),
        Expr::integer(c),
    ]))
}

fn at(value: &RationalFunction, variable: &Symbol, point: i64) -> BigRational {
    value
        .evaluate(&HashMap::from([(
            variable.clone(),
            BigRational::from_integer(point.into()),
        )]))
        .unwrap()
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

#[test]
fn supplied_point_checks_curve_and_selects_signed_ordinate() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let q = radicand(&x, 2, 0, 2);
    assert_eq!(
        QuadraticRationalization::discover(&q, &x, &t),
        Err(RationalizationError::NoDiscoveredPoint)
    );
    for ordinate in [-2, 2] {
        let chart = QuadraticRationalization::from_point(
            &q,
            &x,
            &t,
            &RationalPoint::new(integer(1), integer(ordinate)),
        )
        .unwrap();
        assert_eq!(at(chart.variable_map(), &t, ordinate / 2), ratio(1, 1));
        assert_eq!(at(chart.root_map(), &t, ordinate / 2), ratio(ordinate, 1));
        assert_eq!(at(chart.jacobian(), &t, 0), ratio(ordinate, 1));
        assert_eq!(
            chart.pullback(chart.radicand()).unwrap(),
            chart.root_map().pow(2).unwrap()
        );
    }
    assert_eq!(
        QuadraticRationalization::from_point(
            &q,
            &x,
            &t,
            &RationalPoint::new(integer(1), integer(0))
        ),
        Err(RationalizationError::PointOffCover)
    );
}

#[test]
fn discovery_uses_branch_point_expanded_square_or_infinity() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let zero = QuadraticRationalization::discover(&radicand(&x, 2, 3, 0), &x, &t).unwrap();
    assert_eq!(at(zero.variable_map(), &t, 2), ratio(3, 2));
    assert_eq!(at(zero.root_map(), &t, 2), ratio(3, 1));

    let q = polynomial(Expr::add([
        Expr::mul([Expr::integer(2), Expr::pow(Expr::symbol("x"), 2).unwrap()]),
        Expr::symbol("x"),
        Expr::pow(Expr::add([Expr::symbol("m"), Expr::integer(-1)]), 2).unwrap(),
    ]));
    let symbolic = QuadraticRationalization::discover(&q, &x, &t).unwrap();
    let values = HashMap::from([(t.clone(), ratio(0, 1)), (Symbol::new("m"), ratio(3, 1))]);
    assert_eq!(
        symbolic.variable_map().evaluate(&values).unwrap(),
        ratio(-1, 2)
    );
    assert_eq!(symbolic.root_map().evaluate(&values).unwrap(), ratio(2, 1));

    let infinity = QuadraticRationalization::discover(&radicand(&x, 1, 0, 2), &x, &t).unwrap();
    assert_eq!(at(infinity.variable_map(), &t, 1), ratio(1, 2));
    assert_eq!(at(infinity.root_map(), &t, 1), ratio(3, 2));
    assert_eq!(at(infinity.jacobian(), &t, 1), ratio(-3, 2));
}

#[test]
fn threshold_uses_a_rational_branch_point() {
    let (x, t, m) = (Symbol::new("x"), Symbol::new("t"), Symbol::new("m"));
    let first = RationalFunction::variable(m.clone())
        .add(&integer(1))
        .unwrap()
        .reciprocal()
        .unwrap();
    let chart = QuadraticRationalization::threshold(&x, &t, &first, &integer(2)).unwrap();
    let values = HashMap::from([(t.clone(), ratio(2, 1)), (m, ratio(1, 1))]);
    assert_eq!(
        chart.variable_map().evaluate(&values).unwrap(),
        ratio(5, 16)
    );
    assert_eq!(chart.root_map().evaluate(&values).unwrap(), ratio(-9, 16));
    assert_eq!(chart.jacobian().evaluate(&values).unwrap(), ratio(-9, 32));
    assert_eq!(
        chart.pullback(chart.radicand()).unwrap(),
        chart.root_map().pow(2).unwrap()
    );
    assert_eq!(
        QuadraticRationalization::threshold(&x, &t, &first, &first),
        Err(RationalizationError::SingularQuadratic)
    );
}

#[test]
fn positive_half_line_requires_scoped_sign_conditions() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let ordinary = QuadraticRationalization::positive_half_line(&radicand(&x, 1, -1, 1), &x, &t)
        .unwrap()
        .unwrap();
    assert_eq!(at(ordinary.variable_map(), &t, 0), ratio(0, 1));
    assert_eq!(at(ordinary.root_map(), &t, 0), ratio(1, 1));
    assert_eq!(at(ordinary.variable_map(), &t, 1), ratio(8, 5));
    assert_eq!(at(ordinary.root_map(), &t, 1), ratio(7, 5));
    assert_eq!(at(ordinary.jacobian(), &t, 1), ratio(28, 25));
    let threshold = QuadraticRationalization::positive_half_line(&radicand(&x, 4, 6, 0), &x, &t)
        .unwrap()
        .unwrap();
    assert_eq!(at(threshold.variable_map(), &t, 0), ratio(0, 1));
    assert_eq!(at(threshold.root_map(), &t, 0), ratio(0, 1));
    assert_eq!(at(threshold.variable_map(), &t, 1), ratio(6, 5));
    assert_eq!(at(threshold.root_map(), &t, 1), ratio(18, 5));
    assert_eq!(at(threshold.jacobian(), &t, 1), ratio(36, 25));
    for (a, b, c) in [
        (1, -2, 1),
        (1, -3, 1),
        (1, 0, 0),
        (1, -1, 0),
        (2, 1, 1),
        (1, 1, 2),
    ] {
        assert_eq!(
            QuadraticRationalization::positive_half_line(&radicand(&x, a, b, c), &x, &t),
            Ok(None)
        );
    }
}

#[test]
fn discriminant_and_contour_probe_leave_other_degrees_unresolved() {
    let (x, y, t) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("t"));
    let source = polynomial(Expr::add([
        Expr::pow(Expr::symbol("x"), 2).unwrap(),
        Expr::mul([Expr::symbol("x"), Expr::symbol("y")]),
        Expr::integer(-2),
    ]));
    let discriminant = quadratic_discriminant(&source, &x).unwrap().unwrap();
    assert_eq!(discriminant, radicand(&y, 1, 0, 8));
    assert_eq!(quadratic_discriminant(&source, &y), Ok(None));
    assert_eq!(
        QuadraticRationalization::positive_half_line(&source, &y, &t),
        Ok(None)
    );
    let cubic = polynomial(Expr::pow(Expr::symbol("x"), 3).unwrap());
    assert_eq!(quadratic_discriminant(&cubic, &x), Ok(None));
    assert_eq!(
        QuadraticRationalization::positive_half_line(&cubic, &x, &t),
        Ok(None)
    );
}

#[test]
fn exhausted_square_test_is_not_a_proof_of_no_point() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let source = polynomial(Expr::add([
        Expr::mul([Expr::integer(2), Expr::pow(Expr::symbol("x"), 2).unwrap()]),
        Expr::symbol("x"),
        Expr::pow(Expr::symbol("w"), 100).unwrap(),
        Expr::integer(1),
    ]));
    assert!(matches!(
        QuadraticRationalization::discover(&source, &x, &t),
        Err(RationalizationError::SquareTestLimit(_))
    ));
}

#[test]
fn untrusted_polynomials_and_colliding_parameters_fail_closed() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let q = radicand(&x, 1, 0, 2);
    let malformed = Polynomial {
        variables: vec![x.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([])), ratio(1, 1))]),
    };
    assert_eq!(
        QuadraticRationalization::discover(&malformed, &x, &t),
        Err(RationalizationError::MalformedPolynomial)
    );
    assert_eq!(
        QuadraticRationalization::discover(&q, &x, &x),
        Err(RationalizationError::ParameterCollision(x.clone()))
    );
    assert_eq!(
        QuadraticRationalization::discover(&radicand(&x, 1, 2, 1), &x, &t),
        Err(RationalizationError::SingularQuadratic)
    );
    let dependent = RationalPoint::new(
        RationalFunction::variable(x.clone()),
        RationalFunction::zero(),
    );
    assert_eq!(
        QuadraticRationalization::from_point(&q, &x, &t, &dependent),
        Err(RationalizationError::CoordinateDependsOnVariable(x.clone()))
    );
    let invalid = RationalPoint::new(
        RationalFunction::from_rational(BigRational::new_raw(1.into(), 0.into())),
        RationalFunction::zero(),
    );
    assert_eq!(
        QuadraticRationalization::from_point(&q, &x, &t, &invalid),
        Err(RationalizationError::MalformedPolynomial)
    );
    let chart = QuadraticRationalization::discover(&q, &x, &t).unwrap();
    assert_eq!(
        chart.pullback(&RationalFunction::variable(t.clone())),
        Err(RationalizationError::ParameterCollision(t))
    );
}
