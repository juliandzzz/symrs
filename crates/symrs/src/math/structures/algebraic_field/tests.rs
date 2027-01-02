use super::*;
use crate::{CancellationToken, ExactConstant, with_cancellation};
use num_rational::BigRational;

fn sqrt(n: i64) -> Expr {
    Expr::pow_rational(Expr::integer(n), BigRational::new(1.into(), 2.into())).unwrap()
}

fn scalar(e: &Expr) -> AlgebraicScalar {
    AlgebraicScalar::from_expr(e).unwrap()
}

#[test]
fn compositum_inverse_descends_and_coordinates_round_trip() {
    let a = scalar(&sqrt(2));
    let b = scalar(&sqrt(3));
    let sum = a.add(&b).unwrap();
    let inverse = sum.reciprocal().unwrap();
    assert!(sum.mul(&inverse).unwrap().is_one());
    assert!(inverse.sub(&b.sub(&a).unwrap()).unwrap().is_zero());
    assert!(sum.div(&sum).unwrap().is_one());
    let field = AlgebraicScalarField::common_extension([&a, &b]).unwrap();
    assert_eq!(field.degree(), 4);
    let coords = field.coordinates(&sum).unwrap();
    assert_eq!(coords.len(), 4);
    assert!(
        field
            .from_coordinates(coords)
            .unwrap()
            .sub(&sum)
            .unwrap()
            .is_zero()
    );
    assert!(matches!(
        field.from_coordinates(vec![]),
        Err(Error::CoordinateCount { .. })
    ));
    assert!(scalar(&sum.to_expr().unwrap()).sub(&sum).unwrap().is_zero());
}

#[test]
fn division_with_parameters_and_dependent_extensions() {
    let x = Expr::symbol("x");
    let scalar_x = scalar(&(&x + sqrt(3)));
    let product = scalar_x.mul(&scalar_x.reciprocal().unwrap()).unwrap();
    assert!(product.is_one());
    assert_eq!(product.coordinates().len(), 1);
    assert!(product.field().is_none());
    assert!(
        scalar(&sqrt(12))
            .sub(&scalar(&(2 * sqrt(3))))
            .unwrap()
            .is_zero()
    );
    let nested = Expr::pow_rational(2 + sqrt(3), BigRational::new(1.into(), 2.into())).unwrap();
    let nested = scalar(&nested);
    assert!(
        nested
            .mul(&nested)
            .unwrap()
            .sub(&scalar(&(2 + sqrt(3))))
            .unwrap()
            .is_zero()
    );
    assert!(scalar(&Expr::integer(0)).reciprocal().is_err());
    assert!(AlgebraicScalar::from_expr(&Expr::apply("sqrt", [x])).is_err());
}

#[test]
fn root_binders_and_imaginary_unit_are_not_free_parameters() {
    let t = Expr::symbol("t");
    let polynomial = Expr::pow(t.clone(), 3).unwrap() + &t - 1;
    let alpha = scalar(&Expr::apply("Root", [polynomial, Expr::integer(0)]));
    assert!(alpha.symbols().next().is_none());
    assert!(
        alpha
            .clone()
            .pow(&3.into())
            .unwrap()
            .add(&alpha)
            .unwrap()
            .is_one()
    );
    let shifted = alpha
        .add(&scalar(&t))
        .unwrap()
        .substitute(&HashMap::from([(
            Symbol::new("t"),
            RationalFunction::one(),
        )]))
        .unwrap();
    assert!(shifted.sub(&alpha).unwrap().is_one());
    let complex = Expr::apply(
        "ComplexRoot",
        [Expr::pow(t, 2).unwrap() + 1, Expr::integer(0)],
    );
    for e in [complex, Expr::exact_constant(ExactConstant::ImaginaryUnit)] {
        let z = scalar(&e);
        assert!(z.mul(&z).unwrap().neg().is_one());
    }
}

#[test]
fn cancellation_is_distinct_from_unsupported_input() {
    let token = CancellationToken::new();
    token.cancel();
    let result = with_cancellation(&token, || AlgebraicScalar::from_expr(&sqrt(2)));
    assert!(matches!(
        result,
        Err(crate::math::AlgebraicScalarImportError::Cancelled(_))
    ));
}

#[test]
fn composita_in_multiple_independent_quadratic_extensions() {
    let mut sum = scalar(&Expr::integer(0));
    for (n, degree) in [(2, 2), (3, 4), (5, 8)] {
        let next = scalar(&sqrt(n));
        let timer = std::time::Instant::now();
        sum = sum.add(&next).unwrap();
        let product = sum.mul(&sum.reciprocal().unwrap()).unwrap();
        eprintln!("field degree {degree}: {:?}", timer.elapsed());
        assert_eq!(sum.coordinates().len(), degree);
        assert!(product.is_one());
    }
}

fn root(base: Expr, degree: i64) -> Expr {
    Expr::pow_rational(base, BigRational::new(1.into(), degree.into())).unwrap()
}

fn power(base: &Expr, degree: i64) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn assert_minpoly(value: &Expr, expected: Expr) -> Expr {
    let actual = expr_minimal_polynomial(value, &Symbol::new("t")).unwrap();
    assert_eq!(
        crate::Polynomial::from_expr(&actual).unwrap(),
        crate::Polynomial::from_expr(&expected).unwrap(),
        "input: {value}, polynomial: {actual}"
    );
    actual
}

#[test]
fn minimal_polynomial_real_branches_and_exact_annihilation() {
    let t = Expr::symbol("t");
    let u = power(&t, 2);
    let v = power(&t, 3);
    let fourth = power(&t, 4);
    let cases = [
        (sqrt(2) + sqrt(3), &fourth - 10 * &u + 1),
        (root(2 + sqrt(3), 2), &fourth - 4 * &u + 1),
        (root(3 + 2 * sqrt(2), 2), &u - 2 * &t - 1),
        (
            sqrt(2) + root(Expr::integer(2), 3),
            power(&(&v + 6 * &t - 2), 2) - 2 * power(&(3 * &u + 2), 2),
        ),
    ];
    for (value, expected) in cases {
        let polynomial = assert_minpoly(&value, expected);
        let substituted = crate::traversal::substitute_symbols(
            &polynomial,
            &HashMap::from([(Symbol::new("t"), value)]),
            |name, args| Ok(Expr::apply(name, args)),
        )
        .unwrap();
        assert!(scalar(&substituted).is_zero());
    }
}

#[test]
fn minimal_polynomial_trigonometric_and_rational_constants() {
    let t = Expr::symbol("t");
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let q = Expr::from_normalized_rational(BigRational::new(1.into(), 5.into()));
    assert_minpoly(
        &Expr::apply("cos", [&q * &pi]),
        4 * power(&t, 2) - 2 * &t - 1,
    );
    assert_minpoly(
        &Expr::apply("sin", [&q * pi]),
        16 * power(&t, 4) - 20 * power(&t, 2) + 5,
    );
    assert_minpoly(&q, 5 * t - 1);
}

#[test]
fn minimal_polynomial_preserves_independent_parameters() {
    let [t, a, b] = ["t", "a", "b"].map(Expr::symbol);
    let u = power(&t, 2);
    let square_sum = root(a.clone(), 2) + root(b.clone(), 2);
    let polynomial = assert_minpoly(
        &square_sum,
        power(&t, 4) - 2 * (&a + &b) * &u + power(&(&a - &b), 2),
    );
    let p = RationalFunction::variable(Symbol::new("p"));
    let q = RationalFunction::variable(Symbol::new("q"));
    let residual = RationalFunction::from_expr_algebraic(&polynomial)
        .unwrap()
        .substitute(&HashMap::from([
            (Symbol::new("t"), p.add(&q).unwrap()),
            (Symbol::new("a"), p.pow(2).unwrap()),
            (Symbol::new("b"), q.pow(2).unwrap()),
        ]))
        .unwrap();
    assert!(residual.is_zero());
    assert_minpoly(&(root(a.clone(), 3) + &b), power(&(&t - &b), 3) - &a);
    assert_minpoly(
        &(root(a.clone(), 3) + root(b.clone(), 2)),
        power(&(power(&t, 3) + 3 * &t * &b - &a), 2) - &b * power(&(3 * &u + &b), 2),
    );
    assert_minpoly(
        &(root(&a + 1, 2) + root(&a - 1, 2)),
        power(&t, 4) - 4 * &a * &u + 4,
    );
    assert_minpoly(&root(power(&a, -1), 2), &a * &u - 1);
    let collision = Expr::symbol("__minpoly2");
    assert_minpoly(&root(collision.clone(), 2), &u - collision);
}

#[test]
fn minimal_polynomial_reuses_roots_of_the_same_base() {
    let a = Expr::symbol("a");
    let t = Expr::symbol("t");
    let sum = root(a.clone(), 4) + Expr::apply("sqrt", [a.clone()]);
    assert_minpoly(
        &sum,
        power(&(power(&t, 2) + &a), 2) - &a * power(&(2 * &t + 1), 2),
    );
}

#[test]
fn minimal_polynomial_rejects_uncertified_branches_and_cancellation() {
    let t = Symbol::new("t");
    let a = Expr::symbol("a");
    assert!(matches!(
        expr_minimal_polynomial(&a, &Symbol::new("a")),
        Err(MinimalPolynomialError::VariableConflict(_))
    ));
    assert!(matches!(
        expr_minimal_polynomial(&Expr::apply("sin", [a.clone()]), &t),
        Err(MinimalPolynomialError::UnsupportedExpression)
    ));
    assert!(matches!(
        expr_minimal_polynomial(&Expr::apply("sqrt", [power(&a, 2)]), &t),
        Err(MinimalPolynomialError::UncertifiedBranch)
    ));
    let token = CancellationToken::new();
    token.cancel();
    let result = with_cancellation(&token, || expr_minimal_polynomial(&sqrt(2), &t));
    assert!(matches!(result, Err(MinimalPolynomialError::Cancelled(_))));
}
