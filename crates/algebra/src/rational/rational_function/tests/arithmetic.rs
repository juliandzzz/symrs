use super::support::*;
use super::*;

#[test]
fn normalizes_units_zero_and_polynomial_round_trips() {
    let x = Expr::symbol("x");
    let polynomial_expr = Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::integer(2),
    ]);
    let source_polynomial = polynomial(&polynomial_expr);
    let value = RationalFunction::from_polynomial(source_polynomial.clone());
    assert_eq!(
        value.to_polynomial().expect("polynomial denominator"),
        source_polynomial
    );
    assert_eq!(
        RationalFunction::from_expr_algebraic(&value.to_expr().expect("strict expression"))
            .expect("algebraic round trip"),
        value
    );

    let x_poly = polynomial(&x);
    let negative_x = x_poly
        .mul(&polynomial(&Expr::integer(-1)))
        .expect("scalar product");
    let ratio = RationalFunction::new(
        x_poly
            .mul(&polynomial(&Expr::integer(2)))
            .expect("scalar product"),
        negative_x
            .mul(&polynomial(&Expr::integer(4)))
            .expect("scalar product"),
    )
    .expect("nonzero denominator");
    assert_eq!(
        ratio.as_rational(),
        Some(BigRational::new((-1).into(), 2.into()))
    );
    assert_eq!(
        RationalFunction::new(Polynomial::zero(), Polynomial::one()).expect("zero function"),
        RationalFunction::zero()
    );
    assert_eq!(
        RationalFunction::new(Polynomial::one(), Polynomial::zero()),
        Err(RationalFunctionError::ZeroDenominator)
    );
    assert_eq!(value.to_polynomial(), Ok(source_polynomial));
    let non_polynomial = RationalFunction::new(
        Polynomial::one(),
        polynomial(&difference(x, Expr::integer(1))),
    )
    .expect("nonzero denominator");
    assert_eq!(
        non_polynomial.to_polynomial(),
        Err(RationalFunctionError::NotPolynomial)
    );
}

#[test]
fn cancels_multivariate_common_factors_and_is_idempotent() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let common = Expr::add([x.clone(), y.clone()]);
    let numerator = Expr::mul([common.clone(), Expr::add([x.clone(), z.clone()])]);
    let denominator = Expr::mul([common, Expr::add([y.clone(), z.clone()])]);
    let function = RationalFunction::new(polynomial(&numerator), polynomial(&denominator))
        .expect("nonzero polynomial denominator");
    let expected = RationalFunction::new(
        polynomial(&Expr::add([x, z.clone()])),
        polynomial(&Expr::add([y, z])),
    )
    .expect("nonzero polynomial denominator");
    assert_eq!(function, expected);
    assert_eq!(
        RationalFunction::new(function.numerator().clone(), function.denominator().clone(),)
            .expect("already normalized"),
        function
    );
}
