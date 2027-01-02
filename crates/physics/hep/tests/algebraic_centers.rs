//! Exact local solutions in the power basis of a specified algebraic center.

use num_rational::BigRational;
use symrs_algebra::{AlgExtElem, AlgebraicRoot, ExtPoly, RationalFunction, UniPolynomial};
use symrs_core::{CancellationToken, Cancelled, Expr, Symbol, with_cancellation};
use symrs_hep::flow::elliptic::{
    EllipticError, FrobeniusLimits, PicardFuchsOperator, Result, algebraic_center,
};

#[test]
fn quadratic_singularity_annihilates_both_power_log_jets() -> Result<()> {
    // L = (x²−2)D² + 2xD + 1; at a = √2, t L = 2a θ² + t (θ² + θ + 1).
    let a = algebraic_center(&sqrt(2))?;
    let field = a.field();
    let q = |n| field.from_rational(integer(n));
    let op = operator(&[&[1], &[0, 2], &[-2, 0, 1]])?;
    let limits = FrobeniusLimits::default();
    let indicial = op.indicial_polynomial_at_algebraic(&a, limits)?;
    assert_eq!(
        indicial,
        ExtPoly::from_rationals(field, [0, 0, 1].map(integer))
    );
    let basis = op.frobenius_at_algebraic(&a, 18, limits)?;
    let c = basis.first().coefficients();
    let d = basis.second()?.coefficients();
    assert_eq!(basis.second()?.log_coefficients(), &[c]);
    assert_eq!(c[0], q(1));
    assert_eq!(c[1], a.neg().div(&q(4))?);
    assert_eq!(d[0], q(0));
    assert_eq!(d[1], a.div(&q(4))?);
    for n in 1..=18 {
        let i = n as i64;
        let pivot = a.mul(&q(2 * i * i))?;
        let lag = q(i * (i - 1) + 1);
        let residual = |v: &[AlgExtElem]| pivot.mul(&v[n])?.add(&lag.mul(&v[n - 1])?);
        assert!(residual(c)?.is_zero());
        let log_derivative = a
            .mul(&q(4 * i))?
            .mul(&c[n])?
            .add(&q(2 * i - 1).mul(&c[n - 1])?)?;
        assert!(residual(d)?.add(&log_derivative)?.is_zero());
    }
    assert_eq!(basis.nome(&integer(1))?[2], d[1]);
    // L(x) = 3x, so prescribing y(a) = a recovers y = a+t.
    let series = op.analytic_solution_at_algebraic(&a, &poly(&[0, 3]), a.clone(), 8, limits)?;
    assert_eq!(&series.coefficients()[..2], &[a.clone(), q(1)]);
    assert!(series.coefficients()[2..].iter().all(AlgExtElem::is_zero));
    Ok(())
}

#[test]
fn apery_period_at_both_quadratic_conjugates() -> Result<()> {
    // Sign-reversed Apéry operator: (p y′)′ + (3−x)y, p=x+11x²−x³.
    let op = operator(&[&[3, -1], &[1, 22, -3], &[0, 1, 11, -1]])?;
    let limits = FrobeniusLimits::default();
    for index in 0..2 {
        let root = AlgebraicRoot::new([-1, -11, 1].map(integer), index)?;
        let a = algebraic_center(&root.to_expr())?;
        let field = a.field();
        let q = |n| field.from_rational(integer(n));
        let p = op.indicial_polynomial_at_algebraic(&a, limits)?;
        assert_eq!(p, ExtPoly::from_rationals(field, [0, 0, 1].map(integer)));
        let basis = op.frobenius_at_algebraic(&a, 12, limits)?;
        let c = basis.first().coefficients();
        assert_eq!(basis.second()?.log_coefficients(), &[c]);
        let slope = q(-2).sub(&q(11).mul(&a)?)?;
        let curvature = q(11).sub(&q(3).mul(&a)?)?;
        for n in 1..c.len() {
            let i = n as i64;
            let lag = q(i * (i - 1)).mul(&curvature)?.add(&q(3).sub(&a)?)?;
            let residual = q(i * i)
                .mul(&slope)?
                .mul(&c[n])?
                .add(&lag.mul(&c[n - 1])?)?;
            let expected = if n == 1 {
                q(0)
            } else {
                q((i - 1) * (i - 1)).mul(&c[n - 2])?
            };
            assert_eq!(residual, expected);
        }
    }
    Ok(())
}

#[test]
fn positive_resonance_introduces_the_required_log_at_the_algebraic_center() -> Result<()> {
    let a = algebraic_center(&sqrt(2))?;
    let op = operator(&[&[1], &[0], &[-2, 0, 1]])?;
    let limits = FrobeniusLimits::default();
    let basis = op.frobenius_at_algebraic(&a, 5, limits)?;
    let log = &basis.first().log_coefficients()[0];
    assert!(log[0].is_zero());
    assert_eq!(log[1], a.field().from_rational(ratio(-1, 4)).mul(&a)?);
    assert_eq!(basis.second()?.exponent(), &integer(1));
    assert_eq!(
        op.analytic_solution_at_algebraic(&a, &poly(&[0]), a.field().one(), 5, limits),
        Err(EllipticError::Resonance(1))
    );
    Ok(())
}

#[test]
fn split_k3_at_reciprocal_landau_center_satisfies_the_ordinary_operator() -> Result<()> {
    let denominator = Expr::add([Expr::integer(7), Expr::mul([Expr::integer(2), sqrt(21)])]);
    let a = algebraic_center(&Expr::pow(denominator, -1)?)?;
    let field = a.field();
    assert_eq!(a, field.from_coefficients([ratio(-1, 5), ratio(2, 35)]));
    // The (1,1,1,2) split K3 equation in ordinary derivatives, multiplied by 2/x².
    let input: &[&[i64]] = &[
        &[472, -3122, 6610, -4500],
        &[-248, 8106, -37128, 63830, -36000],
        &[8, -884, 15348, -59594, 87440, -42750],
        &[0, 10, -556, 6900, -23944, 31090, -13500],
        &[0, 0, 2, -77, 768, -2438, 2870, -1125],
    ];
    let op = operator(input)?;
    let limits = FrobeniusLimits::default();
    let indicial = op.indicial_polynomial_at_algebraic(&a, limits)?;
    assert_eq!(
        indicial,
        ExtPoly::from_rationals(field, [0, -6, 11, -6, 1].map(integer))
    );
    let basis = op.frobenius_at_algebraic(&a, 7, limits)?;
    assert_eq!(basis.solutions().len(), 4);
    assert!(!basis.is_logarithmic());
    let shifted = input
        .iter()
        .map(|p| ExtPoly::from_rationals(field, p.iter().copied().map(integer)).shift(&a))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (r, solution) in basis.solutions().iter().enumerate() {
        assert_eq!(solution.exponent(), &integer(r as i64));
        assert_eq!(solution.coefficients().len(), 8);
        assert!(solution.coefficients()[0].is_one());
        let mut coefficients = vec![field.zero(); r];
        coefficients.extend_from_slice(solution.coefficients());
        let mut derivative = ExtPoly::new(field, coefficients)?;
        let mut residual = ExtPoly::zero(field);
        for p in &shifted {
            residual = residual.add(&p.mul(&derivative)?)?;
            derivative = derivative.derivative();
        }
        for n in 0..=r + 7 - op.order() {
            assert!(residual.coefficient(n).is_zero(), "branch {r}, degree {n}");
        }
    }
    Ok(())
}

#[test]
fn cubic_indexed_root_preserves_the_embedding() -> Result<()> {
    let root = AlgebraicRoot::new([-2, 0, 0, 1].map(integer), 0)?;
    let a = algebraic_center(&root.to_expr())?;
    let field = a.field();
    let op = operator(&[&[0, 0, -3], &[-2, 0, 0, 1]])?;
    // Normalize y=x³−2 to unit coefficient of t at the chosen root.
    let basis = op.frobenius_at_algebraic(&a, 5, FrobeniusLimits::default())?;
    let y = basis.first();
    assert_eq!(y.exponent(), &integer(1));
    assert_eq!(
        y.coefficients(),
        &[
            field.one(),
            a.inverse()?,
            field.from_rational(ratio(1, 6)).mul(&a)?,
            field.zero(),
            field.zero(),
            field.zero()
        ]
    );
    assert_eq!(
        field.from_expr(&y.coefficients()[1].to_expr())?,
        y.coefficients()[1]
    );
    Ok(())
}

#[test]
fn nonrational_indicial_coefficient_is_exact_not_a_rational_exponent() -> Result<()> {
    let a = algebraic_center(&Expr::apply("sqrt", [Expr::integer(2)]))?;
    let op = operator(&[&[1], &[-2, 0, 1]])?;
    let limits = FrobeniusLimits::default();
    let p = op.indicial_polynomial_at_algebraic(&a, limits)?;
    assert_eq!(
        p.coefficient(0),
        a.mul(&a.field().from_rational(ratio(1, 4)))?
    );
    assert!(p.coefficient(1).is_one());
    assert_eq!(
        op.frobenius_at_algebraic(&a, 4, limits),
        Err(EllipticError::IrrationalExponent)
    );
    Ok(())
}

#[test]
fn algebraic_orders_obey_explicit_limits_and_cancellation() -> Result<()> {
    let a = algebraic_center(&sqrt(2))?;
    let op = operator(&[&[-1], &[0, 1]])?;
    let limits = FrobeniusLimits::default();
    for order in [129, 516] {
        let basis = op.frobenius_at_algebraic(&a, order, limits)?;
        assert_eq!(basis.first().coefficients().len(), order + 1);
        assert_eq!(basis.first().coefficients()[1], a.inverse()?);
        assert!(
            basis.first().coefficients()[2..]
                .iter()
                .all(AlgExtElem::is_zero)
        );
    }
    assert_eq!(
        op.frobenius_at_algebraic(&a, 8, limits.with_max_order(7)),
        Err(EllipticError::LimitExceeded("series order"))
    );
    assert_eq!(
        op.frobenius_at_algebraic(&a, usize::MAX, limits),
        Err(EllipticError::LimitExceeded("series order"))
    );
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        with_cancellation(&token, || op.frobenius_at_algebraic(&a, 8, limits)),
        Err(EllipticError::Cancelled(Cancelled::requested()))
    );
    Ok(())
}

fn operator(coefficients: &[&[i64]]) -> Result<PicardFuchsOperator> {
    PicardFuchsOperator::new(
        Symbol::new("x"),
        coefficients.iter().map(|p| poly(p)).collect::<Vec<_>>(),
    )
}

fn poly(coefficients: &[i64]) -> RationalFunction {
    let p = UniPolynomial::from_coefficients(coefficients.iter().copied().map(integer));
    RationalFunction::from_polynomial(p.to_polynomial(&Symbol::new("x")))
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn ratio(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn sqrt(n: i64) -> Expr {
    Expr::pow_rational(Expr::integer(n), ratio(1, 2)).unwrap()
}
