use super::*;
use PicardFuchsFactor::{Elliptic, Rational, Unresolved};

fn op(coefficients: impl Into<Vec<RationalFunction>>) -> Result<PicardFuchsOperator> {
    PicardFuchsOperator::new(Symbol::new("x"), coefficients)
}

fn check_product(operator: &PicardFuchsOperator, factors: &[PicardFuchsFactor]) -> Result<()> {
    let (ring, expected) = operator.to_ore()?;
    let mut actual = ring.scalar(scalar(1))?;
    for factor in factors {
        let (_, polynomial) = factor.operator().to_ore()?;
        actual = ring.multiply(&actual, &polynomial, OreLimits::unbounded())?;
    }
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn ordered_second_order_split_keeps_leibniz_term() -> Result<()> {
    let x = RationalFunction::variable(Symbol::new("x"));
    // (D + x) (D - x) = D² - x² - 1, not D² - x².
    let operator = op([x.pow(2)?.neg().sub(&scalar(1))?, scalar(0), scalar(1)])?;
    let factors = PicardFuchsFactor::decompose(&operator)?;
    assert_eq!(
        factors,
        [
            Rational(op([x.clone(), scalar(1)])?),
            Rational(op([x.neg(), scalar(1)])?)
        ]
    );
    check_product(&operator, &factors)
}

#[test]
fn order_three_recovers_the_elliptic_factor_on_either_side() -> Result<()> {
    let x = RationalFunction::variable(Symbol::new("x"));
    let b = x.mul(&x.sub(&scalar(1))?)?;
    let a = scalar(2).mul(&x)?.sub(&scalar(1))?;
    let c = scalar(1).div(&scalar(4))?;
    let k = op([c.clone(), a.clone(), b.clone()])?;
    let d = op([scalar(0), scalar(1)])?;
    let kd = op([scalar(0), c.clone(), a.clone(), b.clone()])?;
    let dk = op([scalar(0), c.add(&scalar(2))?, scalar(2).mul(&a)?, b.clone()])?;
    // D K has a zero constant term as well. Use (D+1) K to force left extraction.
    let shifted = op([
        c.clone(),
        c.add(&scalar(2))?.add(&a)?,
        scalar(2).mul(&a)?.add(&b)?,
        b,
    ])?;
    assert_ne!(dk, kd);
    for (operator, expected) in [
        (kd, [Elliptic(k.clone()), Rational(d)]),
        (
            shifted,
            [Rational(op([scalar(1), scalar(1)])?), Elliptic(k)],
        ),
    ] {
        let factors = PicardFuchsFactor::decompose(&operator)?;
        assert_eq!(factors, expected);
        check_product(&operator, &factors)?;
    }
    Ok(())
}

#[test]
fn mobius_quartic_and_cubic_euler_split_have_exact_witnesses() -> Result<()> {
    let variable = Symbol::new("x");
    let x = RationalFunction::variable(variable.clone());
    let periods = QuarticPeriods::new(variable, [scalar(-2), scalar(1), scalar(5), x.clone()])?;
    let operator = periods.operator()?;
    assert_eq!(
        PicardFuchsFactor::decompose(&operator)?,
        [Elliptic(operator)]
    );
    // (θ−1)(θ−2)(θ−3) = x³ D³ − 3x² D² + 6x D − 6.
    let cubic = op([
        scalar(-6),
        scalar(6).mul(&x)?,
        scalar(-3).mul(&x.pow(2)?)?,
        x.pow(3)?,
    ])?;
    let factors = PicardFuchsFactor::decompose(&cubic)?;
    assert!(matches!(
        factors.as_slice(),
        [Rational(_), Rational(_), Rational(_)]
    ));
    check_product(&cubic, &factors)
}

#[test]
fn polynomial_factor_comes_from_a_terminating_ordinary_jet() -> Result<()> {
    let x = RationalFunction::variable(Symbol::new("x"));
    for n in [2, 8, 24] {
        let operator = op([
            scalar(n * (n + 1)),
            scalar(-2).mul(&x)?,
            scalar(1).sub(&x.pow(2)?)?,
        ])?;
        let factors = PicardFuchsFactor::decompose(&operator)?;
        assert!(matches!(factors.as_slice(), [Rational(_), Rational(_)]));
        check_product(&operator, &factors)?;
        let r = &factors[1].operator().coefficients()[0];
        assert_eq!(
            symrs_algebra::UniPolynomial::sparse_degree(r.denominator(), operator.variable())
                .unwrap(),
            Some(usize::try_from(n).unwrap())
        );
    }
    Ok(())
}

#[test]
fn fractional_residues_and_nonunit_left_scalar_are_preserved() -> Result<()> {
    let x = RationalFunction::variable(Symbol::new("x"));
    // x²D² + xD - 1/4 admits y = x^(±1/2).
    let operator = op([scalar(-1).div(&scalar(4))?, x.clone(), x.pow(2)?])?;
    let factors = PicardFuchsFactor::decompose(&operator)?;
    assert!(matches!(factors.as_slice(), [Rational(_), Rational(_)]));
    check_product(&operator, &factors)
}

#[test]
fn elliptic_requires_a_period_witness_not_just_order_two() -> Result<()> {
    let operator =
        EqualMassSunrise::new(Symbol::new("x"), Symbol::new("eps"))?.at_epsilon(integer(0))?;
    assert_eq!(
        PicardFuchsFactor::decompose(&operator)?,
        [Elliptic(operator.clone())]
    );
    let mut changed = operator.coefficients().to_vec();
    changed[0] = changed[0].add(&scalar(1))?;
    let changed = op(changed)?;
    assert_eq!(
        PicardFuchsFactor::decompose(&changed)?,
        [Unresolved(changed)]
    );
    Ok(())
}

#[test]
fn sparse_trailing_derivatives_scale_and_cancellation_is_observed() -> Result<()> {
    for order in [96, 512, 2048] {
        let mut coefficients = vec![scalar(0); order + 1];
        coefficients[order] = scalar(7);
        let operator = op(coefficients)?;
        let factors = PicardFuchsFactor::decompose(&operator)?;
        assert_eq!(factors.len(), order);
        assert_eq!(factors[0].operator().coefficients(), [scalar(0), scalar(7)]);
        assert!(
            factors[1..]
                .iter()
                .all(|f| f.operator().coefficients() == [scalar(0), scalar(1)])
        );
        let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            PicardFuchsFactor::decompose(&operator)
        });
        assert!(matches!(cancelled, Err(EllipticError::Cancelled(e)) if e.is_timeout()));
    }
    Ok(())
}
