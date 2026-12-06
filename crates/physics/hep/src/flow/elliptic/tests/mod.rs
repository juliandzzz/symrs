use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::multivariate_ore::OreLimits;
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use super::super::de_system::derivative_rational;
use super::*;

#[test]
fn regulated_sunrise_reduces_exactly_in_the_cut_ore_module() -> Result<()> {
    let s = Symbol::new("s");
    let e = Symbol::new("epsilon");
    let sunrise = EqualMassSunrise::new(s.clone(), e.clone())?;
    assert!(sunrise.verify_maximal_cut(&Symbol::new("x"), OreLimits::default())?);
    let (_, ore) = sunrise.operator().to_ore()?;
    assert_eq!(ore.terms().len(), 3);
    let zero = sunrise.at_epsilon(integer(0))?;
    let x = RationalFunction::variable(s);
    assert_eq!(zero.coefficients()[0], x.sub(&scalar(3))?);
    assert_eq!(
        zero.coefficients()[1],
        scalar(3)
            .mul(&x.pow(2)?)?
            .sub(&scalar(20).mul(&x)?)?
            .add(&scalar(9))?
    );
    assert_eq!(
        zero.coefficients()[2],
        x.mul(&x.sub(&scalar(1))?)?.mul(&x.sub(&scalar(9))?)?
    );
    assert_eq!(sunrise.normalized_source(), integer(-6));
    Ok(())
}

#[test]
fn quartic_pullback_matches_the_sunrise_operator_and_abel_wronskian() -> Result<()> {
    let r = Symbol::new("r");
    let s = Symbol::new("s");
    let ra = RationalFunction::variable(r.clone());
    let sa = ra.pow(2)?;
    let ds = scalar(2).mul(&ra)?;
    let periods = EqualMassSunrise::periods_d2(r.clone())?;
    let op = periods.operator()?;
    let sunrise =
        EqualMassSunrise::new(s.clone(), Symbol::new("epsilon"))?.at_epsilon(integer(0))?;
    let substitutions = HashMap::from([(s, sa.clone())]);
    let [a0, a1, a2] = sunrise.coefficients();
    assert_eq!(
        op.coefficients()[1],
        a1.div(a2)?
            .substitute(&substitutions)?
            .mul(&ds)?
            .sub(&ra.reciprocal()?)?
    );
    assert_eq!(
        op.coefficients()[0],
        a0.div(a2)?.substitute(&substitutions)?.mul(&ds.pow(2)?)?
    );
    let w = periods.wronskian_over_pi()?;
    assert!(
        derivative_rational(&w, &r)?
            .add(&op.coefficients()[1].mul(&w)?)?
            .is_zero()
    );
    assert_eq!(
        w,
        scalar(-3)
            .div(&scalar(2))?
            .mul(&ds)?
            .div(&a2.substitute(&substitutions)?)?
    );
    Ok(())
}

#[test]
fn generic_quartic_cross_ratio_varies_under_a_rational_family() -> Result<()> {
    let s = Symbol::new("s");
    let x = RationalFunction::variable(s.clone());
    let roots = [scalar(-2), scalar(0), x.clone(), x.pow(2)?.add(&scalar(1))?];
    let periods = QuarticPeriods::new(s.clone(), roots)?;
    let [first, second] = periods.complete_periods()?;
    assert_ne!(first, second);
    let sample = HashMap::from([(s.clone(), integer(2))]);
    assert_eq!(periods.radicand().evaluate(&sample)?, integer(20));
    assert_eq!(periods.parameter().evaluate(&sample)?, rational(7, 10));
    let w = periods.wronskian_over_pi()?;
    let op = periods.operator()?;
    assert!(
        derivative_rational(&w, &s)?
            .add(&op.coefficients()[1].mul(&w)?)?
            .is_zero()
    );
    let constant = QuarticPeriods::new(s.clone(), [scalar(1), scalar(2), scalar(3), scalar(4)])?;
    assert_eq!(constant.operator(), Err(EllipticError::ConstantModulus));
    assert_eq!(
        QuarticPeriods::new(s, [scalar(0), scalar(0), scalar(1), scalar(2)]),
        Err(EllipticError::CollidingRoots)
    );
    Ok(())
}

#[test]
fn legendre_frobenius_recovers_hypergeometric_period_and_modular_nome() -> Result<()> {
    let m = Symbol::new("m");
    let x = RationalFunction::variable(m.clone());
    let operator = PicardFuchsOperator::new(
        m,
        [
            RationalFunction::from_rational(rational(-1, 4)),
            scalar(1).sub(&scalar(2).mul(&x)?)?,
            x.mul(&scalar(1).sub(&x)?)?,
        ],
    )?;
    let basis = operator.frobenius(
        FrobeniusCenter::Finite(integer(0)),
        4,
        FrobeniusLimits::default(),
    )?;
    assert!(basis.is_logarithmic());
    assert_eq!(
        basis.first().coefficients()[..4],
        [
            integer(1),
            rational(1, 4),
            rational(9, 64),
            rational(25, 256)
        ]
    );
    assert_eq!(
        basis.nome(&rational(1, 16))?,
        [
            integer(0),
            rational(1, 16),
            rational(1, 32),
            rational(21, 1024),
            rational(31, 2048)
        ]
    );
    Ok(())
}

#[test]
fn sunrise_frobenius_covers_pseudothreshold_threshold_and_infinity() -> Result<()> {
    let sunrise = EqualMassSunrise::new(Symbol::new("s"), Symbol::new("epsilon"))?;
    let d2 = sunrise.at_epsilon(integer(0))?;
    let limits = FrobeniusLimits::default();
    let at_zero = d2.frobenius(FrobeniusCenter::Finite(integer(0)), 4, limits)?;
    assert_eq!(
        at_zero.first().coefficients()[..4],
        [
            integer(1),
            rational(1, 3),
            rational(5, 27),
            rational(31, 243)
        ]
    );
    assert_eq!(
        at_zero.nome(&rational(-1, 9))?,
        [
            integer(0),
            rational(-1, 9),
            rational(-4, 81),
            rational(-22, 729),
            rational(-140, 6561)
        ]
    );
    for center in [1, 9] {
        let basis = d2.frobenius(FrobeniusCenter::Finite(integer(center)), 4, limits)?;
        assert!(basis.is_logarithmic());
        assert!(basis.first().exponent().is_zero());
    }
    let infinity = d2.frobenius(FrobeniusCenter::Infinity, 4, limits)?;
    assert!(infinity.is_logarithmic());
    assert!(infinity.first().exponent().is_one());
    let regulated = sunrise.at_epsilon(rational(1, 7))?;
    let basis = regulated.frobenius(FrobeniusCenter::Finite(integer(0)), 8, limits)?;
    assert!(!basis.is_logarithmic());
    assert!(basis.first().exponent().is_zero());
    assert_eq!(*basis.second().exponent(), rational(1, 7));
    let rhs = RationalFunction::from_rational(sunrise.normalized_source());
    let particular = d2.analytic_solution(integer(0), &rhs, integer(0), 4, limits)?;
    assert_eq!(
        particular.coefficients(),
        [
            integer(0),
            rational(-2, 3),
            rational(-23, 54),
            rational(-145, 486),
            rational(-1331, 5832)
        ]
    );
    assert_eq!(
        d2.frobenius(FrobeniusCenter::Infinity, 5, limits.with_max_order(4)),
        Err(EllipticError::LimitExceeded("series order"))
    );
    Ok(())
}

#[test]
fn symbolic_regulator_frobenius_agrees_with_specialized_recurrence() -> Result<()> {
    let e = Symbol::new("eps");
    let sunrise = EqualMassSunrise::new(Symbol::new("s"), e.clone())?;
    let limits = FrobeniusLimits::default();
    let value = rational(1, 7);
    let values = HashMap::from([(e, value.clone())]);
    let specialized = sunrise.at_epsilon(value)?;
    for (point, center) in [
        (
            SunriseSingularity::Zero,
            FrobeniusCenter::Finite(integer(0)),
        ),
        (
            SunriseSingularity::Pseudothreshold,
            FrobeniusCenter::Finite(integer(1)),
        ),
        (
            SunriseSingularity::Threshold,
            FrobeniusCenter::Finite(integer(9)),
        ),
        (SunriseSingularity::Infinity, FrobeniusCenter::Infinity),
    ] {
        let basis = specialized.frobenius(center, 5, limits)?;
        let symbolic = sunrise.regulated_frobenius(point, 5, limits)?;
        for branch in symbolic {
            let exponent = branch.exponent().evaluate(&values)?;
            let expected = [basis.first(), basis.second()]
                .into_iter()
                .find(|f| f.exponent() == &exponent)
                .unwrap();
            let coeffs = branch
                .coefficients()
                .iter()
                .map(|a| a.evaluate(&values))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            assert_eq!(coeffs, expected.coefficients());
        }
    }
    let analytic = specialized.analytic_solution(integer(0), &scalar(-6), integer(0), 5, limits)?;
    let regulated = sunrise.regulated_particular_at_zero(5, limits)?;
    let coeffs = regulated
        .coefficients()
        .iter()
        .map(|a| a.evaluate(&values))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(coeffs, analytic.coefficients());
    Ok(())
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
