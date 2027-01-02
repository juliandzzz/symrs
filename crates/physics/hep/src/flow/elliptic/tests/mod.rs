mod algebraic;
mod factor;

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::multivariate_ore::OreLimits;
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use super::super::de_system::derivative_rational;
use super::*;

#[test]
fn rational_operators_project_the_indicial_polynomial_after_eliminating_spectators() -> Result<()> {
    let x = Symbol::new("x");
    let a = RationalFunction::variable(Symbol::new("a"));
    let limits = FrobeniusLimits::default();
    let point = FrobeniusCenter::Finite(integer(0));
    let ordinary = PicardFuchsOperator::new(x.clone(), [a.clone(), scalar(0), scalar(1)])?;
    assert!(ordinary.singular_points()?.is_empty());
    assert_eq!(
        ordinary
            .indicial_polynomial(point.clone(), limits)?
            .coefficients(),
        [0, -1, 1].map(integer)
    );
    let euler = PicardFuchsOperator::new(x.clone(), [a.clone(), RationalFunction::variable(x)])?;
    let zero = symrs_core::Expr::integer(0);
    assert_eq!(euler.singular_points()?, std::slice::from_ref(&zero));
    assert_eq!(
        euler.indicial_polynomial(point, limits),
        Err(EllipticError::ParametricIndicial)
    );
    let symbolic = PicardFuchsOperator::<AlgebraicScalar>::from(euler);
    assert_eq!(
        symbolic.indicial_polynomial(Some(&zero), limits)?,
        Local::Algebraic(vec![a.into(), scalar(1).into()])
    );
    Ok(())
}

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
    let [a0, a1, a2] = sunrise.coefficients() else {
        panic!("expected order two")
    };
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
    assert_eq!(*basis.second()?.exponent(), rational(1, 7));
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
            let expected = [basis.first(), basis.second()?]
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

#[test]
fn sunrise_sparse_recurrence_scaling() -> Result<()> {
    let op = EqualMassSunrise::new(Symbol::new("s"), Symbol::new("e"))?.at_epsilon(integer(0))?;
    let mut previous = Vec::new();
    for order in [80, 160, 320] {
        let start = std::time::Instant::now();
        let basis = op.frobenius(
            FrobeniusCenter::Finite(integer(0)),
            order,
            FrobeniusLimits::default(),
        )?;
        eprintln!("sunrise pair, N={order}: {:?}", start.elapsed());
        let a = basis.first().coefficients();
        assert_eq!(a.len(), order + 1);
        assert!(a.starts_with(&previous));
        assert_eq!(basis.second()?.coefficients().len(), order + 1);
        let n = order as i64;
        // The regular part b of the logarithmic companion also solves the
        // derivative of the same three-term recurrence.
        let b = basis.second()?.coefficients();
        assert_eq!(basis.second()?.log_coefficients()[0], a);
        assert_eq!(
            &b[order] * integer(9 * n * n) + &a[order] * integer(18 * n),
            &b[order - 1] * integer(10 * n * (n - 1) + 3) + &a[order - 1] * integer(20 * n - 10)
                - &b[order - 2] * integer((n - 1) * (n - 1))
                - &a[order - 2] * integer(2 * (n - 1))
        );
        assert_eq!(
            &a[order] * integer(9 * n * n),
            &a[order - 1] * integer(10 * n * (n - 1) + 3)
                - &a[order - 2] * integer((n - 1) * (n - 1))
        );
        previous = a.to_vec();
    }
    Ok(())
}

#[test]
fn unequal_sunrise_graph_fiber_and_cut_independently_agree() -> Result<()> {
    let s = Symbol::new("s");
    let family = UnequalMassSunrise::new(s.clone(), [1, 2, 3].map(integer))?;
    assert_eq!(
        family.weierstrass_coefficients(integer(28))?,
        [0, 0, 0, 16128, 0].map(integer)
    );
    assert_eq!(family.j_invariant(integer(28))?, integer(1728));
    assert_eq!(
        family.weierstrass_coefficients(integer(36)),
        Err(EllipticError::SingularFiber)
    );
    assert_eq!(
        UnequalMassSunrise::new(s.clone(), [1, 0, 2].map(integer)),
        Err(EllipticError::NonpositiveMass)
    );
    let family = UnequalMassSunrise::new(s.clone(), [1, 2, 4].map(integer))?;
    let operator = family.operator()?;
    let expansion = operator.frobenius(FrobeniusCenter::Infinity, 3, FrobeniusLimits::default())?;
    assert_eq!(
        expansion.first().coefficients(),
        [1, 21, 609, 20613].map(integer)
    );
    let r = Symbol::new("r");
    let cut = family.periods_d2(r.clone())?.operator()?;
    let root = RationalFunction::variable(r);
    let ds = scalar(2).mul(&root)?;
    let substitution = HashMap::from([(s, root.pow(2)?)]);
    assert_eq!(
        cut.coefficients()[0],
        operator.coefficients()[0]
            .substitute(&substitution)?
            .mul(&ds.pow(2)?)?
    );
    assert_eq!(
        cut.coefficients()[1],
        operator.coefficients()[1]
            .substitute(&substitution)?
            .mul(&ds)?
            .sub(&root.reciprocal()?)?
    );
    Ok(())
}

#[test]
fn banana_k3_and_cy3_maximal_logarithms() -> Result<()> {
    // Row k is the polynomial multiplying x^k ∂^k in the equal-mass torus operator.
    let k3: &[&[i64]] = &[
        [0, -4, 64].as_slice(),
        &[1, -68, 448],
        &[3, -90, 384],
        &[1, -20, 64],
    ];
    let cy3: &[&[i64]] = &[
        [0, -5, 285, -900].as_slice(),
        &[1, -196, 3963, -7200],
        &[7, -518, 6501, -8550],
        &[6, -280, 2590, -2700],
        &[1, -35, 259, -225],
    ];
    let x = Symbol::new("x");
    let variable = RationalFunction::variable(x.clone());
    for (rows, initial, factor) in [(k3, [1, 4, 28, 256], 2), (cy3, [1, 5, 45, 545], 6)] {
        let coefficients = rows
            .iter()
            .enumerate()
            .map(|(k, row)| {
                let poly = row
                    .iter()
                    .rev()
                    .try_fold(scalar(0), |p, &a| p.mul(&variable)?.add(&scalar(a)))?;
                poly.mul(&variable.pow(k as u32)?)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let op = PicardFuchsOperator::new(x.clone(), coefficients)?;
        assert_eq!(op.order(), rows.len() - 1);
        assert_eq!(op.to_ore()?.1.terms().len(), rows.len());
        let limits = FrobeniusLimits::default();
        let center = FrobeniusCenter::Finite(integer(0));
        let indicial = op.indicial_polynomial(center.clone(), limits)?;
        assert_eq!(
            indicial,
            symrs_algebra::UniPolynomial::monomial(op.order(), integer(1))
        );
        let basis = op.frobenius(center, 3, limits)?;
        assert_eq!(basis.solutions().len(), op.order());
        assert_eq!(basis.first().coefficients(), initial.map(integer));
        let last = &basis.solutions()[op.order() - 1];
        assert_eq!(last.log_coefficients().len(), op.order() - 1);
        assert_eq!(
            last.log_coefficients()[op.order() - 2],
            initial.map(|n| rational(n, factor))
        );
    }
    Ok(())
}

#[test]
fn resonances_irrational_roots_and_rational_sources() -> Result<()> {
    let s = Symbol::new("s");
    let x = RationalFunction::variable(s.clone());
    let limits = FrobeniusLimits::default();
    let center = FrobeniusCenter::Finite(integer(0));
    let op = PicardFuchsOperator::new(s.clone(), [scalar(1), scalar(0), x.clone()])?;
    let basis = op.frobenius(center.clone(), 3, limits)?;
    assert_eq!(basis.first().log_coefficients()[0][1], integer(-1));
    assert_eq!(basis.second()?.exponent(), &integer(1));
    assert_eq!(
        op.analytic_solution(integer(0), &scalar(0), integer(1), 3, limits),
        Err(EllipticError::Resonance(1))
    );
    let op = PicardFuchsOperator::new(s.clone(), [scalar(-2), x.clone(), x.pow(2)?])?;
    assert_eq!(
        op.indicial_polynomial(center.clone(), limits)?
            .coefficients(),
        [-2, 0, 1].map(integer)
    );
    assert_eq!(
        op.frobenius(center.clone(), 3, limits),
        Err(EllipticError::IrrationalExponent)
    );
    let first = PicardFuchsOperator::new(s.clone(), [scalar(0), scalar(1)])?;
    let source = scalar(1).sub(&x)?.reciprocal()?;
    let series = first.analytic_solution(integer(0), &source, integer(0), 4, limits)?;
    assert_eq!(
        series.coefficients(),
        [
            integer(0),
            integer(1),
            rational(1, 2),
            rational(1, 3),
            rational(1, 4)
        ]
    );
    assert_eq!(
        first.frobenius(center, 3, limits)?.second(),
        Err(EllipticError::NoSecondSolution)
    );
    assert_eq!(
        PicardFuchsOperator::new(s, [scalar(1)]),
        Err(EllipticError::InvalidOrder)
    );
    Ok(())
}

#[test]
fn ordinary_third_order_initial_data_and_finite_shift() -> Result<()> {
    let x = Symbol::new("x");
    let op = PicardFuchsOperator::new(x, [1, 2, 3, 4].map(scalar))?;
    let center = FrobeniusCenter::Finite(integer(7));
    let limits = FrobeniusLimits::default();
    assert_eq!(
        op.indicial_polynomial(center.clone(), limits)?
            .coefficients(),
        [0, 2, -3, 1].map(integer)
    );
    let basis = op.frobenius(center, 4, limits)?;
    assert!(!basis.is_logarithmic());
    for (n, initial) in [rational(-1, 24), rational(-1, 12), rational(-1, 4)]
        .iter()
        .enumerate()
    {
        let solution = &basis.solutions()[n];
        assert_eq!(*solution.exponent(), integer(n as i64));
        assert_eq!(&solution.coefficients()[3 - n], initial);
    }
    let y = op.analytic_solution(integer(7), &scalar(1), integer(1), 5, limits)?;
    assert!(y.coefficients()[1..].iter().all(Zero::is_zero));
    Ok(())
}

#[test]
fn frobenius_limits_preserve_large_orders_and_sparse_input_degrees() -> Result<()> {
    const LARGE: FrobeniusLimits = FrobeniusLimits::unbounded()
        .with_max_order(516)
        .with_max_input_degree(257);
    let x = Symbol::new("x");
    let power = RationalFunction::variable(x.clone()).pow(257)?;
    let op = PicardFuchsOperator::new(x, [power, scalar(-1)])?;
    let center = FrobeniusCenter::Finite(integer(0));
    // y′ = x^257 y has normalized solution exp(x^258 / 258).
    for limits in [
        FrobeniusLimits::default(),
        FrobeniusLimits::unbounded(),
        LARGE,
    ] {
        let basis = op.frobenius(center.clone(), 516, limits)?;
        let coefficients = basis.first().coefficients();
        assert_eq!(coefficients.len(), 517);
        assert_eq!(coefficients[258], rational(1, 258));
        assert_eq!(coefficients[516], rational(1, 2 * 258 * 258));
    }
    assert!(matches!(
        op.frobenius(center.clone(), 516, LARGE.with_max_input_degree(256)),
        Err(EllipticError::Polynomial(
            PolynomialConversionError::DegreeLimit { .. }
        ))
    ));
    assert_eq!(
        op.frobenius(center, usize::MAX, FrobeniusLimits::unbounded()),
        Err(EllipticError::LimitExceeded("series order"))
    );
    Ok(())
}

#[test]
fn frobenius_reports_the_active_cancellation_reason() -> Result<()> {
    use symrs_core::{CancellationToken, Cancelled, with_cancellation, with_timeout};

    let op = PicardFuchsOperator::new(Symbol::new("x"), [scalar(1), scalar(1)])?;
    let solve = || {
        op.frobenius(
            FrobeniusCenter::Finite(integer(0)),
            4,
            FrobeniusLimits::default(),
        )
    };
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        with_cancellation(&token, solve),
        Err(EllipticError::Cancelled(Cancelled::requested()))
    );
    assert_eq!(
        with_timeout(std::time::Duration::ZERO, solve),
        Err(EllipticError::Cancelled(Cancelled::timeout()))
    );
    Ok(())
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
