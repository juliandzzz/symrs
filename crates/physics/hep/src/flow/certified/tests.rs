use super::*;
use crate::flow::elliptic::{EqualMassSunrise, FrobeniusCenter, FrobeniusLimits};
use crate::flow::{Complex64, amflow};
use crate::ibp::{IntegralFamily, IntegralId, SeedBounds};
use num_bigint::BigInt;
use symrs_algebra::ball::RealBall;

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
fn point(n: i64, d: i64) -> Point {
    Point::from(q(n, d))
}
fn p() -> BinaryPrecision {
    BinaryPrecision::new(288).unwrap()
}
fn real(n: i64, d: i64) -> ComplexBall {
    ComplexBall::from_real(RealBall::from_rational(&q(n, d), p()))
}
fn c(n: i64) -> RationalFunction {
    RationalFunction::from_rational(q(n, 1))
}
fn tolerance() -> BigRational {
    BigRational::new(BigInt::one(), BigInt::from(10).pow(64))
}

fn certified(value: &ComplexBall, reference: &ComplexBall) {
    assert!(value.overlaps(reference), "{value:?} misses {reference:?}");
    for ball in [value, reference] {
        assert!(
            ball.real().width() + ball.imaginary().width() < tolerance(),
            "wide: {ball:?}"
        );
    }
}

#[test]
fn one_mass_banana_vacua_include_a_connected_five_loop_period() -> Result<(), FlowError> {
    // At d=3 the five-loop subgraph is UV divergent before dimensional continuation.
    let path = [point(1, 1), point(3, 2), point(2, 1)];
    let pi = ComplexBall::pi(p())?;
    let two_loop = amflow::one_mass_vacuum_certified(2, &[1, 1], &q(1, 2), &path, p())?;
    certified(&two_loop, &pi.sqrt());
    let five_loop = amflow::one_mass_vacuum_certified(4, &[1; 5], &q(1, 2), &path, p())?;
    let expected = pi
        .square()
        .mul(&pi.sqrt())
        .div(&real(-12, 1).mul(&real(2, 1).sqrt()))?;
    certified(&five_loop, &expected);
    // h=9/8 is also inside the domain of absolute convergence. Reflection
    // gives a reference using neither of the massless convolution Γ arguments.
    let convergent = amflow::one_mass_vacuum_certified(1, &[1; 5], &q(7, 8), &path, p())?;
    let reflected = |n| -> Result<_, FlowError> {
        let sin = pi.mul(&real(n, 8)).sin()?;
        Ok(pi.div(&sin.mul(&real(8 - n, 8).gamma()?))?)
    };
    let expected = real(8, 1)
        .mul(&reflected(3)?)
        .mul(&reflected(1)?.square().square())
        .div(&real(8, 1).sqrt().sqrt().sqrt())?;
    certified(&convergent, &expected);
    assert!(amflow::one_mass_vacuum_certified(4, &[1; 5], &q(1, 2), &path[1..], p()).is_err());
    assert!(amflow::one_mass_vacuum_certified(1, &[1; 5], &q(0, 1), &path, p()).is_err());
    Ok(())
}

#[test]
fn regular_singular_sunrise_agrees_with_a_rigorously_bounded_rational_series()
-> Result<(), FlowError> {
    let op = EqualMassSunrise::new(Symbol::new("s"), Symbol::new("eps"))?.at_epsilon(q(0, 1))?;
    let path = [point(0, 1), point(1, 16), point(1, 8)];
    let output =
        op.continue_frobenius_certified(&path, &q(0, 1), &[real(1, 1), real(0, 1)], p())?;
    // The nth coefficient is the sum of squared trinomial coefficients / 9^n,
    // hence in [0,1]. Its omitted tail at s=1/8 is bounded by a geometric series.
    let series = op.frobenius(
        FrobeniusCenter::Finite(q(0, 1)),
        104,
        FrobeniusLimits::unbounded(),
    )?;
    let sum = series
        .first()
        .coefficients()
        .iter()
        .rev()
        .fold(BigRational::zero(), |s, c| s * q(1, 8) + c);
    let tail = q(1, 8).pow(105) * q(8, 7);
    assert!(output[0].real().upper() >= sum && output[0].real().lower() <= sum + tail);
    assert!(output[0].imaginary().contains(&q(0, 1)));
    assert!(output[0].real().width() + output[0].imaginary().width() < tolerance());
    Ok(())
}

#[test]
fn two_loop_ibp_sunrise_on_an_exact_complex_contour() -> Result<(), FlowError> {
    let x = Symbol::new("rho");
    let family = IntegralFamily::massless_sunrise(RationalFunction::variable(x.clone())).unwrap();
    let system = DifferentialEquationSystem::from_family(
        &family,
        &[IntegralId::new(vec![1, 1, 1, 0, 0])],
        x,
        Symbol::new("eps"),
        SeedBounds::new(2, 1),
    )?;
    let path = [point(1, 1), Point::new(q(1, 1), q(1, 4)), point(2, 1)];
    let result = system.continue_certified(&path, &q(1, 4), &[real(1, 1)], p())?;
    certified(&result[0], &real(2, 1).sqrt());
    assert!(
        system
            .continue_certified(&[point(1, 1), point(-1, 1)], &q(1, 4), &[real(1, 1)], p())
            .is_err()
    );
    Ok(())
}

#[test]
fn noncommuting_flat_multiscale_system_transports_all_masters() -> Result<(), FlowError> {
    // dU U^-1 for U = [[1,x],[y,1]].
    let [x, y] = ["x", "y"].map(Symbol::new);
    let u = RationalFunction::variable(x.clone());
    let v = RationalFunction::variable(y.clone());
    let inv = c(1).sub(&u.mul(&v)?)?.reciprocal()?;
    let ax = vec![vec![inv.mul(&v)?.neg(), inv.clone()], vec![c(0), c(0)]];
    let ay = vec![vec![c(0), c(0)], vec![inv.clone(), inv.mul(&u)?.neg()]];
    let system = MultiParameterDifferentialEquation::from_matrices(
        vec![x, y],
        Symbol::new("eps"),
        vec![ax, ay],
    )?;
    system.verify_integrability()?;
    let points = [
        vec![Complex64::ZERO; 2],
        vec![Complex64::from(0.25), Complex64::from(0.125)],
        vec![Complex64::from(0.5), Complex64::from(0.25)],
    ];
    let path = ParameterPath::linear(&points, &[ThresholdPrescription::Straight; 2])?;
    let boundary = [real(2, 1), real(3, 1)];
    let values = system.continue_certified(&path, &q(0, 1), &boundary, p())?;
    certified(&values[0], &real(7, 2));
    certified(&values[1], &real(7, 2));
    let implicit = ParameterPath::linear(&points, &[ThresholdPrescription::Upper; 2])?;
    assert!(
        system
            .continue_certified(&implicit, &q(0, 1), &boundary, p())
            .is_err()
    );
    Ok(())
}

#[test]
fn gaussian_connection_uses_exact_complex_initial_derivative() -> Result<(), FlowError> {
    let x = Symbol::new("x");
    let system = DifferentialEquationSystem::from_complex_matrices(
        x.clone(),
        Symbol::new("eps"),
        vec![vec![c(0)]],
        vec![vec![RationalFunction::variable(x)]],
    )?;
    let path = [Point::new(q(1, 1), q(1, 2)), point(1, 1)];
    let result = system.continue_certified(&path, &q(0, 1), &[real(1, 1)], p())?;
    let expected = ComplexBall::from_rationals(&q(1, 2), &q(1, 8), p()).exp()?;
    certified(&result[0], &expected);
    Ok(())
}

#[test]
fn diagonal_propagator_scales_without_repeating_continuation() -> Result<(), FlowError> {
    let path = [point(0, 1), point(1, 2), point(1, 1)];
    let e = ComplexBall::e(p())?;
    for dimension in [16, 64, 256] {
        let mut matrix = vec![vec![c(0); dimension]; dimension];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = c(1);
        }
        let system =
            DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix)?;
        let initial: Vec<_> = (1..=dimension)
            .map(|i| real(i.try_into().unwrap(), 1))
            .collect();
        let values = system.continue_certified(&path, &q(0, 1), &initial, p())?;
        for (value, boundary) in values.iter().zip(&initial) {
            certified(value, &boundary.mul(&e));
        }
        assert!(
            system
                .continue_certified(&[], &q(0, 1), &initial, p())
                .is_err()
        );
        assert!(
            system
                .continue_certified(&path, &q(0, 1), &initial[1..], p())
                .is_err()
        );
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            system.continue_certified(&path, &q(0, 1), &initial, p())
        });
        assert!(matches!(result, Err(FlowError::Cancelled(e)) if e.is_timeout()));
    }
    Ok(())
}
