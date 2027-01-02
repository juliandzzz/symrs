//! Exact work laws for driven systems initially in Gibbs equilibrium.
//!
//! Work is positive when done on the system, and `beta` is the inverse
//! temperature in units with Boltzmann's constant set to one. Each reverse
//! experiment starts afresh in equilibrium at the forward endpoint.

mod harmonic;
mod two_level;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{DomainCondition, Expr};
use thiserror::Error;

pub use harmonic::{GaussianWork, HarmonicAction, HarmonicDrive};
pub use two_level::{TwoLevelDrive, TwoLevelWork};

/// Invalid parameters for an exact work protocol.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkError {
    #[error("inverse temperature must be positive")]
    NonPositiveInverseTemperature,
    #[error("trap stiffness must be positive")]
    NonPositiveStiffness,
    #[error("relaxation retention at action {action} must lie in [0, 1]")]
    InvalidRetention { action: usize },
    #[error("level-flip probability must lie in [0, 1]")]
    InvalidFlipProbability,
}

fn validate_beta(beta: &BigRational) -> Result<(), WorkError> {
    if beta.is_positive() {
        Ok(())
    } else {
        Err(WorkError::NonPositiveInverseTemperature)
    }
}

fn exp_rational(exponent: BigRational) -> Expr {
    if exponent.is_zero() {
        Expr::integer(1)
    } else {
        symrs::exp(Expr::from_normalized_rational(exponent))
    }
}

fn divide_by_positive(numerator: Expr, denominator: Expr) -> Expr {
    let quotient = numerator
        .div(&denominator)
        .expect("denominator is strictly positive");
    let proved = DomainCondition::canonical_nonzero(&denominator);
    // The evaluator cannot certify transcendental nonzero guards; the models
    // prove this one analytically. Retain all other source conditions.
    quotient.without_conditions().with_conditions(
        quotient
            .domain_conditions()
            .iter()
            .filter(|condition| !proved.contains(condition))
            .cloned(),
    )
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs::math::optimize_for_evaluation;
    use symrs_core::Expr;

    use super::{HarmonicAction::*, HarmonicDrive, TwoLevelDrive, WorkError};

    #[test]
    fn harmonic_two_jumps_propagate_lag_and_covariance() {
        let beta = q(3, 1);
        let drive = HarmonicDrive::new(
            beta.clone(),
            q(2, 1),
            vec![Shift(q(1, 1)), Relax(q(1, 2)), Shift(q(2, 1))],
        )
        .unwrap();
        let forward = drive.forward();
        let reverse = drive.reverse();
        // The second shift sees mean offset -1/2, and the two sampled
        // offsets have covariance (1/2)/(beta*k).
        assert_eq!(forward.mean(), &q(7, 1));
        assert_eq!(forward.variance(), &q(14, 3));
        assert_eq!(reverse, forward);
        assert_eq!(drive.free_energy_change(), q(0, 1));
        assert_eq!(
            forward.moment_generating_function(&q(1, 1)),
            symrs::exp(Expr::from_normalized_rational(q(28, 3)))
        );
        assert_eq!(forward.moment_generating_function(&-beta), Expr::integer(1));
        let width = symrs::sqrt(Expr::from_normalized_rational(q(28, 3)) * symrs::pi());
        let expected_density = |num: Expr| num.div(&width).unwrap().without_conditions();
        assert_eq!(
            forward.density_at(&q(7, 1)).unwrap(),
            expected_density(Expr::integer(1))
        );
        // At w=2 the two Gaussian log-kernels differ by 168/28 = beta*w.
        assert_eq!(
            forward.density_at(&q(2, 1)).unwrap(),
            expected_density(symrs::exp(Expr::from_normalized_rational(q(-75, 28))))
        );
        assert_eq!(
            reverse.density_at(&q(-2, 1)).unwrap(),
            expected_density(symrs::exp(Expr::from_normalized_rational(q(-243, 28))))
        );
        assert_eq!(forward.mass_at(&q(7, 1)), q(0, 1));
        assert!(drive.verify_jarzynski());
        assert!(drive.verify_crooks());
    }

    #[test]
    fn harmonic_three_jumps_include_nonadjacent_covariance() {
        let drive = HarmonicDrive::new(
            q(5, 1),
            q(3, 1),
            vec![
                Shift(q(2, 1)),
                Relax(q(1, 2)),
                Shift(q(-1, 1)),
                Relax(q(1, 3)),
                Shift(q(3, 1)),
            ],
        )
        .unwrap();
        // The independent pair-covariance sum is 14 + 2*(-1 + 1 - 1) = 12.
        assert_eq!(drive.forward().mean(), &q(18, 1));
        assert_eq!(drive.forward().variance(), &q(36, 5));
        assert_eq!(drive.reverse(), drive.forward());
        assert!(drive.verify_crooks());
        assert!(drive.verify_jarzynski());
    }

    #[test]
    fn harmonic_hold_limits_separate_independent_shifts_from_zero_work() {
        let round_trip = |r| {
            HarmonicDrive::new(
                q(3, 1),
                q(2, 1),
                vec![Shift(q(1, 1)), Relax(r), Shift(q(-1, 1))],
            )
            .unwrap()
        };
        let independent = round_trip(q(0, 1));
        assert_eq!(independent.forward().mean(), &q(2, 1));
        assert_eq!(independent.forward().variance(), &q(4, 3));
        let immediate = round_trip(q(1, 1));
        let atom = immediate.forward();
        assert_eq!(atom.variance(), &q(0, 1));
        assert_eq!(atom.mass_at(&q(0, 1)), q(1, 1));
        assert_eq!(atom.mass_at(&q(1, 1)), q(0, 1));
        assert_eq!(atom.density_at(&q(0, 1)), None);
        assert!(immediate.verify_crooks());
        assert!(immediate.verify_jarzynski());
    }

    #[test]
    fn two_level_masses_moments_and_fluctuation_identities() {
        let beta = q(1, 2);
        let drive = TwoLevelDrive::new(beta.clone(), q(2, 1), q(5, 1), q(1, 4)).unwrap();
        let f = drive.forward();
        let r = drive.reverse();
        assert_eq!(
            f.support().cloned().collect::<Vec<_>>(),
            [-2, 0, 3, 5].map(|w| q(w, 1))
        );
        assert_eq!(
            r.support().cloned().collect::<Vec<_>>(),
            [-5, -3, 0, 2].map(|w| q(w, 1))
        );
        let a = (-1.0_f64).exp();
        let b = (-2.5_f64).exp();
        let z_initial = 1.0 + a;
        let z_final = 1.0 + b;
        let expected_delta_f = -2.0 * (z_final / z_initial).ln();
        let delta_f = value(&drive.free_energy_change());
        close(delta_f, expected_delta_f);
        let expected_masses = [a / 4.0, 0.75, 0.75 * a, 0.25];
        let expected_reflected_masses = [0.25, 0.75, 0.75 * b, b / 4.0];
        for ((w, expected_f), expected_r) in f
            .support()
            .zip(expected_masses)
            .zip(expected_reflected_masses)
        {
            let p_f = value(&f.probability(w));
            let p_r = value(&r.probability(&-w));
            close(p_f, expected_f / z_initial);
            close(p_r, expected_r / z_final);
            let work = value(&Expr::from_normalized_rational(w.clone()));
            close(p_f / p_r, (0.5 * (work - delta_f)).exp());
        }
        let mean = (5.0 + 7.0 * a) / (4.0 * z_initial);
        let second = (25.0 + 31.0 * a) / (4.0 * z_initial);
        close(value(&f.mean()), mean);
        close(value(&f.variance()), second - mean * mean);
        assert_eq!(f.moment_generating_function(&q(0, 1)), Expr::integer(1));
        assert_eq!(r.moment_generating_function(&q(0, 1)), Expr::integer(1));
        assert_eq!(
            f.moment_generating_function(&-beta),
            drive.partition_ratio()
        );
        assert!(drive.verify_jarzynski());
        assert!(drive.verify_crooks());
    }

    #[test]
    fn two_level_coalesces_equal_work_and_omits_impossible_atoms() {
        let unchanged = TwoLevelDrive::new(q(1, 1), q(2, 1), q(2, 1), q(1, 4)).unwrap();
        assert_eq!(unchanged.forward().support().len(), 3);
        close(value(&unchanged.forward().probability(&q(0, 1))), 0.75);
        assert!(unchanged.verify_crooks());
        assert!(unchanged.verify_jarzynski());
        let degenerate = TwoLevelDrive::new(q(1, 1), q(0, 1), q(0, 1), q(2, 3)).unwrap();
        let law = degenerate.forward();
        assert_eq!(law.support().len(), 1);
        assert_eq!(law.probability(&q(0, 1)), Expr::integer(1));
        assert_eq!(law.probability(&q(1, 1)), Expr::integer(0));
        assert_eq!(law.variance(), Expr::integer(0));
        assert!(degenerate.verify_crooks());
        for (flip, support) in [(0, [0, 3]), (1, [-2, 5])] {
            let drive = TwoLevelDrive::new(q(1, 1), q(2, 1), q(5, 1), q(flip, 1)).unwrap();
            assert_eq!(
                drive.forward().support().cloned().collect::<Vec<_>>(),
                support.map(|w| q(w, 1))
            );
            assert!(drive.verify_jarzynski());
            assert!(drive.verify_crooks());
        }
    }

    #[test]
    fn invalid_protocol_parameters_are_rejected() {
        assert_eq!(
            HarmonicDrive::new(q(0, 1), q(1, 1), vec![]),
            Err(WorkError::NonPositiveInverseTemperature)
        );
        assert_eq!(
            HarmonicDrive::new(q(1, 1), q(-1, 1), vec![]),
            Err(WorkError::NonPositiveStiffness)
        );
        assert_eq!(
            HarmonicDrive::new(q(1, 1), q(1, 1), vec![Shift(q(1, 1)), Relax(q(3, 2))]),
            Err(WorkError::InvalidRetention { action: 1 })
        );
        assert_eq!(
            TwoLevelDrive::new(q(-1, 1), q(2, 1), q(3, 1), q(0, 1)),
            Err(WorkError::NonPositiveInverseTemperature)
        );
        assert_eq!(
            TwoLevelDrive::new(q(1, 1), q(2, 1), q(3, 1), q(-1, 2)),
            Err(WorkError::InvalidFlipProbability)
        );
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn value(expr: &Expr) -> f64 {
        optimize_for_evaluation(expr)
            .unwrap()
            .eval_point_f64(&[])
            .unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "expected {expected}, got {actual}"
        );
    }
}
