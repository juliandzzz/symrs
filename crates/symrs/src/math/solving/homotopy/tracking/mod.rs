mod certificate;
mod evaluate;
mod numerical;

use num_rational::BigRational;
use rayon::prelude::*;
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::linear::numeric::Complex64;

use super::{CertifiedRoot, HomotopyError, HomotopyLimits, Result};

use evaluate::Evaluator;

pub(super) struct LiftedSystem {
    approximate: Evaluator<Complex64>,
    rigorous: Evaluator<ComplexBall>,
    precision: BinaryPrecision,
}

impl LiftedSystem {
    pub(super) fn new(
        supports: &[Vec<Vec<u32>>],
        coefficients: &[Vec<BigRational>],
        powers: &[Vec<u32>],
        bend: f64,
        precision: BinaryPrecision,
    ) -> Result<Self> {
        let approximate = Evaluator::new(
            supports,
            coefficients,
            powers,
            Complex64::new(0.0, bend),
            |value| {
                numerical::rational(value)
                    .map(Complex64::from)
                    .ok_or(HomotopyError::ResourceLimit("floating coefficient range"))
            },
        )?;
        let rigorous = Evaluator::new(
            supports,
            coefficients,
            powers,
            ComplexBall::zero(precision),
            |value| {
                Ok(ComplexBall::from_real(RealBall::from_rational(
                    value, precision,
                )))
            },
        )?;
        Ok(Self {
            approximate,
            rigorous,
            precision,
        })
    }

    pub(super) fn track_paths(
        &self,
        cell: usize,
        seeds: &[Vec<ComplexBall>],
        limits: HomotopyLimits,
    ) -> Vec<Result<CertifiedRoot>> {
        let solve = |(path, seed): (usize, &Vec<ComplexBall>)| {
            self.track(seed, limits)?
                .map(CertifiedRoot)
                .ok_or(HomotopyError::PathTracking { cell, path })
        };
        // Keep path order so reporting a failed certificate does not depend on scheduling.
        if seeds.len() >= 3 {
            let active = symrs_core::ActiveCancellation::snapshot();
            seeds
                .par_iter()
                .enumerate()
                .map(|seed| active.enter(|| solve(seed)))
                .collect()
        } else {
            seeds.iter().enumerate().map(solve).collect()
        }
    }

    fn track(
        &self,
        seed: &[ComplexBall],
        limits: HomotopyLimits,
    ) -> Result<Option<Vec<ComplexBall>>> {
        symrs_core::check_cancelled()?;
        let Some(mut point) = seed
            .iter()
            .map(numerical::midpoint)
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let mut t = 0.0_f64;
        if limits.max_newton_iterations == 0 {
            return Ok(None);
        }
        let mut step = 0.125_f64;
        for _ in 0..limits.max_steps_per_path {
            symrs_core::check_cancelled()?;
            let next = (t + step).min(1.0);
            if next <= t {
                // Loss of numerical rank can stall continuation before the
                // target is reachable in binary64. Try a ball Newton solve
                // from the last accepted point on this individual path.
                return Ok(self.rigorous.certify_endpoint(
                    &point,
                    None,
                    self.precision,
                    limits.max_newton_iterations,
                )?);
            }
            let Some(candidate) =
                self.approximate
                    .propose(&point, t, next, limits.max_newton_iterations)?
            else {
                step *= 0.5;
                continue;
            };
            if next == 1.0 {
                let inverse = self.approximate.preconditioner(next, &candidate)?;
                let result = self.rigorous.certify_endpoint(
                    &candidate,
                    inverse.as_deref(),
                    self.precision,
                    limits.max_newton_iterations,
                )?;
                return Ok(result);
            }
            point = candidate;
            t = next;
            step *= 1.5;
        }
        Ok(None)
    }
}
