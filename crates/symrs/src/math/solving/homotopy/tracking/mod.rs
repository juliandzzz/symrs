mod certificate;
mod evaluate;
mod numerical;

use num_rational::BigRational;
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;

use super::{HomotopyError, HomotopyLimits, Result};
use certificate::boxes;
use evaluate::{Evaluator, Scalar};
use numerical::Approx;

pub(super) struct LiftedSystem {
    approximate: Evaluator<Approx>,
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
            Approx::ZERO,
            Approx::ONE,
            Approx::imaginary(bend),
            |value| {
                Approx::rational(value)
                    .ok_or(HomotopyError::ResourceLimit("floating coefficient range"))
            },
        )?;
        let imaginary_bend = RealBall::from_rational(&dyadic(bend), precision);
        let rigorous = Evaluator::new(
            supports,
            coefficients,
            powers,
            ComplexBall::zero(precision),
            ComplexBall::one(precision),
            ComplexBall::new(RealBall::zero(precision), imaginary_bend),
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

    pub(super) fn track(
        &self,
        seed: &[ComplexBall],
        limits: HomotopyLimits,
    ) -> Result<Option<Vec<ComplexBall>>> {
        let mut point = seed.to_vec();
        let mut t = 0.0;
        let mut step = 0.125_f64;
        let mut accepted = 0;
        for _ in 0..limits.max_steps_per_path {
            let next = (t + step).min(1.0);
            if next <= t {
                return Ok(None);
            }
            if let Some(endpoint) = self.advance(&point, t, next, limits.max_newton_iterations)? {
                if next == 1.0 {
                    return Ok(Some(endpoint));
                }
                t = next;
                point = endpoint;
                accepted += 1;
                if accepted == 3 {
                    step = (step * 2.0).min(0.25);
                    accepted = 0;
                }
            } else {
                step *= 0.5;
                accepted = 0;
            }
        }
        Ok(None)
    }

    fn advance(
        &self,
        previous: &[ComplexBall],
        start: f64,
        end: f64,
        newton_iterations: usize,
    ) -> Result<Option<Vec<ComplexBall>>> {
        let Some(x) = previous
            .iter()
            .map(Approx::midpoint)
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let Some(y) = self.approximate.propose(&x, start, end, newton_iterations) else {
            return Ok(None);
        };
        let middle: Vec<_> = x
            .iter()
            .zip(&y)
            .map(|(p, q)| p.scaled(0.5).add(&q.scaled(0.5)))
            .collect();
        let midpoint = 0.5 * (start + end);
        let Some(inverse) = self.approximate.preconditioner(midpoint, &middle) else {
            return Ok(None);
        };
        let interval = RealBall::from_bounds(dyadic(start), dyadic(end), self.precision)?;
        let movement = x
            .iter()
            .zip(&y)
            .map(|(p, q)| p.sub(q).size())
            .fold(0.0, f64::max);
        let scale = y.iter().map(|z| z.size()).fold(1.0, f64::max);
        let roundoff = 64.0 * f64::EPSILON * scale;
        for expansion in [1.0, 4.0, 16.0] {
            let radius = expansion * (0.25 * movement + 16.0 * roundoff);
            let Some(start_box) = boxes(&x, radius, self.precision) else {
                return Ok(None);
            };
            let Some(end_box) = boxes(&y, radius, self.precision) else {
                return Ok(None);
            };
            // The input enclosure links this tube to the exact start or previous root.
            if encloses(&start_box, previous)
                && self
                    .rigorous
                    .certify_segment(&interval, &start_box, &end_box, &inverse)?
                && let Some(endpoint) = self.endpoint(&y, end, &end_box, roundoff)?
            {
                return Ok(Some(endpoint));
            }
        }
        Ok(None)
    }

    fn endpoint(
        &self,
        y: &[Approx],
        time: f64,
        tube: &[ComplexBall],
        roundoff: f64,
    ) -> Result<Option<Vec<ComplexBall>>> {
        let Some(inverse) = self.approximate.preconditioner(time, y) else {
            return Ok(None);
        };
        let t = RealBall::from_rational(&dyadic(time), self.precision);
        for expansion in [1.0, 4.0, 16.0, 64.0, 256.0] {
            let Some(region) = boxes(y, roundoff * expansion, self.precision) else {
                return Ok(None);
            };
            if !encloses(tube, &region) {
                break;
            }
            if let Some(image) = self.rigorous.certify_endpoint(&t, &region, &inverse)? {
                return Ok(Some(image));
            }
        }
        Ok(None)
    }
}

fn dyadic(value: f64) -> BigRational {
    BigRational::from_float(value).expect("finite dyadic arc parameter")
}

fn encloses(outer: &[ComplexBall], inner: &[ComplexBall]) -> bool {
    outer.iter().zip(inner).all(|(a, b)| a.encloses(b))
}
