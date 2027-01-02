//! Local interval certificates and exact checks at output precision.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    GaussianRational,
    ball::{self, ComplexBall, KrawczykBox, RealBall},
    complex_exact::evaluate_exact_polynomial,
    rational::univariate_prs::count_real_roots_in_interval,
};

use crate::Symbol;
use crate::math::{
    BinaryPrecision, HighPrecisionComplex, RealAlgebraic, RealAlgebraicLimits,
    refine_real_algebraic_to_width,
};

use super::polynomial::{PolynomialData, power_of_two_reciprocal};
use super::{
    ApproximateRoot, ExactComplexResidual, NumericalRootError, NumericalRootResult,
    ProvedGaussianRationalRoot, RootPrecisionEvidence,
};

impl PolynomialData {
    pub(super) fn check_candidate(
        &self,
        variable: &Symbol,
        candidate: HighPrecisionComplex,
        work_precision: BinaryPrecision,
        tolerance_squared: &BigRational,
        iterations: usize,
    ) -> Result<Option<NumericalRootResult>, NumericalRootError> {
        let precision = candidate.precision();
        let point = GaussianRational::new(
            candidate.real().to_rational(),
            candidate.imaginary().to_rational(),
        )?;
        let residual = ExactComplexResidual(evaluate_exact_polynomial(
            self.dense.coefficients(),
            &point,
        )?);
        if &residual.squared_magnitude() > tolerance_squared {
            return Ok(None);
        }
        if candidate.imaginary().is_zero() {
            if let Some(root) = self.nearby_real(
                point.real_part(),
                residual.real(),
                precision,
                work_precision,
            )? {
                return Ok(Some(NumericalRootResult::ProvedReal(root)));
            }
        } else {
            if !self.isolated_complex(&candidate, &residual, work_precision)? {
                self.check_global_separation(precision)?;
            }
            if residual.is_zero() {
                return Ok(Some(NumericalRootResult::ProvedGaussianRational(
                    ProvedGaussianRationalRoot {
                        polynomial: self.polynomial.clone(),
                        variable: variable.clone(),
                        point,
                    },
                )));
            }
        }
        Ok(Some(NumericalRootResult::Approximate(ApproximateRoot {
            value: candidate,
            residual,
            iterations,
            precision,
        })))
    }

    pub(super) fn nearby_real(
        &self,
        center: &BigRational,
        center_value: &BigRational,
        precision: BinaryPrecision,
        work_precision: BinaryPrecision,
    ) -> Result<Option<RealAlgebraic>, NumericalRootError> {
        let width = power_of_two_reciprocal(precision.bits());
        let region = neighborhood(center.clone(), precision, work_precision)?;
        let mut lower = region.lower();
        let mut upper = region.upper();
        let image = ball::certify_unique_root_1d(
            &region,
            |_| Ok(RealBall::from_rational(center_value, work_precision)),
            |interval| {
                let mut value = RealBall::zero(work_precision);
                for coefficient in self.derivative.coefficients().iter().rev() {
                    crate::check_cancelled()?;
                    value = value
                        .mul(interval)
                        .add(&RealBall::from_rational(coefficient, work_precision));
                }
                Ok(value)
            },
        );
        match image {
            Ok(image) => {
                // Sturm brackets are open, whereas an interval Newton image
                // can be a singleton or have a root on its boundary.
                let pad = &width / BigInt::from(4);
                lower = lower.max(image.lower() - &pad);
                upper = upper.min(image.upper() + pad);
            }
            Err(ball::Error::NoCertificate | ball::Error::Domain(_)) => {
                let mut count =
                    count_real_roots_in_interval(&self.integer, Some(&lower), Some(&upper))?;
                let mut endpoint = None;
                for bound in [&lower, &upper] {
                    if self.integer.eval_sign_at_rational(bound)? == num_bigint::Sign::NoSign {
                        count += 1;
                        endpoint = Some(bound);
                    }
                }
                if count != 1 {
                    self.check_global_separation(precision)?;
                }
                if count == 0 {
                    return Ok(None);
                }
                if count > 1 {
                    return Err(
                        NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                            requested_bits: precision.bits(),
                            evidence: RootPrecisionEvidence::NearbyRealRoots { count },
                        },
                    );
                }
                if let Some(bound) = endpoint {
                    return Ok(Some(RealAlgebraic::from_rational(bound.clone())?));
                }
            }
            Err(error) => return Err(error.into()),
        }
        if center_value.is_zero() {
            return Ok(Some(RealAlgebraic::from_rational(center.clone())?));
        }
        let mut root =
            RealAlgebraic::from_isolating_interval(self.polynomial.clone(), lower, upper)?;
        refine_real_algebraic_to_width(&mut root, &width, RealAlgebraicLimits::unbounded())?;
        Ok(Some(root))
    }

    fn isolated_complex(
        &self,
        candidate: &HighPrecisionComplex,
        residual: &ExactComplexResidual,
        work_precision: BinaryPrecision,
    ) -> Result<bool, NumericalRootError> {
        let precision = candidate.precision();
        let region = [
            neighborhood(candidate.real().to_rational(), precision, work_precision)?,
            neighborhood(
                candidate.imaginary().to_rational(),
                precision,
                work_precision,
            )?,
        ];
        let point = ComplexBall::new(region[0].clone(), region[1].clone());
        let mut derivative = ComplexBall::zero(work_precision);
        for coefficient in self.derivative.coefficients().iter().rev() {
            crate::check_cancelled()?;
            let constant =
                ComplexBall::from_real(RealBall::from_rational(coefficient, work_precision));
            derivative = derivative.mul(&point).add(&constant);
        }
        if derivative.contains_zero() {
            return Ok(false);
        }
        // Complex multiplication by a + ib acts on R² by [[a,-b],[b,a]].
        let (a, b) = derivative.midpoint();
        let norm = a * a + b * b;
        let (re, im) = (a / &norm, b / norm);
        let (a, b) = (derivative.real(), derivative.imaginary());
        let enclosure = KrawczykBox::new(
            &region,
            &[
                RealBall::from_rational(residual.real(), work_precision),
                RealBall::from_rational(residual.imaginary(), work_precision),
            ],
            &[vec![a.clone(), b.neg()], vec![b.clone(), a.clone()]],
            &[vec![re.clone(), im.clone()], vec![-im, re]],
        )?;
        match enclosure.certify() {
            Ok(_) => Ok(true),
            Err(ball::Error::NoCertificate) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }
}

fn neighborhood(
    center: BigRational,
    precision: BinaryPrecision,
    work_precision: BinaryPrecision,
) -> ball::Result<RealBall> {
    let radius = power_of_two_reciprocal(precision.bits()) * BigInt::from(16);
    RealBall::from_midpoint_radius(center, radius, work_precision)
}
