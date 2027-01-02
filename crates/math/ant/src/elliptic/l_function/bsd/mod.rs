//! BSD leading-term comparison using the arithmetic of the minimal curve.

use num_bigint::BigUint;
use symrs_algebra::ball::RealBall;

use super::super::TorsionLimits;
use super::{AnalyticCurve, AnalyticRankReport, LFunctionResult, period};
use crate::{AntError, Result};
use symrs_algebra::high_precision::BinaryPrecision;

/// Numerical BSD comparison. The predicted Sha value is conditional on the supplied generators.
#[derive(Clone, Debug)]
pub struct BsdReport {
    pub real_period: LFunctionResult,
    pub tamagawa_product: BigUint,
    pub torsion_order: usize,
    pub analytic_rank: AnalyticRankReport,
    pub leading_coefficient: Option<LFunctionResult>,
    pub regulator: Option<LFunctionResult>,
    pub predicted_sha: Option<LFunctionResult>,
}

impl AnalyticCurve {
    pub(super) fn compare_bsd(
        &self,
        regulator_provider: Option<(usize, impl FnOnce(BinaryPrecision) -> Result<RealBall>)>,
    ) -> Result<BsdReport> {
        let limits = self.limits;
        let (analytic_rank, leading) = self.rank()?;
        let period = period::real_period(&self.curve, self.rate.precision())?;
        let tamagawa_product: BigUint = self
            .bad
            .values()
            .map(|local| BigUint::from(local.tamagawa))
            .product();
        let torsion_order = self
            .curve
            .torsion_subgroup(TorsionLimits::default())?
            .points()
            .len();
        let regulator = match (analytic_rank.rank, regulator_provider) {
            (Some(0), None) => Some(RealBall::one(period.precision())),
            (Some(r), Some((count, evaluate))) if r == count => Some(evaluate(period.precision())?),
            (_, Some(_)) => {
                return Err(AntError::InvalidInput(
                    "BSD generators must match the certified analytic rank",
                ));
            }
            _ => None,
        };
        // The regulator uses the full x-height (the BSD pairing).
        let predicted_sha = if let (Some(leading), Some(regulator)) = (&leading, &regulator) {
            let sha = leading
                .mul_int(BigUint::from(torsion_order).pow(2))
                .div(&period.mul(regulator).mul_int(tamagawa_product.clone()))?;
            Some(LFunctionResult::report(&sha, limits)?)
        } else {
            None
        };
        Ok(BsdReport {
            real_period: LFunctionResult::enclose(&period, limits)?,
            tamagawa_product,
            torsion_order,
            analytic_rank,
            leading_coefficient: leading
                .as_ref()
                .map(|c| LFunctionResult::enclose(c, limits))
                .transpose()?,
            regulator: regulator
                .as_ref()
                .map(|c| LFunctionResult::report(c, limits))
                .transpose()?,
            predicted_sha,
        })
    }
}
