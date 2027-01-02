//! Rank certificates, bounded point search, and saturation modulo good primes.

mod saturation;
mod search;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};
use symrs_algebra::modular::Zp64;

use super::{
    MinimalModel, RationalPoint, TorsionLimits, TwoIsogenyDescentLimits, WeierstrassCurve, rational,
};
use crate::{AntError, Result};

/// Limits for integral-model point enumeration and the local saturation search.
#[derive(Clone, Copy, Debug)]
pub struct MordellWeilLimits {
    max_height: u32,
    max_prime_saturation: u32,
    working_bits: u32,
}

impl Default for MordellWeilLimits {
    fn default() -> Self {
        Self {
            max_height: 32,
            max_prime_saturation: 13,
            working_bits: 56,
        }
    }
}

impl MordellWeilLimits {
    /// Bounds `max(|numerator(x)|, denominator(x))` on the minimal model.
    #[must_use]
    pub const fn with_max_height(mut self, height: u32) -> Self {
        self.max_height = height;
        self
    }

    #[must_use]
    pub const fn with_max_prime_saturation(mut self, prime: u32) -> Self {
        self.max_prime_saturation = prime;
        self
    }

    #[must_use]
    pub const fn with_working_bits(mut self, bits: u32) -> Self {
        self.working_bits = bits;
        self
    }

    fn precision(self) -> Result<BinaryPrecision> {
        if self.working_bits == 0 {
            return Err(AntError::InvalidInput(
                "Mordell–Weil precision must be positive",
            ));
        }
        let bits = self
            .working_bits
            .checked_mul(4)
            .and_then(|n| n.checked_add(96))
            .ok_or(AntError::ResourceLimit("Mordell–Weil precision"))?;
        Ok(BinaryPrecision::new(bits)?)
    }
}

/// A basis of a certified independent subgroup, not automatically of the entire free part.
#[derive(Clone, Debug)]
pub struct MordellWeilBasis {
    pub torsion_generators: Vec<RationalPoint>,
    pub free_generators: Vec<RationalPoint>,
    pub regulator: HighPrecisionReal,
    pub regulator_error_bound: BigRational,
    pub rank_lower_bound: u32,
    pub rank_upper_bound: Option<u32>,
    /// Primes for which saturation was proved by reduction, not merely attempted.
    pub saturation_primes_checked: Vec<u32>,
    /// Upper bound for the index in the saturation of the free span, when available.
    pub saturation_index_bound: Option<u32>,
}

impl MordellWeilBasis {
    pub fn is_rank_certified(&self) -> bool {
        self.rank_upper_bound == Some(self.rank_lower_bound)
    }

    pub fn is_saturated(&self) -> bool {
        self.saturation_index_bound.is_some_and(|bound| {
            (2..=bound).all(|p| {
                Zp64::new(u64::from(p)).is_none() || self.saturation_primes_checked.contains(&p)
            })
        })
    }
}

/// Exact and bounded arithmetic of the rational point group.
pub trait MordellWeilExt: super::sealed::Curve {
    /// Finds rational points up to the configured naive x-height on the minimal model.
    /// Only one point from each pair `P, -P` is reported; infinity is not included.
    fn rational_points(&self, limits: MordellWeilLimits) -> Result<Vec<RationalPoint>> {
        symrs_core::check_cancelled()?;
        MinimalModel::new(self.as_curve())?.bounded_points(limits.max_height)
    }

    /// Finds independent points, bounds the rank by descent, and tests small-prime saturation.
    fn mordell_weil_basis(&self, limits: MordellWeilLimits) -> Result<MordellWeilBasis> {
        symrs_core::check_cancelled()?;
        let precision = limits.precision()?;
        MinimalModel::new(self.as_curve())?.compute_mordell_weil_basis(limits, precision)
    }
}

impl MordellWeilExt for WeierstrassCurve {}

impl MinimalModel {
    fn bounded_points(&self, max_height: u32) -> Result<Vec<RationalPoint>> {
        search::points(self.curve(), max_height)?
            .iter()
            .map(|p| self.from_minimal(p))
            .collect()
    }

    fn compute_mordell_weil_basis(
        &self,
        limits: MordellWeilLimits,
        precision: BinaryPrecision,
    ) -> Result<MordellWeilBasis> {
        let curve = self.curve();
        let torsion = curve.torsion_subgroup(TorsionLimits::default())?;
        let torsion_generators =
            search::torsion_generators(curve, torsion.points(), torsion.invariant_factors());
        let rank_upper_bound = self.mw_rank_bound(torsion.points())?;
        let mut gram = self.height_pairing(precision)?;
        let mut basis = Vec::new();
        let candidates = if rank_upper_bound == Some(0) {
            Vec::new()
        } else {
            search::points(curve, limits.max_height)?
        };
        for point in &candidates {
            if Some(basis.len() as u32) == rank_upper_bound {
                break;
            }
            if !torsion.points().contains(point) && gram.try_insert(&basis, point)? {
                basis.push(point.clone());
            }
        }
        let before = basis.clone();
        let mut saturation_index_bound =
            gram.index_bound(&candidates, torsion.points(), limits.max_height)?;
        let cap = saturation_index_bound
            .unwrap_or(u32::MAX)
            .min(limits.max_prime_saturation);
        let saturation_primes_checked =
            saturation::saturate(curve, &mut basis, torsion.points(), &candidates, cap)?;
        if basis != before {
            gram = self.height_pairing(precision)?;
            for (i, p) in basis.iter().enumerate() {
                if !gram.try_insert(&basis[..i], p)? {
                    return Err(AntError::ResourceLimit(
                        "saturated height pairing precision",
                    ));
                }
            }
            saturation_index_bound =
                gram.index_bound(&candidates, torsion.points(), limits.max_height)?;
        }
        let (regulator, regulator_error_bound) = gram.regulator_estimate(limits.working_bits)?;
        let transport = |points: &[RationalPoint]| {
            points
                .iter()
                .map(|p| self.from_minimal(p))
                .collect::<Result<_>>()
        };
        Ok(MordellWeilBasis {
            torsion_generators: transport(&torsion_generators)?,
            free_generators: transport(&basis)?,
            regulator,
            regulator_error_bound,
            rank_lower_bound: basis.len() as u32,
            rank_upper_bound,
            saturation_primes_checked,
            saturation_index_bound,
        })
    }

    fn mw_rank_bound(&self, torsion: &[RationalPoint]) -> Result<Option<u32>> {
        let curve = self.curve();
        let rank = if let Some(root) = search::two_torsion_x(curve, torsion) {
            let inv = curve.invariants();
            let a = &inv.b2 + &root * BigInt::from(12);
            let b = root.pow(2) * BigInt::from(48)
                + &inv.b2 * &root * BigInt::from(8)
                + &inv.b4 * BigInt::from(8);
            let transformed = WeierstrassCurve::new([rational(0), a, rational(0), b, rational(0)])?;
            // This pass needs only local obstructions, not a second rational point search.
            let descent = TwoIsogenyDescentLimits::default().with_max_witness_height(0);
            transformed
                .two_isogeny_descent(descent)
                .map(|bound| Some(bound.rank_upper_bound()))
        } else {
            self.cubic_rank_bound()
        };
        match rank {
            Err(AntError::ResourceLimit(_) | AntError::Unsupported(_)) => Ok(None),
            result => result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_accepts_extended_search_and_precision_limits() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let limits = MordellWeilLimits::default()
            .with_max_height(4097)
            .with_max_prime_saturation(131)
            .with_working_bits(513);
        let basis = curve.mordell_weil_basis(limits).unwrap();
        assert_eq!(basis.rank_upper_bound, Some(0));
        assert!(basis.regulator.precision().bits() >= 513);
        assert!(
            curve
                .mordell_weil_basis(limits.with_working_bits(u32::MAX))
                .is_err()
        );
    }

    #[test]
    fn point_search_observes_cancellation_at_large_heights() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            search::points(&curve, u32::MAX)
        });
        assert!(matches!(result, Err(AntError::Cancelled(_))));
    }
}
