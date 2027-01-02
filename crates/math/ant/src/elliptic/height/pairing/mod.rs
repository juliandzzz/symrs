use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::ball::{
    self, RealBall,
    linear::positive_determinant,
    subdivision::{Branch, Outcome, SubdivisionLimits, subdivide},
};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};
use symrs_core::check_cancelled;

use super::super::{MinimalModel, RationalPoint, WeierstrassCurve, enclosure::reported_value};
use super::Duplication;
use crate::{AntError, Result};

/// Certified Gram matrix for the full-logarithmic-height (BSD) convention.
pub(in crate::elliptic) struct HeightPairing<'a> {
    curve: &'a WeierstrassCurve,
    precision: BinaryPrecision,
    squarefree_delta: bool,
    rows: Vec<Vec<RealBall>>,
    determinant: RealBall,
}

impl<'a> HeightPairing<'a> {
    fn new(
        curve: &'a WeierstrassCurve,
        precision: BinaryPrecision,
        squarefree_delta: bool,
    ) -> Self {
        Self {
            curve,
            precision,
            squarefree_delta,
            rows: Vec::new(),
            determinant: RealBall::one(precision),
        }
    }

    pub(in crate::elliptic) fn try_insert(
        &mut self,
        basis: &[RationalPoint],
        point: &RationalPoint,
    ) -> Result<bool> {
        check_cancelled()?;
        let h = self.height(point)?;
        if !h.is_strictly_positive() {
            return Ok(false);
        }
        let mut row = basis
            .iter()
            .enumerate()
            .map(|(i, other)| {
                let sum = self.curve.add(other, point)?;
                Ok(self
                    .height(&sum)?
                    .sub(&h)
                    .sub(&self.rows[i][i])
                    .div_int(2)?)
            })
            .collect::<Result<Vec<_>>>()?;
        for (previous, entry) in self.rows.iter_mut().zip(&row) {
            previous.push(entry.clone());
        }
        row.push(h);
        self.rows.push(row);
        let result = positive_determinant(&self.rows, self.precision);
        if let Ok(Some(determinant)) = result {
            self.determinant = determinant;
            return Ok(true);
        }
        self.rows.pop();
        for previous in &mut self.rows {
            previous.pop();
        }
        result?;
        Ok(false)
    }

    pub(in crate::elliptic) fn regulator_estimate(
        &self,
        working_bits: u32,
    ) -> Result<(HighPrecisionReal, BigRational)> {
        reported_value(&self.determinant, working_bits)
    }

    pub(in crate::elliptic) fn index_bound(
        &self,
        candidates: &[RationalPoint],
        torsion: &[RationalPoint],
        search_height: u32,
    ) -> Result<Option<u32>> {
        let rank = self.rows.len();
        if rank == 0 {
            return Ok(Some(1));
        }
        if !self.squarefree_delta {
            return Ok(None);
        }
        let duplication = Duplication::new(self.curve.invariants());
        let Some(lower) = minimum_archimedean_scale(&duplication, self.precision)? else {
            return Ok(None);
        };
        let shift = RealBall::from_rational(&lower, self.precision)
            .ln()?
            .div_int(3)?;
        let mut minimum = RealBall::from_integer(u64::from(search_height) + 1, self.precision)
            .ln()?
            .add(&shift)
            .lower();
        for point in candidates {
            check_cancelled()?;
            if torsion.contains(point) {
                continue;
            }
            let RationalPoint::Affine { x, .. } = point else {
                unreachable!("affine search candidate")
            };
            let h = RealBall::from_integer(
                x.numer().magnitude().max(x.denom().magnitude()).clone(),
                self.precision,
            );
            if h.ln()?.add(&shift).lower() >= minimum {
                continue;
            }
            minimum = minimum.min(self.height(point)?.lower());
        }
        if !minimum.is_positive() {
            return Ok(None);
        }
        // Minkowski applied to the inscribed cube in the Euclidean height ball:
        // any rank-r saturated span has Gram determinant at least (min/r)^r.
        let exponent =
            i32::try_from(rank).map_err(|_| AntError::ResourceLimit("height pairing rank"))?;
        let lower_det = (minimum / BigInt::from(rank)).pow(exponent);
        let upper_det = self.determinant.upper();
        let square = (upper_det / lower_det).to_integer();
        Ok(square.sqrt().to_u32())
    }

    fn height(&self, point: &RationalPoint) -> Result<RealBall> {
        let RationalPoint::Affine { x, .. } = point else {
            return Ok(RealBall::zero(self.precision));
        };
        let duplication = Duplication::new(self.curve.invariants());
        if self.squarefree_delta {
            return archimedean_height(x.numer(), x.denom(), &duplication, self.precision);
        }
        let (mut x, mut z) = (x.numer().clone(), x.denom().clone());
        // Exact doubling costs roughly four times as many coordinate bits per step.
        // Keep its work proportional to the requested precision and enclose the remainder.
        let mut scale = BigInt::one();
        let target = BigInt::from(self.precision.bits()) * 32_u32;
        while scale < target {
            check_cancelled()?;
            (x, z) = duplication.double(&x, &z);
            if z == BigInt::ZERO {
                return Ok(RealBall::zero(self.precision));
            }
            scale *= 4;
        }
        let value =
            RealBall::from_integer(x.magnitude().max(z.magnitude()).clone(), self.precision)
                .ln()?
                .div_int(scale.clone())?;
        let tail = RealBall::from_integer(duplication.height_difference_bound()?, self.precision)
            .div_int(scale * 3_u32)?;
        Ok(value.widen(&tail))
    }
}

impl MinimalModel {
    pub(in crate::elliptic) fn height_pairing(
        &self,
        precision: BinaryPrecision,
    ) -> Result<HeightPairing<'_>> {
        let squarefree_delta = self
            .bad_reductions()?
            .iter()
            .all(|(_, r)| r.discriminant_valuation == 1);
        Ok(HeightPairing::new(
            self.curve(),
            precision,
            squarefree_delta,
        ))
    }

    pub(in crate::elliptic) fn regulator(
        &self,
        points: &[RationalPoint],
        precision: BinaryPrecision,
    ) -> Result<RealBall> {
        let mut gram = self.height_pairing(precision)?;
        let mut basis = Vec::new();
        for point in points {
            let point = self.to_minimal(point)?;
            if !gram.try_insert(&basis, &point)? {
                return Err(AntError::InvalidInput(
                    "BSD generators are dependent or not resolved by the height bound",
                ));
            }
            basis.push(point);
        }
        Ok(gram.determinant)
    }
}

fn archimedean_height(
    x: &BigInt,
    z: &BigInt,
    d: &Duplication<'_>,
    precision: BinaryPrecision,
) -> Result<RealBall> {
    // For squarefree Δ every bad fibre is I₁ with trivial component group.
    // A Qₚ point reduces to the smooth locus, so the duplication forms have
    // no common factor on primitive projective x-coordinates at any prime.
    let scale = x.abs().max(z.abs());
    let mut sum = RealBall::from_integer(scale.clone(), precision).ln()?;
    let mut x = RealBall::from_rational(&BigRational::new(x.clone(), scale.clone()), precision);
    let mut z = RealBall::from_rational(&BigRational::new(z.clone(), scale), precision);
    let mut scale = BigInt::one();
    for _ in 0..precision.bits() / 8 {
        check_cancelled()?;
        let (f, g) = duplicate(&x, &z, d)?;
        let m = f.abs().max(&g.abs());
        if !m.is_strictly_positive() {
            break;
        }
        scale *= 4;
        sum = sum.add(&m.ln()?.div_int(scale.clone())?);
        (x, z) = (f.div(&m)?, g.div(&m)?);
    }
    let tail =
        RealBall::from_integer(d.height_difference_bound()?, precision).div_int(scale * 3_u32)?;
    Ok(sum.widen(&tail))
}

fn minimum_archimedean_scale(
    d: &Duplication<'_>,
    precision: BinaryPrecision,
) -> Result<Option<BigRational>> {
    let one = RealBall::one(precision);
    let mut minimum = BigRational::one();
    // By homogeneity, the two charts (u,1) and (1,u), -1 ≤ u ≤ 1, suffice.
    let domain = RealBall::from_bounds(-BigRational::one(), BigRational::one(), precision)?;
    // Starting at width two, bits + 1 bisections reach one grid unit.
    let depth = usize::try_from(precision.bits())
        .ok()
        .and_then(|b| b.checked_add(1))
        .ok_or(AntError::ResourceLimit("height subdivision depth"))?;
    let limits = SubdivisionLimits::unbounded().with_max_depth(depth);
    let initial_width = BigRational::new(1.into(), 16.into());
    let outcome = subdivide(vec![domain], limits, |cell| -> ball::Result<Branch<()>> {
        let u = &cell[0];
        if u.width() > initial_width {
            return Ok(Branch::Split);
        }
        let (f, g) = duplicate(u, &one, d)?;
        let (p, q) = duplicate(&one, u, d)?;
        let lower = f
            .abs()
            .max(&g.abs())
            .lower()
            .min(p.abs().max(&q.abs()).lower());
        if !lower.is_positive() {
            return Ok(Branch::Split);
        }
        if lower < minimum {
            minimum = lower;
        }
        Ok(Branch::Accept)
    })?;
    Ok(matches!(outcome, Outcome::Covered { .. }).then_some(minimum))
}

fn duplicate(
    x: &RealBall,
    z: &RealBall,
    d: &Duplication<'_>,
) -> ball::Result<(RealBall, RealBall)> {
    let x2 = x.checked_pow_u32(2)?;
    let z2 = z.checked_pow_u32(2)?;
    let z4 = z2.checked_pow_u32(2)?;
    let xz = x.mul(z);
    let xz2 = xz.checked_pow_u32(2)?;
    let xz3 = xz.mul(&z2);
    let f = x2
        .checked_pow_u32(2)?
        .sub(&xz2.mul_int(d.b4.clone()))
        .sub(&xz3.mul_int(d.b6 * 2))
        .sub(&z4.mul_int(d.b8.clone()));
    let g = x2
        .mul(&xz)
        .mul_int(4)
        .add(&xz2.mul_int(d.b2.clone()))
        .add(&xz3.mul_int(d.b4 * 2))
        .add(&z4.mul_int(d.b6.clone()));
    Ok((f, g))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::rational;

    #[test]
    fn rejected_point_preserves_pairing_for_later_independent_point() {
        let curve = WeierstrassCurve::from_integers([0, 1, 1, -2, 0]).unwrap();
        let model = MinimalModel::new(&curve).unwrap();
        let mut pairing = model
            .height_pairing(BinaryPrecision::new(192).unwrap())
            .unwrap();
        let p = RationalPoint::Affine {
            x: rational(0),
            y: rational(0),
        };
        let q = RationalPoint::Affine {
            x: rational(-1),
            y: rational(1),
        };
        assert!(pairing.try_insert(&[], &p).unwrap());
        let first = pairing.regulator_estimate(32).unwrap();
        let basis = std::slice::from_ref(&p);
        assert!(!pairing.try_insert(basis, &p).unwrap());
        assert_eq!(pairing.regulator_estimate(32).unwrap(), first);
        assert!(pairing.try_insert(basis, &q).unwrap());
        let (value, error) = pairing.regulator_estimate(32).unwrap();
        assert!(value.to_rational() > error);
    }
}
