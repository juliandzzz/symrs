use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::high_precision::BinaryPrecision;

use super::super::{MinimalModel, RationalPoint, WeierstrassCurve, enclosure::Ball};
use super::{Duplication, check_projective_size};
use crate::{AntError, Result};

/// Certified Gram matrix for the full-logarithmic-height (BSD) convention.
pub(in crate::elliptic) struct HeightPairing<'a> {
    curve: &'a WeierstrassCurve,
    precision: BinaryPrecision,
    squarefree_delta: bool,
    rows: Vec<Vec<Ball>>,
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
        }
    }

    pub(in crate::elliptic) fn try_insert(
        &mut self,
        basis: &[RationalPoint],
        point: &RationalPoint,
    ) -> Result<bool> {
        let h = self.height(point)?;
        if h.sign() != Some(Ordering::Greater) {
            return Ok(false);
        }
        let mut row = basis
            .iter()
            .enumerate()
            .map(|(i, other)| {
                let sum = self.curve.add(other, point)?;
                Ok(self.height(&sum)?.sub(&h).sub(&self.rows[i][i]).div_int(2))
            })
            .collect::<Result<Vec<_>>>()?;
        row.push(h);
        self.rows.push(row);
        if self.determinant().is_some() {
            return Ok(true);
        }
        self.rows.pop();
        Ok(false)
    }

    pub(in crate::elliptic) fn determinant(&self) -> Option<Ball> {
        let mut rows = self.rows.clone();
        let mut determinant = Ball::integer(1, self.precision);
        for i in 0..rows.len() {
            let pivot = rows[i][i].clone();
            if pivot.sign() != Some(Ordering::Greater) {
                return None;
            }
            determinant = determinant.mul(&pivot);
            for j in i + 1..rows.len() {
                let multiplier = rows[j][i].div(&pivot).expect("positive pivot");
                for k in i + 1..=j {
                    rows[j][k] = rows[j][k].sub(&multiplier.mul(&rows[k][i]));
                }
            }
        }
        Some(determinant)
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
        let Some(lower) = minimum_archimedean_scale(&duplication, self.precision) else {
            return Ok(None);
        };
        let shift = Ball::rational(&lower, self.precision).ln()?.div_int(3);
        let mut minimum = Ball::integer(search_height + 1, self.precision)
            .ln()?
            .add(&shift)
            .endpoints()
            .0;
        for point in candidates {
            if torsion.contains(point) {
                continue;
            }
            let RationalPoint::Affine { x, .. } = point else {
                unreachable!("affine search candidate")
            };
            let h = Ball::integer(
                x.numer().magnitude().max(x.denom().magnitude()).clone(),
                self.precision,
            );
            if h.ln()?.add(&shift).endpoints().0 >= minimum {
                continue;
            }
            minimum = minimum.min(self.height(point)?.endpoints().0);
        }
        if !minimum.is_positive() {
            return Ok(None);
        }
        // Minkowski applied to the inscribed cube in the Euclidean height ball:
        // any rank-r saturated span has Gram determinant at least (min/r)^r.
        let lower_det = (minimum / BigInt::from(rank)).pow(rank as i32);
        let upper_det = self
            .determinant()
            .expect("accepted Gram matrix")
            .endpoints()
            .1;
        let square = (upper_det / lower_det).to_integer();
        Ok(square.sqrt().to_u32())
    }

    fn height(&self, point: &RationalPoint) -> Result<Ball> {
        let RationalPoint::Affine { x, .. } = point else {
            return Ok(Ball::integer(0, self.precision));
        };
        let duplication = Duplication::new(self.curve.invariants());
        if self.squarefree_delta {
            return archimedean_height(x.numer(), x.denom(), &duplication, self.precision);
        }
        let (mut x, mut z) = (x.numer().clone(), x.denom().clone());
        let mut steps = 0;
        while steps < 7 && x.bits().max(z.bits()) < 16_384 {
            (x, z) = duplication.double(&x, &z);
            if z == BigInt::ZERO {
                return Ok(Ball::integer(0, self.precision));
            }
            steps += 1;
        }
        check_projective_size(&x, &z, 65_536)?;
        let scale = 1_u64 << (2 * steps);
        let value = Ball::integer(x.magnitude().max(z.magnitude()).clone(), self.precision)
            .ln()?
            .div_int(scale);
        let tail =
            Ball::integer(duplication.height_difference_bound(), self.precision).div_int(3 * scale);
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
    ) -> Result<Ball> {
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
        Ok(gram.determinant().expect("accepted Gram matrix"))
    }
}

fn archimedean_height(
    x: &BigInt,
    z: &BigInt,
    d: &Duplication<'_>,
    precision: BinaryPrecision,
) -> Result<Ball> {
    // For squarefree Δ every bad fibre is I₁ with trivial component group.
    // A Qₚ point reduces to the smooth locus, so the duplication forms have
    // no common factor on primitive projective x-coordinates at any prime.
    let scale = x.abs().max(z.abs());
    let mut sum = Ball::integer(scale.clone(), precision).ln()?;
    let mut x = Ball::rational(&BigRational::new(x.clone(), scale.clone()), precision);
    let mut z = Ball::rational(&BigRational::new(z.clone(), scale), precision);
    let steps = (precision.bits() / 8).min(42);
    for j in 1..=steps {
        let (f, g) = duplicate(&x, &z, d);
        let m = f.abs().max(&g.abs());
        sum = sum.add(&m.ln()?.div_int(BigInt::from(1) << (2 * j)));
        (x, z) = (f.div(&m)?, g.div(&m)?);
    }
    let tail = Ball::integer(d.height_difference_bound(), precision)
        .div_int(BigInt::from(3) << (2 * steps));
    Ok(sum.widen(&tail))
}

fn minimum_archimedean_scale(
    d: &Duplication<'_>,
    precision: BinaryPrecision,
) -> Option<BigRational> {
    let one = Ball::integer(1, precision);
    for sections in [16, 64, 256] {
        let sample = |i| {
            Ball::integer(i, precision)
                .div_int(sections)
                .hull(&Ball::integer(i + 1, precision).div_int(sections))
        };
        let mut minimum = BigRational::one();
        for i in -sections..sections {
            let u = sample(i);
            let (f, g) = duplicate(&u, &one, d);
            minimum = minimum.min(f.abs().max(&g.abs()).endpoints().0);
            if i >= 0 {
                for x in [&one, &one.neg()] {
                    let (f, g) = duplicate(x, &u, d);
                    minimum = minimum.min(f.abs().max(&g.abs()).endpoints().0);
                }
            }
        }
        if minimum.is_positive() {
            return Some(minimum);
        }
    }
    None
}

fn duplicate(x: &Ball, z: &Ball, d: &Duplication<'_>) -> (Ball, Ball) {
    let x2 = x.pow(2);
    let z2 = z.pow(2);
    let xz = x.mul(z);
    let xz2 = xz.pow(2);
    let xz3 = xz.mul(&z2);
    let f = x2
        .pow(2)
        .sub(&xz2.mul_int(d.b4.clone()))
        .sub(&xz3.mul_int(d.b6 * 2))
        .sub(&z2.pow(2).mul_int(d.b8.clone()));
    let g = x2
        .mul(&xz)
        .mul_int(4)
        .add(&xz2.mul_int(d.b2.clone()))
        .add(&xz3.mul_int(d.b4 * 2))
        .add(&z2.pow(2).mul_int(d.b6.clone()));
    (f, g)
}
