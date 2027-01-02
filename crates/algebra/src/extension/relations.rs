//! Integer relation discovery for certified complex approximations.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::check_cancelled;

use crate::ball::{ComplexBall, RealBall};
use crate::fields::generic_ring::{AlgebraError, AlgebraResult};
use crate::linear::lattice::{self, ExactReductionError};

/// Finds short integer vectors `a` compatible with `sum(a[j] * values[j]) = 0`.
///
/// The final two lattice coordinates are rounded real and imaginary parts,
/// scaled to the least absolute accuracy of the inputs. Every retained row
/// passes an independent interval check using the original balls. This is a
/// necessary condition, **not** a proof, even for arbitrarily narrow balls.
/// The search need not find every relation (or any particular relation).
pub fn integer_relation_candidates(values: &[ComplexBall]) -> AlgebraResult<Vec<Vec<BigInt>>> {
    check_cancelled()?;
    let n = values.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let cols = n
        .checked_add(2)
        .ok_or(AlgebraError::Unable("lattice width"))?;
    n.checked_mul(cols)
        .and_then(|len| std::alloc::Layout::array::<BigInt>(len).ok())
        .ok_or(AlgebraError::Unable("lattice size"))?;
    let bits = values
        .iter()
        .flat_map(|z| [z.real(), z.imaginary()])
        .map(|x| {
            let r = x.radius();
            if r.is_zero() {
                return x.precision().bits();
            }
            let accuracy = r.denom().bits().saturating_sub(r.numer().bits());
            u64::from(x.precision().bits()).min(accuracy) as u32
        })
        .min()
        .unwrap_or_default();
    let coordinates = values
        .iter()
        .map(|z| [z.real().midpoint(), z.imaginary().midpoint()]);
    let (rows, _) =
        lattice::reduced_relation_rows(coordinates, bits).map_err(|error| match error {
            ExactReductionError::Cancelled(reason) => reason.into(),
            ExactReductionError::InvalidRow(_) => AlgebraError::Unable("dependent relation basis"),
        })?;
    let mut candidates = Vec::new();
    for row in rows {
        check_cancelled()?;
        if integer_relation_residual(values, &row)?.contains_zero() {
            candidates.push(row);
        }
    }
    Ok(candidates)
}

/// Exact rectangular image of an integer linear form, without grid rounding.
pub fn integer_relation_residual(
    values: &[ComplexBall],
    coefficients: &[BigInt],
) -> AlgebraResult<ComplexBall> {
    if values.is_empty() || values.len() != coefficients.len() {
        return Err(AlgebraError::Domain(
            "expected one weight per nonempty input",
        ));
    }
    let component = |part: fn(&ComplexBall) -> &RealBall| {
        let mut midpoint = BigRational::zero();
        let mut radius = BigRational::zero();
        let mut precision = values[0].precision();
        for (z, c) in values.iter().zip(coefficients) {
            check_cancelled()?;
            if z.precision().bits() < precision.bits() {
                precision = z.precision();
            }
            if !c.is_zero() {
                midpoint += part(z).midpoint() * c;
                radius += part(z).radius() * c.abs();
            }
        }
        RealBall::from_midpoint_radius(midpoint, radius, precision)
            .map_err(|_| AlgebraError::Unable("invalid relation radius"))
    };
    Ok(ComplexBall::new(
        component(ComplexBall::real)?,
        component(ComplexBall::imaginary)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BinaryPrecision;
    use num_traits::One;

    #[test]
    fn candidates_preserve_reduced_row_order_and_signs() {
        let one = ComplexBall::one(BinaryPrecision::new(64).unwrap());
        let rows = integer_relation_candidates(&[one.clone(), one.clone(), one]).unwrap();
        assert_eq!(rows, [[-1, 1, 0], [-1, 0, 1]].map(|r| r.map(BigInt::from)));
    }

    #[test]
    fn relation_uses_both_coordinates_and_checks_the_actual_radii() {
        for bits in [64, 256, 1024] {
            let p = BinaryPrecision::new(bits).unwrap();
            let z = ComplexBall::new(RealBall::pi(p).unwrap(), RealBall::e(p).unwrap());
            let w = ComplexBall::new(z.imaginary().neg(), z.real().clone());
            let y = ComplexBall::new(
                z.real().mul_int(127).sub(&w.real().mul_int(19)),
                z.imaginary().mul_int(127).sub(&w.imaginary().mul_int(19)),
            );
            let rows = integer_relation_candidates(&[z, w, y]).unwrap();
            let found = rows
                .iter()
                .any(|r| r[2].abs().is_one() && r[0] == -&r[2] * 127 && r[1] == &r[2] * 19);
            assert!(found);
        }
        let p = BinaryPrecision::new(64).unwrap();
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 512);
        let z = ComplexBall::from_real(RealBall::from_rational(&tiny, p));
        assert!(integer_relation_candidates(&[z]).unwrap().is_empty());
    }
}
