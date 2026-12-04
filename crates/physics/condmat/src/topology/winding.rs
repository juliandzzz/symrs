//! Chiral winding in the convention `H = [[0, q*], [q, 0]]`.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use symrs_algebra::complex_exact::GaussianRational;
use thiserror::Error;

#[derive(Debug, Error, Eq, PartialEq)]
pub enum WindingError {
    #[error("a polygonal loop requires at least three vertices")]
    TooFewVertices,
    #[error("a chiral gap closes on the loop")]
    GapClosing,
}

/// Exact continuum SSH winding for `q(k)=intracell + intercell exp(ik)`.
/// The argument principle counts the zero of this affine polynomial inside the unit disk.
pub fn ssh_winding(
    intracell: &GaussianRational,
    intercell: &GaussianRational,
) -> Result<u8, WindingError> {
    use std::cmp::Ordering;
    match intracell.norm_squared().cmp(&intercell.norm_squared()) {
        Ordering::Less => Ok(1),
        Ordering::Greater => Ok(0),
        Ordering::Equal => Err(WindingError::GapClosing),
    }
}

/// Signed winding of the *polygon* obtained by straight-line interpolation of q values
/// (or det q for a multiband off-diagonal block), including the closing edge.
/// A winding of non-affine interpolants between the supplied values is not inferred.
pub fn polygon_winding(vertices: &[GaussianRational]) -> Result<BigInt, WindingError> {
    if vertices.len() < 3 {
        return Err(WindingError::TooFewVertices);
    }
    let mut winding = BigInt::zero();
    for (a, b) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
        let relative = a.conjugate() * b.clone();
        let cross = relative.imaginary_part();
        if cross.is_zero() && !relative.real_part().is_positive() {
            return Err(WindingError::GapClosing);
        }
        let (above_a, above_b) = (
            a.imaginary_part().is_positive(),
            b.imaginary_part().is_positive(),
        );
        if !above_a && above_b && cross.is_positive() {
            winding += 1;
        }
        if above_a && !above_b && cross.is_negative() {
            winding -= 1;
        }
    }
    Ok(winding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use GaussianRational as G;
    #[test]
    fn ssh_phase_and_gap_closure_are_exact() {
        for (t1, t2, expected) in [
            (1, 2, Ok(1)),
            (-3, 2, Ok(0)),
            (-2, 2, Err(WindingError::GapClosing)),
            (0, 0, Err(WindingError::GapClosing)),
        ] {
            assert_eq!(
                ssh_winding(&G::from_integer(t1), &G::from_integer(t2)),
                expected
            );
        }
    }
    #[test]
    fn winding_resolves_more_than_a_wannier_center_parity() {
        let square = [
            G::one(),
            G::imaginary_unit(),
            -G::one(),
            -G::imaginary_unit(),
        ];
        let twice = square
            .iter()
            .rev()
            .cycle()
            .take(8)
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(polygon_winding(&twice), Ok((-2).into()));
        assert_eq!(
            polygon_winding(&[G::one(), -G::one(), G::imaginary_unit()]),
            Err(WindingError::GapClosing)
        );
    }
}
