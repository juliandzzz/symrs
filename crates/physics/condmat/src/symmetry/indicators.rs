//! Inversion and rotation eigenvalue indicators, and compatibility tests for supplied TQC data.

use num_bigint::{BigInt, BigUint};
use num_traits::Zero;
use thiserror::Error;

/// Inversion eigenvalue of **one** state in an occupied Kramers pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Parity {
    Even,
    Odd,
}

/// Rotation eigenvalue labels at the inequivalent little-group momenta (counterclockwise generators).
/// Label `j` for an order-`m` rotation means exp[iπ(2j + F)/m], where F=1 for spinful bands.
pub enum RotationEigenvalues<'a> {
    /// Γ, X, Y, M (all C2).
    C2([&'a [u8]; 4]),
    /// Γ, K, K′ (all C3).
    C3([&'a [u8]; 3]),
    /// Γ and M (C4), X (C2).
    C4([&'a [u8]; 3]),
    /// Γ (C6), K (C3), M (C2).
    C6([&'a [u8]; 3]),
}

/// Branching constraints and elementary band representations (EBRs) in one irrep ordering.
#[derive(Debug)]
pub struct CompatibilityTable {
    irreps: usize,
    relations: Vec<Vec<BigInt>>,
    generators: Vec<Vec<BigUint>>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum IndicatorError {
    #[error("the occupied rank must agree at all symmetry momenta")]
    InconsistentFilling,
    #[error("eigenvalue label {label} is outside 0..{order}")]
    RotationLabel { label: u8, order: u8 },
    #[error("irrep vector, relation, or EBR has the wrong dimension")]
    Shape,
    #[error("an input EBR violates a supplied compatibility relation")]
    IncompatibleGenerator,
}

/// Fu–Kane invariant from four TRIM. Inner slices contain one parity per occupied Kramers pair.
pub fn fu_kane_2d(parities: [&[Parity]; 4]) -> Result<u8, IndicatorError> {
    let bits = trim_bits(parities)?;
    Ok(bits.into_iter().fold(0, |a, b| a ^ b))
}

/// Returns `[ν0, ν1, ν2, ν3]`. TRIM `(n1,n2,n3)/2` has index `n1 + 2 n2 + 4 n3`.
pub fn fu_kane_3d(parities: [&[Parity]; 8]) -> Result<[u8; 4], IndicatorError> {
    let bits = trim_bits(parities)?;
    Ok(std::array::from_fn(|axis| {
        bits.iter()
            .enumerate()
            .filter(|(i, _)| axis == 0 || i & (1 << (axis - 1)) != 0)
            .fold(0, |a, (_, b)| a ^ b)
    }))
}

impl RotationEigenvalues<'_> {
    /// Returns C modulo n, equivalently the phase exp(2πi C/n), for a gapped Cn-symmetric 2D insulator.
    pub fn chern_residue(&self, spinful: bool) -> Result<u8, IndicatorError> {
        let (points, orders, n): (&[&[u8]], &[u8], u8) = match self {
            Self::C2(p) => (p, &[2, 2, 2, 2], 2),
            Self::C3(p) => (p, &[3, 3, 3], 3),
            Self::C4(p) => (p, &[4, 4, 2], 4),
            Self::C6(p) => (p, &[6, 3, 2], 6),
        };
        let occupied = points[0].len();
        let f = u8::from(spinful);
        let mut exponent = if n != 2 && spinful && occupied % 2 == 1 {
            n
        } else {
            0
        };
        for (&bands, &order) in points.iter().zip(orders) {
            if bands.len() != occupied {
                return Err(IndicatorError::InconsistentFilling);
            }
            for &label in bands {
                if label >= order {
                    return Err(IndicatorError::RotationLabel { label, order });
                }
                exponent = (exponent + (2 * label + f) * (n / order)) % (2 * n);
            }
        }
        Ok(exponent / 2)
    }
}

impl CompatibilityTable {
    /// Rows encode signed differences of restriction multiplicities on a common line/plane;
    /// each generator is a column of nonnegative irrep counts for an EBR.
    pub fn new(
        irreps: usize,
        relations: Vec<Vec<BigInt>>,
        generators: Vec<Vec<BigUint>>,
    ) -> Result<Self, IndicatorError> {
        if irreps == 0
            || relations.iter().any(|r| r.len() != irreps)
            || generators.iter().any(|g| g.len() != irreps)
        {
            return Err(IndicatorError::Shape);
        }
        let table = Self {
            irreps,
            relations,
            generators,
        };
        for generator in &table.generators {
            if !table.is_compatible(generator)? {
                return Err(IndicatorError::IncompatibleGenerator);
            }
        }
        Ok(table)
    }

    /// Checks all supplied endpoint-to-line restrictions, not sufficiency for an atomic insulator.
    pub fn is_compatible(&self, bands: &[BigUint]) -> Result<bool, IndicatorError> {
        if bands.len() != self.irreps {
            return Err(IndicatorError::Shape);
        }
        Ok(self.relations.iter().all(|row| {
            row.iter()
                .zip(bands)
                .map(|(r, b)| r * BigInt::from(b.clone()))
                .sum::<BigInt>()
                .is_zero()
        }))
    }

    /// Checks a proposed nonnegative EBR decomposition, not merely equality of band dimensions.
    pub fn verifies_decomposition(
        &self,
        bands: &[BigUint],
        copies: &[BigUint],
    ) -> Result<bool, IndicatorError> {
        if bands.len() != self.irreps || copies.len() != self.generators.len() {
            return Err(IndicatorError::Shape);
        }
        Ok(bands.iter().enumerate().all(|(i, b)| {
            &self
                .generators
                .iter()
                .zip(copies)
                .map(|(g, c)| &g[i] * c)
                .sum::<BigUint>()
                == b
        }))
    }
}

fn trim_bits<const N: usize>(parities: [&[Parity]; N]) -> Result<[u8; N], IndicatorError> {
    if parities
        .iter()
        .any(|pairs| pairs.len() != parities[0].len())
    {
        return Err(IndicatorError::InconsistentFilling);
    }
    Ok(parities.map(|pairs| pairs.iter().fold(0, |a, &b| a ^ u8::from(b == Parity::Odd))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Parity::{Even as E, Odd as O};

    #[test]
    fn parity_inversions_distinguish_weak_stacks_from_strong_inversions() {
        assert_eq!(fu_kane_2d([&[O, E], &[E, E], &[O, O], &[E, E]]), Ok(1));
        assert_eq!(
            fu_kane_3d([&[E], &[O], &[E], &[E], &[E], &[E], &[E], &[O]]),
            Ok([0, 0, 1, 1])
        );
        assert_eq!(
            fu_kane_2d([&[], &[E], &[E], &[E]]),
            Err(IndicatorError::InconsistentFilling)
        );
    }

    #[test]
    fn rotation_lifts_include_the_spinful_atomic_origin_correction() {
        for spectrum in [
            RotationEigenvalues::C2([&[0]; 4]),
            RotationEigenvalues::C3([&[0]; 3]),
            RotationEigenvalues::C4([&[0]; 3]),
            RotationEigenvalues::C6([&[0]; 3]),
        ] {
            assert_eq!(spectrum.chern_residue(true), Ok(0));
        }
        let c6 = RotationEigenvalues::C6([&[0], &[1], &[1]]);
        assert_eq!(c6.chern_residue(false), Ok(5));
        assert!(
            RotationEigenvalues::C4([&[0], &[0], &[2]])
                .chern_residue(false)
                .is_err()
        );
    }

    #[test]
    fn compatibility_is_weaker_than_the_supplied_ebr_witness() -> Result<(), IndicatorError> {
        let generator = [1u32, 1, 2].map(BigUint::from);
        let table = CompatibilityTable::new(
            3,
            vec![vec![1.into(), 1.into(), (-1).into()]],
            vec![generator.to_vec()],
        )?;
        let other = [2u32, 0, 2].map(BigUint::from);
        assert!(table.is_compatible(&other)?);
        assert!(!table.verifies_decomposition(&other, &[1u32.into()])?);
        assert!(table.verifies_decomposition(&generator, &[1u32.into()])?);
        assert!(!table.is_compatible(&[2u32, 0, 1].map(BigUint::from))?);
        Ok(())
    }
}
