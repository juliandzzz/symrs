//! Exact Bogoliubov–de Gennes Hamiltonians in the canonical Nambu basis.

use symrs_algebra::fields::complex_exact::GaussianRational;
use thiserror::Error;

/// An exact pair `H(k), H(-k)` in the basis `(c_k, c†_{-k})` and its partner.
///
/// Both Hamiltonians are Hermitian and obey `τ_x H(k)* τ_x = -H(-k)`, where
/// `*` means entrywise conjugation and `τ_x` swaps the particle and hole blocks.
/// This type checks the relation for the supplied pair, not continuity or a
/// global Bloch Hamiltonian across the Brillouin zone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BdgPair {
    at_k: Vec<Vec<GaussianRational>>,
    at_minus_k: Vec<Vec<GaussianRational>>,
}

/// Failure to construct a canonical BdG pair.
#[derive(Debug, Error, Eq, PartialEq)]
pub enum BdgError {
    #[error("a BdG Hamiltonian needs at least one particle orbital")]
    NoOrbitals,
    #[error("Nambu dimension {0} is odd")]
    OddNambuDimension(usize),
    #[error("{matrix} must be a square {expected}×{expected} matrix")]
    Shape {
        matrix: &'static str,
        expected: usize,
    },
    #[error("{matrix} is not Hermitian at ({row}, {column})")]
    NotHermitian {
        matrix: &'static str,
        row: usize,
        column: usize,
    },
    #[error("H(-k) violates particle-hole symmetry at ({row}, {column})")]
    ParticleHoleMismatch { row: usize, column: usize },
}

impl BdgPair {
    /// Builds the pair from Hermitian normal blocks `h(k)` and `h(-k)` and
    /// a pairing block `Δ(k)`. The blocks of `H(k)` are
    /// `[[h(k), Δ(k)], [Δ(k)†, -h(-k)^T]]`; the partner uses `Δ(-k) = -Δ(k)^T`.
    /// At a self-conjugate momentum, `h(k) = h(-k)` and `Δ(k) = -Δ(k)^T`
    /// must hold for the two outputs to describe the same point.
    ///
    /// # Errors
    /// Returns an error for empty, inconsistent, or non-square blocks or a
    /// non-Hermitian normal block.
    pub fn from_blocks(
        normal_k: &[Vec<GaussianRational>],
        normal_minus_k: &[Vec<GaussianRational>],
        pairing_k: &[Vec<GaussianRational>],
    ) -> Result<Self, BdgError> {
        let orbitals = normal_k.len();
        if orbitals == 0 {
            return Err(BdgError::NoOrbitals);
        }
        check_hermitian(normal_k, orbitals, "h(k)")?;
        check_hermitian(normal_minus_k, orbitals, "h(-k)")?;
        check_square(pairing_k, orbitals, "Δ(k)")?;

        let at_k: Vec<_> = (0..orbitals)
            .map(|row| {
                normal_k[row]
                    .iter()
                    .chain(&pairing_k[row])
                    .cloned()
                    .collect()
            })
            .chain((0..orbitals).map(|row| {
                pairing_k
                    .iter()
                    .map(|entries| entries[row].conjugate())
                    .chain(normal_minus_k.iter().map(|entries| -entries[row].clone()))
                    .collect()
            }))
            .collect();
        let at_minus_k = (0..at_k.len())
            .map(|row| {
                (0..at_k.len())
                    .map(|column| particle_hole_partner_entry(&at_k, row, column))
                    .collect()
            })
            .collect();
        Ok(Self { at_k, at_minus_k })
    }

    /// Checks independently supplied Nambu matrices and stores them without
    /// modification. For a self-conjugate momentum, supply the same matrix
    /// for both arguments.
    ///
    /// # Errors
    /// Returns an error for empty, odd, or inconsistent dimensions, a
    /// non-Hermitian matrix, or a violation of particle-hole symmetry.
    pub fn from_nambu(
        at_k: Vec<Vec<GaussianRational>>,
        at_minus_k: Vec<Vec<GaussianRational>>,
    ) -> Result<Self, BdgError> {
        let dimension = at_k.len();
        if dimension == 0 {
            return Err(BdgError::NoOrbitals);
        }
        if !dimension.is_multiple_of(2) {
            return Err(BdgError::OddNambuDimension(dimension));
        }
        check_hermitian(&at_k, dimension, "H(k)")?;
        check_hermitian(&at_minus_k, dimension, "H(-k)")?;
        for (row, entries) in at_minus_k.iter().enumerate() {
            for (column, entry) in entries.iter().enumerate() {
                if *entry != particle_hole_partner_entry(&at_k, row, column) {
                    return Err(BdgError::ParticleHoleMismatch { row, column });
                }
            }
        }
        Ok(Self { at_k, at_minus_k })
    }

    /// Returns `H(k)` and `H(-k)` as rows in their canonical Nambu bases.
    pub fn matrices(&self) -> (&[Vec<GaussianRational>], &[Vec<GaussianRational>]) {
        (&self.at_k, &self.at_minus_k)
    }
}

fn check_hermitian(
    entries: &[Vec<GaussianRational>],
    dimension: usize,
    matrix: &'static str,
) -> Result<(), BdgError> {
    check_square(entries, dimension, matrix)?;
    for (row, values) in entries.iter().enumerate() {
        for (column, value) in values.iter().enumerate().skip(row) {
            if *value != entries[column][row].conjugate() {
                return Err(BdgError::NotHermitian {
                    matrix,
                    row,
                    column,
                });
            }
        }
    }
    Ok(())
}

fn check_square(
    entries: &[Vec<GaussianRational>],
    dimension: usize,
    matrix: &'static str,
) -> Result<(), BdgError> {
    if entries.len() != dimension || entries.iter().any(|row| row.len() != dimension) {
        return Err(BdgError::Shape {
            matrix,
            expected: dimension,
        });
    }
    Ok(())
}

fn particle_hole_partner_entry(
    at_k: &[Vec<GaussianRational>],
    row: usize,
    column: usize,
) -> GaussianRational {
    let orbitals = at_k.len() / 2;
    -at_k[(row + orbitals) % at_k.len()][(column + orbitals) % at_k.len()].conjugate()
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;

    #[test]
    fn blocks_form_a_complex_multiorbital_pair_without_assuming_even_dispersion() {
        let i = GaussianRational::imaginary_unit();
        let fractional = GaussianRational::new(
            BigRational::new(1.into(), 3.into()),
            BigRational::new(1.into(), 3.into()),
        )
        .unwrap();
        let at_k = vec![vec![z(2, 0), i.clone()], vec![-i.clone(), z(-1, 0)]];
        let at_minus_k = vec![vec![z(3, 0), z(1, 2)], vec![z(1, -2), z(4, 0)]];
        let pairing = vec![vec![fractional.clone(), z(0, 2)], vec![z(3, 0), -i.clone()]];

        let pair = BdgPair::from_blocks(&at_k, &at_minus_k, &pairing).unwrap();
        let (h, partner) = pair.matrices();
        assert_eq!(
            h,
            [
                vec![z(2, 0), i.clone(), fractional.clone(), z(0, 2)],
                vec![z(0, -1), z(-1, 0), z(3, 0), z(0, -1)],
                vec![fractional.conjugate(), z(3, 0), z(-3, 0), z(-1, 2)],
                vec![z(0, -2), i.clone(), z(-1, -2), z(-4, 0)],
            ],
        );
        assert_eq!(
            partner,
            [
                vec![z(3, 0), z(1, 2), -fractional.clone(), z(-3, 0)],
                vec![z(1, -2), z(4, 0), z(0, -2), i.clone()],
                vec![-fractional.conjugate(), z(0, 2), z(-2, 0), i],
                vec![z(-3, 0), z(0, -1), z(0, -1), z(1, 0)],
            ],
        );
        assert_eq!(
            BdgPair::from_nambu(h.to_vec(), partner.to_vec()).unwrap(),
            pair
        );
    }

    #[test]
    fn self_conjugate_momentum_rejects_non_antisymmetric_pairing() {
        let h = vec![vec![z(1, 0), z(0, 2)], vec![z(0, -2), z(-1, 0)]];
        assert_eq!(
            BdgPair::from_nambu(h.clone(), h),
            Err(BdgError::ParticleHoleMismatch { row: 0, column: 1 }),
        );
        let h = vec![vec![z(1, 0), z(0, 0)], vec![z(0, 0), z(-1, 0)]];
        assert!(BdgPair::from_nambu(h.clone(), h).is_ok());
    }

    #[test]
    fn a_hermitian_but_unrelated_partner_is_rejected() {
        let h = vec![vec![z(1, 0), z(0, 1)], vec![z(0, -1), z(2, 0)]];
        let partner = vec![vec![z(-2, 0), z(0, -1)], vec![z(0, 1), z(-2, 0)]];
        assert_eq!(
            BdgPair::from_nambu(h, partner),
            Err(BdgError::ParticleHoleMismatch { row: 1, column: 1 }),
        );
    }

    #[test]
    fn malformed_blocks_and_nonhermitian_matrices_are_rejected() {
        assert_eq!(
            BdgPair::from_nambu(vec![], vec![]),
            Err(BdgError::NoOrbitals)
        );
        let h = vec![vec![z(0, 0)]];
        assert_eq!(
            BdgPair::from_nambu(h.clone(), h),
            Err(BdgError::OddNambuDimension(1))
        );
        let h = vec![vec![z(0, 0), z(0, 0)], vec![z(0, 0), z(0, 0)]];
        let ragged = vec![vec![z(0, 0)], vec![z(0, 0), z(0, 0)]];
        assert_eq!(
            BdgPair::from_blocks(&h, &h, &ragged),
            Err(BdgError::Shape {
                matrix: "Δ(k)",
                expected: 2
            }),
        );
        let partner = vec![vec![z(0, 1), z(0, 0)], vec![z(0, 0), z(0, 0)]];
        assert_eq!(
            BdgPair::from_nambu(h, partner),
            Err(BdgError::NotHermitian {
                matrix: "H(-k)",
                row: 0,
                column: 0
            }),
        );
    }

    fn z(real: i64, imaginary: i64) -> GaussianRational {
        GaussianRational::new(
            BigRational::from_integer(real.into()),
            BigRational::from_integer(imaginary.into()),
        )
        .unwrap()
    }
}
