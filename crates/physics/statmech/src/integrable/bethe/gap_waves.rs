//! Exact wave polynomials from the bounded six-site coordinate-matching blocks.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{AlgebraicNumber, AlgebraicNumberField};

use super::{BetheError, GapSector, jacobi_step};

pub(super) struct GapEigenwave {
    pub(super) energy: Vec<BigRational>,
    pub(super) polynomials: Vec<Vec<AlgebraicNumber>>,
}

pub(super) fn eigenwaves(sector: &GapSector) -> Result<Vec<GapEigenwave>, BetheError> {
    let matrix = sector.matching_matrix();
    let weights = sector
        .gap_basis()
        .iter()
        .map(|gaps| {
            // Translation orbits have 6 configurations, except (2,2,2), which has 2.
            BigRational::from_integer(if *gaps == [2; 3] { 1 } else { 3 }.into())
        })
        .collect();
    Matching {
        matrix,
        field: matrix[0][0].field(),
        weights,
    }
    .eigenwaves()
}

struct Matching<'a> {
    matrix: &'a [Vec<AlgebraicNumber>],
    field: &'a AlgebraicNumberField,
    weights: Vec<BigRational>,
}

struct KrylovVector {
    coordinate: Vec<AlgebraicNumber>,
    norm: BigRational,
    continuant: Vec<BigRational>,
}

impl Matching<'_> {
    fn eigenwaves(&self) -> Result<Vec<GapEigenwave>, BetheError> {
        let mut basis = Vec::with_capacity(self.matrix.len());
        let mut waves = Vec::new();
        for index in 0..self.matrix.len() {
            let start = basis.len();
            let seed = self.orthogonal_seed(index, &basis)?;
            if seed.iter().all(AlgebraicNumber::is_zero) {
                continue;
            }
            let energy = self.extend_krylov_basis(seed, &mut basis)?;
            waves.push(GapEigenwave {
                energy,
                polynomials: self.wave_polynomials(&basis[start..])?,
            });
        }
        debug_assert_eq!(basis.len(), self.matrix.len());
        Ok(waves)
    }

    fn orthogonal_seed(
        &self,
        index: usize,
        basis: &[KrylovVector],
    ) -> Result<Vec<AlgebraicNumber>, BetheError> {
        let mut seed = vec![self.field.zero(); self.matrix.len()];
        seed[index] = self.field.one();
        for vector in basis {
            let weight = self
                .field
                .from_rational(&self.weights[index] / &vector.norm);
            let scalar = weight.multiply(&conjugate(&vector.coordinate[index])?)?;
            subtract_scaled(&mut seed, &vector.coordinate, &scalar)?;
        }
        Ok(seed)
    }

    fn extend_krylov_basis(
        &self,
        mut vector: Vec<AlgebraicNumber>,
        basis: &mut Vec<KrylovVector>,
    ) -> Result<Vec<BigRational>, BetheError> {
        // Lanczos is exact for the orbit-weighted Hermitian matching matrix.
        // On breakdown the current block and its orthogonal complement are invariant.
        let start = basis.len();
        let mut continuant = vec![BigRational::one()];
        while !vector.iter().all(AlgebraicNumber::is_zero) {
            assert!(
                basis.len() < self.matrix.len(),
                "exact Krylov vectors exceed the gap dimension"
            );
            let norm = self.inner_product(&vector, &vector)?;
            let mut next = self.apply(&vector)?;
            let diagonal = self.inner_product(&vector, &next)? / &norm;
            subtract_scaled(
                &mut next,
                &vector,
                &self.field.from_rational(diagonal.clone()),
            )?;
            let (earlier, coupling) = if basis.len() == start {
                (&[][..], BigRational::zero())
            } else {
                let previous = &basis[basis.len() - 1];
                let coupling = &norm / &previous.norm;
                subtract_scaled(
                    &mut next,
                    &previous.coordinate,
                    &self.field.from_rational(coupling.clone()),
                )?;
                (previous.continuant.as_slice(), coupling)
            };
            let polynomial = jacobi_step(&continuant, earlier, &-diagonal, &coupling);
            basis.push(KrylovVector {
                coordinate: vector,
                norm,
                continuant,
            });
            vector = next;
            continuant = polynomial;
        }
        Ok(continuant)
    }

    fn wave_polynomials(
        &self,
        basis: &[KrylovVector],
    ) -> Result<Vec<Vec<AlgebraicNumber>>, BetheError> {
        // ψ(E) = Σ_j p_j(E) u_j / ‖u_j‖². The seed component p_0 = 1
        // makes each eigenwave nonzero, including when another block has the same energy.
        let mut polynomials = vec![vec![self.field.zero(); basis.len()]; self.matrix.len()];
        for vector in basis {
            for (row, value) in polynomials.iter_mut().zip(&vector.coordinate) {
                for (entry, coefficient) in row.iter_mut().zip(&vector.continuant) {
                    let scale = self.field.from_rational(coefficient / &vector.norm);
                    *entry = entry.add(&value.multiply(&scale)?)?;
                }
            }
        }
        Ok(polynomials)
    }

    fn inner_product(
        &self,
        left: &[AlgebraicNumber],
        right: &[AlgebraicNumber],
    ) -> Result<BigRational, BetheError> {
        let mut sum = self.field.zero();
        for ((left, right), weight) in left.iter().zip(right).zip(&self.weights) {
            let term = conjugate(left)?
                .multiply(right)?
                .multiply(&self.field.from_rational(weight.clone()))?;
            sum = sum.add(&term)?;
        }
        sum.as_rational()
            .cloned()
            .ok_or(BetheError::NonRationalGapCoefficient)
    }

    fn apply(&self, vector: &[AlgebraicNumber]) -> Result<Vec<AlgebraicNumber>, BetheError> {
        self.matrix
            .iter()
            .map(|row| {
                let mut sum = self.field.zero();
                for (entry, coordinate) in row.iter().zip(vector) {
                    sum = sum.add(&entry.multiply(coordinate)?)?;
                }
                Ok(sum)
            })
            .collect()
    }
}

fn conjugate(value: &AlgebraicNumber) -> Result<AlgebraicNumber, BetheError> {
    // The chosen generator ζ₆ satisfies conjugate(ζ₆) = 1 − ζ₆.
    match value.coefficients() {
        [a, b] => Ok(value.field().from_coefficients(vec![a + b, -b])?),
        _ => Ok(value.clone()),
    }
}

fn subtract_scaled(
    target: &mut [AlgebraicNumber],
    vector: &[AlgebraicNumber],
    scale: &AlgebraicNumber,
) -> Result<(), BetheError> {
    for (entry, coordinate) in target.iter_mut().zip(vector) {
        *entry = entry.subtract(&coordinate.multiply(scale)?)?;
    }
    Ok(())
}
