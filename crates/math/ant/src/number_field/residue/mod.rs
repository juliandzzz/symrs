use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::ToPrimitive;
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::Zp64;

use super::lattice::{integer_basis, row_hermite};
use crate::{AntError, Result};

pub(super) struct ResidueComponent {
    pub(super) preimage: Vec<Vec<BigInt>>,
    pub(super) dimension: usize,
    pub(super) residue_degree: usize,
}

pub(super) struct ResidueAlgebra {
    field: Zp64,
    prime: BigInt,
    degree: usize,
    products: Vec<Vec<u64>>,
    one: Vec<u64>,
}

impl ResidueAlgebra {
    pub(super) fn new(field: Zp64, products: &[Vec<BigInt>], one: &[BigInt]) -> Self {
        let prime = BigInt::from(field.characteristic());
        let reduce = |entry: &BigInt| canonical_residue(entry, &prime);
        let products = products
            .iter()
            .map(|row| row.iter().map(reduce).collect())
            .collect();
        let one: Vec<_> = one.iter().map(reduce).collect();
        Self {
            field,
            prime,
            degree: one.len(),
            products,
            one,
        }
    }

    pub(super) fn local_components(&self, trials: u64) -> Result<Vec<ResidueComponent>> {
        symrs_core::check_cancelled()?;
        let components = self.primitive_idempotents(trials)?;
        let stable_frobenius = self.stable_frobenius();
        components
            .into_iter()
            .map(|component| {
                let projection: Vec<_> = (0..self.degree)
                    .map(|i| self.product(&component, &self.basis_vector(i)))
                    .collect();
                let projected_frobenius: Vec<_> = stable_frobenius
                    .iter()
                    .map(|column| self.product(&component, column))
                    .collect();
                let kernel = self.kernel(&projected_frobenius)?;
                let residue_degree = self.degree - kernel.len();
                Ok(ResidueComponent {
                    preimage: self.lift_subspace(kernel)?,
                    dimension: self.matrix(&projection).try_rank()?,
                    residue_degree,
                })
            })
            .collect()
    }

    pub(super) fn residue(&self, entry: &BigInt) -> u64 {
        canonical_residue(entry, &self.prime)
    }

    pub(super) fn frobenius(&self, element: &[BigInt]) -> Vec<BigInt> {
        let reduced = element.iter().map(|entry| self.residue(entry)).collect();
        self.pow(reduced, self.field.characteristic())
            .into_iter()
            .map(BigInt::from)
            .collect()
    }

    pub(super) fn stable_frobenius(&self) -> Vec<Vec<u64>> {
        let mut columns: Vec<_> = (0..self.degree).map(|i| self.basis_vector(i)).collect();
        let prime = self.field.characteristic();
        // All nilpotents in a degree-n algebra have nilpotence index at most n.
        let mut power = 1_u64;
        while power < self.degree as u64 {
            columns = columns
                .into_iter()
                .map(|column| self.pow(column, prime))
                .collect();
            power = power.saturating_mul(prime);
        }
        columns
    }

    pub(super) fn kernel(&self, columns: &[Vec<u64>]) -> Result<Vec<Vec<u64>>> {
        Ok(self
            .matrix(columns)
            .try_nullspace()?
            .expect("number-field residue matrix fits in memory"))
    }

    pub(super) fn lift_subspace(&self, vectors: Vec<Vec<u64>>) -> Result<Vec<Vec<BigInt>>> {
        let rows = integer_basis(self.degree, &self.prime)
            .chain(
                vectors
                    .into_iter()
                    .map(|row| row.into_iter().map(BigInt::from).collect()),
            )
            .collect();
        row_hermite(rows, self.degree)
    }

    fn primitive_idempotents(&self, mut trials: u64) -> Result<Vec<Vec<u64>>> {
        let prime = self.field.characteristic();
        let columns: Vec<_> = (0..self.degree)
            .map(|i| {
                let mut column = self.pow(self.basis_vector(i), prime);
                column[i] = self.field.sub(column[i], 1);
                column
            })
            .collect();
        // Frobenius-fixed elements form F_p^r even when A is not reduced.
        let fixed = self.kernel(&columns)?;
        let mut pending = vec![self.one.clone()];
        let mut components = Vec::with_capacity(fixed.len());
        while let Some(idempotent) = pending.pop() {
            let pivot = idempotent
                .iter()
                .position(|&entry| entry != 0)
                .expect("component idempotents are nonzero");
            let witness = fixed
                .iter()
                .map(|candidate| self.product(&idempotent, candidate))
                .find(|candidate| {
                    candidate.iter().zip(&idempotent).any(|(&entry, &id)| {
                        self.field.mul(entry, idempotent[pivot])
                            != self.field.mul(id, candidate[pivot])
                    })
                });
            if let Some(witness) = witness {
                pending.extend(self.split(&idempotent, &witness, &mut trials)?);
            } else {
                components.push(idempotent);
            }
        }
        Ok(components)
    }

    fn split(
        &self,
        idempotent: &[u64],
        witness: &[u64],
        trials: &mut u64,
    ) -> Result<Vec<Vec<u64>>> {
        let field = self.field;
        let prime = field.characteristic();
        if prime == 2 {
            let complement = idempotent
                .iter()
                .zip(witness)
                .map(|(&id, &entry)| field.sub(id, entry))
                .collect();
            return Ok(vec![witness.to_vec(), complement]);
        }
        let half = prime / 2 + 1;
        for shift in 0..prime {
            symrs_core::check_cancelled()?;
            *trials = trials
                .checked_sub(1)
                .ok_or(AntError::ResourceLimit("prime residue splitting trials"))?;
            let shifted = witness
                .iter()
                .zip(idempotent)
                .map(|(&entry, &id)| field.add(entry, field.mul(shift, id)))
                .collect();
            let sign = self.pow(shifted, prime / 2);
            let square = self.product(&sign, &sign);
            // The quadratic character lies in {0, 1, -1} on each residue component.
            let selectors = [
                square
                    .iter()
                    .zip(idempotent)
                    .map(|(&sq, &id)| field.sub(id, sq))
                    .collect::<Vec<_>>(),
                square
                    .iter()
                    .zip(&sign)
                    .map(|(&sq, &sgn)| field.mul(half, field.add(sq, sgn)))
                    .collect(),
                square
                    .iter()
                    .zip(&sign)
                    .map(|(&sq, &sgn)| field.mul(half, field.sub(sq, sgn)))
                    .collect(),
            ];
            let pieces: Vec<_> = selectors
                .into_iter()
                .filter(|row| row.iter().any(|&entry| entry != 0))
                .collect();
            if pieces.len() > 1 {
                return Ok(pieces);
            }
        }
        unreachable!("a shift vanishing at one value separates any nonscalar witness")
    }

    fn basis_vector(&self, index: usize) -> Vec<u64> {
        let mut vector = vec![0; self.degree];
        vector[index] = 1;
        vector
    }

    fn matrix(&self, columns: &[Vec<u64>]) -> SparseMatrixZp64 {
        let triplets = columns.iter().enumerate().flat_map(|(column, values)| {
            values
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, value)| value != 0)
                .map(move |(row, value)| (row, column, value))
        });
        SparseMatrixZp64::from_triplets(self.field, columns[0].len(), columns.len(), triplets)
            .expect("columns of a generated matrix have equal length")
    }

    fn product(&self, left: &[u64], right: &[u64]) -> Vec<u64> {
        let mut result = vec![0; self.degree];
        for (i, &left) in left.iter().enumerate().filter(|&(_, &entry)| entry != 0) {
            for (j, &right) in right.iter().enumerate().filter(|&(_, &entry)| entry != 0) {
                let scalar = self.field.mul(left, right);
                for (value, &term) in result.iter_mut().zip(&self.products[i * self.degree + j]) {
                    *value = self.field.add(*value, self.field.mul(scalar, term));
                }
            }
        }
        result
    }

    fn pow(&self, mut base: Vec<u64>, mut exponent: u64) -> Vec<u64> {
        let mut result = self.one.clone();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = self.product(&result, &base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.product(&base, &base);
            }
        }
        result
    }
}

fn canonical_residue(entry: &BigInt, prime: &BigInt) -> u64 {
    entry
        .mod_floor(prime)
        .to_u64()
        .expect("canonical residue modulo a u64 prime")
}
