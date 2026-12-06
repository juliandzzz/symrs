use num_bigint::{BigInt, Sign};
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_row_hermite_form_with_limits,
    integer_smith_form_with_limits,
};

use crate::Result;
use crate::complex::CellularChains;
use crate::field::ExactField;
use crate::matrix::matrix;
use crate::matrix::reduction::{FieldBasis, nullspace};

use super::super::{nonzero_diagonal, reduce_coefficients};
use super::{CupBasis, coboundaries};

pub(super) struct FieldCohomology<F: ExactField> {
    basis: FieldBasis<F>,
    representatives: DenseMatrix<F::Scalar>,
    boundary_rank: usize,
}

impl<F: ExactField> FieldCohomology<F> {
    pub(super) fn new(field: F, chains: &CellularChains, degree: usize) -> Result<Self> {
        let (incoming, outgoing) = coboundaries(chains, degree)?;
        let incoming = reduce_coefficients(field, &incoming)?;
        let cycles = nullspace(field, &reduce_coefficients(field, &outgoing)?)?;
        let mut basis = FieldBasis::new(field, incoming.rows());
        basis.insert_columns(&incoming);
        let boundary_rank = basis.dimension();
        basis.insert_columns(&cycles);
        let representatives = basis.basis_matrix(boundary_rank)?;
        Ok(Self {
            basis,
            representatives,
            boundary_rank,
        })
    }
}

impl<F: ExactField> CupBasis<F::Scalar> for FieldCohomology<F> {
    fn representatives(&self) -> &DenseMatrix<F::Scalar> {
        &self.representatives
    }

    fn coordinates(&self, cocycle: &[F::Scalar]) -> Vec<F::Scalar> {
        self.basis
            .coordinates(cocycle)
            .expect("the cup product of cocycles is a cocycle")
            .into_iter()
            .skip(self.boundary_rank)
            .collect()
    }

    fn into_parts(self) -> (DenseMatrix<F::Scalar>, Vec<BigInt>) {
        (self.representatives, Vec::new())
    }
}

pub(super) struct IntegralCohomology {
    representatives: DenseMatrix<BigInt>,
    projection: DenseMatrix<BigInt>,
    torsion: Vec<BigInt>,
}

impl IntegralCohomology {
    pub(super) fn new(
        chains: &CellularChains,
        degree: usize,
        limits: NormalFormLimits,
    ) -> Result<Self> {
        let (incoming, outgoing) = coboundaries(chains, degree)?;
        let (diagonal, _, right) = integer_smith_form_with_limits(&outgoing, limits)?;
        let outgoing_rank = nonzero_diagonal(&diagonal).count();
        // Trailing columns of V identify Z^nullity with the saturated cocycle lattice.
        let inclusion = last_columns(&right, outgoing_rank)?;
        let inverse_right = unimodular_inverse(&right, limits)?;
        let restriction = last_rows(&inverse_right, outgoing_rank)?;
        let relations = restriction.multiply(&incoming)?;

        let (diagonal, left, _) = integer_smith_form_with_limits(&relations, limits)?;
        let units = nonzero_diagonal(&diagonal)
            .take_while(|entry| entry.is_one())
            .count();
        let torsion = nonzero_diagonal(&diagonal).skip(units).cloned().collect();
        let left_inverse = unimodular_inverse(&left, limits)?;
        let representatives = inclusion.multiply(&last_columns(&left_inverse, units)?)?;
        let projection = last_rows(&left, units)?.multiply(&restriction)?;
        Ok(Self {
            representatives,
            projection,
            torsion,
        })
    }
}

impl CupBasis<BigInt> for IntegralCohomology {
    fn representatives(&self) -> &DenseMatrix<BigInt> {
        &self.representatives
    }

    fn coordinates(&self, cocycle: &[BigInt]) -> Vec<BigInt> {
        (0..self.projection.rows())
            .map(|row| {
                let mut coefficient = cocycle
                    .iter()
                    .enumerate()
                    .fold(BigInt::zero(), |sum, (col, value)| {
                        sum + &self.projection[(row, col)] * value
                    });
                if let Some(order) = self.torsion.get(row) {
                    coefficient %= order;
                    if coefficient.sign() == Sign::Minus {
                        coefficient += order;
                    }
                }
                coefficient
            })
            .collect()
    }

    fn into_parts(self) -> (DenseMatrix<BigInt>, Vec<BigInt>) {
        (self.representatives, self.torsion)
    }
}

fn unimodular_inverse(
    input: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<DenseMatrix<BigInt>> {
    // The row Hermite form of an integral unimodular matrix is the identity.
    let (_, inverse) = integer_row_hermite_form_with_limits(input, limits)?;
    Ok(inverse)
}

fn last_rows(input: &DenseMatrix<BigInt>, start: usize) -> Result<DenseMatrix<BigInt>> {
    matrix(input.rows() - start, input.cols(), |row, col| {
        input[(start + row, col)].clone()
    })
}

fn last_columns(input: &DenseMatrix<BigInt>, start: usize) -> Result<DenseMatrix<BigInt>> {
    matrix(input.rows(), input.cols() - start, |row, col| {
        input[(row, start + col)].clone()
    })
}
