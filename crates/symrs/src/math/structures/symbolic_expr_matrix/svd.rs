use symrs_algebra::extension::AlgExtElem;

use super::decompositions::half_power;
use super::determinant::check_determinant_dimension;
use super::field::{FieldWork, RationalEntry};
use super::number_field::{embed, rational_eigenspaces};
use super::{SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits};
use crate::Expr;

impl SymbolicExprMatrix {
    /// Returns an exact thin real SVD `(U, S, V)` of a rational matrix.
    ///
    /// The factors satisfy `A = U S Vᵀ`, with orthonormal columns in `U` and
    /// `V` and positive diagonal `S`. Singular values are not sorted.
    pub fn singular_value_decomposition(&self) -> Result<(Self, Self, Self), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        let transposed = self.transpose_with_limits(limits)?;
        if self.rows < self.columns {
            let (left, singular, right) = transposed.svd_from_right_gram(self, limits)?;
            Ok((right, singular, left))
        } else {
            self.svd_from_right_gram(&transposed, limits)
        }
    }

    fn svd_from_right_gram(
        &self,
        transposed: &Self,
        limits: SymbolicMatrixLimits,
    ) -> Result<(Self, Self, Self), SymbolicMatrixError> {
        check_determinant_dimension(self.columns, limits)?;
        let entries = self
            .rational_entries()?
            .ok_or(SymbolicMatrixError::SvdRequiresRationalEntries)?;
        let gram = transposed.mul_with_limits(self, limits)?;
        let gram_entries = gram.rational_entries()?.expect("rational Gram matrix");
        let mut work = FieldWork::new(limits);
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut singular = Vec::new();
        for space in rational_eigenspaces(gram.rows, &gram_entries, &mut work)? {
            crate::check_cancelled()?;
            assert_eq!(
                space.basis.len(),
                space.multiplicity,
                "a real Gram matrix is diagonalizable"
            );
            let eigenvalue = space.generator;
            if eigenvalue.is_zero() {
                continue;
            }
            // A real Gram matrix is positive semidefinite, so every remaining
            // embedding gives a positive eigenvalue and positive squared norms.
            for (vector, norm_squared) in orthogonalize(space.basis, &mut work)? {
                let image = apply_rational_matrix(self.rows, &entries, &vector, &mut work)?;
                for root in &space.roots {
                    crate::check_cancelled()?;
                    let column = singular.len();
                    let right_scale = half_power(embed(&norm_squared, root), -1);
                    let left_scale = Expr::mul([right_scale.clone(), half_power(root.clone(), -1)]);
                    left.extend(embedded_column(column, &image, root, &left_scale));
                    right.extend(embedded_column(column, &vector, root, &right_scale));
                    singular.push((column, column, half_power(root.clone(), 1)));
                }
            }
        }
        let rank = singular.len();
        Ok((
            Self::from_decomposition_entries(
                self.rows,
                rank,
                left,
                &self.domain_conditions,
                limits,
            )?,
            Self::from_decomposition_entries(
                rank,
                rank,
                singular,
                &self.domain_conditions,
                limits,
            )?,
            Self::from_decomposition_entries(
                self.columns,
                rank,
                right,
                &self.domain_conditions,
                limits,
            )?,
        ))
    }
}

type OrthogonalVector = (Vec<AlgExtElem>, AlgExtElem);

fn orthogonalize(
    vectors: Vec<Vec<AlgExtElem>>,
    work: &mut FieldWork,
) -> Result<Vec<OrthogonalVector>, SymbolicMatrixError> {
    let mut basis: Vec<OrthogonalVector> = Vec::new();
    for mut vector in vectors {
        crate::check_cancelled()?;
        for (previous, squared_norm) in &basis {
            let inner = dot(&vector, previous, work)?;
            if inner.is_zero() {
                continue;
            }
            work.charge(2)?;
            let projection = inner.div(squared_norm)?;
            for (value, direction) in vector.iter_mut().zip(previous) {
                if !direction.is_zero() {
                    work.charge(2)?;
                    *value = value.sub(&direction.mul(&projection)?)?;
                }
            }
        }
        let squared_norm = dot(&vector, &vector, work)?;
        basis.push((vector, squared_norm));
    }
    Ok(basis)
}

fn dot(
    left: &[AlgExtElem],
    right: &[AlgExtElem],
    work: &mut FieldWork,
) -> Result<AlgExtElem, SymbolicMatrixError> {
    let mut sum = left[0].field().zero();
    for (a, b) in left.iter().zip(right) {
        crate::check_cancelled()?;
        if !a.is_zero() && !b.is_zero() {
            work.charge(2)?;
            sum = sum.add(&a.mul(b)?)?;
        }
    }
    Ok(sum)
}

fn apply_rational_matrix(
    rows: usize,
    entries: &[RationalEntry<'_>],
    vector: &[AlgExtElem],
    work: &mut FieldWork,
) -> Result<Vec<AlgExtElem>, SymbolicMatrixError> {
    let field = vector[0].field();
    let mut image = vec![field.zero(); rows];
    for &(row, column, value) in entries {
        crate::check_cancelled()?;
        if !vector[column].is_zero() {
            work.charge(2)?;
            image[row] =
                image[row].add(&vector[column].mul(&field.from_rational(value.clone()))?)?;
        }
    }
    Ok(image)
}

fn embedded_column<'a>(
    column: usize,
    vector: &'a [AlgExtElem],
    root: &'a Expr,
    scale: &'a Expr,
) -> impl Iterator<Item = (usize, usize, Expr)> + 'a {
    vector
        .iter()
        .enumerate()
        .filter(|(_, value)| !value.is_zero())
        .map(move |(row, value)| (row, column, Expr::mul([embed(value, root), scale.clone()])))
}
