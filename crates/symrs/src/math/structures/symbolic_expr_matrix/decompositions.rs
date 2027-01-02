use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::UniPolynomial;

use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_smith_form_with_limits,
};

use super::field::{FieldWork, is_constant};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_dense_cells, extend_conditions, resource_limit,
};
use crate::math::PredicateDecision;
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::reasoning::domain_reasoning::{DomainImplication, implies_condition};
use crate::{Assumptions, DomainCondition, Expr, Polynomial, Predicate, RationalFunction};

impl SymbolicExprMatrix {
    /// Returns `(L, U, permutation)` with `P A = L U` over the rational-function field.
    ///
    /// Row `i` of `P A` is original row `permutation[i]`. For an `m × n` input,
    /// `L` is unit lower triangular of order `m` and `U` is `m × n` in row echelon form.
    /// Both factors carry the conditions on generic pivots used for divisions.
    pub fn lu_decomposition(&self) -> Result<(Self, Self, Vec<usize>), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        check_dense_cells::<RationalFunction>(self.rows, self.rows, limits)?;
        let mut work = self.field_work(None, None, limits)?;
        let mut upper = self.dense_field(&mut work, limits)?;
        let mut lower =
            dense_identity(self.rows, RationalFunction::zero(), RationalFunction::one());
        let mut permutation: Vec<_> = (0..self.rows).collect();
        let mut conditions: BTreeSet<_> = self.domain_conditions.iter().cloned().collect();
        let mut target = 0;
        for column in 0..self.columns {
            crate::check_cancelled()?;
            let Some(pivot) = (target..self.rows)
                .filter(|&row| !upper[row][column].is_zero())
                .min_by_key(|&row| upper[row][column].as_rational().is_none())
            else {
                continue;
            };
            upper.swap(target, pivot);
            permutation.swap(target, pivot);
            if pivot != target {
                let (leading, trailing) = lower.split_at_mut(pivot);
                leading[target][..target].swap_with_slice(&mut trailing[0][..target]);
            }
            let (leading, trailing) = upper.split_at_mut(target + 1);
            let pivot_row = &leading[target];
            if trailing.iter().any(|row| !row[column].is_zero()) {
                if let Some(guard) = work.nonzero_condition(pivot_row[column].numerator())? {
                    extend_conditions(&mut conditions, &[guard], limits)?;
                }
                let inverse = pivot_row[column].reciprocal()?;
                for (offset, row) in trailing.iter_mut().enumerate() {
                    crate::check_cancelled()?;
                    if row[column].is_zero() {
                        continue;
                    }
                    let scale = work.mul(&row[column], &inverse)?;
                    row[column] = RationalFunction::zero();
                    for (entry, pivot_entry) in
                        row[column + 1..].iter_mut().zip(&pivot_row[column + 1..])
                    {
                        if !pivot_entry.is_zero() {
                            let product = work.mul(&scale, pivot_entry)?;
                            *entry = work.add(entry, &product.neg())?;
                        }
                    }
                    lower[target + 1 + offset][target] = scale;
                }
            }
            target += 1;
            if target == self.rows {
                break;
            }
        }
        Ok((
            Self::from_dense_field(self.rows, lower, &conditions, &work, limits)?,
            Self::from_dense_field(self.columns, upper, &conditions, &work, limits)?,
            permutation,
        ))
    }

    /// Returns exact thin `(Q, R)` with `A = Q R` and `Qᵀ Q = I`.
    ///
    /// `Q` has one column per generic independent input column; `R` is upper
    /// trapezoidal. Algebraic coefficients are supported. Symbolic parameters
    /// are treated as real. The transpose pairing (not Hermitian) requires
    /// nonzero squared norms even for nonzero complex residuals.
    pub fn qr_decomposition(&self) -> Result<(Self, Self), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        let mut work = self.field_work(None, None, limits)?;
        let dense = self.dense_field(&mut work, limits)?;
        let mut basis = Vec::<OrthogonalColumn>::new();
        let mut q = Vec::new();
        let mut r = Vec::new();
        let mut conditions: BTreeSet<_> = self.domain_conditions.iter().cloned().collect();
        for column in 0..self.columns {
            crate::check_cancelled()?;
            let mut residual: Vec<_> = dense.iter().map(|row| row[column].clone()).collect();
            for (index, previous) in basis.iter().enumerate() {
                crate::check_cancelled()?;
                let projection = field_dot(&previous.vector, &residual, &mut work)?;
                if projection.is_zero() {
                    continue;
                }
                let scale = work.mul(&projection, &previous.inverse_squared_norm)?;
                for (value, direction) in residual.iter_mut().zip(&previous.vector) {
                    if !direction.is_zero() {
                        let product = work.mul(&scale, direction)?;
                        *value = work.add(value, &product.neg())?;
                    }
                }
                r.push((
                    index,
                    column,
                    Expr::mul([
                        work.expressions().convert(&projection)?,
                        previous.inverse_norm.clone(),
                    ]),
                ));
            }
            if residual.iter().all(RationalFunction::is_zero) {
                continue;
            }
            let squared_norm = field_dot(&residual, &residual, &mut work)?;
            let inverse_squared_norm = squared_norm.reciprocal()?;
            let norm_expr = work.expressions().convert(&squared_norm)?;
            let (norm, inverse_norm) = qr_norm(norm_expr)?;
            extend_conditions(&mut conditions, inverse_norm.domain_conditions(), limits)?;
            let index = basis.len();
            for (row, value) in residual.iter().enumerate().filter(|(_, v)| !v.is_zero()) {
                q.push((
                    row,
                    index,
                    Expr::mul([work.expressions().convert(value)?, inverse_norm.clone()]),
                ));
            }
            r.push((index, column, norm));
            basis.push(OrthogonalColumn {
                vector: residual,
                inverse_squared_norm,
                inverse_norm,
            });
        }
        let rank = basis.len();
        Ok((
            Self::from_decomposition_entries(self.rows, rank, q, &conditions, limits)?,
            Self::from_decomposition_entries(rank, self.columns, r, &conditions, limits)?,
        ))
    }

    /// Returns the lower triangular real Cholesky factor `L`, with `A = L Lᵀ`.
    ///
    /// Algebraic coefficients are supported. All Schur pivots must be provably
    /// strictly positive. As in QR, symbolic parameters are treated as real.
    pub fn cholesky_decomposition(&self) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        let mut work = self.field_work(None, None, limits)?;
        let mut schur = self.dense_field(&mut work, limits)?;
        for row in 0..self.rows {
            crate::check_cancelled()?;
            for column in 0..row {
                if !work
                    .add(&schur[row][column], &schur[column][row].neg())?
                    .is_zero()
                {
                    return Err(SymbolicMatrixError::NotSymmetric);
                }
            }
        }
        let mut entries = Vec::new();
        for index in 0..self.rows {
            crate::check_cancelled()?;
            let pivot = &schur[index][index];
            let pivot_expr = work.expressions().convert(pivot)?;
            self.require_positive_pivot(index, pivot, &pivot_expr, &work)?;
            let root = half_power(pivot_expr, 1);
            entries.push((index, index, root.clone()));
            let inverse = pivot.reciprocal()?;
            for row in index + 1..self.rows {
                crate::check_cancelled()?;
                if schur[row][index].is_zero() {
                    continue;
                }
                let scale = work.mul(&schur[row][index], &inverse)?;
                entries.push((
                    row,
                    index,
                    Expr::mul([work.expressions().convert(&scale)?, root.clone()]),
                ));
                for column in index + 1..=row {
                    if !schur[column][index].is_zero() {
                        let product = work.mul(&scale, &schur[column][index])?;
                        schur[row][column] = work.add(&schur[row][column], &product.neg())?;
                    }
                }
            }
        }
        Self::from_decomposition_entries(
            self.rows,
            self.columns,
            entries,
            &self.domain_conditions,
            limits,
        )
    }

    /// Returns `(U, S, V)` with `U A V = S` over the integers.
    ///
    /// `U` and `V` are unimodular; `S` is diagonal with positive nonzero diagonal
    /// entries in divisibility order, followed by zeros.
    pub fn smith_normal_form_int(&self) -> Result<(Self, Self, Self), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        let cells = check_dense_cells::<BigInt>(self.rows, self.columns, limits)?;
        check_dense_cells::<BigInt>(self.rows, self.rows, limits)?;
        check_dense_cells::<BigInt>(self.columns, self.columns, limits)?;
        let mut entries = vec![BigInt::zero(); cells];
        for (row, column, expr) in self.iter_stored() {
            crate::check_cancelled()?;
            let integer = expr
                .as_rational()
                .filter(|value| value.is_integer())
                .ok_or(SymbolicMatrixError::NonIntegerEntry { row, column })?;
            entries[row * self.columns + column] = integer.to_integer();
        }
        let input = DenseMatrix::new(self.rows, self.columns, entries)
            .expect("validated dimensions match row-major entry count");
        let nf_limits = NormalFormLimits::default()
            .with_max_matrix_entries(limits.max_input_entries)
            .with_max_operations(limits.max_scalar_operations);
        let smith = integer_smith_form_with_limits(&input, nf_limits);
        crate::check_cancelled()?;
        let (normal, left, right) = smith.map_err(|err| match err {
            NormalFormError::Operations { limit } => {
                resource_limit(SymbolicMatrixResource::ScalarOperations, limit)
            }
            NormalFormError::CoefficientBits { limit } => {
                resource_limit(SymbolicMatrixResource::ExpressionNodes, limit as usize)
            }
            _ => resource_limit(
                SymbolicMatrixResource::InputEntries,
                limits.max_input_entries,
            ),
        })?;
        let make = |matrix: &DenseMatrix<BigInt>| {
            let sparse = (0..matrix.rows()).flat_map(|row| {
                (0..matrix.cols()).filter_map(move |column| {
                    let value = &matrix[(row, column)];
                    (!value.is_zero()).then(|| (row, column, Expr::integer(value.clone())))
                })
            });
            Self::from_decomposition_entries(
                matrix.rows(),
                matrix.cols(),
                sparse,
                &self.domain_conditions,
                limits,
            )
        };
        Ok((make(&left)?, make(&normal)?, make(&right)?))
    }

    fn dense_field(
        &self,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Vec<RationalFunction>>, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        check_dense_cells::<RationalFunction>(self.rows, self.columns, limits)?;
        let mut dense = vec![vec![RationalFunction::zero(); self.columns]; self.rows];
        for (row, column, expr) in self.iter_stored() {
            dense[row][column] = work.parse(expr)?;
        }
        Ok(dense)
    }

    fn from_dense_field(
        columns: usize,
        entries: Vec<Vec<RationalFunction>>,
        conditions: &BTreeSet<DomainCondition>,
        work: &FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let rows = entries.len();
        let entries = entries.into_iter().enumerate().flat_map(|(row, entries)| {
            entries
                .into_iter()
                .enumerate()
                .filter_map(move |(column, value)| {
                    (!value.is_zero()).then_some((row, column, value))
                })
        });
        Self::from_field_entries(
            rows,
            columns,
            entries,
            conditions,
            work.expressions(),
            limits,
        )
    }

    pub(super) fn from_decomposition_entries<'a>(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, Expr)>,
        source_conditions: impl IntoIterator<Item = &'a DomainCondition>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut result = Self::from_triplets_with_limits(rows, columns, entries, limits)?;
        let mut conditions: BTreeSet<_> = result.domain_conditions.into_vec().into_iter().collect();
        for condition in source_conditions {
            extend_conditions(&mut conditions, std::slice::from_ref(condition), limits)?;
        }
        result.domain_conditions = conditions.into_iter().collect();
        Ok(result)
    }

    fn require_positive_pivot(
        &self,
        index: usize,
        value: &RationalFunction,
        pivot: &Expr,
        work: &FieldWork,
    ) -> Result<(), SymbolicMatrixError> {
        let assumption = Predicate::positive(pivot.clone());
        match Assumptions::new().decide(&assumption) {
            PredicateDecision::True => Ok(()),
            PredicateDecision::False => Err(SymbolicMatrixError::NotPositiveDefinite),
            PredicateDecision::Unknown => {
                let condition =
                    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [pivot.clone()]);
                if (!work.is_constant(value)
                    && is_constant(value.denominator())
                    && strictly_positive_quadratic(value.numerator()))
                    || implies_condition(&self.domain_conditions, &condition)
                        == DomainImplication::Implied
                {
                    Ok(())
                } else {
                    Err(SymbolicMatrixError::CholeskyPositivityUndetermined { index })
                }
            }
        }
    }
}

fn strictly_positive_quadratic(polynomial: &Polynomial) -> bool {
    let [variable] = polynomial.variables() else {
        return false;
    };
    let Ok(univariate) = UniPolynomial::from_polynomial(polynomial, variable, 2) else {
        return false;
    };
    let [c, b, a] = univariate.coefficients() else {
        return false;
    };
    a.is_positive() && a * c * BigRational::from_integer(4.into()) > b * b
}

fn dense_identity<T: Clone>(size: usize, zero: T, one: T) -> Vec<Vec<T>> {
    let mut identity = vec![vec![zero; size]; size];
    for (index, row) in identity.iter_mut().enumerate() {
        row[index] = one.clone();
    }
    identity
}

struct OrthogonalColumn {
    vector: Vec<RationalFunction>,
    inverse_squared_norm: RationalFunction,
    inverse_norm: Expr,
}

fn field_dot(
    left: &[RationalFunction],
    right: &[RationalFunction],
    work: &mut FieldWork,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let mut sum = RationalFunction::zero();
    for (left, right) in left
        .iter()
        .zip(right)
        .filter(|(l, r)| !l.is_zero() && !r.is_zero())
    {
        let product = work.mul(left, right)?;
        sum = work.add(&sum, &product)?;
    }
    Ok(sum)
}

fn qr_norm(square: Expr) -> Result<(Expr, Expr), SymbolicMatrixError> {
    use crate::math::primitives::complex_branch::{ComplexBranchError, principal_sqrt};
    let imaginary = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
    if square.as_rational().is_some_and(Signed::is_negative)
        || square.subexprs().any(|e| e == &imaginary)
    {
        let norm = principal_sqrt(square).map_err(|error| match error {
            ComplexBranchError::Cancelled(e) => SymbolicMatrixError::Cancelled(e),
            ComplexBranchError::Expression(e) => {
                crate::math::RationalFunctionError::Expression(e).into()
            }
            other => {
                crate::math::RationalFunctionError::UnsupportedExpression(other.to_string()).into()
            }
        })?;
        let inverse =
            Expr::pow(norm.clone(), -1).map_err(crate::math::RationalFunctionError::from)?;
        Ok((norm, inverse))
    } else {
        Ok((half_power(square.clone(), 1), half_power(square, -1)))
    }
}

pub(super) fn half_power(base: Expr, numerator: i32) -> Expr {
    Expr::pow_rational(base, BigRational::new(numerator.into(), 2.into()))
        .expect("a positive squared norm or Cholesky pivot has a real half power")
}
