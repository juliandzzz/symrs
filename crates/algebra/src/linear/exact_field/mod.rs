//! Dense elimination over exact fields. Use [`MatrixField`] to dispatch
//! to optimized matrix algorithms by context, or [`CanonicalField`] for
//! a generic reference computation with the scalar’s own field operations.

pub(super) mod checked_rational;

use std::convert::Infallible;

use num_rational::BigRational;
use thiserror::Error;

use super::normal_forms::{DenseMatrix, MatrixShapeError};
pub use super::{CancelOnly, FieldContext, FieldError, WorkMeter};
pub(super) use super::{EntryProfile, checkpoint};
use crate::{
    AlgebraicNumber, AlgebraicNumberError, AlgebraicNumberField, PrimeField, RationalField,
    RationalFunctionField,
};
use crate::{GaussianRational, RationalFunction, RationalFunctionError, Zp64};

/// Exact field operations. Zero is the only non-unit. Arithmetic may fail
/// when the representation cannot encode a result (e.g. exponent overflow).
pub trait ExactField: Clone + Eq {
    type Error;

    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(&self) -> bool;
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn neg(&self) -> Self;
    fn try_inv(&self) -> Option<Self>;
}

/// Stateless field adapter, including for scalars without `Default`.
#[derive(Debug)]
pub struct CanonicalField<F>(std::marker::PhantomData<fn() -> F>);

impl<F> CanonicalField<F> {
    #[must_use]
    pub const fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<F> Default for CanonicalField<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F> Copy for CanonicalField<F> {}
impl<F> Clone for CanonicalField<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: ExactField> FieldContext<F> for CanonicalField<F> {
    type Error = F::Error;

    fn zero(&self) -> F {
        F::zero()
    }
    fn one(&self) -> F {
        F::one()
    }
    fn is_zero(&self, x: &F) -> bool {
        x.is_zero()
    }
    fn add(&self, x: &F, y: &F) -> Result<F, Self::Error> {
        x.add(y)
    }
    fn sub(&self, x: &F, y: &F) -> Result<F, Self::Error> {
        x.sub(y)
    }
    fn mul(&self, x: &F, y: &F) -> Result<F, Self::Error> {
        x.mul(y)
    }
    fn neg(&self, x: &F) -> F {
        x.neg()
    }
    fn try_inv(&self, x: &F) -> Option<F> {
        x.try_inv()
    }
}

/// The reduced matrix has the original shape, including any zero rows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactFieldRref<F> {
    pub matrix: DenseMatrix<F>,
    pub pivots: Vec<usize>,
}

/// Carrying the characteristic in the type makes mixing moduli impossible
/// and defines both identities even for a matrix with no entries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Zp64Elem<const P: u64>(u64, Zp64);

/// Type-directed dense algorithms. Implement this trait without overrides
/// for generic elimination. `RationalField` selects certified modular lifting;
/// `Zp64` and `PrimeField` select residue PLUQ. Free `*_with` functions use the
/// generic algorithm, including for metered or symbolic execution.
pub trait MatrixField<T: Clone>: FieldContext<T> + Sized {
    fn rref(&self, a: &DenseMatrix<T>) -> Result<ExactFieldRref<T>, FieldError<Self::Error>> {
        rref_with(self, a.clone())
    }

    fn rref_augmented(
        &self,
        matrix: DenseMatrix<T>,
        pivot_cols: usize,
    ) -> Result<ExactFieldRref<T>, FieldError<Self::Error>> {
        rref_augmented_with(self, matrix, pivot_cols)
    }

    fn rank(&self, a: &DenseMatrix<T>) -> Result<usize, FieldError<Self::Error>> {
        rank_with(self, a)
    }

    fn nullspace(&self, a: &DenseMatrix<T>) -> Result<Vec<Vec<T>>, FieldError<Self::Error>> {
        nullspace_with(self, a)
    }

    fn determinant(&self, a: &DenseMatrix<T>) -> Result<Option<T>, FieldError<Self::Error>> {
        determinant_with(self, a)
    }

    /// Coefficients of `det(tI - A)` in descending powers, including the leading one.
    /// Returns `None` for a nonsquare matrix.
    fn charpoly(&self, a: &DenseMatrix<T>) -> Result<Option<Vec<T>>, FieldError<Self::Error>> {
        super::charpoly::characteristic_polynomial_with(&super::FieldRing(self), a)
    }

    fn solve(
        &self,
        a: &DenseMatrix<T>,
        rhs: &DenseMatrix<T>,
    ) -> Result<Option<DenseMatrix<T>>, FieldError<Self::Error>> {
        solve_with(self, a, rhs)
    }

    fn inverse(
        &self,
        a: &DenseMatrix<T>,
    ) -> Result<Option<DenseMatrix<T>>, FieldError<Self::Error>> {
        inverse_with(self, a)
    }
}

impl<F: ExactField> MatrixField<F> for CanonicalField<F> {}
impl MatrixField<BigRational> for BigRational {}
impl MatrixField<GaussianRational> for GaussianRational {}
impl MatrixField<RationalFunction> for RationalFunction {}
impl MatrixField<RationalFunction> for RationalFunctionField {}

/// Canonical reduced row echelon form, with zero-based pivot columns.
pub fn rref<F: ExactField>(a: &DenseMatrix<F>) -> Result<ExactFieldRref<F>, FieldError<F::Error>> {
    rref_with(&CanonicalField::new(), a.clone())
}

/// Reduce an owned matrix in a runtime field context.
pub fn rref_with<T, C: FieldContext<T>>(
    field: &C,
    matrix: DenseMatrix<T>,
) -> Result<ExactFieldRref<T>, FieldError<C::Error>> {
    rref_metered(field, matrix, &mut CancelOnly)
}

pub fn rref_metered<T, C: FieldContext<T>>(
    field: &C,
    matrix: DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<ExactFieldRref<T>, FieldError<C::Error>> {
    let columns = matrix.cols();
    rref_augmented_metered(field, matrix, columns, meter)
}

/// Pivot only in `0..pivot_cols`; apply the same row operations to every
/// trailing column. A zero coefficient row may retain a nonzero RHS.
pub fn rref_augmented_with<T, C: FieldContext<T>>(
    field: &C,
    matrix: DenseMatrix<T>,
    pivot_cols: usize,
) -> Result<ExactFieldRref<T>, FieldError<C::Error>> {
    rref_augmented_metered(field, matrix, pivot_cols, &mut CancelOnly)
}

pub fn rref_augmented_metered<T, C: FieldContext<T>>(
    field: &C,
    mut matrix: DenseMatrix<T>,
    pivot_cols: usize,
    meter: &mut impl WorkMeter,
) -> Result<ExactFieldRref<T>, FieldError<C::Error>> {
    let pivots = eliminate(field, &mut matrix, pivot_cols, Form::Reduced, meter)?;
    Ok(ExactFieldRref { matrix, pivots })
}

pub(super) fn check_pivot_cols(pivot_cols: usize, cols: usize) -> Result<(), MatrixShapeError> {
    if pivot_cols > cols {
        return Err(MatrixShapeError::PivotColumns { pivot_cols, cols });
    }
    Ok(())
}

/// Dimension of the column space. No backward sweep is needed.
pub fn rank<F: ExactField>(a: &DenseMatrix<F>) -> Result<usize, FieldError<F::Error>> {
    rank_with(&CanonicalField::new(), a)
}

/// Rank in a runtime field context.
pub fn rank_with<T: Clone, C: FieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
) -> Result<usize, FieldError<C::Error>> {
    rank_metered(field, a, &mut CancelOnly)
}

pub fn rank_metered<T: Clone, C: FieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<usize, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    Ok(eliminate(field, &mut a.clone(), a.cols(), Form::Upper, meter)?.len())
}

/// A basis of the right kernel in increasing free-column order.
pub fn nullspace<F: ExactField>(a: &DenseMatrix<F>) -> Result<Vec<Vec<F>>, FieldError<F::Error>> {
    nullspace_with(&CanonicalField::new(), a)
}

/// Right kernel in a runtime field context, in increasing free-column order.
pub fn nullspace_with<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
) -> Result<Vec<Vec<F>>, FieldError<C::Error>> {
    nullspace_metered(field, a, &mut CancelOnly)
}

pub fn nullspace_metered<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    meter: &mut impl WorkMeter,
) -> Result<Vec<Vec<F>>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    let reduced = rref_metered(field, a.clone(), meter)?;
    kernel_basis(field, &reduced, meter)
}

pub(super) fn kernel_basis<F: Clone, C: FieldContext<F>>(
    field: &C,
    reduced: &ExactFieldRref<F>,
    meter: &mut impl WorkMeter,
) -> Result<Vec<Vec<F>>, FieldError<C::Error>> {
    let a = &reduced.matrix;
    let rows = a.cols() - reduced.pivots.len();
    if super::dense_entry_count::<F>(rows, a.cols()).is_none()
        || super::dense_entry_count::<Vec<F>>(rows, 1).is_none()
    {
        return Err(MatrixShapeError::SizeOverflow {
            rows,
            cols: a.cols(),
        }
        .into());
    }
    let mut basis = Vec::with_capacity(rows);
    for col in 0..a.cols() {
        checkpoint(meter, a.cols())?;
        if reduced.pivots.binary_search(&col).is_ok() {
            continue;
        }
        let mut v = vec![field.zero(); a.cols()];
        v[col] = field.one();
        for (i, &pivot) in reduced.pivots.iter().enumerate() {
            v[pivot] = field.neg(&reduced.matrix[(i, col)]);
        }
        basis.push(v);
    }
    Ok(basis)
}

/// Signed determinant, or `None` for a nonsquare matrix.
pub fn determinant<F: ExactField>(a: &DenseMatrix<F>) -> Result<Option<F>, FieldError<F::Error>> {
    determinant_with(&CanonicalField::new(), a)
}

pub fn determinant_with<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
) -> Result<Option<F>, FieldError<C::Error>> {
    determinant_metered(field, a, &mut CancelOnly)
}

pub fn determinant_metered<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    meter: &mut impl WorkMeter,
) -> Result<Option<F>, FieldError<C::Error>> {
    determinant_profiled(field, a, meter, None)
}

pub(super) fn determinant_profiled<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    meter: &mut impl WorkMeter,
    mut profile: Option<EntryProfile<'_, F>>,
) -> Result<Option<F>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    if a.rows() != a.cols() {
        return Ok(None);
    }
    if let Some(p) = &mut profile {
        p.counts.push(a.as_slice().iter().map(p.size).sum());
    }
    let mut d = field.one();
    let pivots = eliminate(
        field,
        &mut a.clone(),
        a.cols(),
        Form::Determinant(&mut d, profile),
        meter,
    )?;
    Ok(Some(if pivots.len() == a.cols() {
        d
    } else {
        field.zero()
    }))
}

/// Solve `A X = B`. Returns `None` for nonsquare, incompatible or singular inputs.
pub fn solve<F: ExactField>(
    a: &DenseMatrix<F>,
    rhs: &DenseMatrix<F>,
) -> Result<Option<DenseMatrix<F>>, FieldError<F::Error>> {
    solve_with(&CanonicalField::new(), a, rhs)
}

/// Solve a square system, sharing all pivots across right-hand sides.
pub fn solve_with<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    rhs: &DenseMatrix<F>,
) -> Result<Option<DenseMatrix<F>>, FieldError<C::Error>> {
    solve_metered(field, a, rhs, &mut CancelOnly)
}

pub fn solve_metered<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    rhs: &DenseMatrix<F>,
    meter: &mut impl WorkMeter,
) -> Result<Option<DenseMatrix<F>>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    let n = a.rows();
    if n != a.cols() || rhs.rows() != n {
        return Ok(None);
    }
    let width = n
        .checked_add(rhs.cols())
        .ok_or(MatrixShapeError::SizeOverflow {
            rows: n,
            cols: rhs.cols(),
        })?;
    let mut augmented = DenseMatrix::from_fn(n, width, |i, j| {
        if j < n {
            a[(i, j)].clone()
        } else {
            rhs[(i, j - n)].clone()
        }
    })?;
    if eliminate(field, &mut augmented, n, Form::Reduced, meter)?.len() != n {
        return Ok(None);
    }
    Ok(Some(DenseMatrix::from_fn(n, rhs.cols(), |i, j| {
        augmented[(i, n + j)].clone()
    })?))
}

/// Returns `None` if the matrix has no two-sided inverse.
pub fn inverse<F: ExactField>(
    a: &DenseMatrix<F>,
) -> Result<Option<DenseMatrix<F>>, FieldError<F::Error>> {
    inverse_with(&CanonicalField::new(), a)
}

pub fn inverse_with<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
) -> Result<Option<DenseMatrix<F>>, FieldError<C::Error>> {
    inverse_metered(field, a, &mut CancelOnly)
}

pub fn inverse_metered<F: Clone, C: FieldContext<F>>(
    field: &C,
    a: &DenseMatrix<F>,
    meter: &mut impl WorkMeter,
) -> Result<Option<DenseMatrix<F>>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    if a.rows() != a.cols() {
        return Ok(None);
    }
    let identity = DenseMatrix::from_fn(a.rows(), a.rows(), |i, j| {
        if i == j { field.one() } else { field.zero() }
    })?;
    solve_metered(field, a, &identity, meter)
}

enum Form<'a, F> {
    Upper,
    Reduced,
    Determinant(&'a mut F, Option<EntryProfile<'a, F>>),
}

fn eliminate<F, C: FieldContext<F>>(
    field: &C,
    a: &mut DenseMatrix<F>,
    columns: usize,
    mut form: Form<'_, F>,
    meter: &mut impl WorkMeter,
) -> Result<Vec<usize>, FieldError<C::Error>> {
    check_pivot_cols(columns, a.cols())?;
    checkpoint(meter, 1)?;
    let mut pivots = Vec::new();
    for col in 0..columns {
        let k = pivots.len();
        if k == a.rows() {
            break;
        }
        checkpoint(meter, a.rows() - k)?;
        let mut row = k;
        while row < a.rows()
            && field
                .try_is_zero(&a[(row, col)])
                .map_err(FieldError::Arithmetic)?
        {
            row += 1;
        }
        if row == a.rows() {
            if matches!(form, Form::Determinant(..)) {
                break;
            }
            continue;
        }
        let inv = field
            .try_inverse(&a[(row, col)])
            .map_err(FieldError::Arithmetic)?
            .ok_or(FieldError::NonUnit)?;
        if let Form::Determinant(d, _) = &mut form {
            let product = field
                .mul(d, &a[(row, col)])
                .map_err(FieldError::Arithmetic)?;
            **d = if row != k {
                field.neg(&product)
            } else {
                product
            };
        }
        if row != k {
            a.swap_rows(k, row);
        }
        checkpoint(meter, a.cols() - col)?;
        // Only RREF needs normalized pivot rows. In forward elimination,
        // scaling each multiplier instead avoids expanding untouched rows.
        let reduced = matches!(form, Form::Reduced);
        if reduced {
            a[(k, col)] = field.one();
            for j in col + 1..a.cols() {
                a[(k, j)] = field
                    .mul(&a[(k, j)], &inv)
                    .map_err(FieldError::Arithmetic)?;
            }
        }
        let start = if reduced { 0 } else { k + 1 };
        for i in start..a.rows() {
            checkpoint(meter, a.cols() - col)?;
            if i == k
                || field
                    .try_is_zero(&a[(i, col)])
                    .map_err(FieldError::Arithmetic)?
            {
                continue;
            }
            let lower = std::mem::replace(&mut a[(i, col)], field.zero());
            let factor = if reduced {
                lower
            } else {
                field.mul(&lower, &inv).map_err(FieldError::Arithmetic)?
            };
            for j in col + 1..a.cols() {
                if !field.is_zero(&a[(k, j)]) {
                    let term = field
                        .mul(&factor, &a[(k, j)])
                        .map_err(FieldError::Arithmetic)?;
                    a[(i, j)] = field
                        .sub(&a[(i, j)], &term)
                        .map_err(FieldError::Arithmetic)?;
                }
            }
        }
        pivots.push(col);
        if let Form::Determinant(_, Some(p)) = &mut form {
            p.counts.push(a.as_slice().iter().map(p.size).sum());
        }
    }
    Ok(pivots)
}

/// A modular image could not certify a result over the rationals.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("rational matrix result could not be certified")]
pub struct UncertifiedRational;

impl FieldContext<BigRational> for RationalField {
    type Error = UncertifiedRational;
    fn zero(&self) -> BigRational {
        num_traits::Zero::zero()
    }
    fn one(&self) -> BigRational {
        num_traits::One::one()
    }
    fn is_zero(&self, x: &BigRational) -> bool {
        num_traits::Zero::is_zero(x)
    }
    fn add(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Self::Error> {
        Ok(x + y)
    }
    fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Self::Error> {
        Ok(x - y)
    }
    fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Self::Error> {
        Ok(x * y)
    }
    fn neg(&self, x: &BigRational) -> BigRational {
        -x
    }
    fn try_inv(&self, x: &BigRational) -> Option<BigRational> {
        ExactField::try_inv(x)
    }
}

/// As with scalar `Zp64` operations, values must be canonical residues.
impl FieldContext<u64> for Zp64 {
    type Error = Infallible;
    fn zero(&self) -> u64 {
        0
    }
    fn one(&self) -> u64 {
        1
    }
    fn is_zero(&self, x: &u64) -> bool {
        *x == 0
    }
    fn add(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok((*self).add(*x, *y))
    }
    fn sub(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok((*self).sub(*x, *y))
    }
    fn mul(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok((*self).mul(*x, *y))
    }
    fn neg(&self, x: &u64) -> u64 {
        (*self).neg(*x)
    }
    fn try_inv(&self, x: &u64) -> Option<u64> {
        self.inv(*x)
    }
}

impl FieldContext<u64> for PrimeField {
    type Error = Infallible;
    fn zero(&self) -> u64 {
        0
    }
    fn one(&self) -> u64 {
        1
    }
    fn is_zero(&self, x: &u64) -> bool {
        self.normalize(*x) == 0
    }
    fn add(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok((*self).add(*x, *y))
    }
    fn sub(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok(self.subtract(*x, *y))
    }
    fn mul(&self, x: &u64, y: &u64) -> Result<u64, Infallible> {
        Ok(self.multiply(*x, *y))
    }
    fn neg(&self, x: &u64) -> u64 {
        self.negate(*x)
    }
    fn try_inv(&self, x: &u64) -> Option<u64> {
        (*self).inverse(*x).ok()
    }
}

// Both number-field representations carry their defining field on each
// element. Check membership even on a pivot that needs no arithmetic.
macro_rules! number_field {
    ($field:ty, $value:ty, $error:ident, $mismatch:ident, $sub:ident, $mul:ident, $neg:expr) => {
        impl FieldContext<$value> for $field {
            type Error = $error;
            fn zero(&self) -> $value {
                self.zero()
            }
            fn one(&self) -> $value {
                self.one()
            }
            fn is_zero(&self, x: &$value) -> bool {
                x.is_zero()
            }
            fn try_is_zero(&self, x: &$value) -> Result<bool, Self::Error> {
                if x.field() != self {
                    return Err($error::$mismatch);
                }
                Ok(x.is_zero())
            }
            fn add(&self, x: &$value, y: &$value) -> Result<$value, Self::Error> {
                x.add(y)
            }
            fn sub(&self, x: &$value, y: &$value) -> Result<$value, Self::Error> {
                x.$sub(y)
            }
            fn mul(&self, x: &$value, y: &$value) -> Result<$value, Self::Error> {
                x.$mul(y)
            }
            fn neg(&self, x: &$value) -> $value {
                ($neg)(x)
            }
            fn try_inv(&self, x: &$value) -> Option<$value> {
                self.try_inverse(x).ok().flatten()
            }
            fn try_inverse(&self, x: &$value) -> Result<Option<$value>, Self::Error> {
                if self.try_is_zero(x)? {
                    return Ok(None);
                }
                x.inverse().map(Some)
            }
        }
        impl MatrixField<$value> for $field {}
        impl MatrixField<$value> for $value {}
    };
}

pub(crate) use number_field;

number_field!(
    AlgebraicNumberField,
    AlgebraicNumber,
    AlgebraicNumberError,
    DifferentFields,
    subtract,
    multiply,
    |x: &AlgebraicNumber| x
        .field()
        .zero()
        .subtract(x)
        .expect("zero in the same field")
);

// A sample element can select its own field, without requiring the caller
// to thread a separate field handle through generic code.
macro_rules! context_via {
    ($context:ty, $value:ty, $target:ty, $this:ident => $source:expr) => {
        impl FieldContext<$value> for $context {
            type Error = <$target as FieldContext<$value>>::Error;
            fn zero(&$this) -> $value { ($source).zero() }
            fn one(&$this) -> $value { ($source).one() }
            fn is_zero(&$this, x: &$value) -> bool { ($source).is_zero(x) }
            fn try_is_zero(&$this, x: &$value) -> Result<bool, Self::Error> { ($source).try_is_zero(x) }
            fn add(&$this, x: &$value, y: &$value) -> Result<$value, Self::Error> { ($source).add(x,y) }
            fn sub(&$this, x: &$value, y: &$value) -> Result<$value, Self::Error> { ($source).sub(x,y) }
            fn mul(&$this, x: &$value, y: &$value) -> Result<$value, Self::Error> { ($source).mul(x,y) }
            fn neg(&$this, x: &$value) -> $value { ($source).neg(x) }
            fn try_inv(&$this, x: &$value) -> Option<$value> { ($source).try_inv(x) }
            fn try_inverse(&$this, x: &$value) -> Result<Option<$value>, Self::Error> { ($source).try_inverse(x) }
        }
    };
}

pub(crate) use context_via;

context_via!(AlgebraicNumber, AlgebraicNumber, AlgebraicNumberField, self => self.field());
context_via!(BigRational, BigRational, CanonicalField<BigRational>, self => CanonicalField::<BigRational>::new());
context_via!(GaussianRational, GaussianRational, CanonicalField<GaussianRational>, self => CanonicalField::<GaussianRational>::new());
context_via!(RationalFunction, RationalFunction, CanonicalField<RationalFunction>, self => CanonicalField::<RationalFunction>::new());
context_via!(RationalFunctionField, RationalFunction, CanonicalField<RationalFunction>, self => CanonicalField::<RationalFunction>::new());

impl ExactField for BigRational {
    type Error = Infallible;
    fn zero() -> Self {
        num_traits::Zero::zero()
    }
    fn one() -> Self {
        num_traits::One::one()
    }
    fn is_zero(&self) -> bool {
        num_traits::Zero::is_zero(self)
    }
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self + rhs)
    }
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self - rhs)
    }
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self * rhs)
    }
    fn neg(&self) -> Self {
        -self
    }
    fn try_inv(&self) -> Option<Self> {
        (!num_traits::Zero::is_zero(self)).then(|| self.recip())
    }
}

impl ExactField for RationalFunction {
    type Error = RationalFunctionError;
    fn zero() -> Self {
        Self::zero()
    }
    fn one() -> Self {
        Self::one()
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error> {
        self.add(rhs)
    }
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error> {
        self.sub(rhs)
    }
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error> {
        self.mul(rhs)
    }
    fn neg(&self) -> Self {
        self.neg()
    }
    fn try_inv(&self) -> Option<Self> {
        self.reciprocal().ok()
    }
}

impl ExactField for GaussianRational {
    type Error = Infallible;
    fn zero() -> Self {
        Self::zero()
    }
    fn one() -> Self {
        Self::one()
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self.clone() + rhs.clone())
    }
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self.clone() - rhs.clone())
    }
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(self.clone() * rhs.clone())
    }
    fn neg(&self) -> Self {
        -self.clone()
    }
    fn try_inv(&self) -> Option<Self> {
        Self::one().try_div(self).ok()
    }
}

impl<const P: u64> Zp64Elem<P> {
    /// Constructs a residue modulo `P`. Panics if `P` is not prime.
    #[must_use]
    pub fn new(value: u64) -> Self {
        let field = Zp64::new(P).expect("Zp64Elem requires a prime characteristic");
        Self(field.normalize(value), field)
    }

    #[must_use]
    pub const fn residue(self) -> u64 {
        self.0
    }
}

impl<const P: u64> ExactField for Zp64Elem<P> {
    type Error = Infallible;
    fn zero() -> Self {
        Self::new(0)
    }
    fn one() -> Self {
        Self::new(1)
    }
    fn is_zero(&self) -> bool {
        self.0 == 0
    }
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(Self(self.1.add(self.0, rhs.0), self.1))
    }
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(Self(self.1.sub(self.0, rhs.0), self.1))
    }
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error> {
        Ok(Self(self.1.mul(self.0, rhs.0), self.1))
    }
    fn neg(&self) -> Self {
        Self(self.1.neg(self.0), self.1)
    }
    fn try_inv(&self) -> Option<Self> {
        Some(Self(self.1.inv(self.0)?, self.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AlgebraicExtension;
    use symrs_core::Cancelled;

    fn exercise<F: ExactField + std::fmt::Debug>(x: F)
    where
        F::Error: std::fmt::Debug,
    {
        let a = DenseMatrix::new(2, 2, vec![F::zero(), x.clone(), F::one(), F::one()]).unwrap();
        assert_eq!(determinant(&a).unwrap(), Some(x.neg()));
        let id = DenseMatrix::new(2, 2, vec![F::one(), F::zero(), F::zero(), F::one()]).unwrap();
        assert_eq!(solve(&a, &a).unwrap(), Some(id.clone()));
        assert_eq!(rref(&a).unwrap().matrix, id);
        let inv = x.try_inv().unwrap();
        assert_eq!(
            inverse(&a).unwrap().unwrap().as_slice(),
            [inv.neg(), F::one(), inv, F::zero()]
        );
        let b = DenseMatrix::new(
            2,
            3,
            vec![
                F::zero(),
                F::one(),
                x.clone(),
                F::zero(),
                F::zero(),
                F::zero(),
            ],
        )
        .unwrap();
        assert_eq!(rank(&b).unwrap(), 1);
        assert_eq!(
            nullspace(&b).unwrap(),
            vec![
                vec![F::one(), F::zero(), F::zero()],
                vec![F::zero(), x.neg(), F::one()]
            ]
        );
        assert_eq!(determinant(&b).unwrap(), None);
        let singular = DenseMatrix::new(1, 1, vec![F::zero()]).unwrap();
        assert_eq!(inverse(&singular).unwrap(), None);
    }

    #[test]
    fn elimination_in_each_field() {
        exercise(BigRational::new(3.into(), 7.into()));
        exercise(RationalFunction::variable(crate::Symbol::new("x")));
        exercise(GaussianRational::imaginary_unit());
        exercise(Zp64Elem::<7>::new(12));
        exercise(Zp64Elem::<2>::new(1));
    }

    fn check_dispatch<T: Clone + Eq + std::fmt::Debug, C: MatrixField<T>>(field: &C, x: T)
    where
        C::Error: std::fmt::Debug,
    {
        let a = DenseMatrix::new(
            2,
            2,
            vec![field.zero(), x.clone(), field.one(), field.one()],
        )
        .unwrap();
        let b = DenseMatrix::new(
            2,
            3,
            vec![
                x.clone(),
                field.zero(),
                field.one(),
                field.one(),
                x.clone(),
                field.zero(),
            ],
        )
        .unwrap();
        let inv = field.inverse(&a).unwrap().unwrap();
        assert_eq!(field.determinant(&a).unwrap(), Some(field.neg(&x)));
        assert_eq!(
            field.charpoly(&a).unwrap(),
            Some(vec![field.one(), field.neg(&field.one()), field.neg(&x)])
        );
        assert_eq!(field.charpoly(&b).unwrap(), None);
        assert_eq!(
            field.solve(&a, &b).unwrap(),
            solve_with(field, &a, &b).unwrap()
        );
        assert_eq!(field.inverse(&inv).unwrap(), Some(a.clone()));
        assert_eq!(field.rank(&b).unwrap(), 2);
        assert_eq!(
            field.rref(&b).unwrap(),
            rref_with(field, b.clone()).unwrap()
        );
        assert_eq!(
            field.nullspace(&b).unwrap(),
            nullspace_with(field, &b).unwrap()
        );
    }

    #[test]
    fn canonical_and_runtime_contexts_agree_on_exact_identities() {
        assert_eq!(std::mem::size_of::<CanonicalField<RationalFunction>>(), 0);
        assert_eq!(std::mem::size_of::<CancelOnly>(), 0);
        let q = BigRational::new(5.into(), 9.into());
        check_dispatch(&q, q.clone());
        check_dispatch(&RationalField, q.clone());
        check_dispatch(&CanonicalField::new(), q);
        let i = GaussianRational::imaginary_unit();
        check_dispatch(&i, i.clone());
        let x = RationalFunction::variable(crate::Symbol::new("x"));
        check_dispatch(&x, x.clone());
        check_dispatch(&RationalFunctionField, x);
        check_dispatch(&PrimeField::new(11).unwrap(), 3);
        check_dispatch(&Zp64::new(11).unwrap(), 3);
    }

    #[test]
    fn number_fields_validate_pivots_even_without_row_operations() {
        let ext = AlgebraicExtension::new(
            [-2, 0, 1].map(|x| BigRational::from_integer(x.into())),
            crate::Expr::apply("sqrt", [crate::Expr::integer(2)]),
        )
        .unwrap();
        let value = ext.generator();
        check_dispatch(&ext, value.clone());
        check_dispatch(&value, value.clone());
        let nf = AlgebraicNumberField::new(vec![(-2).into(), 0.into(), 1.into()]).unwrap();
        check_dispatch(&nf, nf.generator());
        check_dispatch(&nf.generator(), nf.generator());
        let other = AlgebraicNumberField::new(vec![(-3).into(), 0.into(), 1.into()]).unwrap();
        for entry in [other.zero(), other.one()] {
            let a = DenseMatrix::new(1, 1, vec![entry]).unwrap();
            assert_eq!(
                nf.rank(&a),
                Err(FieldError::Arithmetic(
                    AlgebraicNumberError::DifferentFields
                ))
            );
        }
    }

    #[test]
    fn rhs_columns_are_transformed_but_never_pivoted() {
        let f = Zp64::new(11).unwrap();
        let a = DenseMatrix::new(3, 4, vec![0, 2, 4, 6, 0, 4, 8, 7, 0, 0, 4, 4]).unwrap();
        let reduced = rref_augmented_with(&f, a.clone(), 2).unwrap();
        assert_eq!(reduced.pivots, [1]);
        assert_eq!(
            reduced.matrix.as_slice(),
            [0, 1, 2, 3, 0, 0, 0, 6, 0, 0, 4, 4]
        );
        assert_eq!(f.rref_augmented(a.clone(), 2).unwrap(), reduced);
        assert_eq!(f.rref_augmented(a.clone(), 0).unwrap().matrix, a);
        assert!(matches!(
            rref_augmented_with(&f, a.clone(), 5),
            Err(FieldError::Shape(MatrixShapeError::PivotColumns { .. }))
        ));
        assert!(matches!(f.rref_augmented(a, 5), Err(FieldError::Shape(_))));
    }

    struct Probe;
    impl FieldContext<u64> for Probe {
        type Error = &'static str;
        fn zero(&self) -> u64 {
            0
        }
        fn one(&self) -> u64 {
            1
        }
        fn is_zero(&self, x: &u64) -> bool {
            *x == 0
        }
        fn try_is_zero(&self, x: &u64) -> Result<bool, Self::Error> {
            if *x == 2 {
                Err("unknown zero")
            } else {
                Ok(self.is_zero(x))
            }
        }
        fn sub(&self, x: &u64, y: &u64) -> Result<u64, Self::Error> {
            Ok((x + 7 - y) % 7)
        }
        fn mul(&self, x: &u64, y: &u64) -> Result<u64, Self::Error> {
            Ok((x * y) % 7)
        }
        fn neg(&self, x: &u64) -> u64 {
            (7 - x) % 7
        }
        fn try_inv(&self, x: &u64) -> Option<u64> {
            (*x == 1).then_some(1)
        }
        fn try_inverse(&self, x: &u64) -> Result<Option<u64>, Self::Error> {
            if *x == 3 {
                Err("probe exhausted")
            } else {
                Ok(self.try_inv(x))
            }
        }
    }

    #[test]
    fn undecidable_zero_and_failed_inversion_are_not_rank_deficiency() {
        let a = |x| DenseMatrix::new(1, 1, vec![x]).unwrap();
        assert_eq!(rank_with(&Probe, &a(0)), Ok(0));
        assert_eq!(rank_with(&Probe, &a(1)), Ok(1));
        assert_eq!(
            rank_with(&Probe, &a(2)),
            Err(FieldError::Arithmetic("unknown zero"))
        );
        assert_eq!(
            inverse_with(&Probe, &a(3)),
            Err(FieldError::Arithmetic("probe exhausted"))
        );
        assert_eq!(determinant_with(&Probe, &a(4)), Err(FieldError::NonUnit));
    }

    #[test]
    fn generic_kernels_honor_explicit_and_ambient_cancellation() {
        let f = Zp64::new(17).unwrap();
        let a = DenseMatrix::new(2, 2, vec![1, 3, 2, 1]).unwrap();
        let mut stop = |_| Err(Cancelled::requested());
        assert!(rank_metered(&f, &a, &mut stop).is_err());
        assert!(rref_metered(&f, a.clone(), &mut stop).is_err());
        assert!(rref_augmented_metered(&f, a.clone(), 1, &mut stop).is_err());
        assert!(inverse_metered(&f, &a, &mut stop).is_err());
        assert!(nullspace_metered(&f, &a, &mut stop).is_err());
        assert!(solve_metered(&f, &a, &a, &mut stop).is_err());
        assert!(determinant_metered(&f, &a, &mut stop).is_err());
        let mut work = 0;
        assert!(matches!(rref_metered(&f, a.clone(), &mut |n| {
            work += n;
            if work > 6 { Err(Cancelled::timeout()) } else { Ok(()) }
        }), Err(FieldError::Cancelled(e)) if e.is_timeout()));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(rank_with(&f, &a).is_err());
            assert!(rref_with(&f, a.clone()).is_err());
            assert!(inverse_with(&f, &a).is_err());
            assert!(nullspace_with(&f, &a).is_err());
            assert!(solve_with(&f, &a, &a).is_err());
            assert!(determinant_with(&f, &a).is_err());
        });
    }
}
