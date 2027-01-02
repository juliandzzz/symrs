//! Fraction-free elimination over an integral domain. The division-free kernels in
//! [`super::charpoly`] need only the commutative ring operations.

use std::collections::BTreeMap;
use std::convert::Infallible;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::normal_forms::{DenseMatrix, MatrixShapeError};
use super::{CancelOnly, EntryProfile, FieldError, WorkMeter, checkpoint};
use crate::{
    CompactPoly, Expr, Polynomial, PolynomialError, RationalFunction, RationalFunctionError,
    SmallInt, UniPolynomial,
};

/// A commutative ring with identity. Operations may depend on runtime data,
/// e.g. a modulus. A failed zero test is not a proof of nonzero.
pub trait RingContext<T> {
    type Error;

    fn zero(&self) -> T;
    fn one(&self) -> T;
    fn try_is_zero(&self, x: &T) -> Result<bool, Self::Error>;
    fn add(&self, x: &T, y: &T) -> Result<T, Self::Error>;
    fn sub(&self, x: &T, y: &T) -> Result<T, Self::Error>;
    fn mul(&self, x: &T, y: &T) -> Result<T, Self::Error>;
    fn neg(&self, x: &T) -> Result<T, Self::Error> {
        self.sub(&self.zero(), x)
    }
}

/// Use a runtime field as a ring in division-free algorithms.
#[derive(Clone, Copy, Debug)]
pub struct FieldRing<'a, F>(pub &'a F);

impl<T, F: super::FieldContext<T>> RingContext<T> for FieldRing<'_, F> {
    type Error = F::Error;
    fn zero(&self) -> T {
        self.0.zero()
    }
    fn one(&self) -> T {
        self.0.one()
    }
    fn try_is_zero(&self, x: &T) -> Result<bool, Self::Error> {
        self.0.try_is_zero(x)
    }
    fn add(&self, x: &T, y: &T) -> Result<T, Self::Error> {
        self.0.add(x, y)
    }
    fn sub(&self, x: &T, y: &T) -> Result<T, Self::Error> {
        self.0.sub(x, y)
    }
    fn mul(&self, x: &T, y: &T) -> Result<T, Self::Error> {
        self.0.mul(x, y)
    }
    fn neg(&self, x: &T) -> Result<T, Self::Error> {
        Ok(self.0.neg(x))
    }
}

/// Integral domain with exact quotients (not necessarily multiplicative inverses).
pub trait ExactDivRing<T>: RingContext<T> {
    /// Returns `None` for a zero divisor or a nonzero remainder.
    fn div_exact(&self, x: &T, y: &T) -> Result<Option<T>, Self::Error>;
}

/// Built-in arithmetic for [`SmallInt`], [`BigInt`], [`BigRational`], [`CompactPoly`],
/// [`Polynomial`], [`RationalFunction`], [`Expr`] and [`UniPolynomial`].
/// Expression zero tests are structural, suitable for division-free evaluation
/// but not for certifying nonzero pivots. Polynomial identities start in
/// the constant ring; compare values across ambient rings by subtraction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CanonicalRing;

/// Original zero-based pivot indices in elimination order. Columns increase;
/// rows break ties by smallest original index, not by current storage position.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RankProfile {
    pub pivot_rows: Vec<usize>,
    pub pivot_columns: Vec<usize>,
}

impl RankProfile {
    /// Rank over the fraction field.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.pivot_columns.len()
    }
}

/// A common denominator certificate: `A * numerator = denominator * B`.
/// The denominator is `det(A)`, including the sign of the pivot permutation;
/// no common factors are removed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FractionFreeSolution<T> {
    pub numerator: DenseMatrix<T>,
    pub denominator: T,
}

/// Signed Bareiss determinant, or `None` for a nonsquare matrix.
/// The determinant of the empty square matrix is one.
pub fn determinant<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
) -> Result<Option<T>, FieldError<R::Error>> {
    determinant_metered(ring, a, &mut CancelOnly)
}

/// Like [`determinant`], charging for workspace entries, probes and minor updates.
///
/// # Errors
/// Reports cancellation, invalid workspace sizes, arithmetic failures and
/// unexpected non-exact divisions. The other Bareiss entry points do likewise.
pub fn determinant_metered<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<T>, FieldError<R::Error>> {
    determinant_profiled(ring, a, meter, None)
}

pub(super) fn determinant_profiled<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
    mut profile: Option<EntryProfile<'_, T>>,
) -> Result<Option<T>, FieldError<R::Error>> {
    checkpoint(meter, 1)?;
    if a.rows() != a.cols() {
        return Ok(None);
    }
    if let Some(p) = &mut profile {
        p.counts.push(a.as_slice().iter().map(p.size).sum());
    }
    let form = eliminate(
        ring,
        a,
        Objective::Determinant(profile),
        Some(quotient),
        meter,
    )?;
    if form.columns.len() != a.rows() {
        return Ok(Some(ring.zero()));
    }
    form.determinant(ring).map(Some)
}

/// Signed determinant of an `n × n` sparse matrix, where `n = rows.len()`.
/// Column indices are zero-based. Explicit zeros are allowed; any out-of-range
/// index yields `None`, distinct from a singular matrix with determinant zero.
pub fn determinant_sparse<T, R: ExactDivRing<T>>(
    ring: &R,
    rows: Vec<BTreeMap<usize, T>>,
) -> Result<Option<T>, FieldError<R::Error>> {
    determinant_sparse_metered(ring, rows, &mut CancelOnly)
}

/// Like [`determinant_sparse`], charging for stored entries, pivot candidates
/// and minor updates, not for the implicit zeros between them.
pub fn determinant_sparse_metered<T, R: ExactDivRing<T>>(
    ring: &R,
    rows: Vec<BTreeMap<usize, T>>,
    meter: &mut impl WorkMeter,
) -> Result<Option<T>, FieldError<R::Error>> {
    let n = rows.len();
    checkpoint(meter, 1)?;
    let mut buckets: Vec<Vec<SparseRow<T>>> = (0..n).map(|_| Vec::new()).collect();
    for (original, row) in rows.into_iter().enumerate() {
        checkpoint(meter, 1)?;
        if row.last_key_value().is_some_and(|(&j, _)| j >= n) {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(row.len());
        for (j, value) in row.into_iter().rev() {
            checkpoint(meter, 1)?;
            if !ring.try_is_zero(&value).map_err(FieldError::Arithmetic)? {
                entries.push((j, value));
            }
        }
        if let Some(&(j, _)) = entries.last() {
            buckets[j].push(SparseRow {
                original,
                scale: 0,
                entries,
            });
        }
    }

    // Bucket rows by leading column. Only rows with a nonzero below the
    // pivot participate; the rest retain their previous Bareiss scale.
    let mut pivots = Vec::new();
    pivots
        .try_reserve_exact(n)
        .map_err(|_| MatrixShapeError::SizeOverflow { rows: n, cols: 1 })?;
    let mut order = Vec::with_capacity(n);
    for column in 0..n {
        let mut active = std::mem::take(&mut buckets[column]);
        checkpoint(meter, active.len())?;
        let Some((owner, _)) = active
            .iter()
            .enumerate()
            .min_by_key(|(_, row)| (row.entries.len(), row.original))
        else {
            return Ok(Some(ring.zero()));
        };
        let mut top = active.swap_remove(owner);
        order.push(top.original);
        if top.scale != column {
            let previous = &pivots[column - 1];
            let divisor = pivots[..top.scale].last();
            for (_, x) in &mut top.entries {
                checkpoint(meter, 1)?;
                *x = quotient(ring, product(ring, previous, x)?, divisor)?;
            }
        }
        let (_, pivot) = top.entries.pop().expect("bucket has a leading entry");
        for mut row in active {
            let (_, lower) = row.entries.pop().expect("bucket has a leading entry");
            row.entries = sparse_minors(
                ring,
                &pivot,
                &top.entries,
                &lower,
                &row.entries,
                pivots[..row.scale].last(),
                meter,
            )?;
            let Some(&(next, _)) = row.entries.last() else {
                return Ok(Some(ring.zero()));
            };
            row.scale = column + 1;
            buckets[next].push(row);
        }
        pivots.push(pivot);
    }
    // Sorting the chosen row order in place counts the parity of the pivot permutation.
    let mut odd = false;
    for i in 0..n {
        while order[i] != i {
            let j = order[i];
            order.swap(i, j);
            odd = !odd;
        }
    }
    let det = pivots.pop().unwrap_or_else(|| ring.one());
    if odd {
        return ring.neg(&det).map(Some).map_err(FieldError::Arithmetic);
    }
    Ok(Some(det))
}

/// Solve `A X = B` for any number of right-hand sides, including zero.
/// Returns `None` if `A` is nonsquare, singular, or incompatible with `B`.
pub fn solve<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    rhs: &DenseMatrix<T>,
) -> Result<Option<FractionFreeSolution<T>>, FieldError<R::Error>> {
    solve_metered(ring, a, rhs, &mut CancelOnly)
}

/// Like [`solve`], charging for elimination and back substitution.
pub fn solve_metered<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    rhs: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<FractionFreeSolution<T>>, FieldError<R::Error>> {
    checkpoint(meter, 1)?;
    let n = a.rows();
    if n != a.cols() || n != rhs.rows() {
        return Ok(None);
    }
    let mut form = eliminate(ring, a, Objective::Solve(rhs), Some(quotient), meter)?;
    if form.columns.len() != n {
        return Ok(None);
    }
    let denominator = form.determinant(ring)?;
    form.back_substitute(ring, &denominator, meter)?;
    let mut entries = Vec::with_capacity(rhs.as_slice().len());
    for mut row in form.rows {
        checkpoint(meter, rhs.cols())?;
        entries.extend(row.values.drain(n..));
    }
    Ok(Some(FractionFreeSolution {
        numerator: DenseMatrix::new(n, rhs.cols(), entries)?,
        denominator,
    }))
}

/// Rank-revealing minor of a rectangular matrix, skipping dependent columns.
pub fn rank_profile<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
) -> Result<RankProfile, FieldError<R::Error>> {
    rank_profile_metered(ring, a, &mut CancelOnly)
}

/// Like [`rank_profile`], charging for skipped columns as well as pivots.
pub fn rank_profile_metered<T: Clone, R: ExactDivRing<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<RankProfile, FieldError<R::Error>> {
    checkpoint(meter, 1)?;
    if a.rows() == 0 || a.cols() == 0 {
        return Ok(RankProfile::default());
    }
    let form = eliminate(ring, a, Objective::Rank, Some(quotient), meter)?;
    let pivot_rows = form.rows[..form.columns.len()]
        .iter()
        .map(|row| row.original)
        .collect();
    Ok(RankProfile {
        pivot_rows,
        pivot_columns: form.columns,
    })
}

/// Division-free pivots over an integral domain. Inverting these values
/// localizes to a chart on which the selected rows remain independent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PivotProfile<T> {
    pub pivot_rows: Vec<usize>,
    pub pivot_columns: Vec<usize>,
    pub pivot_values: Vec<T>,
}

/// Compute a rank profile using only cross products, without assuming that
/// exact division is available. The entries must lie in an integral domain.
/// Unlike Bareiss pivots these values can contain repeated factors.
pub fn rank_profile_with_pivots_metered<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<PivotProfile<T>, FieldError<R::Error>> {
    checkpoint(meter, 1)?;
    let mut profile = PivotProfile {
        pivot_rows: Vec::new(),
        pivot_columns: Vec::new(),
        pivot_values: Vec::new(),
    };
    if a.rows() == 0 || a.cols() == 0 {
        return Ok(profile);
    }
    let form = eliminate(ring, a, Objective::Rank, None, meter)?;
    for (mut row, &column) in form.rows.into_iter().zip(&form.columns) {
        profile.pivot_rows.push(row.original);
        profile.pivot_values.push(row.values.swap_remove(column));
    }
    profile.pivot_columns = form.columns;
    Ok(profile)
}

type ExactQuotient<T, R> =
    fn(&R, T, Option<&T>) -> Result<T, FieldError<<R as RingContext<T>>::Error>>;

enum Objective<'a, T> {
    Determinant(Option<EntryProfile<'a, T>>),
    Solve(&'a DenseMatrix<T>),
    Rank,
}

struct Echelon<T> {
    rows: Vec<Row<T>>,
    columns: Vec<usize>,
    odd_permutation: bool,
}

struct Row<T> {
    original: usize,
    values: Vec<T>,
    // The row stores minors at the scale of this many pivots. A zero below
    // the pivot needs no update: postpone scaling until this row participates.
    scale: usize,
}

fn eliminate<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    mut objective: Objective<'_, T>,
    divide: Option<ExactQuotient<T, R>>,
    meter: &mut impl WorkMeter,
) -> Result<Echelon<T>, FieldError<R::Error>> {
    let rhs = match objective {
        Objective::Solve(rhs) => Some(rhs),
        _ => None,
    };
    let mut rows = workspace(a, rhs, meter)?;
    let mut columns: Vec<usize> = Vec::new();
    let mut odd_permutation = false;

    for col in 0..a.cols() {
        let rank = columns.len();
        let (done, active) = rows.split_at_mut(rank);
        if active.is_empty() {
            break;
        }
        let mut owner = 0;
        while owner < active.len() {
            checkpoint(meter, 1)?;
            if !ring
                .try_is_zero(&active[owner].values[col])
                .map_err(FieldError::Arithmetic)?
            {
                break;
            }
            owner += 1;
        }
        if owner == active.len() {
            if matches!(objective, Objective::Rank) {
                continue;
            }
            break;
        }
        // Stable extraction preserves the row order for later ties.
        active[..=owner].rotate_right(1);
        odd_permutation ^= owner % 2 == 1;
        let (pivot, below) = active.split_first_mut().expect("pivot located");
        // The current minor of a stale row is its stored entry times
        // the latest pivot divided by its own scale pivot. In a cross
        // product the latest pivot cancels the usual Bareiss divisor.
        let scale = |count: usize| count.checked_sub(1).map(|k| &done[k].values[columns[k]]);
        if let Some(divide) = divide
            && let Some(previous) = scale(rank).filter(|_| pivot.scale != rank)
        {
            let divisor = scale(pivot.scale);
            for x in &mut pivot.values[col..] {
                checkpoint(meter, 1)?;
                if !ring.try_is_zero(x).map_err(FieldError::Arithmetic)? {
                    let scaled = ring.mul(x, previous).map_err(FieldError::Arithmetic)?;
                    *x = divide(ring, scaled, divisor)?;
                }
            }
        }
        for row in below {
            checkpoint(meter, 1)?;
            let (left, tail) = row.values.split_at_mut(col + 1);
            let lower = &left[col];
            if ring.try_is_zero(lower).map_err(FieldError::Arithmetic)? {
                continue;
            }
            let divisor = scale(row.scale);
            for (x, upper) in tail.iter_mut().zip(&pivot.values[col + 1..]) {
                checkpoint(meter, 1)?;
                let diagonal = product(ring, &pivot.values[col], x)?;
                let cross = product(ring, lower, upper)?;
                let minor = ring
                    .sub(&diagonal, &cross)
                    .map_err(FieldError::Arithmetic)?;
                *x = match divide {
                    Some(divide) => divide(ring, minor, divisor)?,
                    None => minor,
                };
            }
            left[col] = ring.zero();
            row.scale = rank + 1;
        }
        columns.push(col);
        if let Objective::Determinant(Some(p)) = &mut objective
            && columns.len() < a.cols()
        {
            p.counts
                .push(rows.iter().flat_map(|row| &row.values).map(p.size).sum());
        }
    }
    Ok(Echelon {
        rows,
        columns,
        odd_permutation,
    })
}

fn workspace<T: Clone, E>(
    a: &DenseMatrix<T>,
    rhs: Option<&DenseMatrix<T>>,
    meter: &mut impl WorkMeter,
) -> Result<Vec<Row<T>>, FieldError<E>> {
    let extra = rhs.map_or(0, DenseMatrix::cols);
    let width = a
        .cols()
        .checked_add(extra)
        .ok_or(MatrixShapeError::SizeOverflow {
            rows: a.rows(),
            cols: extra,
        })?;
    let overflow = MatrixShapeError::SizeOverflow {
        rows: a.rows(),
        cols: width,
    };
    super::dense_entry_count::<Row<T>>(a.rows(), 1).ok_or(overflow)?;
    let mut rows = Vec::with_capacity(a.rows());
    for original in 0..a.rows() {
        checkpoint(meter, width)?;
        let mut values = Vec::new();
        values.try_reserve_exact(width).map_err(|_| overflow)?;
        for matrix in std::iter::once(a).chain(rhs) {
            let start = original * matrix.cols();
            values.extend_from_slice(&matrix.as_slice()[start..start + matrix.cols()]);
        }
        rows.push(Row {
            original,
            values,
            scale: 0,
        });
    }
    Ok(rows)
}

impl<T: Clone> Echelon<T> {
    fn determinant<R: RingContext<T>>(&self, ring: &R) -> Result<T, FieldError<R::Error>> {
        let Some(last) = self.rows.last() else {
            return Ok(ring.one());
        };
        let d = &last.values[self.rows.len() - 1];
        if self.odd_permutation {
            ring.neg(d).map_err(FieldError::Arithmetic)
        } else {
            Ok(d.clone())
        }
    }

    fn back_substitute<R: ExactDivRing<T>>(
        &mut self,
        ring: &R,
        denominator: &T,
        meter: &mut impl WorkMeter,
    ) -> Result<(), FieldError<R::Error>> {
        let n = self.rows.len();
        for i in (0..n).rev() {
            let (head, solved) = self.rows.split_at_mut(i + 1);
            let (coefficients, rhs) = head[i].values.split_at_mut(n);
            for (j, b) in rhs.iter_mut().enumerate() {
                checkpoint(meter, 1)?;
                let mut value = product(ring, denominator, b)?;
                for (weight, row) in coefficients[i + 1..].iter().zip(solved.iter()) {
                    checkpoint(meter, 1)?;
                    if ring.try_is_zero(weight).map_err(FieldError::Arithmetic)? {
                        continue;
                    }
                    let term = product(ring, weight, &row.values[n + j])?;
                    value = ring.sub(&value, &term).map_err(FieldError::Arithmetic)?;
                }
                *b = quotient(ring, value, Some(&coefficients[i]))?;
            }
        }
        Ok(())
    }
}

struct SparseRow<T> {
    original: usize,
    scale: usize,
    // Descending columns keep the leading entry at the back for removal.
    entries: Vec<(usize, T)>,
}

fn sparse_minors<T, R: ExactDivRing<T>>(
    ring: &R,
    pivot: &T,
    top: &[(usize, T)],
    lower: &T,
    row: &[(usize, T)],
    divisor: Option<&T>,
    meter: &mut impl WorkMeter,
) -> Result<Vec<(usize, T)>, FieldError<R::Error>> {
    let mut entries = Vec::with_capacity(row.len().max(top.len()));
    let mut row = row.iter().peekable();
    let mut top = top.iter().peekable();
    while let Some(column) = row.peek().map(|x| x.0).max(top.peek().map(|x| x.0)) {
        checkpoint(meter, 1)?;
        let minor = match (
            row.next_if(|x| x.0 == column),
            top.next_if(|x| x.0 == column),
        ) {
            (Some((_, x)), Some((_, y))) => ring
                .sub(&product(ring, pivot, x)?, &product(ring, lower, y)?)
                .map_err(FieldError::Arithmetic)?,
            (Some((_, x)), None) => product(ring, pivot, x)?,
            (None, Some((_, y))) => ring
                .neg(&product(ring, lower, y)?)
                .map_err(FieldError::Arithmetic)?,
            (None, None) => unreachable!("column is the larger of the two row heads"),
        };
        if !ring.try_is_zero(&minor).map_err(FieldError::Arithmetic)? {
            entries.push((column, quotient(ring, minor, divisor)?));
        }
    }
    Ok(entries)
}

fn product<T, R: RingContext<T>>(ring: &R, factor: &T, x: &T) -> Result<T, FieldError<R::Error>> {
    if ring.try_is_zero(x).map_err(FieldError::Arithmetic)? {
        return Ok(ring.zero());
    }
    ring.mul(factor, x).map_err(FieldError::Arithmetic)
}

fn quotient<T, R: ExactDivRing<T>>(
    ring: &R,
    x: T,
    divisor: Option<&T>,
) -> Result<T, FieldError<R::Error>> {
    let Some(y) = divisor else {
        return Ok(x);
    };
    if ring.try_is_zero(&x).map_err(FieldError::Arithmetic)? {
        return Ok(x);
    }
    ring.div_exact(&x, y)
        .map_err(FieldError::Arithmetic)?
        .ok_or(FieldError::NonUnit)
}

macro_rules! canonical_ring {
    ($scalar:ty, $error:ty, $zero:expr, $one:expr, |$x:ident, $y:ident| $product:expr) => {
        canonical_ring!($scalar, $error, $zero, $one, |$x, $y| $product, |v| v
            .is_zero());
    };
    ($scalar:ty, $error:ty, $zero:expr, $one:expr, |$x:ident, $y:ident| $product:expr, |$v:ident| $is_zero:expr) => {
        impl RingContext<$scalar> for CanonicalRing {
            type Error = $error;
            fn zero(&self) -> $scalar {
                $zero
            }
            fn one(&self) -> $scalar {
                $one
            }
            fn try_is_zero(&self, $v: &$scalar) -> Result<bool, Self::Error> {
                Ok($is_zero)
            }
            fn add(&self, x: &$scalar, y: &$scalar) -> Result<$scalar, Self::Error> {
                Ok(x + y)
            }
            fn sub(&self, x: &$scalar, y: &$scalar) -> Result<$scalar, Self::Error> {
                Ok(x - y)
            }
            fn mul(&self, $x: &$scalar, $y: &$scalar) -> Result<$scalar, Self::Error> {
                $product
            }
            fn neg(&self, x: &$scalar) -> Result<$scalar, Self::Error> {
                Ok(-x)
            }
        }
    };
}

canonical_ring!(
    BigInt,
    Infallible,
    BigInt::zero(),
    BigInt::one(),
    |x, y| Ok(x * y)
);
canonical_ring!(
    BigRational,
    Infallible,
    BigRational::zero(),
    BigRational::one(),
    |x, y| Ok(x * y)
);
canonical_ring!(
    UniPolynomial,
    Infallible,
    UniPolynomial::zero(),
    UniPolynomial::one(),
    |x, y| Ok(x.mul(y))
);
canonical_ring!(
    CompactPoly,
    PolynomialError,
    CompactPoly::default(),
    CompactPoly::constant(Vec::new(), SmallInt::from(1)),
    |x, y| x.mul(y)
);
canonical_ring!(
    Polynomial,
    RationalFunctionError,
    Polynomial::zero(),
    Polynomial::one(),
    |x, y| x.mul(y).map_err(Into::into)
);

impl RingContext<RationalFunction> for CanonicalRing {
    type Error = RationalFunctionError;
    fn zero(&self) -> RationalFunction {
        RationalFunction::zero()
    }
    fn one(&self) -> RationalFunction {
        RationalFunction::one()
    }
    fn try_is_zero(&self, x: &RationalFunction) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }
    fn add(
        &self,
        x: &RationalFunction,
        y: &RationalFunction,
    ) -> Result<RationalFunction, Self::Error> {
        x.add(y)
    }
    fn sub(
        &self,
        x: &RationalFunction,
        y: &RationalFunction,
    ) -> Result<RationalFunction, Self::Error> {
        x.sub(y)
    }
    fn mul(
        &self,
        x: &RationalFunction,
        y: &RationalFunction,
    ) -> Result<RationalFunction, Self::Error> {
        x.mul(y)
    }
    fn neg(&self, x: &RationalFunction) -> Result<RationalFunction, Self::Error> {
        Ok(x.neg())
    }
}

// A guarded zero is not the additive identity: skipping it would drop its domain.
canonical_ring!(
    Expr,
    Infallible,
    Expr::integer(0),
    Expr::integer(1),
    |x, y| Ok(x * y),
    |x| x.is_zero() && x.domain_conditions().is_empty()
);

impl RingContext<SmallInt> for CanonicalRing {
    type Error = Infallible;
    fn zero(&self) -> SmallInt {
        SmallInt::from(0)
    }
    fn one(&self) -> SmallInt {
        SmallInt::from(1)
    }
    fn try_is_zero(&self, x: &SmallInt) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }
    fn add(&self, x: &SmallInt, y: &SmallInt) -> Result<SmallInt, Self::Error> {
        Ok(x.add(y))
    }
    fn sub(&self, x: &SmallInt, y: &SmallInt) -> Result<SmallInt, Self::Error> {
        Ok(x.sub(y))
    }
    fn mul(&self, x: &SmallInt, y: &SmallInt) -> Result<SmallInt, Self::Error> {
        Ok(x.mul(y))
    }
    fn neg(&self, x: &SmallInt) -> Result<SmallInt, Self::Error> {
        Ok(x.neg())
    }
}

impl ExactDivRing<SmallInt> for CanonicalRing {
    fn div_exact(&self, x: &SmallInt, y: &SmallInt) -> Result<Option<SmallInt>, Infallible> {
        Ok(x.div_exact(y))
    }
}

impl ExactDivRing<BigInt> for CanonicalRing {
    fn div_exact(&self, x: &BigInt, y: &BigInt) -> Result<Option<BigInt>, Infallible> {
        Ok((!y.is_zero() && (x % y).is_zero()).then(|| x / y))
    }
}

impl ExactDivRing<BigRational> for CanonicalRing {
    fn div_exact(
        &self,
        x: &BigRational,
        y: &BigRational,
    ) -> Result<Option<BigRational>, Infallible> {
        Ok((!y.is_zero()).then(|| x / y))
    }
}

impl ExactDivRing<UniPolynomial> for CanonicalRing {
    fn div_exact(
        &self,
        x: &UniPolynomial,
        y: &UniPolynomial,
    ) -> Result<Option<UniPolynomial>, Infallible> {
        Ok(x.exact_quotient(y))
    }
}

impl ExactDivRing<CompactPoly> for CanonicalRing {
    fn div_exact(
        &self,
        x: &CompactPoly,
        y: &CompactPoly,
    ) -> Result<Option<CompactPoly>, PolynomialError> {
        x.div_exact(y)
    }
}

impl ExactDivRing<Polynomial> for CanonicalRing {
    fn div_exact(
        &self,
        x: &Polynomial,
        y: &Polynomial,
    ) -> Result<Option<Polynomial>, RationalFunctionError> {
        match crate::rational_function::exact_quotient(x, y) {
            Ok(value) => Ok(Some(value)),
            Err(
                RationalFunctionError::ZeroDenominator | RationalFunctionError::GcdInvariant(_),
            ) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PackedMonomial, Symbol};
    use symrs_core::{CancellationToken, Cancelled, with_cancellation};

    fn integers<const M: usize, const N: usize>(entries: [[i32; N]; M]) -> DenseMatrix<BigInt> {
        DenseMatrix::from_fn(M, N, |i, j| BigInt::from(entries[i][j])).unwrap()
    }

    #[test]
    fn sparse_determinant_checks_shapes_and_scales_with_the_support() {
        let ring = CanonicalRing;
        let invalid = vec![
            BTreeMap::new(),
            BTreeMap::from([(usize::MAX, SmallInt::from(0))]),
        ];
        assert_eq!(determinant_sparse(&ring, invalid), Ok(None));
        assert_eq!(
            determinant_sparse::<SmallInt, _>(&ring, vec![]),
            Ok(Some(SmallInt::from(1)))
        );
        let zero = vec![BTreeMap::from([(0, SmallInt::from(0))])];
        assert_eq!(determinant_sparse(&ring, zero), Ok(Some(SmallInt::from(0))));
        let identity = vec![BTreeMap::from([(0, SmallInt::from(1))])];
        let mut stop = |_| Err(Cancelled::timeout());
        assert_eq!(
            determinant_sparse_metered(&ring, identity, &mut stop),
            Err(FieldError::Cancelled(Cancelled::timeout()))
        );

        for n in [32, 512, 8192] {
            // A cyclic row permutation of a tridiagonal matrix, with det = -(n+1).
            let rows = (0..n)
                .map(|i| {
                    let j = (i + 1) % n;
                    let mut row = BTreeMap::from([(j, SmallInt::from(2))]);
                    if j != 0 {
                        row.insert(j - 1, SmallInt::from(-1));
                    }
                    if j + 1 < n {
                        row.insert(j + 1, SmallInt::from(-1));
                    }
                    row
                })
                .collect();
            let mut work = 0;
            let det = determinant_sparse_metered(&ring, rows, &mut |units: usize| {
                work += units;
                Ok(())
            })
            .unwrap();
            assert_eq!(det, Some(SmallInt::from(-(n as i64 + 1))));
            assert!(work < 20 * n, "expected linear sparse work, got {work}");
        }
    }

    #[test]
    fn bareiss_matches_rational_elimination_with_delayed_row_scales() {
        use crate::linear::exact_field;
        let mut state = 0x7d37_4b95_u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            BigInt::from((state >> 24) % 7) - 3
        };
        let rational = |v: &BigInt| BigRational::from_integer(v.clone());
        for n in 1..=7 {
            for trial in 0..8 {
                let a = DenseMatrix::from_fn(n, n, |i, j| {
                    if (i + j + trial).is_multiple_of(4) {
                        BigInt::zero()
                    } else {
                        sample()
                    }
                })
                .unwrap();
                let b = DenseMatrix::from_fn(n, 2, |_, _| sample()).unwrap();
                let q = DenseMatrix::from_fn(n, n, |i, j| rational(&a[(i, j)])).unwrap();
                let det = determinant(&CanonicalRing, &a).unwrap().unwrap();
                let sparse = (0..n)
                    .map(|i| (0..n).map(|j| (j, a[(i, j)].clone())).collect())
                    .collect();
                assert_eq!(
                    determinant_sparse(&CanonicalRing, sparse).unwrap().as_ref(),
                    Some(&det)
                );
                assert_eq!(Some(rational(&det)), exact_field::determinant(&q).unwrap());
                let profile = rank_profile(&CanonicalRing, &a).unwrap();
                assert_eq!(profile.pivot_columns, exact_field::rref(&q).unwrap().pivots);
                let mut row_set = profile.pivot_rows;
                row_set.sort_unstable();
                assert_eq!(row_set, exact_field::rref(&q.transpose()).unwrap().pivots);
                let x = solve(&CanonicalRing, &a, &b).unwrap();
                assert_eq!(x.is_none(), det.is_zero());
                if let Some(x) = x {
                    assert_eq!(x.denominator, det);
                    let db = DenseMatrix::from_fn(n, 2, |i, j| &b[(i, j)] * &det).unwrap();
                    assert_eq!(a.multiply(&x.numerator).unwrap(), db);
                }
            }
        }
    }

    #[test]
    fn shared_signed_denominator_certifies_nonintegral_right_hand_sides() {
        let a = integers([[0, 3, 0, 1], [0, 0, 4, 1], [0, 0, 0, 5], [2, 0, 0, 1]]);
        let b = integers([[1, 0, 7], [0, 1, -3], [0, 0, 2], [0, 0, 5]]);
        let x = solve(&CanonicalRing, &a, &b).unwrap().unwrap();
        assert_eq!(x.denominator, BigInt::from(-120));
        assert_eq!(
            determinant(&CanonicalRing, &a).unwrap(),
            Some(x.denominator.clone())
        );
        assert_eq!(x.numerator[(1, 0)], BigInt::from(-40));
        assert_eq!(x.numerator[(2, 1)], BigInt::from(-30));
        let scaled = DenseMatrix::from_fn(4, 3, |i, j| &b[(i, j)] * &x.denominator).unwrap();
        assert_eq!(a.multiply(&x.numerator).unwrap(), scaled);
    }

    #[test]
    fn profile_uses_original_row_order_after_swaps_and_skips_dependent_columns() {
        let a = integers([
            [0, 0, 0, 3, 0, 1],
            [0, 0, 0, 4, 0, 2],
            [0, 5, 10, 1, 0, 0],
            [0, 0, 0, 6, 0, 2],
        ]);
        let profile = rank_profile(&CanonicalRing, &a).unwrap();
        assert_eq!(profile.rank(), 3);
        assert_eq!(profile.pivot_rows, [2, 0, 1]);
        let chart = rank_profile_with_pivots_metered(&CanonicalRing, &a, &mut CancelOnly).unwrap();
        assert_eq!(chart.pivot_rows, profile.pivot_rows);
        assert_eq!(chart.pivot_columns, profile.pivot_columns);
        assert_eq!(chart.pivot_values, [5, 3, 2].map(BigInt::from));
        assert_eq!(profile.pivot_columns, [1, 3, 5]);
        let transposed = rank_profile(&CanonicalRing, &a.transpose()).unwrap();
        assert_eq!(transposed.pivot_columns, [0, 1, 2]);
        assert_eq!(transposed.pivot_rows, [3, 5, 1]);
    }

    #[test]
    fn malformed_singular_and_empty_shapes_remain_distinct() {
        let singular = integers([[2, 3], [4, 6]]);
        let narrow = integers([[1], [0]]);
        assert_eq!(
            determinant(&CanonicalRing, &singular).unwrap(),
            Some(BigInt::zero())
        );
        assert_eq!(determinant(&CanonicalRing, &narrow).unwrap(), None);
        assert_eq!(solve(&CanonicalRing, &singular, &narrow).unwrap(), None);
        assert_eq!(solve(&CanonicalRing, &narrow, &narrow).unwrap(), None);
        assert_eq!(
            solve(&CanonicalRing, &integers([[1]]), &narrow).unwrap(),
            None
        );
        let empty = DenseMatrix::<BigInt>::new(0, 0, vec![]).unwrap();
        let wide = DenseMatrix::<BigInt>::new(0, usize::MAX, vec![]).unwrap();
        assert_eq!(rank_profile(&CanonicalRing, &wide).unwrap().rank(), 0);
        assert_eq!(
            rank_profile(&CanonicalRing, &wide.transpose())
                .unwrap()
                .rank(),
            0
        );
        let x = solve(&CanonicalRing, &empty, &wide).unwrap().unwrap();
        assert_eq!(x.denominator, BigInt::one());
        assert_eq!(x.numerator, wide);
        let no_rhs = DenseMatrix::new(1, 0, vec![]).unwrap();
        let x = solve(&CanonicalRing, &integers([[9]]), &no_rhs)
            .unwrap()
            .unwrap();
        assert_eq!(x.numerator, no_rhs);
        assert_eq!(x.denominator, BigInt::from(9));
    }

    #[test]
    fn banded_system_preserves_quadratic_work_and_exact_inverse_columns() {
        let n = 128;
        let a = DenseMatrix::from_fn(n, n, |i, j| {
            BigInt::from(match i.abs_diff(j) {
                0 => 2,
                1 => -1,
                _ => 0,
            })
        })
        .unwrap();
        let b =
            DenseMatrix::from_fn(n, 2, |i, j| BigInt::from(i32::from(i == j * (n - 1)))).unwrap();
        let mut work = 0usize;
        let x = solve_metered(&CanonicalRing, &a, &b, &mut |units: usize| {
            work += units;
            Ok(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(x.denominator, BigInt::from(n + 1));
        for i in 0..n {
            assert_eq!(x.numerator[(i, 0)], BigInt::from(n - i));
            assert_eq!(x.numerator[(i, 1)], BigInt::from(i + 1));
        }
        assert!(
            (n * n..10 * n * n).contains(&work),
            "unexpected work: {work}"
        );
    }

    #[test]
    fn canonical_domains_agree_on_symbolic_tridiagonal_system() {
        // For T = tridiag(1,x,1), det(T) = x^3 - 2x and
        // adj(T) e_1 = (x^2 - 1, -x, 1). The solution stays in the input ring.
        fn check<T: Clone>(x: T)
        where
            CanonicalRing: ExactDivRing<T>,
            <CanonicalRing as RingContext<T>>::Error: std::fmt::Debug,
        {
            let ring = CanonicalRing;
            let one: T = ring.one();
            let a = DenseMatrix::from_fn(3, 3, |i, j| match i.abs_diff(j) {
                0 => x.clone(),
                1 => one.clone(),
                _ => ring.zero(),
            })
            .unwrap();
            let b = DenseMatrix::new(3, 1, vec![one.clone(), ring.zero(), ring.zero()]).unwrap();
            let solution = solve(&ring, &a, &b).unwrap().unwrap();
            let square = ring.mul(&x, &x).unwrap();
            let cube = ring.mul(&square, &x).unwrap();
            let det = ring.sub(&cube, &ring.add(&x, &x).unwrap()).unwrap();
            let expected = [
                ring.sub(&square, &one).unwrap(),
                ring.neg(&x).unwrap(),
                one,
                det,
            ];
            let obtained = solution
                .numerator
                .as_slice()
                .iter()
                .chain([&solution.denominator]);
            for (actual, expected) in obtained.zip(expected) {
                let error = ring.sub(actual, &expected).unwrap();
                assert!(ring.try_is_zero(&error).unwrap());
            }
        }
        let x = UniPolynomial::monomial(1, BigRational::one());
        let polynomial = x.to_polynomial(&Symbol::new("x"));
        check(CompactPoly::from_polynomial(&polynomial).0);
        check(polynomial);
        check(x);
        check(BigRational::new(1.into(), 2.into()));
    }

    #[test]
    fn inexact_division_and_arithmetic_errors_are_not_silent_zeros() {
        assert_eq!(
            CanonicalRing.div_exact(&BigInt::one(), &BigInt::from(2)),
            Ok(None)
        );
        assert_eq!(
            CanonicalRing.div_exact(&BigInt::one(), &BigInt::zero()),
            Ok(None)
        );
        assert_eq!(
            quotient(&CanonicalRing, BigInt::one(), Some(&BigInt::from(2))),
            Err(FieldError::NonUnit)
        );
        let x = CompactPoly::from_sorted_terms(
            vec![Symbol::new("x")],
            vec![(PackedMonomial::new(&[u32::MAX]), SmallInt::from(1))],
        )
        .unwrap();
        let a = DenseMatrix::new(
            2,
            2,
            vec![x.clone(), CompactPoly::default(), CompactPoly::default(), x],
        )
        .unwrap();
        assert_eq!(
            determinant(&CanonicalRing, &a),
            Err(FieldError::Arithmetic(PolynomialError::ExponentOverflow))
        );
    }

    #[test]
    fn cancellation_and_meter_failure_abort_without_partial_results() {
        let a = integers([[2, 1, 3], [3, 0, 2], [5, 7, 9]]);
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = with_cancellation(&token, || determinant(&CanonicalRing, &a));
        assert_eq!(
            cancelled,
            Err(FieldError::Cancelled(Cancelled::requested()))
        );
        let budget = || {
            let mut work = 0usize;
            move |units: usize| {
                work += units;
                if work > 16 {
                    Err(Cancelled::timeout())
                } else {
                    Ok(())
                }
            }
        };
        let error = FieldError::Cancelled(Cancelled::timeout());
        assert_eq!(
            determinant_metered(&CanonicalRing, &a, &mut budget()).unwrap_err(),
            error
        );
        assert_eq!(
            rank_profile_metered(&CanonicalRing, &a, &mut budget()).unwrap_err(),
            error
        );
        assert_eq!(
            rank_profile_with_pivots_metered(&CanonicalRing, &a, &mut budget()).unwrap_err(),
            error
        );
        assert_eq!(
            solve_metered(&CanonicalRing, &a, &a, &mut budget()).unwrap_err(),
            error
        );
    }
}
