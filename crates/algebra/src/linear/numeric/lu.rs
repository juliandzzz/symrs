//! Partial pivoting over binary64 or a caller’s fallible coefficient arithmetic.

use std::cmp::Ordering;

use super::{
    DenseMatrix, MatrixView, MatrixViewMut, NumericDecompositionError as Error, Scalar,
    validate_square,
};

/// Packed `P A = L U` with an implicit unit diagonal in `L`.
#[derive(Debug)]
pub struct Lu<M> {
    factors: M,
    swaps: Vec<usize>,
}

/// Numerical policy for reusable factors over non-native scalars, e.g. ball
/// arithmetic. A pivot can be unusable even when its midpoint is nonzero.
pub trait PivotArithmetic<T> {
    type Error: From<symrs_core::Cancelled>;
    fn dimension_error(&self) -> Self::Error;
    fn norm_cmp(&self, a: &T, b: &T) -> Result<Ordering, Self::Error>;
    fn negligible(&self, pivot: &T, scale: &T) -> Result<bool, Self::Error>;
    fn is_zero(&self, x: &T) -> bool;
    fn divide(&self, a: &T, b: &T) -> Result<T, Self::Error>;
    /// Compute `x - a*b`.
    fn subtract_product(&self, x: &T, a: &T, b: &T) -> Result<T, Self::Error>;
}

impl<'a, T: Scalar> Lu<MatrixViewMut<'a, T>> {
    /// Overwrite a square matrix with reusable factors. Only the pivot list is allocated.
    pub fn factor(mut matrix: MatrixViewMut<'a, T>) -> Result<Self, Error> {
        validate_square(matrix.as_view())?;
        let swaps = eliminate(&Binary64, &mut matrix, &T::default())?.ok_or(Error::Singular)?;
        Ok(Self {
            factors: matrix,
            swaps,
        })
    }

    /// Solve `A x = b`, replacing `b` by `x` without allocating.
    pub fn solve_in_place(&self, rhs: &mut [T]) -> Result<(), Error> {
        substitute(&Binary64, self.factors.as_view(), &self.swaps, rhs)
    }

    pub fn inverse(&self) -> Result<DenseMatrix<T>, Error> {
        symrs_core::check_cancelled()?;
        let n = self.swaps.len();
        let mut inverse = DenseMatrix::from_fn(n, n, |_, _| T::default())?;
        let mut column = vec![T::default(); n];
        for j in 0..n {
            column.fill(T::default());
            column[j] = T::from(1.0);
            self.solve_in_place(&mut column)?;
            for i in 0..n {
                inverse[(i, j)] = column[i];
            }
        }
        Ok(inverse)
    }

    /// Include row permutation parity. Accumulate powers of two separately
    /// so intermediate products need not fit in the binary64 exponent range.
    pub fn determinant(&self) -> Result<T, Error> {
        symrs_core::check_cancelled()?;
        let mut product = T::from(1.0);
        let mut exponent = 0_i64;
        for (i, &pivot) in self.swaps.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let diagonal = self.factors[(i, i)];
            let shift = binary_exponent(diagonal.abs());
            let normalized = diagonal / 2.0_f64.powi(shift);
            product = product * if pivot == i { normalized } else { -normalized };
            let adjustment = binary_exponent(product.abs());
            product = product / 2.0_f64.powi(adjustment);
            exponent += i64::from(shift + adjustment);
        }
        while exponent != 0 {
            let step = exponent.clamp(-1022, 1023) as i32;
            product = finite(product * 2.0_f64.powi(step))?;
            if product == T::default() {
                break;
            }
            exponent -= i64::from(step);
        }
        Ok(product)
    }
}

// Choose a normal scale even when the magnitude underflows or overflows.
fn binary_exponent(x: f64) -> i32 {
    (((x.to_bits() >> 52) as i32) - 1023).clamp(-1022, 1023)
}

impl<T> Lu<DenseMatrix<T>> {
    /// Use owned storage when a factor must outlive the arithmetic context.
    /// `None` denotes a pivot rejected by the caller’s numerical policy.
    pub fn factor_with<A: PivotArithmetic<T>>(
        ops: &A,
        mut matrix: DenseMatrix<T>,
        scale: &T,
    ) -> Result<Option<Self>, A::Error> {
        if matrix.rows() != matrix.cols() {
            return Err(ops.dimension_error());
        }
        let swaps = eliminate(ops, &mut matrix.view_mut(), scale)?;
        Ok(swaps.map(|swaps| Self {
            factors: matrix,
            swaps,
        }))
    }

    pub fn solve_with<A: PivotArithmetic<T>>(
        &self,
        ops: &A,
        rhs: &mut [T],
    ) -> Result<(), A::Error> {
        substitute(ops, self.factors.view(), &self.swaps, rhs)
    }
}

fn eliminate<T, A: PivotArithmetic<T>>(
    ops: &A,
    a: &mut MatrixViewMut<T>,
    scale: &T,
) -> Result<Option<Vec<usize>>, A::Error> {
    symrs_core::check_cancelled()?;
    let n = a.rows();
    let mut swaps = Vec::new();
    swaps
        .try_reserve_exact(n)
        .map_err(|_| ops.dimension_error())?;
    for p in 0..n {
        symrs_core::check_cancelled()?;
        let mut pivot = p;
        for i in p + 1..n {
            if ops.norm_cmp(&a[(i, p)], &a[(pivot, p)])?.is_gt() {
                pivot = i;
            }
        }
        if ops.negligible(&a[(pivot, p)], scale)? {
            return Ok(None);
        }
        swaps.push(pivot);
        // The previously stored L multipliers follow their rows too.
        if pivot != p {
            a.swap_rows(p, pivot);
        }
        for i in p + 1..n {
            symrs_core::check_cancelled()?;
            if ops.is_zero(&a[(i, p)]) {
                continue;
            }
            let factor = ops.divide(&a[(i, p)], &a[(p, p)])?;
            for j in p + 1..n {
                if !ops.is_zero(&a[(p, j)]) {
                    a[(i, j)] = ops.subtract_product(&a[(i, j)], &factor, &a[(p, j)])?;
                }
            }
            a[(i, p)] = factor;
        }
    }
    Ok(Some(swaps))
}

fn substitute<T, A: PivotArithmetic<T>>(
    ops: &A,
    a: MatrixView<T>,
    swaps: &[usize],
    rhs: &mut [T],
) -> Result<(), A::Error> {
    symrs_core::check_cancelled()?;
    if rhs.len() != swaps.len() {
        return Err(ops.dimension_error());
    }
    for (p, &pivot) in swaps.iter().enumerate() {
        rhs.swap(p, pivot);
    }
    for i in 0..rhs.len() {
        symrs_core::check_cancelled()?;
        for j in 0..i {
            if !ops.is_zero(&a[(i, j)]) {
                rhs[i] = ops.subtract_product(&rhs[i], &a[(i, j)], &rhs[j])?;
            }
        }
    }
    for i in (0..rhs.len()).rev() {
        symrs_core::check_cancelled()?;
        for j in i + 1..rhs.len() {
            if !ops.is_zero(&a[(i, j)]) {
                rhs[i] = ops.subtract_product(&rhs[i], &a[(i, j)], &rhs[j])?;
            }
        }
        rhs[i] = ops.divide(&rhs[i], &a[(i, i)])?;
    }
    Ok(())
}

struct Binary64;

impl<T: Scalar> PivotArithmetic<T> for Binary64 {
    type Error = Error;
    fn dimension_error(&self) -> Error {
        Error::DimensionMismatch
    }
    fn norm_cmp(&self, a: &T, b: &T) -> Result<Ordering, Error> {
        Ok(a.abs().total_cmp(&b.abs()))
    }
    fn negligible(&self, pivot: &T, _: &T) -> Result<bool, Error> {
        Ok(self.is_zero(pivot))
    }
    fn is_zero(&self, x: &T) -> bool {
        *x == T::default()
    }
    fn divide(&self, a: &T, b: &T) -> Result<T, Error> {
        finite(*a / *b)
    }
    fn subtract_product(&self, x: &T, a: &T, b: &T) -> Result<T, Error> {
        finite(x.subtract_product(*a, *b))
    }
}

fn finite<T: Scalar>(x: T) -> Result<T, Error> {
    x.is_finite().then_some(x).ok_or(Error::NonFiniteFactor)
}

/// Rank-revealing modified Gram–Schmidt with column pivoting and a second
/// projection pass. Unlike full-rank least squares, rank loss terminates
/// with a basis of the numerically resolved image, not an error.
pub fn orthonormal_image<T, A: PivotArithmetic<T>>(
    numeric: &A,
    mut columns: Vec<Vec<T>>,
    scale: &T,
    norm_of: impl Fn(&[T]) -> Result<T, A::Error>,
    inner_product: impl Fn(&[T], &[T]) -> Result<T, A::Error>,
) -> Result<Vec<Vec<T>>, A::Error> {
    symrs_core::check_cancelled()?;
    if let Some(first) = columns.first()
        && columns.iter().any(|c| c.len() != first.len())
    {
        return Err(numeric.dimension_error());
    }
    let mut image = Vec::with_capacity(columns.len());
    while let Some(first) = columns.first() {
        symrs_core::check_cancelled()?;
        let mut pivot = 0;
        let mut norm = norm_of(first)?;
        for (i, column) in columns.iter().enumerate().skip(1) {
            let candidate = norm_of(column)?;
            if numeric.norm_cmp(&candidate, &norm)?.is_gt() {
                pivot = i;
                norm = candidate;
            }
        }
        if numeric.negligible(&norm, scale)? {
            break;
        }
        let mut basis = columns.swap_remove(pivot);
        for entry in &mut basis {
            *entry = numeric.divide(entry, &norm)?;
        }
        for column in &mut columns {
            symrs_core::check_cancelled()?;
            for _ in 0..2 {
                let coordinate = inner_product(&basis, column)?;
                for (x, v) in column.iter_mut().zip(&basis) {
                    *x = numeric.subtract_product(x, v, &coordinate)?;
                }
            }
        }
        image.push(basis);
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::numeric::{Complex64 as C, multiply_into};
    use symrs_core::{CancellationToken, with_cancellation};

    #[test]
    fn permutation_follows_the_lower_triangle_and_reuses_factors() {
        let mut a = DenseMatrix::new(3, 3, vec![4., 2., 0., 1., 0.5, 1., 2., 2., 1.]).unwrap();
        let original = a.clone();
        let lu = Lu::factor(a.view_mut()).unwrap();
        let mut b = [8., 5., 9.];
        lu.solve_in_place(&mut b).unwrap();
        assert_eq!(b, [1., 2., 3.]);
        assert_eq!(lu.determinant().unwrap(), -4.);
        let inverse = lu.inverse().unwrap();
        let mut product = original.clone();
        multiply_into(original.view(), inverse.view(), product.view_mut()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(product[(i, j)], f64::from(i == j));
            }
        }
    }

    #[test]
    fn complex_pivots_and_real_exponents_do_not_overflow_spuriously() {
        let i = C::new(0., 1.);
        let mut a =
            DenseMatrix::new(2, 2, vec![C::default(), i, C::new(3., 4.), C::new(2., -3.)]).unwrap();
        let lu = Lu::factor(a.view_mut()).unwrap();
        assert_eq!(lu.determinant().unwrap(), C::new(4., -3.));
        let mut rhs = [i, C::new(-2., 0.)];
        lu.solve_in_place(&mut rhs).unwrap();
        assert!((rhs[0] - i).abs() < 1e-14 && (rhs[1] - 1.0.into()).abs() < 1e-14);
        for scale in [f64::from_bits(1), 1e-300, 1e300, f64::MAX] {
            let z = C::new(scale, -scale);
            assert!((z / z - C::from(1.)).abs() < 1e-14);
        }
        let mut d = DenseMatrix::from_fn(4, 4, |r, c| {
            if r != c {
                0.
            } else if r < 2 {
                1e300
            } else {
                1e-300
            }
        })
        .unwrap();
        assert!((Lu::factor(d.view_mut()).unwrap().determinant().unwrap() - 1.0_f64).abs() < 1e-14);
    }

    #[test]
    fn validates_shapes_nonfinite_values_singularity_and_cancellation() {
        let mut a = DenseMatrix::new(2, 2, vec![1., 2., 2., 4.]).unwrap();
        assert!(matches!(Lu::factor(a.view_mut()), Err(Error::Singular)));
        a[(0, 1)] = f64::INFINITY;
        assert!(matches!(
            Lu::factor(a.view_mut()),
            Err(Error::NonFiniteInput { row: 0, col: 1 })
        ));
        let mut empty = [];
        let rect = MatrixViewMut::<f64>::new(0, usize::MAX, &mut empty).unwrap();
        assert!(matches!(Lu::factor(rect), Err(Error::NotSquare { .. })));
        let lu = Lu::factor(MatrixViewMut::<f64>::new(0, 0, &mut empty).unwrap()).unwrap();
        assert_eq!(lu.determinant().unwrap(), 1.);
        assert_eq!(lu.solve_in_place(&mut [0.]), Err(Error::DimensionMismatch));
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(Lu::factor(a.view_mut()), Err(Error::Cancelled(_))));
            assert!(matches!(lu.inverse(), Err(Error::Cancelled(_))));
            assert!(matches!(
                lu.solve_in_place(&mut []),
                Err(Error::Cancelled(_))
            ));
        });
    }
}
