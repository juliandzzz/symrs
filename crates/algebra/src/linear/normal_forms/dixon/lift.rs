//! Lift one digit at a time, keeping exact residuals in the original rows.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Cancelled, check_cancelled, check_cancelled_now};

use super::{DixonError, SparseIntegerMatrix, filled};
use crate::linear::{dense_entry_count, normal_forms::wiedemann::block_wiedemann_solve};
use crate::modular::WangReconstruction;
use crate::{SparseMatrixZp64, Zp64};

pub(super) struct Dixon<'a> {
    matrix: &'a SparseIntegerMatrix,
    image: SparseMatrixZp64,
    field: Zp64,
}

impl<'a> Dixon<'a> {
    pub(super) fn new(matrix: &'a SparseIntegerMatrix, field: Zp64) -> Result<Self, Cancelled> {
        let image = matrix.modular_image(field)?;
        Ok(Self {
            matrix,
            image,
            field,
        })
    }

    pub(super) fn solve(&self, rhs: &[BigInt]) -> Result<Option<Vec<BigRational>>, DixonError> {
        let target = precision_bound(self.matrix, rhs)?;
        // A projected solve need not be unique. If its free-coordinate digits
        // do not reconstruct, restart the entire lift with a fixed basis.
        if self.image.prefers_krylov()?
            && let Some(column) = self.lift(rhs, target, None, |r| {
                block_wiedemann_solve(self.field, r, 2, self.field.characteristic(), |x, y| {
                    self.image.apply(x, y);
                })
            })?
        {
            return column.fractions().map(Some);
        }
        let (_, columns) = self.matrix.shape();
        let (_, pivots) = self.image.clone().try_pivot_minor()?;
        let candidate = if pivots.len() < columns {
            let basis = PivotImage::new(self, &pivots)?;
            self.lift(rhs, target, None, |r| basis.solve(r))?
        } else {
            self.lift(rhs, target, None, |r| eliminate(&self.image, r))?
        };
        candidate.map(Column::fractions).transpose()
    }

    pub(super) fn nullspace(&self) -> Result<Option<Vec<Vec<BigRational>>>, DixonError> {
        let (rows, columns) = self.matrix.shape();
        let reduced = self
            .image
            .try_structured_rref(0, false)?
            .expect("empty top block");
        let pivots: Vec<_> = (0..rows)
            .map_while(|i| reduced.row(i)?.first().map(|entry| entry.0))
            .collect();
        if pivots.len() == columns {
            return Ok(Some(Vec::new()));
        }
        let nullity = columns - pivots.len();
        dense_entry_count::<BigRational>(nullity, columns).ok_or(DixonError::Storage)?;
        let mut basis = Vec::new();
        basis
            .try_reserve_exact(nullity)
            .map_err(|_| DixonError::Storage)?;
        let zero = filled(rows, BigInt::zero())?;
        let target = precision_bound(self.matrix, &zero)?;
        let correction = PivotImage::new(self, &pivots)?;
        for (j, index) in correction.positions.iter().enumerate() {
            if index.is_some() {
                continue;
            }
            check_cancelled()?;
            let mut first = filled(columns, 0)?;
            first[j] = 1;
            for (i, &pivot) in pivots.iter().enumerate() {
                first[pivot] = self
                    .field
                    .neg(reduced.get(i, j).expect("valid RREF coordinate"));
            }
            let Some(vector) = self.lift(&zero, target, Some(first), |r| correction.solve(r))?
            else {
                return Ok(None);
            };
            // A nonzero modular minor proves rank ≥ r; the verified kernel
            // with a free identity block proves rank ≤ r. Also reject primes
            // which preserve rank but lose a *prefix* pivot.
            if vector.numerators[j] != vector.denominator
                || vector.numerators.iter().enumerate().any(|(i, n)| {
                    i != j && (correction.positions[i].is_none() || i > j) && !n.is_zero()
                })
            {
                return Ok(None);
            }
            basis.push(vector.fractions()?);
        }
        Ok(Some(basis))
    }

    // For a kernel lift the initial digit fixes the free coordinates; later
    // corrections must have zeros there, as guaranteed by sparse elimination.
    fn lift(
        &self,
        rhs: &[BigInt],
        target: u64,
        mut first: Option<Vec<u64>>,
        solve: impl Fn(&[u64]) -> Result<Option<Vec<u64>>, Cancelled>,
    ) -> Result<Option<Column>, DixonError> {
        let (_, columns) = self.matrix.shape();
        let mut residual = rhs.to_vec();
        let mut values = filled(columns, BigInt::zero())?;
        let mut precision = BigInt::one();
        let mut right = filled(rhs.len(), 0)?;
        let mut next_reconstruction = 1;
        loop {
            check_cancelled()?;
            let digit = if let Some(initial) = first.take() {
                initial
            } else {
                for (x, v) in right.iter_mut().zip(&residual) {
                    *x = self.field.reduce_bigint(v);
                }
                let Some(next) = solve(&right)? else {
                    return Ok(None);
                };
                next
            };
            if !self.advance(&mut residual, &digit)? {
                return Ok(None);
            }
            for (value, &d) in values.iter_mut().zip(&digit) {
                check_cancelled()?;
                if d != 0 {
                    *value += &precision * d;
                }
            }
            precision *= self.field.characteristic();
            let bits = precision.bits();
            if bits < next_reconstruction && bits <= target {
                continue;
            }
            if let Some(column) = Column::recover(&values, &precision)?
                && column.certifies(self.matrix, rhs)?
            {
                return Ok(Some(column));
            }
            if bits > target {
                return Ok(None);
            }
            next_reconstruction = bits.saturating_mul(2).saturating_sub(1);
        }
    }

    fn advance(&self, residual: &mut [BigInt], digit: &[u64]) -> Result<bool, Cancelled> {
        // R = (b - A x) / p^k. Subtract the entire integer product before
        // dividing, including the carry from the least significant digit.
        for (i, r) in residual.iter_mut().enumerate() {
            check_cancelled()?;
            for (j, a) in self.matrix.row(i).expect("residual row") {
                check_cancelled()?;
                if digit[*j] != 0 {
                    *r -= a * digit[*j];
                }
            }
            if self.field.reduce_bigint(r) != 0 {
                return Ok(false);
            }
            *r /= self.field.characteristic();
        }
        Ok(true)
    }
}

// Restrict the image once: subsequent digits have zero free coordinates.
// A full-column-rank solve uses sparse back substitution, without repeating
// all the exchanges needed to put the modular basis in canonical order.
struct PivotImage {
    positions: Vec<Option<usize>>,
    matrix: SparseMatrixZp64,
}

impl PivotImage {
    fn new(system: &Dixon<'_>, pivots: &[usize]) -> Result<Self, DixonError> {
        let (rows, columns) = system.matrix.shape();
        let mut positions = filled(columns, None)?;
        for (index, &pivot) in pivots.iter().enumerate() {
            positions[pivot] = Some(index);
        }
        let entries = (0..rows).flat_map(|i| {
            let row = system.image.row(i).expect("image row");
            let positions = &positions;
            row.iter()
                .filter_map(move |&(j, value)| Some((i, positions[j]?, value)))
        });
        let matrix =
            SparseMatrixZp64::try_from_triplets(system.field, rows, pivots.len(), entries)?
                .expect("projected submatrix with original row count");
        Ok(Self { positions, matrix })
    }

    fn solve(&self, rhs: &[u64]) -> Result<Option<Vec<u64>>, Cancelled> {
        let Some(values) = eliminate(&self.matrix, rhs)? else {
            return Ok(None);
        };
        Ok(Some(
            self.positions
                .iter()
                .map(|pos| pos.map_or(0, |k| values[k]))
                .collect(),
        ))
    }
}

fn eliminate(matrix: &SparseMatrixZp64, rhs: &[u64]) -> Result<Option<Vec<u64>>, Cancelled> {
    let digit = matrix.solve(rhs);
    if digit.is_none() {
        check_cancelled_now()?;
    }
    Ok(digit)
}

// Every Cramer numerator and denominator for a pivot subsystem is bounded
// by the product of the augmented row norms (each rounded up to at least 1).
// At p^k > 2 times its square, Wang must recover a good image. Sum bit
// bounds instead of constructing a potentially enormous Hadamard product.
fn precision_bound(matrix: &SparseIntegerMatrix, rhs: &[BigInt]) -> Result<u64, Cancelled> {
    let mut bits = 1_u64;
    for (i, b) in rhs.iter().enumerate() {
        check_cancelled()?;
        let row = matrix.row(i).expect("augmented row");
        let max = row.iter().fold(b.bits(), |max, (_, x)| max.max(x.bits()));
        let width = u64::from(usize::BITS - row.len().leading_zeros());
        bits = bits
            .saturating_add(max.saturating_mul(2))
            .saturating_add(width);
    }
    Ok(bits)
}

struct Column {
    numerators: Vec<BigInt>,
    denominator: BigInt,
}

impl Column {
    fn recover(values: &[BigInt], modulus: &BigInt) -> Result<Option<Self>, Cancelled> {
        let wang = WangReconstruction::new(modulus).expect("positive prime power");
        let mut denominator = BigInt::one();
        for value in values {
            check_cancelled()?;
            // The common denominator D divides the pivot determinant. Thus
            // both reduced parts of D*x_i still fit the Cramer bound.
            let scaled = (value * &denominator) % modulus;
            let Some(fraction) = wang.recover(&scaled) else {
                check_cancelled_now()?;
                return Ok(None);
            };
            denominator *= fraction.denom();
            if denominator.bits() > modulus.bits().div_ceil(2) {
                return Ok(None);
            }
        }
        // Decode once at the final scale instead of repeatedly rescaling the
        // entire prefix when many coordinates have coprime denominators.
        let half = modulus >> 1_usize;
        let mut numerators = Vec::with_capacity(values.len());
        for value in values {
            check_cancelled()?;
            let mut n = (value * &denominator) % modulus;
            if n > half {
                n -= modulus;
            }
            numerators.push(n);
        }
        Ok(Some(Self {
            numerators,
            denominator,
        }))
    }

    fn certifies(&self, matrix: &SparseIntegerMatrix, rhs: &[BigInt]) -> Result<bool, Cancelled> {
        for (i, b) in rhs.iter().enumerate() {
            check_cancelled()?;
            let row = matrix.row(i).expect("original row");
            let mut dot = BigInt::zero();
            for (j, a) in row {
                check_cancelled()?;
                dot += a * &self.numerators[*j];
            }
            if dot != b * &self.denominator {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn fractions(self) -> Result<Vec<BigRational>, DixonError> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.numerators.len())
            .map_err(|_| DixonError::Storage)?;
        for n in self.numerators {
            check_cancelled()?;
            result.push(BigRational::new(n, self.denominator.clone()));
        }
        Ok(result)
    }
}
