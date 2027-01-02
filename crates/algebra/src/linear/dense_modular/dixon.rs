//! Reuse one modular inverse for all Dixon digits and all right-hand sides.

use std::ops::Range;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;
use symrs_core::{ActiveCancellation, Cancelled, check_cancelled};

use super::{DenseMatrix, center, gemm, squared_bound};
use crate::linear::CancelOnly;
use crate::modular::{WangReconstruction, Zp64};

/// A certified solution column `numerators / denominator` in jointly lowest terms.
pub(super) struct Column {
    numerators: Vec<BigInt>,
    denominator: BigInt,
}

/// A determinant needs only a divisor, not all entries of A⁻¹b.
/// The fixed pair of probe vectors affects cost, never correctness.
pub(super) fn determinant_divisor(
    a: &DenseMatrix<BigInt>,
    inverse: Vec<u64>,
    field: Zp64,
) -> Result<BigInt, Cancelled> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut sample = || {
        let word = crate::modular::ff_kernel::splitmix64(&mut state);
        (word >> 48) as i32 - 32768
    };
    let rhs = DenseMatrix::from_fn(a.rows(), 1, |_, _| BigInt::from(sample()))
        .expect("one column of a nonempty square matrix");
    let system = Dixon::new(a, &rhs, inverse, field)?;
    let left: Vec<_> = (0..a.rows()).map(|_| sample()).collect();
    system.projected_divisor(&left)
}

/// `inverse` is in the row order of `a`, including for a permuted pivot minor.
pub(super) fn lift(
    a: &DenseMatrix<BigInt>,
    rhs: &DenseMatrix<BigInt>,
    inverse: Vec<u64>,
    field: Zp64,
) -> Result<Option<Vec<Column>>, Cancelled> {
    let system = Dixon::new(a, rhs, inverse, field)?;
    // A block spans at most one inverse width, so digit storage does not
    // multiply by the total RHS count for a very wide augmented matrix.
    let mut result = Vec::with_capacity(rhs.cols());
    for first in (0..rhs.cols()).step_by(a.rows()) {
        let end = first + a.rows().min(rhs.cols() - first);
        let Some(solved) = system.solve(first..end)? else {
            return Ok(None);
        };
        result.extend(solved);
    }
    Ok(Some(result))
}

impl Column {
    pub fn fractions(self) -> impl Iterator<Item = BigRational> {
        let d = self.denominator;
        // Each gcd(xᵢ,d) divides gcd(∏ xⱼ,d) over the nonzero coordinates.
        // One large GCD usually leaves only word-sized factors to cancel.
        let common = if d.bits() > 64 && self.numerators.len() > 1 {
            let product = self
                .numerators
                .iter()
                .filter(|x| !x.is_zero())
                .fold(BigInt::one(), |acc, x| acc * x % &d);
            crate::integer_gcd(&product, &d)
        } else {
            d.clone()
        };
        self.numerators.into_iter().map(move |x| {
            if x.is_zero() {
                return BigRational::zero();
            }
            if common.is_one() {
                return BigRational::new_raw(x, d.clone());
            }
            if common == d || common.bits() > 64 {
                return BigRational::new(x, d.clone());
            }
            let factor = crate::integer_gcd(&x, &common);
            BigRational::new_raw(x / &factor, &d / factor)
        })
    }

    /// Verify the remaining rows and the exact prefix rank profile.
    pub fn certifies(
        &self,
        a: &DenseMatrix<BigInt>,
        pivots: &[usize],
        remaining: &[usize],
        col: usize,
    ) -> Result<bool, Cancelled> {
        check_cancelled()?;
        let end = pivots.partition_point(|&p| p < col);
        if self.numerators[end..].iter().any(|x| !x.is_zero()) {
            return Ok(false);
        }
        for &i in remaining {
            let row = &a.as_slice()[i * a.cols()..(i + 1) * a.cols()];
            check_cancelled()?;
            let dot: BigInt = pivots[..end]
                .iter()
                .zip(&self.numerators)
                .map(|(&i, x)| &row[i] * x)
                .sum();
            if dot != &row[col] * &self.denominator {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn reconstruct(
        residues: &[BigInt],
        modulus: &BigInt,
        wang: &WangReconstruction<'_>,
    ) -> Result<Option<Self>, Cancelled> {
        let mut numerators = Vec::with_capacity(residues.len());
        let mut denominator = BigInt::one();
        let mut batch = Vec::new().into_iter();
        for (i, r) in residues.iter().enumerate() {
            check_cancelled()?;
            // A short prefix usually determines the common denominator.
            // Speculate in parallel, invalidating the batch on any change.
            let scale = |r: &BigInt| center((r * &denominator) % modulus, modulus);
            if i == 8 && residues.len() >= 128 && modulus.bits() >= 1024 {
                let active = ActiveCancellation::snapshot();
                batch = residues[i..]
                    .par_iter()
                    .map(|x| {
                        active.enter(|| {
                            check_cancelled()?;
                            Ok(scale(x))
                        })
                    })
                    .collect::<Result<Vec<_>, Cancelled>>()?
                    .into_iter();
            }
            let scaled = batch.next().unwrap_or_else(|| scale(r));
            if 2 * scaled.bits() < modulus.bits() {
                numerators.push(scaled);
                continue;
            }
            // If D is the minimal denominator of the preceding coordinates,
            // the new minimal denominator is D times denom(D*x_i). Since
            // D divides det(A), both parts of D*x_i still fit Cramer's bound.
            let Some(x) = wang.recover(&scaled) else {
                check_cancelled()?;
                return Ok(None);
            };
            if !x.denom().is_one() {
                denominator *= x.denom();
                if denominator.bits() > modulus.bits().div_ceil(2) {
                    return Ok(None);
                }
                batch = Vec::new().into_iter();
                for y in &mut numerators {
                    *y *= x.denom();
                }
            }
            numerators.push(x.into_raw().0);
        }
        Ok(Some(Self {
            numerators,
            denominator,
        }))
    }
}

struct Dixon<'a> {
    a: &'a DenseMatrix<BigInt>,
    rhs: &'a DenseMatrix<BigInt>,
    inverse: Vec<u64>,
    field: Zp64,
    target: u64,
    words: Option<WordImage>,
}

struct LiftColumn {
    index: usize,
    residual: Residual,
    digits: Vec<Vec<u64>>,
}

enum Residual {
    Word(Vec<i64>),
    Exact(Vec<BigInt>),
}

impl<'a> Dixon<'a> {
    fn new(
        a: &'a DenseMatrix<BigInt>,
        rhs: &'a DenseMatrix<BigInt>,
        inverse: Vec<u64>,
        field: Zp64,
    ) -> Result<Self, Cancelled> {
        // Every Cramer numerator and the determinant are bounded by the
        // product of row norms of [A | B]. At this precision Wang must succeed.
        let target = squared_bound(a, Some(rhs))?.bits() + 1;
        Ok(Self {
            a,
            rhs,
            field,
            target,
            inverse,
            words: WordImage::new(a, rhs, field.characteristic()),
        })
    }

    fn projected_divisor(&self, left: &[i32]) -> Result<BigInt, Cancelled> {
        // Cramer bounds the numerator of leftᵀ A⁻¹ b by ||left||₁ times
        // the augmented Hadamard bound H, and its denominator by |det A|.
        // Above 2 (||left||₁ H)², Wang uniqueness *proves* the reduced
        // denominator divides det A; no full-vector substitution is needed.
        let norm: u64 = left.iter().map(|x| u64::from(x.unsigned_abs())).sum();
        let target = self.target + 2 * u64::from(norm.max(1).ilog2() + 1);
        let mut pending = [self.column(0)];
        let mut reduced = vec![0; self.a.rows()];
        let mut modulus = BigInt::one();
        let mut residue = BigInt::zero();
        while modulus.bits() <= target {
            let digit = self.step(&mut pending, &mut reduced)?;
            // A square BigInt matrix has fewer than 2³² rows. With i32
            // coefficients even a full-width unsigned digit fits this sum.
            let dot: i128 = left
                .iter()
                .zip(digit)
                .map(|(&x, y)| i128::from(x) * i128::from(y))
                .sum();
            residue += &modulus * dot;
            modulus *= self.field.characteristic();
        }
        let wang = WangReconstruction::new(&modulus).expect("prime power");
        let value = wang.recover(&residue);
        check_cancelled()?;
        Ok(value.map_or_else(BigInt::one, |x| x.into_raw().1))
    }

    // Each digit is one product A⁻¹R for the columns still needing precision.
    // Independent certification lets easy columns retire after the first digit.
    fn solve(&self, columns: Range<usize>) -> Result<Option<Vec<Column>>, Cancelled> {
        let n = self.a.rows();
        let p = self.field.characteristic();
        let mut pending = columns
            .clone()
            .map(|index| self.column(index))
            .collect::<Vec<_>>();
        let mut answers: Vec<_> = columns.clone().map(|_| None).collect();
        let mut reduced = vec![0; n * columns.len()];
        let mut precision = BigInt::one();
        let mut next = 1;
        let active = ActiveCancellation::snapshot();
        while !pending.is_empty() {
            let width = pending.len();
            reduced.truncate(n * width);
            let digit = self.step(&mut pending, &mut reduced)?;
            for (j, col) in pending.iter_mut().enumerate() {
                col.digits
                    .push(digit[j..].iter().step_by(width).copied().collect());
            }
            precision *= p;
            let depth = pending[0].digits.len();
            if depth < next && precision.bits() <= self.target {
                continue;
            }
            let wang = WangReconstruction::new(&precision).expect("prime power");
            let recover = |column: &LiftColumn| {
                let (_, residues) = radix_tree(&column.digits, p)?;
                Column::reconstruct(&residues, &precision, &wang)
            };
            let mut recovered = if n >= 32 && width > 1 {
                pending
                    .par_iter()
                    .map(|col| active.enter(|| recover(col)))
                    .collect::<Result<Vec<_>, Cancelled>>()?
            } else {
                pending
                    .iter()
                    .map(recover)
                    .collect::<Result<Vec<_>, Cancelled>>()?
            };
            self.certify(&pending, &mut recovered)?;
            for (column, solution) in pending.iter().zip(recovered) {
                answers[column.index - columns.start] = solution;
            }
            pending.retain(|column| answers[column.index - columns.start].is_none());
            // Beyond the Cramer bound no further precision can repair an invalid image.
            if precision.bits() > self.target && !pending.is_empty() {
                return Ok(None);
            }
            next = depth.saturating_mul(8);
        }
        Ok(answers.into_iter().collect())
    }

    fn step(&self, pending: &mut [LiftColumn], reduced: &mut [u64]) -> Result<Vec<u64>, Cancelled> {
        let n = self.a.rows();
        let width = pending.len();
        for (j, column) in pending.iter().enumerate() {
            check_cancelled()?;
            let dst = reduced[j..].iter_mut().step_by(width);
            match &column.residual {
                Residual::Word(values) => {
                    for (out, &v) in dst.zip(values) {
                        let magnitude = self.field.normalize(v.unsigned_abs());
                        *out = if v < 0 {
                            self.field.neg(magnitude)
                        } else {
                            magnitude
                        };
                    }
                }
                Residual::Exact(values) => {
                    for (out, v) in dst.zip(values) {
                        *out = self.field.reduce_bigint(v);
                    }
                }
            }
        }
        let digit = gemm::product(&self.inverse, reduced, n, self.field, &mut CancelOnly)?;
        self.advance(pending, &digit)?;
        Ok(digit)
    }

    fn column(&self, index: usize) -> LiftColumn {
        let values = (0..self.a.rows()).map(|i| &self.rhs[(i, index)]);
        let residual = if self.words.is_some() {
            Residual::Word(
                values
                    .map(|x| x.to_i64().expect("checked right-hand side"))
                    .collect(),
            )
        } else {
            Residual::Exact(values.cloned().collect())
        };
        LiftColumn {
            index,
            residual,
            digits: Vec::new(),
        }
    }

    fn advance(&self, pending: &mut [LiftColumn], digit: &[u64]) -> Result<(), Cancelled> {
        let n = self.a.rows();
        let width = pending.len();
        let p = self.field.characteristic();
        if let Some(words) = &self.words {
            let ay = gemm::product(&words.entries, digit, n, gemm::LowWord, &mut CancelOnly)?;
            for (j, col) in pending.iter_mut().enumerate() {
                check_cancelled()?;
                let Residual::Word(values) = &mut col.residual else {
                    unreachable!()
                };
                for (r, &v) in values.iter_mut().zip(ay[j..].iter().step_by(width)) {
                    *r = (*r as u64).wrapping_sub(v).wrapping_mul(words.inverse) as i64;
                }
            }
        } else {
            let y = digit.iter().copied().map(BigInt::from).collect::<Vec<_>>();
            let ay = gemm::product(self.a.as_slice(), &y, n, gemm::Integers, &mut CancelOnly)?;
            for (j, col) in pending.iter_mut().enumerate() {
                check_cancelled()?;
                let Residual::Exact(values) = &mut col.residual else {
                    unreachable!()
                };
                for (r, v) in values.iter_mut().zip(ay[j..].iter().step_by(width)) {
                    *r -= v;
                    *r /= p;
                }
            }
        }
        Ok(())
    }

    // Check candidate numerators in a single exact product, independently
    // of the chosen image prime and of the residual representation.
    fn certify(
        &self,
        pending: &[LiftColumn],
        candidates: &mut [Option<Column>],
    ) -> Result<(), Cancelled> {
        let indices = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, x)| x.as_ref().map(|_| i))
            .collect::<Vec<_>>();
        if indices.is_empty() {
            return Ok(());
        }
        let n = self.a.rows();
        let mut numerators = Vec::with_capacity(n * indices.len());
        for i in 0..n {
            check_cancelled()?;
            numerators.extend(
                indices
                    .iter()
                    .map(|&j| candidates[j].as_ref().unwrap().numerators[i].clone()),
            );
        }
        let ax = gemm::product(
            self.a.as_slice(),
            &numerators,
            n,
            gemm::Integers,
            &mut CancelOnly,
        )?;
        for (k, &j) in indices.iter().enumerate() {
            check_cancelled()?;
            let d = &candidates[j].as_ref().unwrap().denominator;
            let col = pending[j].index;
            if (0..n).any(|i| ax[i * indices.len() + k] != &self.rhs[(i, col)] * d) {
                candidates[j] = None;
            }
        }
        Ok(())
    }
}

// For R <= i64::MAX bounding both the initial residual and all row 1-norms,
// |r - Ay| <= pR. Thus its exact quotient is determined by its low word.
struct WordImage {
    entries: Vec<u64>,
    inverse: u64,
}

impl WordImage {
    fn new(a: &DenseMatrix<BigInt>, rhs: &DenseMatrix<BigInt>, p: u64) -> Option<Self> {
        if p == 2 {
            return None;
        }
        let bound = i64::MAX as u64;
        for v in rhs.as_slice() {
            if v.to_i64()?.unsigned_abs() > bound {
                return None;
            }
        }
        let mut entries = Vec::with_capacity(a.as_slice().len());
        for row in a.as_slice().chunks_exact(a.cols()) {
            let mut remaining = bound;
            for x in row {
                let v = x.to_i64()?;
                remaining = remaining.checked_sub(v.unsigned_abs())?;
                entries.push(v as u64);
            }
        }
        // For odd p, Newton iteration doubles the number of correct low bits.
        let mut inverse = 1u64;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inverse)));
        }
        Some(Self { entries, inverse })
    }
}

// Convert low-first digits in a balanced product tree, sharing powers
// across every coordinate and doing only logarithmically many large merges.
fn radix_tree(digits: &[Vec<u64>], p: u64) -> Result<(BigInt, Vec<BigInt>), Cancelled> {
    check_cancelled()?;
    if digits.len() <= 16 {
        let mut values = vec![BigInt::zero(); digits[0].len()];
        for row in digits.iter().rev() {
            for (x, &v) in values.iter_mut().zip(row) {
                *x *= p;
                *x += v;
            }
        }
        return Ok((BigInt::from(p).pow(digits.len() as u32), values));
    }
    let (low, high) = digits.split_at(digits.len() / 2);
    let (left, right) = if digits.len().saturating_mul(digits[0].len()) >= 32768 {
        let active = ActiveCancellation::snapshot();
        rayon::join(
            || active.enter(|| radix_tree(low, p)),
            || active.enter(|| radix_tree(high, p)),
        )
    } else {
        (radix_tree(low, p), radix_tree(high, p))
    };
    let (base, mut values) = left?;
    let (power, upper) = right?;
    for (x, y) in values.iter_mut().zip(upper) {
        *x += y * &base;
    }
    Ok((power * base, values))
}

#[cfg(test)]
mod tests {
    use super::super::{determinant, image_fields, invert_mod_p};
    use super::*;

    #[test]
    fn streamed_projection_with_exact_residuals_uses_the_left_probe() {
        // At 58 bits only the row sum overflows i64; at 63 and 100 so do entries.
        for (n, shift) in [(48, 58_usize), (48, 63), (65, 100)] {
            let row = n / 2;
            let scale = BigInt::one() << shift;
            let mut a =
                DenseMatrix::from_fn(n, n, |i, j| BigInt::from(1 + i32::from(i == j))).unwrap();
            for j in 0..n {
                a[(row, j)] *= &scale;
            }
            let rhs = DenseMatrix::from_fn(n, 1, |i, _| BigInt::from(i32::from(i == row))).unwrap();
            let field = image_fields(n).next().unwrap();
            let inverse = invert_mod_p(&a, field).unwrap().unwrap().into_entries();
            let system = Dixon::new(&a, &rhs, inverse, field).unwrap();

            // A⁻¹ eᵣ = (eᵣ − 1/(n+1) · 𝟙) / scale. The full column always
            // needs det(A), but projecting onto 𝟙 + eᵣ cancels the n+1 factor.
            let expected = &scale * (n + 1);
            let mut left = vec![1; n];
            assert_eq!(system.projected_divisor(&left).unwrap(), expected);
            left[row] = 2;
            assert_eq!(system.projected_divisor(&left).unwrap(), scale);
            assert_eq!(determinant(&a).unwrap(), Some(expected));
        }
    }
}
