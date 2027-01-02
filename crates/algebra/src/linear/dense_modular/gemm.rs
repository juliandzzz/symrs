//! Exact Strassen–Winograd products for modular elimination and Dixon lifting.
//! views of the even core; an odd border costs only quadratic work.

use std::{borrow::Cow, convert::Infallible};

use num_bigint::BigInt;
use symrs_core::{Cancelled, check_cancelled};

use crate::linear::exact_field::{CancelOnly, FieldError, WorkMeter, checkpoint};
use crate::linear::{DenseMatrix, MatrixShapeError, dense_entry_count};
use crate::modular::Zp64;

/// Compute `left * right` over `field`, reducing arbitrary input representatives.
/// Returns canonical residues, including the zero product for empty inner dimensions.
pub fn multiply_mod_p_residues(
    left: &DenseMatrix<u64>,
    right: &DenseMatrix<u64>,
    field: Zp64,
) -> Result<DenseMatrix<u64>, FieldError<Infallible>> {
    check_cancelled()?;
    let (rows, inner, cols) = (left.rows(), left.cols(), right.cols());
    if inner != right.rows() {
        return Err(MatrixShapeError::ProductDimension {
            left_cols: inner,
            right_rows: right.rows(),
        }
        .into());
    }
    let overflow = MatrixShapeError::SizeOverflow { rows, cols };
    let len = dense_entry_count::<u64>(rows, cols).ok_or(overflow)?;
    let mut result = Vec::new();
    result.try_reserve_exact(len).map_err(|_| overflow)?;
    result.resize(len, 0);
    if len != 0 && inner != 0 {
        let a = canonical(left.as_slice(), field)?;
        let b = canonical(right.as_slice(), field)?;
        Gemm::new(field, &mut CancelOnly).multiply(
            Block::packed(&a, inner),
            Block::packed(&b, cols),
            &mut result,
        )?;
    }
    Ok(DenseMatrix::new(rows, cols, result)?)
}

fn canonical(values: &[u64], field: Zp64) -> Result<Cow<'_, [u64]>, Cancelled> {
    let mut data = Cow::Borrowed(values);
    for (i, chunk) in values.chunks(4096).enumerate() {
        check_cancelled()?;
        if chunk.iter().any(|&v| v >= field.characteristic()) {
            for x in &mut data.to_mut()[i * 4096..][..chunk.len()] {
                *x = field.normalize(*x);
            }
        }
    }
    Ok(data)
}

/// Internal factors are canonical, nonempty and packed. In TRSM and Dixon
/// the product is a submatrix of the already allocated right-hand side.
pub(super) fn product<R: Ring>(
    a: &[R::Value],
    b: &[R::Value],
    inner: usize,
    field: R,
    meter: &mut impl WorkMeter,
) -> Result<Vec<R::Value>, Cancelled> {
    let left = Block::packed(a, inner);
    let right = Block::packed(b, b.len() / inner);
    Gemm::new(field, meter).product(left, right)
}

struct Gemm<'a, M, R> {
    field: R,
    crossover: usize,
    meter: &'a mut M,
}

impl<'a, M: WorkMeter, R: Ring> Gemm<'a, M, R> {
    fn new(field: R, meter: &'a mut M) -> Self {
        let crossover = field.crossover();
        Self {
            field,
            crossover,
            meter,
        }
    }

    fn product(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
    ) -> Result<Vec<R::Value>, Cancelled> {
        let mut out = vec![R::Value::default(); a.rows * b.cols];
        self.multiply(a, b, &mut out)?;
        Ok(out)
    }

    fn multiply(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
        out: &mut [R::Value],
    ) -> Result<(), Cancelled> {
        check_cancelled()?;
        if a.rows.min(a.cols).min(b.cols) < self.crossover {
            return self.classical(a, b, out);
        }
        self.winograd(a, b, out)?;
        self.border(a, b, out)
    }

    // Winograd's 7 products and 15 additions. Reuse product buffers for the
    // U sums: P1 -> C11, P6 -> U2 -> C12, P7 -> U3 -> C21, P5 -> C22.
    fn winograd(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
        out: &mut [R::Value],
    ) -> Result<(), Cancelled> {
        let [a11, a12, a21, a22] = a.quadrants();
        let [b11, b12, b21, b22] = b.quadrants();
        let (k, n) = (a11.cols, b11.cols);
        let f = self.field;
        let mut p1 = self.product(a11, b11)?;
        let (mut p5, s2, t2) = {
            let s1 = self.combine(a21, a22, R::add)?;
            let t1 = self.combine(b12, b11, R::sub)?;
            let s1 = Block::packed(&s1, k);
            let t1 = Block::packed(&t1, n);
            (
                self.product(s1, t1)?,
                self.combine(s1, a11, R::sub)?,
                self.combine(b22, t1, R::sub)?,
            )
        };
        let s2 = Block::packed(&s2, k);
        let t2 = Block::packed(&t2, n);
        let mut p6 = self.product(s2, t2)?;
        checkpoint(self.meter, p1.len())?;
        f.add(&mut p6, &p1);
        let p2 = self.product(a12, b21)?;
        checkpoint(self.meter, p1.len())?;
        f.add(&mut p1, &p2);
        let mut p7 = {
            let s3 = self.combine(a11, a21, R::sub)?;
            let t3 = self.combine(b22, b12, R::sub)?;
            self.product(Block::packed(&s3, k), Block::packed(&t3, n))?
        };
        checkpoint(self.meter, p1.len() * 3)?;
        f.add(&mut p7, &p6);
        f.add(&mut p6, &p5);
        f.add(&mut p5, &p7);
        {
            let s4 = self.combine(a12, s2, R::sub)?;
            let p3 = self.product(Block::packed(&s4, k), b22)?;
            checkpoint(self.meter, p3.len())?;
            f.add(&mut p6, &p3);
        }
        let t4 = self.combine(t2, b21, R::sub)?;
        let p4 = self.product(a22, Block::packed(&t4, n))?;
        checkpoint(self.meter, p4.len())?;
        f.sub(&mut p7, &p4);
        for (i, row) in out.chunks_exact_mut(b.cols).take(a11.rows * 2).enumerate() {
            let (left, right) = if i < a11.rows { (&p1, &p6) } else { (&p7, &p5) };
            let start = (i % a11.rows) * n;
            row[..n].clone_from_slice(&left[start..start + n]);
            row[n..2 * n].clone_from_slice(&right[start..start + n]);
        }
        Ok(())
    }

    fn combine(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
        op: impl Fn(R, &mut [R::Value], &[R::Value]),
    ) -> Result<Vec<R::Value>, Cancelled> {
        checkpoint(self.meter, a.rows * a.cols)?;
        let mut data = Vec::with_capacity(a.rows * a.cols);
        for i in 0..a.rows {
            data.extend_from_slice(a.row(i));
            op(self.field, &mut data[i * a.cols..], b.row(i));
        }
        Ok(data)
    }

    fn border(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
        out: &mut [R::Value],
    ) -> Result<(), Cancelled> {
        let m = a.rows & !1;
        let n = b.cols & !1;
        if a.cols % 2 == 1 {
            let k = a.cols - 1;
            checkpoint(self.meter, m * n)?;
            for (i, row) in out.chunks_exact_mut(b.cols).take(m).enumerate() {
                self.field.fma(&mut row[..n], &b.row(k)[..n], &a.row(i)[k]);
            }
        }
        if b.cols != n {
            checkpoint(self.meter, m * a.cols)?;
            let col: Vec<_> = (0..b.rows).map(|k| b.row(k)[n].clone()).collect();
            for (i, row) in out.chunks_exact_mut(b.cols).take(m).enumerate() {
                row[n] = self.field.dot(a.row(i), &col);
            }
        }
        if a.rows != m {
            self.classical(Block::packed(a.row(m), a.cols), b, &mut out[m * b.cols..])?;
        }
        Ok(())
    }

    fn classical(
        &mut self,
        a: Block<'_, R::Value>,
        b: Block<'_, R::Value>,
        out: &mut [R::Value],
    ) -> Result<(), Cancelled> {
        // When a modular rank-k update fits in a word we can accumulate
        // whole rows just as in the two integer rings, without a transpose.
        if self.field.row_kernel(a.cols) && b.cols > 1 {
            for (i, row) in out.chunks_exact_mut(b.cols).enumerate() {
                checkpoint(self.meter, b.rows * b.cols)?;
                for (k, factor) in a.row(i).iter().enumerate() {
                    self.field.accumulate(row, b.row(k), factor);
                }
                self.field.finish(row);
            }
            return Ok(());
        }
        let transpose = if b.stride == 1 {
            Cow::Borrowed(&b.data[..b.rows])
        } else {
            let mut columns = Vec::with_capacity(b.rows * b.cols);
            for j in 0..b.cols {
                check_cancelled()?;
                columns.extend((0..b.rows).map(|k| b.row(k)[j].clone()));
            }
            Cow::Owned(columns)
        };
        for (i, row) in out.chunks_exact_mut(b.cols).enumerate() {
            checkpoint(self.meter, b.rows * b.cols)?;
            for (dst, column) in row.iter_mut().zip(transpose.chunks_exact(b.rows)) {
                *dst = self.field.dot(a.row(i), column);
            }
        }
        Ok(())
    }
}

struct Block<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    stride: usize,
}

impl<T> Copy for Block<'_, T> {}
impl<T> Clone for Block<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> Block<'a, T> {
    fn packed(data: &'a [T], cols: usize) -> Self {
        Self {
            data,
            rows: data.len() / cols,
            cols,
            stride: cols,
        }
    }

    fn row(self, i: usize) -> &'a [T] {
        let offset = i * self.stride;
        &self.data[offset..offset + self.cols]
    }

    fn quadrants(self) -> [Self; 4] {
        let (rows, cols) = (self.rows / 2, self.cols / 2);
        let lower = rows * self.stride;
        [0, cols, lower, lower + cols].map(|start| Self {
            data: &self.data[start..],
            rows,
            cols,
            stride: self.stride,
        })
    }
}

/// One schedule for the field, the low-word image, and the exact residual.
pub(super) trait Ring: Copy {
    type Value: Clone + Default;
    fn crossover(self) -> usize;
    fn add(self, dst: &mut [Self::Value], src: &[Self::Value]);
    fn sub(self, dst: &mut [Self::Value], src: &[Self::Value]);
    fn fma(self, dst: &mut [Self::Value], src: &[Self::Value], c: &Self::Value);
    fn dot(self, a: &[Self::Value], b: &[Self::Value]) -> Self::Value;

    fn row_kernel(self, _inner: usize) -> bool {
        true
    }
    fn accumulate(self, dst: &mut [Self::Value], src: &[Self::Value], c: &Self::Value) {
        self.fma(dst, src, c);
    }
    fn finish(self, _row: &mut [Self::Value]) {}
}

impl Ring for Zp64 {
    type Value = u64;
    fn crossover(self) -> usize {
        if self.products_fit_word(128) { 256 } else { 96 }
    }
    fn add(self, dst: &mut [u64], src: &[u64]) {
        self.vec_add_mod(dst, src);
    }
    fn sub(self, dst: &mut [u64], src: &[u64]) {
        self.vec_sub_mod(dst, src);
    }
    fn fma(self, dst: &mut [u64], src: &[u64], c: &u64) {
        self.vec_fma_mod(dst, src, *c);
    }
    fn dot(self, a: &[u64], b: &[u64]) -> u64 {
        self.dot_product_mod(a, b)
    }
    fn row_kernel(self, inner: usize) -> bool {
        self.products_fit_word(inner)
    }
    fn accumulate(self, dst: &mut [u64], src: &[u64], c: &u64) {
        self.vec_accumulate_word(dst, src, *c);
    }
    fn finish(self, row: &mut [u64]) {
        for value in row {
            *value = self.normalize(*value);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LowWord;

impl Ring for LowWord {
    type Value = u64;
    fn crossover(self) -> usize {
        256
    }
    fn add(self, dst: &mut [u64], src: &[u64]) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x = x.wrapping_add(*y);
        }
    }
    fn sub(self, dst: &mut [u64], src: &[u64]) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x = x.wrapping_sub(*y);
        }
    }
    fn fma(self, dst: &mut [u64], src: &[u64], c: &u64) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x = x.wrapping_add(y.wrapping_mul(*c));
        }
    }
    fn dot(self, a: &[u64], b: &[u64]) -> u64 {
        a.iter()
            .zip(b)
            .fold(0, |sum, (x, y)| sum.wrapping_add(x.wrapping_mul(*y)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Integers;

impl Ring for Integers {
    type Value = BigInt;
    fn crossover(self) -> usize {
        64
    }
    fn add(self, dst: &mut [BigInt], src: &[BigInt]) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x += y;
        }
    }
    fn sub(self, dst: &mut [BigInt], src: &[BigInt]) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x -= y;
        }
    }
    fn fma(self, dst: &mut [BigInt], src: &[BigInt], c: &BigInt) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x += y * c;
        }
    }
    fn dot(self, a: &[BigInt], b: &[BigInt]) -> BigInt {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LARGE, WIDE, residues};
    use super::*;

    fn naive(a: &DenseMatrix<u64>, b: &DenseMatrix<u64>, f: Zp64) -> Vec<u64> {
        let mut out = vec![0; a.rows() * b.cols()];
        for (row, left) in out
            .chunks_exact_mut(b.cols())
            .zip(a.as_slice().chunks_exact(a.cols()))
        {
            for (&factor, right) in left.iter().zip(b.as_slice().chunks_exact(b.cols())) {
                for (value, &x) in row.iter_mut().zip(right) {
                    *value = f.add(*value, f.mul(factor, x));
                }
            }
        }
        out
    }

    #[test]
    fn low_word_winograd_keeps_signed_overflow_through_odd_products() {
        let n = 33;
        let a = residues(n, n, Zp64::new(WIDE).unwrap(), 123);
        let b = residues(n, n, Zp64::new(WIDE).unwrap(), 456);
        let mut gemm = Gemm {
            field: LowWord,
            crossover: 8,
            meter: &mut CancelOnly,
        };
        let c = gemm
            .product(
                Block::packed(a.as_slice(), n),
                Block::packed(b.as_slice(), n),
            )
            .unwrap();
        for i in 0..n {
            for j in 0..n {
                let dot: std::num::Wrapping<u64> = (0..n)
                    .map(|k| std::num::Wrapping(a[(i, k)]) * std::num::Wrapping(b[(k, j)]))
                    .sum();
                assert_eq!(c[i * n + j], dot.0);
            }
        }
    }

    #[test]
    fn winograd_odd_rectangles_cover_every_border_and_accumulator_width() {
        for p in [2, 65537, 1_000_000_007, 4_294_967_291, LARGE, WIDE] {
            let f = Zp64::new(p).unwrap();
            for (m, k, n) in [(31, 33, 35), (32, 29, 38), (37, 48, 32)] {
                let a = residues(m, k, f, 500);
                let b = residues(k, n, f, 900);
                let mut gemm = Gemm {
                    field: f,
                    meter: &mut CancelOnly,
                    crossover: 8,
                };
                let c = gemm
                    .product(
                        Block::packed(a.as_slice(), k),
                        Block::packed(b.as_slice(), n),
                    )
                    .unwrap();
                assert_eq!(c, naive(&a, &b, f));
            }
        }
    }

    #[test]
    fn public_product_checks_dimensions_empty_outputs_representatives_and_cancellation() {
        let f = Zp64::new(7).unwrap();
        let a = DenseMatrix::new(1, 2, vec![8, 9]).unwrap();
        let b = DenseMatrix::new(2, 1, vec![17, 18]).unwrap();
        assert_eq!(multiply_mod_p_residues(&a, &b, f).unwrap().as_slice(), [4]);
        assert!(matches!(
            multiply_mod_p_residues(&a, &a, f),
            Err(FieldError::Shape(MatrixShapeError::ProductDimension { .. }))
        ));
        let empty = |r, c| DenseMatrix::new(r, c, vec![]).unwrap();
        assert_eq!(
            multiply_mod_p_residues(&empty(3, 0), &empty(0, 5), f)
                .unwrap()
                .as_slice(),
            [0; 15]
        );
        assert!(matches!(
            multiply_mod_p_residues(&empty(usize::MAX, 0), &empty(0, 1), f),
            Err(FieldError::Shape(MatrixShapeError::SizeOverflow { .. }))
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                multiply_mod_p_residues(&a, &b, f),
                Err(FieldError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn production_dispatch_measures_subcubic_work_and_exact_products() {
        for p in [16_777_213, LARGE] {
            let f = Zp64::new(p).unwrap();
            let mut work = 0;
            let mut charge = |n| {
                work += n;
                Ok(())
            };
            let mut gemm = Gemm::new(f, &mut charge);
            let n = gemm.crossover;
            let a = residues(n, n, f, 1000);
            let b = residues(n, n, f, 2000);
            let c = gemm
                .product(
                    Block::packed(a.as_slice(), n),
                    Block::packed(b.as_slice(), n),
                )
                .unwrap();
            assert_eq!(c, naive(&a, &b, f));
            assert_eq!(work, 7 * (n / 2).pow(3) + 15 * (n / 2).pow(2));
        }
    }

    #[test]
    #[ignore = "release GEMM crossover: --release gemm_scaling -- --ignored --nocapture"]
    fn gemm_scaling() {
        use std::{hint::black_box, time::Instant};
        for p in [16_777_213, LARGE] {
            let f = Zp64::new(p).unwrap();
            for n in [64, 96, 128, 192, 256, 257, 384, 512] {
                let a = residues(n, n, f, 101);
                let b = residues(n, n, f, 301);
                let start = Instant::now();
                let expected = black_box(naive(&a, &b, f));
                let reference = start.elapsed().as_micros();
                assert_eq!(
                    multiply_mod_p_residues(&a, &b, f).unwrap().as_slice(),
                    expected
                );
                let mut samples = [[0; 3]; 3];
                for (trial, times) in samples.iter_mut().enumerate() {
                    let a = residues(n, n, f, 102 + trial as u64);
                    let b = residues(n, n, f, 302 + trial as u64);
                    let mut check = None;
                    for i in 0..3 {
                        let mode = (i + trial) % 3;
                        let mut meter = CancelOnly;
                        let mut gemm = Gemm::new(f, &mut meter);
                        gemm.crossover = [usize::MAX, n, gemm.crossover][mode];
                        let start = Instant::now();
                        let value = black_box(
                            gemm.product(
                                Block::packed(a.as_slice(), n),
                                Block::packed(b.as_slice(), n),
                            )
                            .unwrap(),
                        );
                        times[mode] = start.elapsed().as_micros();
                        if let Some(other) = &check {
                            assert_eq!(other, &value);
                        } else {
                            check = Some(value);
                        }
                    }
                }
                eprintln!("gemm p={p} n={n} naive={reference} [leaf,one,auto] us: {samples:?}");
            }
        }
    }
}
