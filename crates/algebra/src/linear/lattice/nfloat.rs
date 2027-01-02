//! Fixed-width 256-bit normalized floating-point arithmetic (`NFloat256`) and
//! Tier-2 approximate LDLᵀ Gram–Schmidt reduction for LLL.

use std::cmp::Ordering;

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::check_cancelled;

/// Maximum exponent of a size-reduction coefficient `mu` accepted by Tier 2.
/// Leaving >= 76 fractional bits below the binary point guarantees a wide guard
/// margin above roundoff noise before escalating to certified `RealBall`.
const MAX_MU_EXP: i64 = 180;
/// Relative margin exponent for Lovász and half-integer decisions (`2^-64`).
const DECISION_MARGIN_EXP: i64 = -64;
/// Minimum relative orthogonal squared norm tolerated before escalating (`2^-200`).
const MIN_NORM_SHIFT: i64 = 200;

/// Stack-allocated 256-bit normalized binary floating-point value.
///
/// Nonzero values represent `(-1)^neg * (limbs / 2^255) * 2^exp` with bit 255
/// (`limbs[3] >> 63`) always set. Zero is represented canonically with all limbs
/// zero, `exp == 0`, and `neg == false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NFloat256 {
    limbs: [u64; 4],
    exp: i64,
    neg: bool,
}

impl NFloat256 {
    pub(super) const ZERO: Self = Self {
        limbs: [0; 4],
        exp: 0,
        neg: false,
    };
    const ONE: Self = Self {
        limbs: [0, 0, 0, 1_u64 << 63],
        exp: 0,
        neg: false,
    };
    const TWO: Self = Self {
        limbs: [0, 0, 0, 1_u64 << 63],
        exp: 1,
        neg: false,
    };
    const HALF: Self = Self {
        limbs: [0, 0, 0, 1_u64 << 63],
        exp: -1,
        neg: false,
    };

    #[inline]
    pub(super) const fn is_zero(self) -> bool {
        self.limbs[3] == 0
    }

    #[inline]
    pub(super) const fn is_positive(self) -> bool {
        !self.is_zero() && !self.neg
    }

    #[inline]
    pub(super) const fn neg(self) -> Self {
        if self.is_zero() {
            self
        } else {
            Self {
                neg: !self.neg,
                ..self
            }
        }
    }

    #[inline]
    pub(super) const fn abs(self) -> Self {
        Self { neg: false, ..self }
    }

    #[inline]
    pub(super) const fn scale_pow2(self, delta_exp: i64) -> Self {
        if self.is_zero() {
            self
        } else {
            Self {
                exp: self.exp.saturating_add(delta_exp),
                ..self
            }
        }
    }

    pub(super) fn from_biguint(mag: &BigUint, neg: bool) -> Self {
        let bits = mag.bits();
        if bits == 0 {
            return Self::ZERO;
        }
        let mut top = [0_u64; 5];
        for (slot, digit) in top.iter_mut().zip(mag.iter_u64_digits().rev()) {
            *slot = digit;
        }
        let lz = top[0].leading_zeros();
        let (mut limbs, round_bit) = if lz == 0 {
            ([top[3], top[2], top[1], top[0]], (top[4] >> 63) != 0)
        } else {
            let r = 64 - lz;
            let l3 = (top[0] << lz) | (top[1] >> r);
            let l2 = (top[1] << lz) | (top[2] >> r);
            let l1 = (top[2] << lz) | (top[3] >> r);
            let l0 = (top[3] << lz) | (top[4] >> r);
            let round = ((top[4] << lz) >> 63) != 0;
            ([l0, l1, l2, l3], round)
        };
        let mut exp = (bits - 1) as i64;
        if round_bit && inc_256(&mut limbs) {
            limbs = [0, 0, 0, 1_u64 << 63];
            exp += 1;
        }
        Self { limbs, exp, neg }
    }

    pub(super) fn from_bigint(value: &BigInt) -> Self {
        if value.is_zero() {
            return Self::ZERO;
        }
        Self::from_biguint(value.magnitude(), value.sign() == Sign::Minus)
    }

    pub(super) fn from_big_rational(value: &BigRational) -> Option<Self> {
        let num = Self::from_bigint(value.numer());
        let den = Self::from_bigint(value.denom());
        num.div(den)
    }

    fn from_positive_f64(value: f64) -> Self {
        debug_assert!(value.is_finite() && value > 0.0);
        let bits = value.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1_u64 << 52) - 1);
        if biased == 0 {
            let lz = frac.leading_zeros();
            let exp = -1022 - (lz as i64 - 11);
            Self {
                limbs: [0, 0, 0, frac << lz],
                exp,
                neg: false,
            }
        } else {
            let mant = (1_u64 << 63) | (frac << 11);
            Self {
                limbs: [0, 0, 0, mant],
                exp: biased - 1023,
                neg: false,
            }
        }
    }

    pub(super) fn cmp_abs(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .exp
                .cmp(&other.exp)
                .then_with(|| self.limbs[3].cmp(&other.limbs[3]))
                .then_with(|| self.limbs[2].cmp(&other.limbs[2]))
                .then_with(|| self.limbs[1].cmp(&other.limbs[1]))
                .then_with(|| self.limbs[0].cmp(&other.limbs[0])),
        }
    }

    pub(super) fn cmp_signed(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => {
                if other.neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (false, true) => {
                if self.neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (false, false) => match (self.neg, other.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => self.cmp_abs(other),
                (true, true) => other.cmp_abs(self),
            },
        }
    }

    pub(super) fn add(self, rhs: Self) -> Self {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        let (a, b) = if self.cmp_abs(&rhs).is_ge() {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let shift = (a.exp - b.exp) as u64;
        if shift >= 260 {
            return a;
        }
        let a5 = [0, a.limbs[0], a.limbs[1], a.limbs[2], a.limbs[3]];
        let b5 = shr_320(
            [0, b.limbs[0], b.limbs[1], b.limbs[2], b.limbs[3]],
            shift as u32,
        );
        if a.neg == b.neg {
            let (sum, carry) = add_320(a5, b5);
            if carry {
                let round = (sum[1] & 1) != 0;
                let mut limbs = [
                    (sum[1] >> 1) | (sum[2] << 63),
                    (sum[2] >> 1) | (sum[3] << 63),
                    (sum[3] >> 1) | (sum[4] << 63),
                    (sum[4] >> 1) | (1_u64 << 63),
                ];
                let mut exp = a.exp + 1;
                if round && inc_256(&mut limbs) {
                    limbs = [0, 0, 0, 1_u64 << 63];
                    exp += 1;
                }
                Self {
                    limbs,
                    exp,
                    neg: a.neg,
                }
            } else {
                let mut limbs = [sum[1], sum[2], sum[3], sum[4]];
                let mut exp = a.exp;
                if (sum[0] >> 63) != 0 && inc_256(&mut limbs) {
                    limbs = [0, 0, 0, 1_u64 << 63];
                    exp += 1;
                }
                Self {
                    limbs,
                    exp,
                    neg: a.neg,
                }
            }
        } else {
            let diff = sub_320(a5, b5);
            let Some(lz) = clz_320(diff) else {
                return Self::ZERO;
            };
            let norm = shl_320(diff, lz);
            let mut limbs = [norm[1], norm[2], norm[3], norm[4]];
            let mut exp = a.exp - lz as i64;
            if (norm[0] >> 63) != 0 && inc_256(&mut limbs) {
                limbs = [0, 0, 0, 1_u64 << 63];
                exp += 1;
            }
            Self {
                limbs,
                exp,
                neg: a.neg,
            }
        }
    }

    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    pub(super) fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::ZERO;
        }
        let mut prod = [0_u64; 8];
        for i in 0..4 {
            let ai = u128::from(self.limbs[i]);
            let mut carry = 0_u128;
            for j in 0..4 {
                let cur = ai * u128::from(rhs.limbs[j]) + u128::from(prod[i + j]) + carry;
                prod[i + j] = cur as u64;
                carry = cur >> 64;
            }
            prod[i + 4] = carry as u64;
        }
        let (mut limbs, mut exp, round) = if (prod[7] >> 63) != 0 {
            (
                [prod[4], prod[5], prod[6], prod[7]],
                self.exp + rhs.exp + 1,
                (prod[3] >> 63) != 0,
            )
        } else {
            (
                [
                    (prod[4] << 1) | (prod[3] >> 63),
                    (prod[5] << 1) | (prod[4] >> 63),
                    (prod[6] << 1) | (prod[5] >> 63),
                    (prod[7] << 1) | (prod[6] >> 63),
                ],
                self.exp + rhs.exp,
                ((prod[3] >> 62) & 1) != 0,
            )
        };
        if round && inc_256(&mut limbs) {
            limbs = [0, 0, 0, 1_u64 << 63];
            exp += 1;
        }
        Self {
            limbs,
            exp,
            neg: self.neg ^ rhs.neg,
        }
    }

    pub(super) fn div(self, rhs: Self) -> Option<Self> {
        if rhs.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some(Self::ZERO);
        }
        // Newton-Raphson reciprocal of the normalized mantissa d in [1, 2).
        let d = Self {
            limbs: rhs.limbs,
            exp: 0,
            neg: false,
        };
        let d_f64 =
            (d.limbs[3] as f64) * 2.0_f64.powi(-63) + (d.limbs[2] as f64) * 2.0_f64.powi(-127);
        let mut r = Self::from_positive_f64(1.0 / d_f64);
        // 53 -> 105 -> 209 -> 256 bits of precision.
        for _ in 0..3 {
            r = r.mul(Self::TWO.sub(d.mul(r)));
        }
        let q = self.mul(r);
        Some(Self {
            limbs: q.limbs,
            exp: q.exp - rhs.exp,
            neg: self.neg ^ rhs.neg,
        })
    }

    /// Round to the nearest integer when safely away from half-integer ties.
    /// Returns `(rounded, self - rounded)` or `None` when precision is insufficient.
    pub(super) fn round_checked(self) -> Option<(BigInt, Self)> {
        if self.is_zero() || self.exp < -2 {
            return Some((BigInt::zero(), self));
        }
        if self.exp >= MAX_MU_EXP {
            return None;
        }
        let abs_val = self.abs();
        let floor_abs = if self.exp < 0 {
            BigUint::zero()
        } else {
            let rshift = 255 - self.exp as u32;
            biguint_from_limbs(shr_256(self.limbs, rshift))
        };
        let frac = abs_val.sub(Self::from_biguint(&floor_abs, false));
        let dist = frac.sub(Self::HALF).abs();
        let margin_exp = (self.exp.max(0) - 192).max(DECISION_MARGIN_EXP);
        if dist.is_zero() || dist.exp <= margin_exp {
            return None;
        }
        let rounded_abs = if frac.cmp_abs(&Self::HALF).is_gt() {
            floor_abs + 1_u32
        } else {
            floor_abs
        };
        let q = if rounded_abs.is_zero() {
            BigInt::zero()
        } else if self.neg {
            BigInt::from_biguint(Sign::Minus, rounded_abs)
        } else {
            BigInt::from_biguint(Sign::Plus, rounded_abs)
        };
        let rem = self.sub(Self::from_bigint(&q));
        Some((q, rem))
    }

    /// Extract a safe high-order integer chunk when `|self| >= 2^MAX_MU_EXP`.
    /// Uses only the top 192 reliable bits so the integer subtraction is always well-conditioned.
    pub(super) fn round_partial_chunk(self) -> Option<BigInt> {
        if self.is_zero() || self.exp < MAX_MU_EXP || self.exp > 1_000_000 {
            return None;
        }
        let top = biguint_from_limbs(shr_256(self.limbs, 64));
        if top.is_zero() {
            return None;
        }
        let lshift = (self.exp - 191) as usize;
        let mag = top << lshift;
        Some(if self.neg {
            BigInt::from_biguint(Sign::Minus, mag)
        } else {
            BigInt::from_biguint(Sign::Plus, mag)
        })
    }
}

fn biguint_from_limbs(limbs: [u64; 4]) -> BigUint {
    let mut bytes = [0_u8; 32];
    for (i, limb) in limbs.iter().enumerate() {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_le_bytes());
    }
    BigUint::from_bytes_le(&bytes)
}

fn inc_256(limbs: &mut [u64; 4]) -> bool {
    for limb in limbs.iter_mut() {
        let (next, overflow) = limb.overflowing_add(1);
        *limb = next;
        if !overflow {
            return false;
        }
    }
    true
}

fn shr_256(limbs: [u64; 4], shift: u32) -> [u64; 4] {
    if shift >= 256 {
        return [0; 4];
    }
    let word = (shift / 64) as usize;
    let bits = shift % 64;
    let mut out = [0_u64; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let src = i + word;
        if src < 4 {
            let lo = limbs[src] >> bits;
            let hi = if bits != 0 && src + 1 < 4 {
                limbs[src + 1] << (64 - bits)
            } else {
                0
            };
            *slot = lo | hi;
        }
    }
    out
}

fn shr_320(limbs: [u64; 5], shift: u32) -> [u64; 5] {
    if shift >= 320 {
        return [0; 5];
    }
    let word = (shift / 64) as usize;
    let bits = shift % 64;
    let mut out = [0_u64; 5];
    for (i, slot) in out.iter_mut().enumerate() {
        let src = i + word;
        if src < 5 {
            let lo = limbs[src] >> bits;
            let hi = if bits != 0 && src + 1 < 5 {
                limbs[src + 1] << (64 - bits)
            } else {
                0
            };
            *slot = lo | hi;
        }
    }
    out
}

fn shl_320(limbs: [u64; 5], shift: u32) -> [u64; 5] {
    if shift >= 320 {
        return [0; 5];
    }
    let word = (shift / 64) as usize;
    let bits = shift % 64;
    let mut out = [0_u64; 5];
    for (src, slot) in out[word..].iter_mut().enumerate() {
        let hi = limbs[src] << bits;
        let lo = if bits != 0 && src > 0 {
            limbs[src - 1] >> (64 - bits)
        } else {
            0
        };
        *slot = hi | lo;
    }
    out
}

fn add_320(a: [u64; 5], b: [u64; 5]) -> ([u64; 5], bool) {
    let mut out = [0_u64; 5];
    let mut carry = false;
    for i in 0..5 {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(u64::from(carry));
        out[i] = s2;
        carry = c1 || c2;
    }
    (out, carry)
}

fn sub_320(a: [u64; 5], b: [u64; 5]) -> [u64; 5] {
    let mut out = [0_u64; 5];
    let mut borrow = false;
    for i in 0..5 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
        out[i] = d2;
        borrow = b1 || b2;
    }
    out
}

fn clz_320(limbs: [u64; 5]) -> Option<u32> {
    for i in (0..5).rev() {
        if limbs[i] != 0 {
            return Some(((4 - i) as u32) * 64 + limbs[i].leading_zeros());
        }
    }
    None
}

/// Tier-2 lazy LDLᵀ approximate Gram–Schmidt factorization over `NFloat256`.
pub(super) struct NFloatGso {
    nf_rows: Vec<Vec<NFloat256>>,
    coefficients: Vec<Vec<NFloat256>>,
    squared_norms: Vec<NFloat256>,
    row_min_norms: Vec<NFloat256>,
    delta_lo: NFloat256,
    delta_hi: NFloat256,
    refresh_from: Option<usize>,
}

impl NFloatGso {
    pub(super) fn new(
        rows: &[Vec<BigInt>],
        delta: &BigRational,
    ) -> Result<Option<Self>, symrs_core::Cancelled> {
        let Some(delta_nf) = NFloat256::from_big_rational(delta) else {
            return Ok(None);
        };
        let quarter = NFloat256::ONE.scale_pow2(-2);
        if delta_nf.cmp_signed(&quarter).is_le() || delta_nf.cmp_signed(&NFloat256::ONE).is_ge() {
            return Ok(None);
        }
        let margin = NFloat256::ONE.scale_pow2(DECISION_MARGIN_EXP);
        Ok(Some(Self {
            nf_rows: Vec::with_capacity(rows.len()),
            coefficients: Vec::with_capacity(rows.len()),
            squared_norms: Vec::with_capacity(rows.len()),
            row_min_norms: Vec::with_capacity(rows.len()),
            delta_lo: delta_nf.sub(margin),
            delta_hi: delta_nf.add(margin),
            refresh_from: None,
        }))
    }
}

impl super::ApproximateGso for NFloatGso {
    type Scale = BigInt;

    fn ensure_row(
        &mut self,
        target: usize,
        rows: &[Vec<BigInt>],
    ) -> Result<bool, symrs_core::Cancelled> {
        while self.squared_norms.len() <= target {
            check_cancelled()?;
            let i = self.squared_norms.len();
            let nf_row: Vec<NFloat256> = rows[i].iter().map(NFloat256::from_bigint).collect();
            let diag = dot_nf(&nf_row, &nf_row);
            if !diag.is_positive() {
                return Ok(false);
            }
            let min_norm = diag.scale_pow2(-MIN_NORM_SHIFT);
            let mut coefficients: Vec<NFloat256> = Vec::with_capacity(i);
            let mut norm = diag;
            for (prev, prev_coefficients) in self.coefficients.iter().enumerate() {
                let mut cross = dot_nf(&nf_row, &self.nf_rows[prev]);
                for ((&left, &right), &pivot) in coefficients
                    .iter()
                    .zip(prev_coefficients)
                    .zip(&self.squared_norms)
                {
                    cross = cross.sub(left.mul(right).mul(pivot));
                }
                let Some(coefficient) = cross.div(self.squared_norms[prev]) else {
                    return Ok(false);
                };
                coefficients.push(coefficient);
                norm = norm.sub(coefficient.mul(cross));
            }
            if !norm.is_positive() || norm.cmp_abs(&min_norm).is_le() {
                return Ok(false);
            }
            self.nf_rows.push(nf_row);
            self.coefficients.push(coefficients);
            self.squared_norms.push(norm);
            self.row_min_norms.push(min_norm);
        }
        Ok(true)
    }

    fn on_row_updated(&mut self, row: usize, rows: &[Vec<BigInt>]) {
        if row < self.nf_rows.len() {
            self.nf_rows[row] = rows[row].iter().map(NFloat256::from_bigint).collect();
        }
    }

    fn on_rows_swapped(&mut self, left: usize, right: usize) {
        if right < self.nf_rows.len() {
            self.nf_rows.swap(left, right);
        }
        if let Some(cut) = self.refresh_from.take() {
            self.nf_rows.truncate(cut);
            self.coefficients.truncate(cut);
            self.squared_norms.truncate(cut);
            self.row_min_norms.truncate(cut);
        }
    }

    /// Updates the approximate factorization and returns `-round(mu)` or a safe partial chunk.
    fn size_reduce(&mut self, row: usize, source: usize) -> super::ReduceAction<BigInt> {
        let coefficient = self.coefficients[row][source];
        if coefficient.exp >= MAX_MU_EXP {
            return match coefficient.round_partial_chunk() {
                Some(chunk) => super::ReduceAction::Partial(-chunk),
                None => super::ReduceAction::Undecided,
            };
        }
        let Some((rounded, remainder)) = coefficient.round_checked() else {
            return super::ReduceAction::Undecided;
        };
        if !rounded.is_zero() {
            let rounded_nf = NFloat256::from_bigint(&rounded);
            let (prefix, suffix) = self.coefficients.split_at_mut(row);
            for (entry, &previous) in suffix[0].iter_mut().zip(&prefix[source]) {
                *entry = entry.sub(rounded_nf.mul(previous));
            }
            suffix[0][source] = remainder;
        }
        super::ReduceAction::Exact(-rounded)
    }

    /// Tests Lovász and updates the factorization if adjacent rows should swap.
    fn swap_if_needed(&mut self, right: usize) -> Option<bool> {
        let left = right - 1;
        let coefficient = self.coefficients[right][left];
        let ratio = self.squared_norms[right].div(self.squared_norms[left])?;
        let projected_ratio = ratio.add(coefficient.mul(coefficient));
        if projected_ratio.cmp_signed(&self.delta_hi).is_gt() {
            return Some(false);
        }
        if projected_ratio.cmp_signed(&self.delta_lo).is_ge() {
            return None;
        }
        let new_left = self.squared_norms[left].mul(projected_ratio);
        let new_right = self.squared_norms[right].div(projected_ratio)?;
        let new_coefficient = coefficient.div(projected_ratio)?;
        if !new_left.is_positive() || !new_right.is_positive() || !usable_mu(new_coefficient) {
            return None;
        }
        let old_left = self.squared_norms[left];
        if left == 0 || new_left.exp + 16 < old_left.exp {
            self.refresh_from = Some(left);
        }
        self.squared_norms[left] = new_left;
        self.squared_norms[right] = new_right;
        self.row_min_norms.swap(left, right);
        let (prefix, suffix) = self.coefficients.split_at_mut(right);
        prefix[left].swap_with_slice(&mut suffix[0][..left]);
        suffix[0][left] = new_coefficient;
        for row in &mut suffix[1..] {
            let new_right = row[left].sub(coefficient.mul(row[right]));
            let new_left = row[right].add(new_coefficient.mul(new_right));
            row[left] = new_left;
            row[right] = new_right;
        }
        Some(true)
    }
}

fn dot_nf(left: &[NFloat256], right: &[NFloat256]) -> NFloat256 {
    let mut acc = NFloat256::ZERO;
    for (&l, &r) in left.iter().zip(right) {
        if !l.is_zero() && !r.is_zero() {
            acc = acc.add(l.mul(r));
        }
    }
    acc
}

fn usable_mu(mu: NFloat256) -> bool {
    mu.is_zero() || mu.exp < MAX_MU_EXP
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfloat_arithmetic_round_and_div() {
        let a = NFloat256::from_bigint(&BigInt::from(7));
        let b = NFloat256::from_bigint(&BigInt::from(3));
        let q = a.div(b).unwrap();
        let (rounded, rem) = q.round_checked().unwrap();
        assert_eq!(rounded, BigInt::from(2));
        // rem should be ~1/3
        let three_rem = rem.mul(b);
        let err = three_rem.sub(NFloat256::ONE).abs();
        assert!(err.is_zero() || err.exp < -240, "err={err:?}");
        // Huge integer roundtrip: (2^100 + 3) / 2 = 2^99 + 1.5 -> close to tie -> None
        let huge = (BigInt::from(1) << 100) + 3;
        let half_huge = NFloat256::from_bigint(&huge).div(NFloat256::TWO).unwrap();
        assert!(half_huge.round_checked().is_none());
        let big = (BigInt::from(1) << 90) * 5;
        let big_nf = NFloat256::from_bigint(&big);
        let back = big_nf.round_checked().unwrap();
        assert_eq!(back.0, big);
        assert!(back.1.is_zero());
    }
}
