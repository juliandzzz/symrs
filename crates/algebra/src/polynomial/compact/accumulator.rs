//! Exact dot products for the rows contributing to a packed monomial.

use std::{mem, ops::AddAssign};

use num_bigint::BigInt;

use super::SmallInt;

/// Inputs are packed once per operand. Each worker owns a reusable accumulator;
/// only completed, nonzero sums enter the merge tree.
pub(super) trait Accumulator {
    type Factor: Sync;
    type Sum: Default + PartialEq + AddAssign + Send;

    fn pack(value: &SmallInt) -> Self::Factor;
    fn new(bits: u64) -> Self;
    fn add_product(&mut self, left: &Self::Factor, right: &Self::Factor);
    fn take(&mut self) -> Self::Sum;
    fn finish(sum: Self::Sum) -> SmallInt;
}

impl Accumulator for i64 {
    type Factor = i64;
    type Sum = i64;

    fn pack(value: &SmallInt) -> i64 {
        value.as_i64().expect("product bound fits i64")
    }

    fn new(_: u64) -> Self {
        0
    }

    fn add_product(&mut self, left: &i64, right: &i64) {
        *self += left * right;
    }

    fn take(&mut self) -> i64 {
        mem::take(self)
    }

    fn finish(sum: i64) -> SmallInt {
        SmallInt::from(sum)
    }
}

impl Accumulator for i128 {
    type Factor = i128;
    type Sum = i128;

    fn pack(value: &SmallInt) -> i128 {
        value.as_i128().expect("product bound fits i128")
    }

    fn new(_: u64) -> Self {
        0
    }

    fn add_product(&mut self, left: &i128, right: &i128) {
        *self += left * right;
    }

    fn take(&mut self) -> i128 {
        mem::take(self)
    }

    fn finish(sum: i128) -> SmallInt {
        i64::try_from(sum).map_or_else(|_| SmallInt::from(BigInt::from(sum)), SmallInt::from)
    }
}

/// Native factors with a wide sum. Keeping them at 64 bits lets the hot
/// product loop use a single widening multiply instead of full 128 × 128.
#[derive(Default)]
pub(super) struct Widening(i128);

impl Accumulator for Widening {
    type Factor = i64;
    type Sum = i128;

    fn pack(value: &SmallInt) -> i64 {
        i64::pack(value)
    }

    fn new(_: u64) -> Self {
        Self::default()
    }

    #[inline]
    fn add_product(&mut self, left: &i64, right: &i64) {
        self.0 += i128::from(*left) * i128::from(*right);
    }

    fn take(&mut self) -> i128 {
        mem::take(&mut self.0)
    }

    fn finish(sum: i128) -> SmallInt {
        i128::finish(sum)
    }
}

/// Little-endian two's complement. The dispatch bound applies to every partial
/// sum, including reflected products and all intermediate stream merges.
#[derive(Default, PartialEq)]
pub(super) struct I256([u64; 4]);

impl I256 {
    /// Horner evaluation modulo 2^256 in two's complement. The CRT range
    /// is strictly inside the signed width, even with four 62-bit primes.
    pub(super) fn from_mixed_radix(digits: &[i64], radices: &[u64]) -> Self {
        let mut sum = Self::default();
        for (&digit, &radix) in digits.iter().zip(radices).rev() {
            let mut carry = i128::from(digit);
            for word in &mut sum.0 {
                carry += i128::from(*word) * i128::from(radix);
                *word = carry as u64;
                carry >>= 64;
            }
        }
        sum
    }
}

impl Accumulator for I256 {
    type Factor = Factor<[u64; 4]>;
    type Sum = Self;

    fn pack(value: &SmallInt) -> Self::Factor {
        Factor::new(value, [0; 4])
    }

    fn new(_: u64) -> Self {
        Self::default()
    }

    fn add_product(&mut self, left: &Self::Factor, right: &Self::Factor) {
        add_signed_product(&mut self.0, left, right);
    }

    fn take(&mut self) -> Self {
        mem::take(self)
    }

    fn finish(sum: Self) -> SmallInt {
        let low = sum.0[0] as i64;
        if sum.0[1..].iter().all(|&word| word == (low >> 63) as u64) {
            return SmallInt::from(low);
        }
        SmallInt::from(signed_integer(&sum.0, &mut [0; 32]))
    }
}

impl AddAssign for I256 {
    fn add_assign(&mut self, other: Self) {
        let mut carry = 0;
        for (word, rhs) in self.0.iter_mut().zip(other.0) {
            let sum = u128::from(*word) + u128::from(rhs) + carry;
            *word = sum as u64;
            carry = sum >> 64;
        }
    }
}

/// `BigInt` multiplication creates a fresh product. Accumulate into reusable
/// limbs instead and materialize just one `BigInt` per output key.
pub(super) struct BigAccumulator {
    words: Vec<u64>,
    bytes: Vec<u8>,
}

impl Accumulator for BigAccumulator {
    type Factor = Factor<Vec<u64>>;
    type Sum = BigInt;

    fn pack(value: &SmallInt) -> Self::Factor {
        Factor::new(value, vec![0; value.bits().div_ceil(64) as usize])
    }

    fn new(bits: u64) -> Self {
        let count = bits.div_ceil(64) as usize;
        Self {
            words: vec![0; count],
            bytes: vec![0; count * 8],
        }
    }

    fn add_product(&mut self, left: &Self::Factor, right: &Self::Factor) {
        add_signed_product(&mut self.words, left, right);
    }

    fn take(&mut self) -> BigInt {
        let result = signed_integer(&self.words, &mut self.bytes);
        self.words.fill(0);
        result
    }

    fn finish(sum: BigInt) -> SmallInt {
        SmallInt::from(sum)
    }
}

pub(super) struct Factor<D> {
    magnitude: D,
    negative: bool,
}

impl<D: AsMut<[u64]>> Factor<D> {
    fn new(value: &SmallInt, mut magnitude: D) -> Self {
        value.write_magnitude(magnitude.as_mut());
        Self {
            magnitude,
            negative: value.is_negative(),
        }
    }
}

fn add_signed_product<D: AsRef<[u64]>>(sum: &mut [u64], left: &Factor<D>, right: &Factor<D>) {
    // a - b = !(!a + b) modulo the accumulator width. A full limb product,
    // an existing limb and the incoming carry together fit exactly in u128.
    let mask = if left.negative != right.negative {
        u64::MAX
    } else {
        0
    };
    let x = left.magnitude.as_ref();
    let y = right.magnitude.as_ref();
    for (shift, &a) in x.iter().enumerate() {
        if a == 0 {
            continue;
        }
        let mut carry = 0;
        let row = &mut sum[shift..];
        for (word, &b) in row.iter_mut().zip(y) {
            let partial = u128::from(a) * u128::from(b) + u128::from(*word ^ mask) + carry;
            *word = partial as u64 ^ mask;
            carry = partial >> 64;
        }
        for word in row.iter_mut().skip(y.len()) {
            if carry == 0 {
                break;
            }
            carry += u128::from(*word ^ mask);
            *word = carry as u64 ^ mask;
            carry >>= 64;
        }
    }
}

fn signed_integer(words: &[u64], bytes: &mut [u8]) -> BigInt {
    let (chunks, _) = bytes.as_chunks_mut::<8>();
    for (word, chunk) in words.iter().zip(chunks) {
        *chunk = word.to_le_bytes();
    }
    BigInt::from_signed_bytes_le(bytes)
}
