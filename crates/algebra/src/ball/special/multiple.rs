//! Ascending multiple polylogarithms and multiple zeta values.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::super::dyadic::{Dyadic, GUARD_BITS, Scale, div_ceil};
use super::super::dyadic::{unit, working_precision};

use super::{BinaryPrecision, ComplexBall, RealBall, Result};
use crate::ball::Error;

impl ComplexBall {
    /// Ascending ζ(k₁,…,kᵣ) = Σ_{0<n₁<…<nᵣ} ∏ nⱼ^(−kⱼ), as in `symrs-string`.
    /// All indices must be positive, with the last ≥ 2. The empty index is one.
    pub fn multiple_zeta(indices: &[u32], precision: BinaryPrecision) -> Result<Self> {
        validate(indices)?;
        match indices {
            [] => return Ok(Self::one(precision)),
            [.., 1] => {
                return Err(Error::Domain(
                    "ascending multiple zeta requires last index ≥ 2",
                ));
            }
            &[k] => {
                return RealBall::from_integer(k, precision)
                    .zeta()
                    .map(Self::from_real);
            }
            _ => {}
        }
        let bits = precision
            .bits()
            .checked_add(GUARD_BITS)
            .ok_or(Error::Limit("multiple zeta grid"))?;
        // The all-minimal sum ζ(1,…,1,2)=ζ(r+1)<2 by duality. Every
        // index after the first has nⱼ ≥ 2, so a large exponent bounds the
        // whole sum. At n₁=1 shortening k₁ is exact, elsewhere it costs ≤ 1 ulp.
        if indices[1..].iter().any(|&k| k >= bits) {
            return Ok(Self::from_real(RealBall::ordered_bounds(
                BigRational::zero(),
                unit(precision),
                precision,
            )));
        }
        let scale = Scale::new(bits);
        let mut word = integral_word(indices, bits)?;
        // Split the iterated integral at 1/2. Reflecting the second path
        // by t ↦ 1-t reverses its word and interchanges dt/t and dt/(1-t).
        let left = half_periods(&word, &scale)?;
        word.reverse();
        for bit in &mut word {
            *bit = !*bit;
        }
        let right = half_periods(&word, &scale)?;
        let mut sum = Dyadic::point(BigInt::zero());
        for (a, b) in left.iter().zip(right.iter().rev()) {
            symrs_core::check_cancelled()?;
            sum = sum.add(scale.mul_nonnegative(a, b));
        }
        if indices[0] > bits {
            sum.lo -= 4;
        }
        RealBall::from_dyadic(&scale, sum, precision).map(Self::from_real)
    }

    /// Σ_{0<n₁<…<nᵣ} z^nᵣ ∏ nⱼ^(−kⱼ), with positive ascending indices.
    /// Supports the open unit disk and convergent values at z = 1.
    pub fn multiple_polylog(&self, indices: &[u32]) -> Result<Self> {
        validate(indices)?;
        let p = self.precision();
        if indices.is_empty() {
            return Ok(Self::one(p));
        }
        if self.is_zero() {
            return Ok(self.clone());
        }
        if self == &Self::one(p) {
            return Self::multiple_zeta(indices, p);
        }
        let work = working_precision(p, 0, &BigRational::one());
        let scale = Scale::new(work.bits());
        let mut partials = prefix_storage(indices.len())?;
        partials[0] = scale.one();
        let value = self.lifted(work).disk_series(0, self.is_real(), |n| {
            // Descend so each prefix still stops strictly before n.
            for (j, &weight) in indices.iter().enumerate().rev() {
                symrs_core::check_cancelled()?;
                let a = divide_power(&partials[j], n, weight);
                if j + 1 == indices.len() {
                    partials[j + 1] = a;
                } else {
                    partials[j + 1].lo += a.lo;
                    partials[j + 1].hi += a.hi;
                }
            }
            RealBall::from_dyadic(&scale, partials[indices.len()].clone(), work)
                .map(Self::from_real)
        })?;
        Ok(value.rounded(p))
    }
}

fn validate(indices: &[u32]) -> Result<()> {
    symrs_core::check_cancelled()?;
    if indices.contains(&0) {
        return Err(Error::Domain(
            "multiple polylogarithm indices must be positive",
        ));
    }
    Ok(())
}

fn divide_power(value: &Dyadic, n: usize, k: u32) -> Dyadic {
    if n == 1 || value.hi.is_zero() {
        return value.clone();
    }
    if u64::from(k) >= value.hi.bits() {
        return Dyadic {
            lo: BigInt::zero(),
            hi: BigInt::one(),
        };
    }
    let denominator = BigInt::from(n).pow(k);
    Dyadic {
        lo: &value.lo / &denominator,
        hi: div_ceil(&value.hi, &denominator),
    }
}

fn integral_word(indices: &[u32], first_bound: u32) -> Result<Vec<bool>> {
    let mut word = Vec::new();
    for (i, &k) in indices.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let count = if i == 0 { k.min(first_bound) } else { k } as usize;
        word.try_reserve(count)
            .map_err(|_| Error::Limit("multiple zeta word"))?;
        word.push(true);
        word.extend(std::iter::repeat_n(false, count - 1));
    }
    Ok(word)
}

fn prefix_storage(len: usize) -> Result<Vec<Dyadic>> {
    let error = Error::Limit("multiple polylogarithm prefixes");
    let count = len.checked_add(1).ok_or_else(|| error.clone())?;
    let mut storage = Vec::new();
    storage.try_reserve_exact(count).map_err(|_| error)?;
    storage.resize(count, Dyadic::point(BigInt::zero()));
    Ok(storage)
}

// Compute every prefix at 1/2 in O(weight × bits) dyadic operations.
// At letter 0 divide the previous coefficient by n; at 1 divide the sum
// of all earlier coefficients by n. Inductively every coefficient lies in
// [0,1], so each omitted tail is at most 2^-bits, i.e. one grid unit.
fn half_periods(word: &[bool], scale: &Scale) -> Result<Vec<Dyadic>> {
    let mut sums = prefix_storage(word.len())?;
    let mut values = prefix_storage(word.len())?;
    sums[0] = scale.one();
    values[0] = scale.one();
    for n in 1..=scale.bits {
        symrs_core::check_cancelled()?;
        let mut previous = Dyadic::point(BigInt::zero());
        for (i, &one) in word.iter().enumerate() {
            let numerator = if one { &sums[i] } else { &previous };
            let coefficient = numerator.div_u32_nonnegative(n);
            sums[i].lo += previous.lo;
            sums[i].hi += previous.hi;
            let term = coefficient.clone().downshift(n);
            values[i + 1].lo += term.lo;
            values[i + 1].hi += term.hi;
            previous = coefficient;
        }
    }
    for value in &mut values[1..] {
        value.hi += 1;
    }
    Ok(values)
}
