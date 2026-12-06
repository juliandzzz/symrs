//! Dense polynomial arithmetic and square-free factorization over `Zp64`.

use num_bigint::{BigInt, BigUint};

use super::InternalFailure;
use crate::Zp64;

pub(super) type FieldPolynomial = Vec<u64>;

/// Returns `None` for a nonsquare-free image or an exhausted large-prime split.
pub(super) fn factor_squarefree(
    field: Zp64,
    polynomial: FieldPolynomial,
) -> Result<Option<Vec<FieldPolynomial>>, InternalFailure> {
    debug_assert_eq!(polynomial.last(), Some(&1));
    if gcd(field, &polynomial, &derivative(field, &polynomial)).len() != 1 {
        return Ok(None);
    }

    let mut factors = Vec::new();
    let mut remaining = polynomial.clone();
    let x = [0, 1];
    let mut frobenius = x.to_vec();
    let mut frobenius_powers = Vec::new();
    let mut degree = 1;
    while degree <= (remaining.len() - 1) / 2 {
        // x^(p^d) - x selects the irreducibles of degree dividing d. Smaller
        // degrees have already been removed from remaining.
        frobenius = frobenius_mod(field, &frobenius, &remaining, &mut frobenius_powers);
        let block = gcd(field, &remaining, &subtract(field, &frobenius, &x));
        if block.len() > 1 {
            remaining = exact_quotient(field, remaining, &block)?;
            if !split_equal_degree(field, block, degree, &mut factors)? {
                return Ok(None);
            }
            frobenius = remainder(field, frobenius, &remaining);
            frobenius_powers.truncate(remaining.len() - 1);
            for power in &mut frobenius_powers {
                *power = remainder(field, std::mem::take(power), &remaining);
            }
        }
        degree += 1;
    }
    if remaining.len() > 1 {
        factors.push(remaining);
    }
    factors.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let product = factors
        .iter()
        .fold(vec![1], |product, factor| multiply(field, &product, factor));
    if product != polynomial {
        return Err(InternalFailure::Invariant(
            "finite-field factors failed exact product verification",
        ));
    }
    Ok(Some(factors))
}

pub(super) fn from_integers(field: Zp64, polynomial: &[BigInt]) -> FieldPolynomial {
    let mut result = polynomial
        .iter()
        .map(|value| field.reduce_bigint(value))
        .collect();
    trim(&mut result);
    result
}

pub(super) fn trim(polynomial: &mut FieldPolynomial) {
    while polynomial.last() == Some(&0) {
        polynomial.pop();
    }
}

pub(super) fn gcd(field: Zp64, left: &[u64], right: &[u64]) -> FieldPolynomial {
    let (mut a, mut b) = (left.to_vec(), right.to_vec());
    while !b.is_empty() {
        if b.len() == 1 {
            b[0] = 1;
            return b;
        }
        reduce(field, &mut a, &b, |_, _| {});
        std::mem::swap(&mut a, &mut b);
    }
    if let Some(&leading) = a.last() {
        let inverse = inverse_nonzero(field, leading);
        for coefficient in &mut a {
            *coefficient = field.mul(*coefficient, inverse);
        }
    }
    a
}

pub(super) fn inverse_mod(
    field: Zp64,
    polynomial: &[u64],
    modulus: &[u64],
) -> Option<FieldPolynomial> {
    let mut a = modulus.to_vec();
    let mut b = remainder(field, polynomial.to_vec(), modulus);
    let (mut previous, mut current) = (Vec::new(), vec![1]);
    while b.len() > 1 {
        let quotient = divide(field, &mut a, &b);
        std::mem::swap(&mut a, &mut b);
        let next = subtract(field, &previous, &multiply(field, &quotient, &current));
        (previous, current) = (current, next);
    }
    let inverse = field.inv(*b.first()?)?;
    for coefficient in &mut current {
        *coefficient = field.mul(*coefficient, inverse);
    }
    Some(remainder(field, current, modulus))
}

fn multiply_mod(field: Zp64, left: &[u64], right: &[u64], modulus: &[u64]) -> FieldPolynomial {
    let p = field.characteristic();
    if p <= u64::from(u32::MAX) {
        word_remainder(word_product(left, right), modulus, p)
    } else {
        remainder(field, multiply(field, left, right), modulus)
    }
}

pub(super) fn multiply(field: Zp64, left: &[u64], right: &[u64]) -> FieldPolynomial {
    let p = field.characteristic();
    if p <= u64::from(u32::MAX) {
        return word_coefficients(word_product(left, right), p);
    }
    if left.is_empty() || right.is_empty() {
        return Vec::new();
    }
    let mut product = vec![0; left.len() + right.len() - 1];
    for (offset, &a) in left.iter().enumerate().filter(|&(_, a)| *a != 0) {
        for (slot, &b) in product[offset..].iter_mut().zip(right) {
            *slot = field.add(*slot, field.mul(a, b));
        }
    }
    product
}
fn frobenius_mod(
    field: Zp64,
    base: &[u64],
    modulus: &[u64],
    powers: &mut Vec<FieldPolynomial>,
) -> FieldPolynomial {
    let p = field.characteristic();
    if powers.is_empty() {
        let power = pow_mod(field, base, modulus, std::iter::once(p));
        // In a small word-prime quotient, composing with x^p takes fewer
        // products than another binary power; subsequent calls reuse the powers.
        if base == [0, 1] && p <= u64::from(u32::MAX) && modulus.len() <= p.ilog2() as usize + 1 {
            powers.extend([vec![1], power.clone()]);
        }
        return power;
    }
    while powers.len() < base.len() {
        powers.push(multiply_mod(
            field,
            &powers[powers.len() - 1],
            &powers[1],
            modulus,
        ));
    }
    let mut sum = vec![0; modulus.len() - 1];
    for (&coefficient, power) in base.iter().zip(powers.iter()).filter(|&(&a, _)| a != 0) {
        for (slot, &value) in sum.iter_mut().zip(power) {
            *slot += u128::from(coefficient * value);
        }
    }
    let mut power = word_coefficients(sum, p);
    trim(&mut power);
    power
}

fn split_equal_degree(
    field: Zp64,
    block: FieldPolynomial,
    degree: usize,
    output: &mut Vec<FieldPolynomial>,
) -> Result<bool, InternalFailure> {
    if block.len() == degree + 1 {
        output.push(block);
        return Ok(true);
    }

    let p = field.characteristic();
    let exponent = (p != 2).then(|| (num_traits::pow(BigUint::from(p), degree) - 1_u32) >> 1_usize);
    let mut seed = 0;
    let mut pending = vec![block];
    while let Some(block) = pending.pop() {
        if block.len() == degree + 1 {
            output.push(block);
            continue;
        }
        let sampled = exponent
            .as_ref()
            .and_then(|e| cantor_zassenhaus_split(field, &block, e, &mut seed));
        let factor = match sampled {
            Some(factor) => Some(factor),
            None => trace_basis_split(field, &block, degree)?,
        };
        let Some(factor) = factor else {
            return Ok(false);
        };
        pending.push(exact_quotient(field, block, &factor)?);
        pending.push(factor);
    }
    Ok(true)
}

fn cantor_zassenhaus_split(
    field: Zp64,
    block: &[u64],
    exponent: &BigUint,
    seed: &mut u64,
) -> Option<FieldPolynomial> {
    const SAMPLE_TRIALS: usize = 64;
    let mut candidate = vec![0; block.len() - 1];
    for _ in 0..SAMPLE_TRIALS {
        candidate.fill_with(|| field.normalize(splitmix64(seed)));
        if let Some(factor) = split_by_quadratic_character(field, block, exponent, &candidate) {
            return Some(factor);
        }
    }
    None
}

fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *seed;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn split_by_quadratic_character(
    field: Zp64,
    block: &[u64],
    exponent: &BigUint,
    candidate: &[u64],
) -> Option<FieldPolynomial> {
    let last = candidate.iter().rposition(|&a| a != 0)?;
    if last == 0 {
        return None;
    }
    let candidate = &candidate[..=last];
    let mut power = pow_mod(field, candidate, block, exponent.iter_u64_digits());
    // A nonzero residue cannot become zero modulo a square-free block.
    power[0] = field.sub(power[0], 1);
    trim(&mut power);
    proper_gcd(field, block, &power)
}

fn trace_basis_split(
    field: Zp64,
    block: &[u64],
    degree: usize,
) -> Result<Option<FieldPolynomial>, InternalFailure> {
    const MAX_TRACE_PRIME: u64 = 251;
    let p = field.characteristic();
    if p > MAX_TRACE_PRIME {
        return Ok(None);
    }
    // The trace to F_p is surjective in each CRT component, so the traces
    // of the monomial basis distinguish every pair. The constant never splits.
    let shifts = if p == 2 { 1 } else { p };
    for exponent in 1..block.len() - 1 {
        let mut power = vec![0; exponent + 1];
        power[exponent] = 1;
        let mut trace = power.clone();
        for _ in 1..degree {
            power = pow_mod(field, &power, block, std::iter::once(p));
            trace.resize(trace.len().max(power.len()), 0);
            for (slot, &coefficient) in trace.iter_mut().zip(&power) {
                *slot = field.add(*slot, coefficient);
            }
        }
        trim(&mut trace);
        if trace.len() <= 1 {
            continue;
        }
        let constant = trace[0];
        for value in 0..shifts {
            trace[0] = field.sub(constant, value);
            if let Some(factor) = proper_gcd(field, block, &trace) {
                return Ok(Some(factor));
            }
        }
    }
    Err(InternalFailure::Invariant(
        "equal-degree factors did not separate under the trace basis",
    ))
}

fn proper_gcd(field: Zp64, block: &[u64], candidate: &[u64]) -> Option<FieldPolynomial> {
    if candidate.len() <= 1 {
        return None;
    }
    let factor = gcd(field, block, candidate);
    (factor.len() > 1 && factor.len() < block.len()).then_some(factor)
}

fn pow_mod(
    field: Zp64,
    base: &[u64],
    modulus: &[u64],
    mut exponent: impl DoubleEndedIterator<Item = u64>,
) -> FieldPolynomial {
    // Skip the leading 1 and seed the ladder with base, not the identity.
    let high = exponent.next_back().expect("positive polynomial exponent");
    let mut bits = std::iter::once((high, high.ilog2()))
        .chain(exponent.rev().map(|word| (word, u64::BITS)))
        .flat_map(|(word, width)| (0..width).rev().map(move |bit| word >> bit & 1 != 0));
    let step = |power: &[u64], multiply| {
        let square = square_mod(field, power, modulus);
        if multiply {
            multiply_mod(field, &square, base, modulus)
        } else {
            square
        }
    };
    let Some(bit) = bits.next() else {
        return base.to_vec();
    };
    bits.fold(step(base, bit), |power, bit| step(&power, bit))
}

fn word_product(left: &[u64], right: &[u64]) -> Vec<u128> {
    if left.is_empty() || right.is_empty() {
        return Vec::new();
    }
    // Each product fits u64; a coefficient sums at most one term per input coefficient.
    let mut product = vec![0; left.len() + right.len() - 1];
    for (offset, &a) in left.iter().enumerate().filter(|&(_, a)| *a != 0) {
        for (slot, &b) in product[offset..].iter_mut().zip(right) {
            *slot += u128::from(a * b);
        }
    }
    product
}

fn word_square(base: &[u64]) -> Vec<u128> {
    let Some((_, tail)) = base.split_first() else {
        return Vec::new();
    };
    let mut square = vec![0; base.len() + tail.len()];
    for (index, &a) in base.iter().enumerate().filter(|&(_, a)| *a != 0) {
        let diagonal = 2 * index;
        square[diagonal] += u128::from(a * a);
        for (slot, &b) in square[diagonal + 1..].iter_mut().zip(&base[index + 1..]) {
            *slot += u128::from(a * b) << 1;
        }
    }
    square
}

fn word_remainder(mut dividend: Vec<u128>, modulus: &[u64], p: u64) -> FieldPolynomial {
    let lower = &modulus[..modulus.len() - 1];
    while dividend.len() >= modulus.len() {
        // The divisor is monic. Finalize only its leading cancellation; each
        // lower coefficient accumulates at most one word product per cancelled term.
        let leading = (dividend.pop().unwrap() % u128::from(p)) as u64;
        if leading != 0 {
            let scale = p - leading;
            let offset = dividend.len() - lower.len();
            for (slot, &coefficient) in dividend[offset..].iter_mut().zip(lower) {
                *slot += u128::from(scale * coefficient);
            }
        }
    }
    let mut result = word_coefficients(dividend, p);
    trim(&mut result);
    result
}

fn word_coefficients(accumulated: Vec<u128>, p: u64) -> FieldPolynomial {
    let p = u128::from(p);
    accumulated
        .into_iter()
        .map(|value| (value % p) as u64)
        .collect()
}

fn square_mod(field: Zp64, base: &[u64], modulus: &[u64]) -> FieldPolynomial {
    let p = field.characteristic();
    if p != 2 && p <= u64::from(u32::MAX) {
        return word_remainder(word_square(base), modulus, p);
    }
    let Some((_, tail)) = base.split_first() else {
        return Vec::new();
    };
    let mut square = vec![0; base.len() + tail.len()];
    if p == 2 {
        for (slot, &coefficient) in square.iter_mut().step_by(2).zip(base) {
            *slot = coefficient;
        }
    } else {
        for (index, &a) in base.iter().enumerate().filter(|&(_, a)| *a != 0) {
            let diagonal = 2 * index;
            square[diagonal] = field.add(square[diagonal], field.mul(a, a));
            let doubled = field.add(a, a);
            for (slot, &b) in square[diagonal + 1..].iter_mut().zip(&base[index + 1..]) {
                *slot = field.add(*slot, field.mul(doubled, b));
            }
        }
    }
    remainder(field, square, modulus)
}

fn subtract(field: Zp64, left: &[u64], right: &[u64]) -> FieldPolynomial {
    let mut result = vec![0; left.len().max(right.len())];
    result[..left.len()].copy_from_slice(left);
    for (slot, &coefficient) in result.iter_mut().zip(right) {
        *slot = field.sub(*slot, coefficient);
    }
    trim(&mut result);
    result
}

fn derivative(field: Zp64, polynomial: &[u64]) -> FieldPolynomial {
    let mut result = polynomial
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, &coefficient)| field.mul(field.normalize(power as u64), coefficient))
        .collect();
    trim(&mut result);
    result
}

fn exact_quotient(
    field: Zp64,
    mut dividend: FieldPolynomial,
    divisor: &[u64],
) -> Result<FieldPolynomial, InternalFailure> {
    let quotient = divide(field, &mut dividend, divisor);
    if !dividend.is_empty() {
        return Err(InternalFailure::Invariant(
            "finite-field split did not divide its component",
        ));
    }
    Ok(quotient)
}

fn divide(field: Zp64, dividend: &mut FieldPolynomial, divisor: &[u64]) -> FieldPolynomial {
    let mut quotient = vec![0; (dividend.len() + 1).saturating_sub(divisor.len())];
    reduce(field, dividend, divisor, |index, coefficient| {
        quotient[index] = coefficient;
    });
    quotient
}

fn remainder(field: Zp64, mut dividend: FieldPolynomial, divisor: &[u64]) -> FieldPolynomial {
    reduce(field, &mut dividend, divisor, |_, _| {});
    dividend
}

fn reduce(
    field: Zp64,
    dividend: &mut FieldPolynomial,
    divisor: &[u64],
    mut record: impl FnMut(usize, u64),
) {
    let (&leading, lower) = divisor.split_last().expect("nonempty field divisor");
    let inverse = inverse_nonzero(field, leading);
    while dividend.len() >= divisor.len() {
        let offset = dividend.len() - divisor.len();
        let scale = field.mul(dividend.pop().expect("nonempty dividend"), inverse);
        record(offset, scale);
        for (slot, &coefficient) in dividend[offset..].iter_mut().zip(lower) {
            *slot = field.sub(*slot, field.mul(scale, coefficient));
        }
        trim(dividend);
    }
}

fn inverse_nonzero(field: Zp64, value: u64) -> u64 {
    if value == 1 {
        1
    } else {
        field.inv(value).expect("nonzero field divisor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_mixed_degrees_including_an_equal_degree_binary_block() {
        let field = Zp64::new(2).unwrap();
        let expected = vec![
            vec![0, 1],
            vec![1, 1, 1],
            vec![1, 0, 1, 1],
            vec![1, 1, 0, 1],
        ];
        let polynomial = expected
            .iter()
            .fold(vec![1], |product, factor| multiply(field, &product, factor));
        assert_eq!(
            factor_squarefree(field, polynomial).unwrap().unwrap(),
            expected
        );
        assert!(factor_squarefree(field, vec![1, 0, 1]).unwrap().is_none());
    }

    #[test]
    fn separates_two_equal_degree_factors_in_odd_characteristic() {
        let field = Zp64::new(3).unwrap();
        let expected = vec![vec![1, 0, 1], vec![2, 1, 1]];
        let polynomial = multiply(field, &expected[0], &expected[1]);
        assert_eq!(
            factor_squarefree(field, polynomial).unwrap().unwrap(),
            expected
        );
    }

    #[test]
    fn binary_trace_separates_quartics_with_the_same_root_trace() {
        let field = Zp64::new(2).unwrap();
        // Both irreducibles have trace 1 on x, so that monomial cannot split them.
        let expected = vec![vec![1, 0, 0, 1, 1], vec![1, 1, 1, 1, 1]];
        let polynomial = multiply(field, &expected[0], &expected[1]);
        assert_eq!(
            factor_squarefree(field, polynomial).unwrap().unwrap(),
            expected
        );
    }

    #[test]
    fn trace_basis_completes_small_odd_splits_past_equal_root_traces() {
        let field = Zp64::new(3).unwrap();
        // x^3 - x vanishes on F_3, so both cubics are irreducible. Their
        // x^2 coefficients vanish, giving trace zero for x on both.
        let left = vec![1, 2, 0, 1];
        let right = vec![2, 2, 0, 1];
        let block = multiply(field, &left, &right);
        let factor = trace_basis_split(field, &block, 3).unwrap().unwrap();
        assert!(factor == left || factor == right);
    }

    #[test]
    fn trace_fallback_is_bounded_to_small_primes() {
        let small = Zp64::new(251).unwrap();
        let large = Zp64::new(257).unwrap();
        assert_eq!(
            trace_basis_split(small, &[0, small.neg(1), 1], 1).unwrap(),
            Some(vec![0, 1])
        );
        assert!(
            trace_basis_split(large, &[0, large.neg(1), 1], 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn splits_equal_degree_quadratics_at_word_and_full_width_primes() {
        for prime in [1_073_741_789, 18_446_744_073_709_551_557] {
            let field = Zp64::new(prime).unwrap();
            // Since p = 5 mod 8, 2 is a nonsquare and each (x - k)^2 - 2 is irreducible.
            let expected = vec![
                vec![0, 1],
                vec![2, field.neg(4), 1],
                vec![field.neg(2), 0, 1],
                vec![field.neg(1), field.neg(2), 1],
            ];
            let polynomial = expected
                .iter()
                .fold(vec![1], |product, factor| multiply(field, &product, factor));
            for _ in 0..2 {
                let actual = factor_squarefree(field, polynomial.clone())
                    .unwrap()
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn modular_exponentiation_preserves_zero_words_in_the_exponent() {
        let field = Zp64::new(5).unwrap();
        let modulus = [4, 0, 0, 0, 0, 0, 0, 1];
        let exponent = (BigUint::from(1_u32) << 128_usize) + 2_u32;
        // In the quotient x^7 = 1 and (2^128 + 2) mod 7 = 6.
        assert_eq!(
            pow_mod(field, &[0, 1], &modulus, exponent.iter_u64_digits()),
            [0, 0, 0, 0, 0, 0, 1]
        );
    }

    #[test]
    fn word_path_accumulates_more_than_one_word_before_reduction() {
        let field = Zp64::new(4_294_967_291).unwrap();
        let base = [field.neg(1); 8];
        let modulus = [field.neg(1), 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(
            multiply(field, &base, &base),
            [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1]
        );
        // All 64 pair products equal 1, with eight in each degree modulo x^8 - 1.
        assert_eq!(multiply_mod(field, &base, &base, &modulus), [8; 8]);
        assert_eq!(square_mod(field, &base, &modulus), [8; 8]);
    }

    #[test]
    fn agrees_with_berlekamp_on_exhaustive_small_field_inputs() {
        use crate::modular::ff_kernel;

        for prime in [2_u64, 3] {
            let field = Zp64::new(prime).unwrap();
            for degree in 1..=5 {
                for mut digits in 0..prime.pow(degree) {
                    let mut polynomial = Vec::new();
                    for _ in 0..degree {
                        polynomial.push(digits % prime);
                        digits /= prime;
                    }
                    polynomial.push(1);
                    let expected = ff_kernel::factor_squarefree(&polynomial, prime).unwrap();
                    assert_eq!(
                        factor_squarefree(field, polynomial.clone()).unwrap(),
                        expected,
                        "p={prime}, coefficients={polynomial:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn field_products_and_bezout_inverse_work_above_i64_max() {
        let field = Zp64::new(18_446_744_073_709_551_557).unwrap();
        let minus_one = field.neg(1);
        let value = [minus_one, 1];
        let modulus = [1, minus_one, 1];
        let inverse = inverse_mod(field, &value, &modulus).expect("coprime");
        assert_eq!(multiply_mod(field, &value, &inverse, &modulus), [1]);
        assert_eq!(multiply(field, &value, &value), [1, field.neg(2), 1]);
    }
}
