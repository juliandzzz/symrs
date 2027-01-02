//! Dense polynomial arithmetic and square-free factorization over `Zp64`.

use num_bigint::BigUint;

use super::InternalFailure;
use crate::Zp64;
use crate::modular::ff_kernel::{
    FieldPolynomial, derivative, multiply_mod, pow_mod, remainder, splitmix64, subtract, trim,
    word_coefficients,
};
use crate::modular::half_gcd::{divide_remainder, gcd, multiply};

/// Returns `None` for a nonsquare-free image or an exhausted large-prime split.
pub(super) fn factor_squarefree(
    field: Zp64,
    polynomial: FieldPolynomial,
) -> Result<Option<Vec<FieldPolynomial>>, InternalFailure> {
    debug_assert_eq!(polynomial.last(), Some(&1));
    if gcd(field, &polynomial, &derivative(field, &polynomial))?.len() != 1 {
        return Ok(None);
    }

    let mut factors = Vec::new();
    let mut remaining = polynomial.clone();
    let x = [0, 1];
    let mut frobenius = x.to_vec();
    let mut frobenius_powers = Vec::new();
    let mut degree = 1;
    while degree <= (remaining.len() - 1) / 2 {
        symrs_core::check_cancelled()?;
        // x^(p^d) - x selects the irreducibles of degree dividing d. Smaller
        // degrees have already been removed from remaining.
        frobenius = frobenius_mod(field, &frobenius, &remaining, &mut frobenius_powers)?;
        let block = gcd(field, &remaining, &subtract(field, &frobenius, &x))?;
        if block.len() > 1 {
            remaining = exact_quotient(field, remaining, &block)?;
            if !split_equal_degree(field, block, degree, &mut factors)? {
                return Ok(None);
            }
            frobenius = remainder(field, frobenius, &remaining)?;
            frobenius_powers.truncate(remaining.len() - 1);
            for power in &mut frobenius_powers {
                *power = remainder(field, std::mem::take(power), &remaining)?;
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
        .try_fold(vec![1], |product, factor| multiply(field, &product, factor))?;
    if product != polynomial {
        return Err(InternalFailure::Invariant(
            "finite-field factors failed exact product verification",
        ));
    }
    Ok(Some(factors))
}

fn frobenius_mod(
    field: Zp64,
    base: &[u64],
    modulus: &[u64],
    powers: &mut Vec<FieldPolynomial>,
) -> Result<FieldPolynomial, InternalFailure> {
    let p = field.characteristic();
    if powers.is_empty() {
        let power = pow_mod(field, base, modulus, std::iter::once(p))?;
        // In a small word-prime quotient, composing with x^p takes fewer
        // products than another binary power; subsequent calls reuse the powers.
        if base == [0, 1] && p <= u64::from(u32::MAX) && modulus.len() <= p.ilog2() as usize + 1 {
            powers.extend([vec![1], power.clone()]);
        }
        return Ok(power);
    }
    while powers.len() < base.len() {
        powers.push(multiply_mod(
            field,
            &powers[powers.len() - 1],
            &powers[1],
            modulus,
        )?);
    }
    let mut sum = vec![0; modulus.len() - 1];
    for (&coefficient, power) in base.iter().zip(powers.iter()).filter(|&(&a, _)| a != 0) {
        for (slot, &value) in sum.iter_mut().zip(power) {
            *slot += u128::from(coefficient * value);
        }
    }
    Ok(word_coefficients(sum, p)?)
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
        symrs_core::check_cancelled()?;
        if block.len() == degree + 1 {
            output.push(block);
            continue;
        }
        let sampled = match &exponent {
            Some(e) => cantor_zassenhaus_split(field, &block, e, &mut seed)?,
            None => None,
        };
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
) -> Result<Option<FieldPolynomial>, InternalFailure> {
    const SAMPLE_TRIALS: usize = 64;
    let mut candidate = vec![0; block.len() - 1];
    for _ in 0..SAMPLE_TRIALS {
        symrs_core::check_cancelled()?;
        candidate.fill_with(|| field.normalize(splitmix64(seed)));
        if let Some(factor) = split_by_quadratic_character(field, block, exponent, &candidate)? {
            return Ok(Some(factor));
        }
    }
    Ok(None)
}

fn split_by_quadratic_character(
    field: Zp64,
    block: &[u64],
    exponent: &BigUint,
    candidate: &[u64],
) -> Result<Option<FieldPolynomial>, InternalFailure> {
    let Some(last) = candidate.iter().rposition(|&a| a != 0) else {
        return Ok(None);
    };
    if last == 0 {
        return Ok(None);
    }
    let candidate = &candidate[..=last];
    let mut power = pow_mod(field, candidate, block, exponent.iter_u64_digits())?;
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
        symrs_core::check_cancelled()?;
        let mut power = vec![0; exponent + 1];
        power[exponent] = 1;
        let mut trace = power.clone();
        for _ in 1..degree {
            symrs_core::check_cancelled()?;
            power = pow_mod(field, &power, block, std::iter::once(p))?;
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
            symrs_core::check_cancelled()?;
            trace[0] = field.sub(constant, value);
            if let Some(factor) = proper_gcd(field, block, &trace)? {
                return Ok(Some(factor));
            }
        }
    }
    Err(InternalFailure::Invariant(
        "equal-degree factors did not separate under the trace basis",
    ))
}

fn proper_gcd(
    field: Zp64,
    block: &[u64],
    candidate: &[u64],
) -> Result<Option<FieldPolynomial>, InternalFailure> {
    if candidate.len() <= 1 {
        return Ok(None);
    }
    let factor = gcd(field, block, candidate)?;
    Ok((factor.len() > 1 && factor.len() < block.len()).then_some(factor))
}

fn exact_quotient(
    field: Zp64,
    dividend: FieldPolynomial,
    divisor: &[u64],
) -> Result<FieldPolynomial, InternalFailure> {
    let (quotient, remainder) = divide_remainder(field, dividend, divisor)?;
    if !remainder.is_empty() {
        return Err(InternalFailure::Invariant(
            "finite-field split did not divide its component",
        ));
    }
    Ok(quotient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::ff_kernel::{inverse_mod, square_mod};

    #[test]
    fn splits_mixed_degrees_including_an_equal_degree_binary_block() {
        let field = Zp64::new(2).unwrap();
        let expected = vec![
            vec![0, 1],
            vec![1, 1, 1],
            vec![1, 0, 1, 1],
            vec![1, 1, 0, 1],
        ];
        let polynomial = expected.iter().fold(vec![1], |product, factor| {
            multiply(field, &product, factor).unwrap()
        });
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
        let polynomial = multiply(field, &expected[0], &expected[1]).unwrap();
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
        let polynomial = multiply(field, &expected[0], &expected[1]).unwrap();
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
        let block = multiply(field, &left, &right).unwrap();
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
            let polynomial = expected.iter().fold(vec![1], |product, factor| {
                multiply(field, &product, factor).unwrap()
            });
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
            pow_mod(field, &[0, 1], &modulus, exponent.iter_u64_digits()).unwrap(),
            [0, 0, 0, 0, 0, 0, 1]
        );
    }

    #[test]
    fn word_path_accumulates_more_than_one_word_before_reduction() {
        let field = Zp64::new(4_294_967_291).unwrap();
        let base = [field.neg(1); 8];
        let modulus = [field.neg(1), 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(
            multiply(field, &base, &base).unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1]
        );
        // All 64 pair products equal 1, with eight in each degree modulo x^8 - 1.
        assert_eq!(multiply_mod(field, &base, &base, &modulus).unwrap(), [8; 8]);
        assert_eq!(square_mod(field, &base, &modulus).unwrap(), [8; 8]);
    }

    #[test]
    fn agrees_with_berlekamp_on_exhaustive_small_field_inputs() {
        use crate::finite_field_factorization;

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
                    let expected =
                        finite_field_factorization::factor_squarefree(&polynomial, field).unwrap();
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
        let inverse = inverse_mod(field, &value, &modulus)
            .unwrap()
            .expect("coprime");
        assert_eq!(
            multiply_mod(field, &value, &inverse, &modulus).unwrap(),
            [1]
        );
        assert_eq!(
            multiply(field, &value, &value).unwrap(),
            [1, field.neg(2), 1]
        );
    }
}
