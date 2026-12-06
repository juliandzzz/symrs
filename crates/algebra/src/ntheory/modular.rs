//! Modular arithmetic and unit-group algorithms over arbitrary-size integers.

use std::collections::{BTreeMap, HashMap};

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Signed, Zero};

use super::factor::{carmichael_lambda, factor_int, gcd_unsigned};
use super::primes::{is_prime, jacobi_unsigned};

/// Returns the inverse of `value` in `[0, modulus)`, or `None` if the modulus
/// is not positive or the value is not a unit. Modulo 1 the inverse is 0.
#[must_use]
pub fn mod_inverse(value: &BigInt, modulus: &BigInt) -> Option<BigInt> {
    if !modulus.is_positive() {
        return None;
    }
    // num-bigint can return 1 for a negative input modulo 1.
    if modulus.is_one() {
        return Some(BigInt::ZERO);
    }
    value.modinv(modulus)
}

/// Solves `(residue, modulus)` congruences with positive moduli, which need
/// not be coprime. Returns `(residue, lcm)` with `0 <= residue < lcm`, or
/// `None` for an invalid modulus or incompatible congruences.
/// The empty system returns `(0, 1)`.
#[must_use]
pub fn crt(congruences: &[(BigInt, BigInt)]) -> Option<(BigInt, BigInt)> {
    let mut solution = (BigUint::ZERO, BigUint::ONE);
    for (residue, modulus) in congruences {
        if !modulus.is_positive() {
            return None;
        }
        let modulus = modulus.magnitude();
        let next = signed_residue(residue, modulus);
        let common = gcd_unsigned(modulus.clone(), &solution.1);
        let difference = residue_difference(&next, &(&solution.0 % modulus), modulus);
        if !(&difference % &common).is_zero() {
            return None;
        }
        let new_factor = modulus / &common;
        let step = crt_multiplier(&(&solution.1 / &common), &new_factor, difference / common);
        solution.0 += &solution.1 * step;
        solution.1 *= new_factor;
    }
    Some((solution.0.into(), solution.1.into()))
}

/// Returns the Legendre symbol `(value/prime)` in `{-1, 0, 1}`.
/// Returns `None` unless `prime` is an odd prime.
/// For moduli larger than `u64::MAX`, primality is checked by Baillie–PSW
/// (see [`is_prime`]).
#[must_use]
pub fn legendre_symbol(value: &BigInt, prime: &BigUint) -> Option<i8> {
    (prime.bit(0) && is_prime(prime))
        .then(|| jacobi_unsigned(signed_residue(value, prime), prime.clone()))
}

/// Returns the Jacobi symbol `(value/modulus)` in `{-1, 0, 1}`.
/// Returns `None` unless the modulus is positive and odd.
#[must_use]
pub fn jacobi_symbol(value: &BigInt, modulus: &BigUint) -> Option<i8> {
    modulus
        .bit(0)
        .then(|| jacobi_unsigned(signed_residue(value, modulus), modulus.clone()))
}

/// Returns the Kronecker symbol `(value/modulus)` in `{-1, 0, 1}` for any
/// integers. At modulus 0 it is 1 for `value = ±1` and 0 otherwise.
#[must_use]
pub fn kronecker_symbol(value: &BigInt, modulus: &BigInt) -> i8 {
    let Some(twos) = modulus.trailing_zeros() else {
        return i8::from(value.magnitude().is_one());
    };
    if twos != 0 && !value.bit(0) {
        return 0;
    }
    let odd = modulus.magnitude() >> twos;
    let symbol = jacobi_unsigned(signed_residue(value, &odd), odd);
    let negative_sign_factor = modulus.is_negative() && value.is_negative();
    let negative_two_factor = twos % 2 != 0 && (value.bit(1) ^ value.bit(2));
    if negative_sign_factor ^ negative_two_factor {
        -symbol
    } else {
        symbol
    }
}

/// Returns one deterministic square root of `value` modulo a positive
/// `modulus`, including for nonunits. The result lies in `[0, floor(modulus/2)]`
/// but need not be the smallest of all roots. Returns `None` for modulus 0 or
/// if the congruence has no root.
/// Factorization uses the primality test documented in [`factor_int`].
#[must_use]
pub fn sqrt_mod(value: &BigUint, modulus: &BigUint) -> Option<BigUint> {
    if modulus.is_zero() {
        return None;
    }
    let value = value % modulus;
    if value.is_zero() {
        return Some(value);
    }
    let mut solution = (BigUint::ZERO, BigUint::ONE);
    for (prime, exponent) in factor_int(modulus) {
        let power = prime.pow(exponent);
        let root = sqrt_prime_power(&value % &power, &prime, exponent)?;
        merge_coprime(&mut solution, &root, &power);
    }
    let root = solution.0;
    Some((modulus - &root).min(root))
}

/// Returns the least positive primitive root for a modulus greater than 1.
/// Such a root exists exactly for 2, 4, and odd prime powers or twice an odd
/// prime power. Returns `None` outside these cases.
/// Factorization uses the primality test documented in [`factor_int`].
#[must_use]
pub fn primitive_root(modulus: &BigUint) -> Option<BigUint> {
    if modulus <= &BigUint::ONE {
        return None;
    }
    let even = !modulus.bit(0);
    let two = BigUint::from(2u32);
    if even {
        if modulus == &two {
            return Some(BigUint::ONE);
        }
        if modulus == &BigUint::from(4u32) {
            return Some(BigUint::from(3u32));
        }
        if !modulus.bit(1) {
            return None;
        }
    }
    let odd_part = modulus >> u8::from(even);
    let factors = factor_int(&odd_part);
    if factors.len() != 1 {
        return None;
    }
    let prime = factors.into_keys().next().expect("one odd prime factor");
    let order = odd_part / &prime * (&prime - 1u32);
    let tests: Vec<_> = factor_int(&order).into_keys().map(|p| &order / p).collect();
    let mut candidate = if even { BigUint::from(3u32) } else { two };
    let step = 1u32 + u32::from(even);
    loop {
        if !(&candidate % &prime).is_zero()
            && tests
                .iter()
                .all(|test| !candidate.modpow(test, modulus).is_one())
        {
            return Some(candidate);
        }
        candidate += step;
    }
}

/// Returns the least `k >= 0` such that `base^k = target (mod modulus)`.
/// Returns `None` if the modulus is at most 1 or the congruence has no solution.
/// For a nonunit base, common factors are removed before solving in a unit group.
/// Uses Pohlig–Hellman with an order-`q` baby-step giant-step table of
/// `O(sqrt(q))` entries for each prime divisor `q` of the base order.
/// Factorization uses the primality test documented in [`factor_int`].
#[must_use]
pub fn discrete_log(target: &BigUint, base: &BigUint, modulus: &BigUint) -> Option<BigUint> {
    if modulus <= &BigUint::ONE {
        return None;
    }
    let mut modulus = modulus.clone();
    let base = base % &modulus;
    let mut target = target % &modulus;
    let mut multiplier = BigUint::ONE;
    let mut exponent = BigUint::ZERO;
    loop {
        // The reduced equation is multiplier * base^remaining = target (mod modulus).
        if target == multiplier {
            return Some(exponent);
        }
        let common = gcd_unsigned(base.clone(), &modulus);
        if common.is_one() {
            break;
        }
        if !(&target % &common).is_zero() {
            return None;
        }
        target /= &common;
        modulus /= &common;
        multiplier = multiplier * (&base / common) % &modulus;
        exponent += 1_u32;
    }
    let target = target * multiplier.modinv(&modulus)? % &modulus;
    discrete_log_unit(&target, &(&base % &modulus), &modulus).map(|k| exponent + k)
}

fn discrete_log_unit(target: &BigUint, base: &BigUint, modulus: &BigUint) -> Option<BigUint> {
    let inverse = base.modinv(modulus).expect("common factors were removed");
    if base.is_one() {
        return None;
    }
    let (order, factors) = multiplicative_order(base, modulus);
    if !target.modpow(&order, modulus).is_one() {
        return None;
    }
    let mut solution = (BigUint::ZERO, BigUint::ONE);
    for (prime, exponent) in factors {
        let generator = base.modpow(&(&order / &prime), modulus);
        let log = PrimeOrderLog::new(&generator, &prime, modulus);
        let mut partial = BigUint::ZERO;
        let mut power = BigUint::ONE;
        let mut projection = order.clone();
        for _ in 0..exponent {
            projection /= &prime;
            let adjusted = (target * inverse.modpow(&partial, modulus)) % modulus;
            let digit = log.solve(adjusted.modpow(&projection, modulus))?;
            partial += &power * digit;
            power *= &prime;
        }
        merge_coprime(&mut solution, &partial, &power);
    }
    Some(solution.0)
}

fn signed_residue(value: &BigInt, modulus: &BigUint) -> BigUint {
    let remainder = value.magnitude() % modulus;
    if value.is_negative() && !remainder.is_zero() {
        modulus - remainder
    } else {
        remainder
    }
}

fn residue_difference(left: &BigUint, right: &BigUint, modulus: &BigUint) -> BigUint {
    if left < right {
        modulus - (right - left)
    } else {
        left - right
    }
}

fn crt_multiplier(left: &BigUint, right: &BigUint, difference: BigUint) -> BigUint {
    difference * left.modinv(right).expect("CRT cofactors are coprime") % right
}

fn merge_coprime(solution: &mut (BigUint, BigUint), residue: &BigUint, modulus: &BigUint) {
    let difference = residue_difference(residue, &(&solution.0 % modulus), modulus);
    solution.0 += &solution.1 * crt_multiplier(&solution.1, modulus, difference);
    solution.1 *= modulus;
}

fn sqrt_prime_power(mut value: BigUint, prime: &BigUint, exponent: u32) -> Option<BigUint> {
    if value.is_zero() {
        return Some(value);
    }
    let valuation = if prime.bit(0) {
        let mut valuation = 0;
        while (&value % prime).is_zero() {
            value /= prime;
            valuation += 1;
        }
        valuation
    } else {
        let twos = value.trailing_zeros().expect("nonzero residue");
        value >>= twos;
        u32::try_from(twos).expect("valuation is less than the prime power exponent")
    };
    if valuation % 2 != 0 {
        return None;
    }
    let precision = exponent - valuation;
    let root = if prime.bit(0) {
        let root = tonelli_shanks(&value % prime, prime)?;
        lift_odd_root(root, &value, prime, precision)
    } else {
        sqrt_odd_mod_power_of_two(&value, precision)?
    };
    Some(root * prime.pow(valuation / 2))
}

fn tonelli_shanks(value: BigUint, prime: &BigUint) -> Option<BigUint> {
    if jacobi_unsigned(value.clone(), prime.clone()) != 1 {
        return None;
    }
    let minus_one = prime - 1u32;
    let mut twos = minus_one.trailing_zeros().expect("odd prime exceeds 2");
    if twos == 1 {
        return Some(value.modpow(&((prime + 1u32) >> 2u8), prime));
    }
    let odd = minus_one >> twos;
    let mut nonresidue = BigUint::from(2u32);
    while jacobi_unsigned(nonresidue.clone(), prime.clone()) != -1 {
        nonresidue += 1u32;
    }
    let mut generator = nonresidue.modpow(&odd, prime);
    let mut remainder = value.modpow(&odd, prime);
    let mut root = value.modpow(&((&odd + 1u32) >> 1u8), prime);
    while !remainder.is_one() {
        let mut square = remainder.clone();
        let depth = (1..twos)
            .find(|_| {
                square = (&square * &square) % prime;
                square.is_one()
            })
            .expect("square has smaller order than the 2-Sylow generator");
        let correction = (depth + 1..twos).fold(generator, |x, _| (&x * &x) % prime);
        root = (root * &correction) % prime;
        generator = (&correction * &correction) % prime;
        remainder = (remainder * &generator) % prime;
        twos = depth;
    }
    Some(root)
}

fn lift_odd_root(mut root: BigUint, value: &BigUint, prime: &BigUint, exponent: u32) -> BigUint {
    if exponent == 1 {
        return root;
    }
    let derivative_inverse = (&root << 1u8)
        .modinv(prime)
        .expect("simple root modulo odd prime");
    let mut power = prime.clone();
    for _ in 1..exponent {
        let next = &power * prime;
        let error = residue_difference(&(value % &next), &((&root * &root) % &next), &next);
        let correction = (error / &power * &derivative_inverse) % prime;
        root += &power * correction;
        power = next;
    }
    root
}

fn sqrt_odd_mod_power_of_two(value: &BigUint, exponent: u32) -> Option<BigUint> {
    if (exponent >= 2 && value.bit(1)) || (exponent >= 3 && value.bit(2)) {
        return None;
    }
    let mut root = BigUint::ONE;
    for digit in (3..exponent).map(u64::from) {
        // For odd r and k >= 3, adding 2^(k-1) to r toggles bit k of r^2 only
        // among the low k+1 bits, unlike adding the full previous modulus.
        if (&root * &root).bit(digit) != value.bit(digit) {
            root.set_bit(digit - 1, true);
        }
    }
    Some(root)
}

fn multiplicative_order(base: &BigUint, modulus: &BigUint) -> (BigUint, BTreeMap<BigUint, u32>) {
    let mut order = carmichael_lambda(modulus);
    let mut factors = factor_int(&order);
    factors.retain(|prime, exponent| {
        while *exponent > 0 {
            let smaller = &order / prime;
            if !base.modpow(&smaller, modulus).is_one() {
                break;
            }
            order = smaller;
            *exponent -= 1;
        }
        *exponent > 0
    });
    (order, factors)
}

struct PrimeOrderLog<'a> {
    modulus: &'a BigUint,
    order: &'a BigUint,
    width: BigUint,
    giant_step: BigUint,
    baby_steps: HashMap<BigUint, BigUint>,
}

impl<'a> PrimeOrderLog<'a> {
    fn new(generator: &BigUint, order: &'a BigUint, modulus: &'a BigUint) -> Self {
        let width = (order - 1u32).sqrt() + 1u32;
        let mut baby_steps = HashMap::new();
        let mut value = BigUint::ONE;
        let mut exponent = BigUint::ZERO;
        while exponent < width {
            let next = (&value * generator) % modulus;
            baby_steps.insert(value, exponent.clone());
            value = next;
            exponent += 1u32;
        }
        let giant_step = value
            .modinv(modulus)
            .expect("giant-step multiplier is a unit");
        Self {
            modulus,
            order,
            width,
            giant_step,
            baby_steps,
        }
    }

    fn solve(&self, mut target: BigUint) -> Option<BigUint> {
        let mut exponent = BigUint::ZERO;
        while &exponent < self.order {
            if let Some(baby) = self.baby_steps.get(&target) {
                return Some(exponent + baby);
            }
            target = (target * &self.giant_step) % self.modulus;
            exponent += &self.width;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_is_signed_canonical_and_has_no_bit_cap() {
        let inv = |a, m| mod_inverse(&BigInt::from(a), &BigInt::from(m));
        assert_eq!(inv(-3, 11), Some(7.into()));
        assert_eq!(inv(-3, 1), Some(BigInt::ZERO));
        assert_eq!(inv(4, 6), None);
        assert_eq!(inv(1, 0), None);
        assert_eq!(inv(1, -3), None);
        let modulus = (BigInt::ONE << 9_000u32) + 1u32;
        assert_eq!(mod_inverse(&(-BigInt::ONE), &modulus), Some(modulus - 1u32));
    }

    #[test]
    fn crt_agrees_with_small_signed_brute_force() {
        assert_eq!(crt(&[]), Some((BigInt::ZERO, BigInt::ONE)));
        assert_eq!(crt(&[(3.into(), (-5).into())]), None);
        assert_eq!(crt(&[(3.into(), 0.into())]), None);
        for m in 1..=8 {
            for n in 1..=8 {
                let lcm = (m..=m * n).find(|x| x % m == 0 && x % n == 0).unwrap();
                for a in -3i32..=3 {
                    for b in -3i32..=3 {
                        let expected = (0..lcm)
                            .find(|&x| (x - a) % m == 0 && (x - b) % n == 0)
                            .map(|x| (x.into(), lcm.into()));
                        assert_eq!(crt(&[(a.into(), m.into()), (b.into(), n.into())]), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn quadratic_symbols_handle_signed_inputs_and_degenerate_moduli() {
        let legendre = |a, m: u32| legendre_symbol(&BigInt::from(a), &m.into());
        let jacobi = |a, m: u32| jacobi_symbol(&BigInt::from(a), &m.into());
        let kronecker = |a, m| kronecker_symbol(&BigInt::from(a), &BigInt::from(m));
        assert_eq!(legendre(-1, 7), Some(-1));
        assert_eq!(legendre(-1, 5), Some(1));
        assert_eq!(legendre(-14, 7), Some(0));
        assert_eq!(legendre(3, 1), None);
        assert_eq!(legendre(3, 2), None);
        assert_eq!(legendre(2, 9), None);
        assert_eq!(jacobi(2, 9), Some(1));
        assert_eq!(jacobi(-1, 15), Some(-1));
        assert_eq!(jacobi(3, 9), Some(0));
        assert_eq!(jacobi(0, 1), Some(1));
        assert_eq!(jacobi(1, 0), None);
        assert_eq!(jacobi(1, 8), None);
        assert_eq!(kronecker(-1, 0), 1);
        assert_eq!(kronecker(1, 0), 1);
        assert_eq!(kronecker(3, 0), 0);
        assert_eq!(kronecker(0, -1), 1);
        assert_eq!(kronecker(-3, -8), 1);
        assert_eq!(kronecker(3, 4), 1);
        assert_eq!(kronecker(3, 8), -1);
        assert_eq!(kronecker(6, -30), 0);
    }

    #[test]
    fn square_roots_agree_with_small_brute_force() {
        assert_eq!(sqrt_mod(&BigUint::ONE, &BigUint::ZERO), None);
        for m in 1u32..=150 {
            let modulus = BigUint::from(m);
            for a in 0..m {
                let root = sqrt_mod(&(a + m).into(), &modulus);
                let exists = (0..m).any(|x| x * x % m == a);
                assert_eq!(root.is_some(), exists, "a={a}, m={m}");
                if let Some(root) = root {
                    assert!(root <= BigUint::from(m / 2));
                    assert_eq!(&root * &root % &modulus, a.into());
                }
            }
        }
    }

    #[test]
    fn square_roots_lift_singular_mixed_prime_powers() {
        let modulus = (BigUint::ONE << 73u32) * BigUint::from(3u32).pow(23);
        let original = BigUint::from(6u32).pow(7) * BigUint::from(123_457u32);
        let value = &original * &original;
        let root = sqrt_mod(&value, &modulus).unwrap();
        assert_eq!(&root * &root % &modulus, &value % &modulus);
        assert!(sqrt_mod(&(value * 2u32), &modulus).is_none());
    }

    #[test]
    fn primitive_roots_and_discrete_logs_match_small_power_orbits() {
        assert_eq!(primitive_root(&BigUint::ZERO), None);
        assert_eq!(primitive_root(&BigUint::ONE), None);
        assert_eq!(
            discrete_log(&BigUint::ZERO, &BigUint::ONE, &BigUint::ONE),
            None
        );
        for m in 2u32..=28 {
            let unit = |x| (1..m).any(|y| x * y % m == 1);
            let unit_count = (1..m).filter(|&x| unit(x)).count();
            let modulus = BigUint::from(m);
            let mut first_generator = None;
            for base in 0..m {
                let mut exponents = vec![None; usize::try_from(m).unwrap()];
                let mut x = 1;
                let mut exponent = 0u32;
                while exponents[usize::try_from(x).unwrap()].is_none() {
                    exponents[usize::try_from(x).unwrap()] = Some(BigUint::from(exponent));
                    x = x * base % m;
                    exponent += 1;
                }
                if unit(base)
                    && usize::try_from(exponent).unwrap() == unit_count
                    && first_generator.is_none()
                {
                    first_generator = Some(BigUint::from(base));
                }
                for (target, expected) in exponents.into_iter().enumerate() {
                    assert_eq!(
                        discrete_log(
                            &(BigUint::from(target) + &modulus),
                            &(base + m).into(),
                            &modulus
                        ),
                        expected,
                        "target={target}, base={base}, m={m}",
                    );
                }
            }
            assert_eq!(primitive_root(&modulus), first_generator, "m={m}");
        }
    }

    #[test]
    fn discrete_log_recovers_many_digits_for_smooth_order() {
        let modulus = BigUint::from(65_537u32);
        let base = BigUint::from(3u32);
        let exponent = BigUint::from(48_372u32);
        let target = base.modpow(&exponent, &modulus);
        assert_eq!(primitive_root(&modulus), Some(base.clone()));
        assert_eq!(discrete_log(&target, &base, &modulus), Some(exponent));
    }

    #[test]
    fn square_root_and_discrete_log_accept_wide_moduli() {
        let prime = (BigUint::ONE << 64u32) + 13u32;
        let value = (BigUint::ONE << 63u32) - 199u32;
        let square = &value * &value % &prime;
        let root = sqrt_mod(&square, &prime).unwrap();
        assert_eq!(&root * &root % &prime, square);

        let modulus = BigUint::ONE << 72u32;
        let base = BigUint::from(5u32);
        let exponent = (BigUint::ONE << 67u32) + 213u32;
        let target = base.modpow(&exponent, &modulus);
        assert_eq!(discrete_log(&target, &base, &modulus), Some(exponent));
        assert_eq!(discrete_log(&(&modulus - 1u32), &base, &modulus), None);
    }
}
