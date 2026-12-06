use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::number_theory::integer_gcd;
use super::zp64::Zp64;

/// Combines `(residue, modulus)` pairs with positive pairwise coprime moduli.
/// Returns the canonical residue and the product modulus, or `None` for
/// invalid moduli. The empty system returns `(0, 1)`.
pub fn crt_bigint(congruences: &[(BigInt, BigInt)]) -> Option<(BigInt, BigInt)> {
    congruences.iter().try_fold(
        (BigInt::zero(), BigInt::one()),
        |(residue, modulus), (next_residue, next_modulus)| {
            crt_merge(&residue, &modulus, next_residue, next_modulus)
        },
    )
}

/// Merges two congruences with positive coprime moduli, producing the
/// canonical residue and the product modulus.
pub fn crt_merge(
    left_residue: &BigInt,
    left_modulus: &BigInt,
    right_residue: &BigInt,
    right_modulus: &BigInt,
) -> Option<(BigInt, BigInt)> {
    if !left_modulus.is_positive() || !right_modulus.is_positive() {
        return None;
    }
    let left = canonical_residue(left_residue, left_modulus);
    if right_modulus.is_one() {
        return Some((left, left_modulus.clone()));
    }
    let inverse = left_modulus.modinv(right_modulus)?;
    let multiplier = canonical_residue(&((right_residue - &left) * inverse), right_modulus);
    Some((
        left + left_modulus * multiplier,
        left_modulus * right_modulus,
    ))
}

/// Prepared CRT merge shared by coefficient lifts into the same prime image.
pub(crate) struct CrtPrimeStep<'a> {
    modulus: &'a BigInt,
    field: Zp64,
    inverse: u64,
}

impl<'a> CrtPrimeStep<'a> {
    pub(crate) fn new(modulus: &'a BigInt, field: Zp64) -> Option<Self> {
        if !modulus.is_positive() {
            return None;
        }
        let inverse = field.inv(field.reduce_bigint(modulus))?;
        Some(Self {
            modulus,
            field,
            inverse,
        })
    }

    /// Merges canonical residues modulo the old modulus and the field prime.
    pub(crate) fn merge(&self, residue: &BigInt, value: u64) -> BigInt {
        debug_assert!(!residue.is_negative() && residue < self.modulus);
        let old_value = self.field.reduce_bigint(residue);
        let multiplier = self
            .field
            .mul(self.field.sub(value, old_value), self.inverse);
        residue + self.modulus * multiplier
    }

    pub(crate) fn combined_modulus(&self) -> BigInt {
        self.modulus * self.field.characteristic()
    }
}

/// Recovers a reduced fraction `n/d` congruent to `residue` modulo `modulus`
/// by Wang's algorithm. Requires `d > 0`, `2*n² < modulus` and `2*d² < modulus`.
/// These strict bounds make the result unique; returns `None` if no such
/// fraction exists, or if the modulus is not positive.
pub fn reconstruct_rational(residue: &BigInt, modulus: &BigInt) -> Option<BigRational> {
    WangReconstruction::new(modulus)?.recover(residue)
}

pub(crate) struct WangReconstruction<'a> {
    modulus: &'a BigInt,
    bound: BigInt,
}

impl<'a> WangReconstruction<'a> {
    pub(crate) fn new(modulus: &'a BigInt) -> Option<Self> {
        if !modulus.is_positive() {
            return None;
        }
        Some(Self {
            modulus,
            bound: ((modulus - 1_u8) / 2_u8).sqrt(),
        })
    }

    pub(crate) fn recover(&self, residue: &BigInt) -> Option<BigRational> {
        let mut previous = self.modulus.clone();
        let mut numerator = if !residue.is_negative() && residue < self.modulus {
            residue.clone()
        } else {
            canonical_residue(residue, self.modulus)
        };
        let (mut previous_coefficient, mut denominator) = (BigInt::zero(), BigInt::one());
        while numerator > self.bound {
            let quotient = &previous / &numerator;
            (previous, numerator) = (numerator.clone(), previous - &quotient * numerator);
            (previous_coefficient, denominator) = (
                denominator.clone(),
                previous_coefficient - quotient * denominator,
            );
        }
        if denominator.is_negative() {
            numerator = -numerator;
            denominator = -denominator;
        }
        if denominator.is_zero()
            || denominator > self.bound
            || (!denominator.is_one() && !integer_gcd(&numerator, &denominator).is_one())
        {
            return None;
        }
        Some(BigRational::new_raw(numerator, denominator))
    }
}

/// Recovers a rational function over `field` within the inclusive numerator
/// and denominator degree bounds. Requires at least their sum plus one fit
/// sample and one separate verification sample. All coordinates and values
/// must be canonical, and all sample coordinates must be distinct.
///
/// Returns `(numerator, denominator)` in ascending coefficient order, reduced
/// with monic denominator and an empty numerator for zero. Rejects inconsistent
/// samples, including poles at either fit or verification coordinates.
pub fn reconstruct_univariate_rational_zp64(
    field: Zp64,
    samples: &[(u64, u64)],
    numerator_degree: usize,
    denominator_degree: usize,
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    if samples.len() <= numerator_degree.checked_add(denominator_degree)? {
        return None;
    }
    interpolate_rational(
        field,
        samples,
        verification,
        numerator_degree,
        denominator_degree,
    )
}

/// Searches the Newton/Euclid ladder for a candidate of minimum total degree
/// with total degree below the fit sample count. A holdout with a distinct
/// coordinate checks the candidate but does not disambiguate all degree splits.
pub(crate) fn interpolate_rational_adaptive(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    let max_degree = samples.len().checked_sub(1)?;
    interpolate_rational(field, samples, verification, max_degree, max_degree)
}

fn interpolate_rational(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
    numerator_bound: usize,
    denominator_bound: usize,
) -> Option<(Vec<u64>, Vec<u64>)> {
    let (probe, expected) = verification;
    let prime = field.characteristic();
    if probe >= prime
        || expected >= prime
        || samples
            .iter()
            .any(|&(x, y)| x >= prime || y >= prime || x == probe)
    {
        return None;
    }

    let (mut previous_numerator, mut numerator) = newton_polynomials(field, samples)?;
    let (mut previous_denominator, mut denominator) = (Vec::new(), vec![1]);
    let mut best = None;
    let mut best_total = samples.len();
    loop {
        let numerator_degree = numerator.len().saturating_sub(1);
        let denominator_degree = denominator.len() - 1;
        if denominator_degree > denominator_bound || denominator_degree >= best_total {
            break;
        }
        let total = numerator_degree + denominator_degree;
        if numerator_degree <= numerator_bound && total < best_total {
            let probe_denominator = evaluate(field, &denominator, probe);
            if probe_denominator != 0
                && evaluate(field, &numerator, probe) == field.mul(expected, probe_denominator)
                && samples
                    .iter()
                    .all(|&(x, _)| evaluate(field, &denominator, x) != 0)
            {
                let inverse = field.inv(*denominator.last().unwrap()).unwrap();
                let scale = |coefficients: &[u64]| {
                    coefficients
                        .iter()
                        .map(|&coefficient| field.mul(coefficient, inverse))
                        .collect()
                };
                best = Some((scale(&numerator), scale(&denominator)));
                best_total = total;
            }
        }
        if numerator.is_empty() || best_total == 0 {
            break;
        }

        // Each Euclidean remainder stays congruent to the Newton interpolant
        // times its denominator modulo the product of the fit sample factors.
        let quotient = polynomial_divide(field, &mut previous_numerator, &numerator);
        subtract_product(field, &mut previous_denominator, &quotient, &denominator);
        std::mem::swap(&mut previous_numerator, &mut numerator);
        std::mem::swap(&mut previous_denominator, &mut denominator);
    }
    best
}

fn canonical_residue(value: &BigInt, modulus: &BigInt) -> BigInt {
    let mut remainder = value % modulus;
    if remainder.is_negative() {
        remainder += modulus;
    }
    remainder
}

fn newton_polynomials(field: Zp64, samples: &[(u64, u64)]) -> Option<(Vec<u64>, Vec<u64>)> {
    let mut factors = vec![1];
    let mut interpolant = Vec::new();
    for &(x, y) in samples {
        let residual = field.sub(y, evaluate(field, &interpolant, x));
        let scale = field.div(residual, evaluate(field, &factors, x))?;
        if scale != 0 {
            interpolant.resize(factors.len(), 0);
            for (coefficient, &basis) in interpolant.iter_mut().zip(&factors) {
                *coefficient = field.add(*coefficient, field.mul(scale, basis));
            }
        }
        factors.push(0);
        for i in (1..factors.len()).rev() {
            factors[i] = field.sub(factors[i - 1], field.mul(x, factors[i]));
        }
        factors[0] = field.neg(field.mul(x, factors[0]));
    }
    Some((factors, interpolant))
}

fn evaluate(field: Zp64, coefficients: &[u64], x: u64) -> u64 {
    coefficients
        .iter()
        .rev()
        .fold(0, |acc, &value| field.add(field.mul(acc, x), value))
}

fn polynomial_divide(field: Zp64, dividend: &mut Vec<u64>, divisor: &[u64]) -> Vec<u64> {
    let inverse = field.inv(*divisor.last().unwrap()).unwrap();
    let mut quotient = vec![0; dividend.len() - divisor.len() + 1];
    while dividend.len() >= divisor.len() {
        let shift = dividend.len() - divisor.len();
        let scale = field.mul(*dividend.last().unwrap(), inverse);
        quotient[shift] = scale;
        for (lhs, &rhs) in dividend[shift..].iter_mut().zip(divisor) {
            *lhs = field.sub(*lhs, field.mul(scale, rhs));
        }
        while dividend.last() == Some(&0) {
            dividend.pop();
        }
    }
    quotient
}

fn subtract_product(field: Zp64, target: &mut Vec<u64>, left: &[u64], right: &[u64]) {
    target.resize(target.len().max(left.len() + right.len() - 1), 0);
    for (i, &lhs) in left.iter().enumerate() {
        for (coefficient, &rhs) in target[i..].iter_mut().zip(right) {
            *coefficient = field.sub(*coefficient, field.mul(lhs, rhs));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::large_primes;

    #[test]
    fn crt_lifts_signed_residues_past_machine_width_and_shares_a_prepared_step() {
        let value = -(BigInt::one() << 180_usize) + 77_u8;
        let congruences: Vec<_> = large_primes(4)
            .map(|prime| {
                let modulus = BigInt::from(prime);
                (&value % &modulus, modulus)
            })
            .collect();
        let (residue, modulus) = crt_bigint(&congruences).unwrap();
        assert!(modulus.bits() > 200);
        assert_eq!(residue, &modulus + &value);
        let mut prepared_residue = BigInt::zero();
        let mut prepared_modulus = BigInt::one();
        let mut primes = large_primes(5);
        for prime in primes.by_ref().take(4) {
            let field = Zp64::new(prime).unwrap();
            let step = CrtPrimeStep::new(&prepared_modulus, field).unwrap();
            prepared_residue = step.merge(&prepared_residue, field.reduce_bigint(&value));
            prepared_modulus = step.combined_modulus();
            assert!(CrtPrimeStep::new(&prepared_modulus, field).is_none());
        }
        assert_eq!((prepared_residue, prepared_modulus), (residue, modulus));
    }

    #[test]
    fn crt_rejects_invalid_and_non_coprime_moduli() {
        let [(zero, one), (two, three), (four, six)] =
            [(0, 1), (2, 3), (4, 6)].map(|(a, b)| (BigInt::from(a), BigInt::from(b)));
        assert_eq!(crt_bigint(&[]), Some((zero.clone(), one.clone())));
        assert_eq!(
            crt_merge(&four, &six, &two, &one),
            Some((four.clone(), six.clone()))
        );
        assert_eq!(crt_merge(&two, &three, &four, &six), None);
        assert_eq!(crt_merge(&two, &zero, &four, &six), None);
        assert_eq!(crt_merge(&two, &three, &four, &(-six)), None);
    }

    #[test]
    fn wang_matches_all_strictly_bounded_reduced_fractions_for_small_moduli() {
        fn gcd(mut a: i64, mut b: i64) -> i64 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a.abs()
        }

        for modulus in 1_i64..=96 {
            let bound = (0_i64..)
                .take_while(|n| 2 * n * n < modulus)
                .last()
                .unwrap();
            let modulus_big = BigInt::from(modulus);
            for residue in 0..modulus {
                let expected = (1..=bound).find_map(|denominator| {
                    (-bound..=bound).find_map(|numerator| {
                        (gcd(numerator, denominator) == 1
                            && (residue * denominator - numerator) % modulus == 0)
                            .then(|| BigRational::new(numerator.into(), denominator.into()))
                    })
                });
                assert_eq!(
                    reconstruct_rational(&BigInt::from(residue - modulus), &modulus_big),
                    expected,
                    "residue={residue}, modulus={modulus}"
                );
            }
        }
    }

    #[test]
    fn wang_handles_large_fractions_and_excludes_the_exact_numerator_boundary() {
        let modulus: BigInt = large_primes(6).map(BigInt::from).product();
        let numerator = -(BigInt::one() << 150_usize) - 1_u8;
        let denominator = BigInt::one() << 160_usize;
        let value = &numerator * denominator.modinv(&modulus).unwrap();
        assert_eq!(
            reconstruct_rational(&value, &modulus),
            Some(BigRational::new(numerator, denominator))
        );
        assert_eq!(reconstruct_rational(&7.into(), &98.into()), None);
        assert_eq!(
            reconstruct_rational(&7.into(), &99.into()),
            Some(BigRational::from_integer(7.into()))
        );
        assert_eq!(reconstruct_rational(&0.into(), &0.into()), None);
        assert_eq!(reconstruct_rational(&0.into(), &(-1).into()), None);
    }

    #[test]
    fn rational_interpolation_handles_a_zero_denominator_constant_and_loose_bounds() {
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let numerator = [2, 3, 5];
        let denominator = [0, 2, 7];
        let function = |x| {
            field
                .div(
                    evaluate(field, &numerator, x),
                    evaluate(field, &denominator, x),
                )
                .unwrap()
        };
        let samples: Vec<_> = (1..=8).map(|x| (x, function(x))).collect();
        let verification = (9, function(9));
        let normalize = |coefficients: &[u64]| {
            coefficients
                .iter()
                .map(|&coefficient| field.div(coefficient, 7).unwrap())
                .collect()
        };
        let answer = Some((normalize(&numerator), normalize(&denominator)));
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 3, 4, verification),
            answer
        );
        assert_eq!(
            interpolate_rational_adaptive(field, &samples, verification),
            answer
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 1, 4, verification),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 3, 5, verification),
            None
        );
    }

    #[test]
    fn rational_interpolation_recovers_zero_and_cancels_common_polynomial_factors() {
        let field = Zp64::new(101).unwrap();
        let zeros = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)];
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &zeros, 2, 2, (6, 0)),
            Some((vec![], vec![1]))
        );
        assert_eq!(
            interpolate_rational_adaptive(field, &zeros, (6, 0)),
            Some((vec![], vec![1]))
        );
        let function = |x| {
            let common = field.sub(x, 4);
            field
                .div(
                    field.mul(field.add(x, 2), common),
                    field.mul(field.add(x, 3), common),
                )
                .unwrap()
        };
        let samples = [1, 2, 3, 5, 6].map(|x| (x, function(x)));
        assert_eq!(
            reconstruct_univariate_rational_zp64(
                field,
                &samples,
                2,
                2,
                (4, field.div(6, 7).unwrap())
            ),
            Some((vec![2, 1], vec![3, 1]))
        );
    }

    #[test]
    fn rational_interpolation_rejects_dependent_or_false_holdouts_and_poles() {
        let field = Zp64::new(101).unwrap();
        let samples = [(1, 84), (2, 20)];
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 0, 1, (3, 25)),
            Some((vec![1], vec![94, 1]))
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 0, 1, (3, 26)),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 0, 1, (7, 0)),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 0, 1, samples[0]),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &[samples[0]; 2], 0, 1, (3, 25)),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &[(1, 1), (2, 1), (3, 0)], 1, 1, (4, 1)),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 0, 1, (3, 101)),
            None
        );
    }

    #[test]
    fn newton_rational_interpolation_has_no_legacy_degree_ceiling() {
        let field = Zp64::new(1_009).unwrap();
        let samples: Vec<_> = (0..258).map(|x| (x, field.pow(x, 257))).collect();
        let (numerator, denominator) = reconstruct_univariate_rational_zp64(
            field,
            &samples,
            257,
            0,
            (300, field.pow(300, 257)),
        )
        .unwrap();
        let mut expected = vec![0; 258];
        expected[257] = 1;
        assert_eq!((numerator, denominator), (expected, vec![1]));
    }
}
