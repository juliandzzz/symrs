use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::half_gcd;
use super::number_theory::integer_gcd;
use super::zp64::Zp64;

/// Combines `(residue, modulus)` pairs with positive pairwise coprime moduli.
/// Returns the canonical residue and the product modulus, or `None` for
/// invalid moduli. The empty system returns `(0, 1)`.
pub fn crt_bigint(congruences: &[(BigInt, BigInt)]) -> Option<(BigInt, BigInt)> {
    congruences.iter().try_fold(
        (BigInt::zero(), BigInt::one()),
        |(residue, modulus), (next_residue, next_modulus)| {
            symrs_core::check_cancelled().ok()?;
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
            symrs_core::check_cancelled().ok()?;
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
    let (m, p) = interpolation_data(field, samples, verification)?;
    let (n, d) =
        half_gcd::rational_reconstruction(field, &m, &p, numerator_degree + 1, denominator_degree)
            .ok()??;
    let (x, y) = verification;
    let den = evaluate(field, &d, x);
    (den != 0 && evaluate(field, &n, x) == field.mul(y, den)).then_some((n, d))
}

/// Searches the Euclidean ladder for a candidate of minimum total degree
/// with total degree below the fit sample count. A holdout with a distinct
/// coordinate checks the candidate but does not disambiguate all degree splits.
pub(crate) fn interpolate_rational_adaptive(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    let (m, p) = interpolation_data(field, samples, verification)?;
    let (x, y) = verification;
    if p.is_empty() {
        return (y == 0).then(|| (Vec::new(), vec![1]));
    }
    // A quotient of degree k marks a convergent of total degree deg(m)-k.
    // Propagate n(x)-y*d(x) as a scalar through the same transformations.
    // A vanishing residual cannot be a probe pole: the row is primitive and m(x) != 0.
    let mut previous = evaluate(field, &m, x);
    let mut residual = field.sub(evaluate(field, &p, x), y);
    let mut degree = samples.len();
    let mut candidates = Vec::new();
    half_gcd::visit_quotients(field, &m, &p, |q| {
        degree -= q.len() - 1;
        if residual == 0 {
            candidates.push((std::cmp::Reverse(q.len()), degree + 1));
        }
        (previous, residual) = (
            residual,
            field.sub(previous, field.mul(evaluate(field, q, x), residual)),
        );
    })
    .ok()?;
    candidates.sort_by_key(|&(gap, _)| gap);
    for (_, len) in candidates {
        if let Some(pair) =
            half_gcd::rational_reconstruction(field, &m, &p, len, samples.len() - len).ok()?
        {
            return Some(pair);
        }
    }
    None
}

/// Unknown-degree line through distinct generated points. For short lines
/// use Thiele convergents; a vanishing reciprocal difference, an unbalanced
/// degree split or a long line goes through the full Newton–EEA ladder.
pub(super) fn interpolate_line(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    if samples.len() <= NEWTON_LEAF
        && let Some(result) = thiele(field, samples, verification)
    {
        return Some(result);
    }
    interpolate_rational_adaptive(field, samples, verification)
}

const NEWTON_LEAF: usize = 64;

fn thiele(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    let &(mut previous_x, first) = samples.first()?;
    let mut previous = [vec![1], Vec::new()];
    let mut current = [vec![first], vec![1]];
    for &(x, y) in &samples[1..] {
        symrs_core::check_cancelled().ok()?;
        let residual = |[n, d]: &[Vec<u64>; 2]| {
            field.sub(evaluate(field, n, x), field.mul(y, evaluate(field, d, x)))
        };
        let delta = residual(&current);
        if delta == 0 {
            break;
        }
        // C_i = a_i C_{i-1} + (X-x_{i-1}) C_{i-2}, for both N and D.
        let a = field.div(
            field.mul(field.sub(previous_x, x), residual(&previous)),
            delta,
        )?;
        if a == 0 {
            return None;
        }
        for (old, next) in previous.iter_mut().zip(&current) {
            old.push(0);
            for j in (1..old.len()).rev() {
                old[j] = field.sub(old[j - 1], field.mul(previous_x, old[j]));
            }
            old[0] = field.neg(field.mul(previous_x, old[0]));
            old.resize(old.len().max(next.len()), 0);
            for (v, &c) in old.iter_mut().zip(next) {
                *v = field.add(*v, field.mul(a, c));
            }
            super::ff_kernel::trim(old);
        }
        std::mem::swap(&mut previous, &mut current);
        previous_x = x;
    }
    let [mut n, mut d] = current;
    // Even a convergent matching the new point can introduce a common
    // zero at an earlier node. Reject such a pole instead of cancelling it.
    for &(x, y) in std::iter::once(&verification).chain(samples) {
        let den = evaluate(field, &d, x);
        if den == 0 || evaluate(field, &n, x) != field.mul(y, den) {
            return None;
        }
    }
    super::ff_kernel::trim(&mut n);
    let inverse = field.inv(*d.last()?)?;
    for c in n.iter_mut().chain(&mut d) {
        *c = field.mul(*c, inverse);
    }
    Some((n, d))
}

fn interpolation_data(
    field: Zp64,
    samples: &[(u64, u64)],
    verification: (u64, u64),
) -> Option<(Vec<u64>, Vec<u64>)> {
    let (probe, expected) = verification;
    let prime = field.characteristic();
    if samples.is_empty()
        || probe >= prime
        || expected >= prime
        || samples
            .iter()
            .any(|&(x, y)| x >= prime || y >= prime || x == probe)
    {
        return None;
    }
    interpolation_polynomials(field, samples)
}

/// Returns the vanishing polynomial and interpolant at nonempty, canonical samples.
pub(super) fn interpolation_polynomials(
    field: Zp64,
    samples: &[(u64, u64)],
) -> Option<(Vec<u64>, Vec<u64>)> {
    if samples.len() <= NEWTON_LEAF {
        return newton_polynomials(field, samples);
    }
    // Barycentric interpolation: weights y_i/M'(x_i), assembled by multiplying
    // each partial interpolant by its sibling modulus. Repeated points give M'(x_i)=0.
    let tree = ProductTree::build(field, samples)?;
    let derivative = super::ff_kernel::derivative(field, &tree.modulus);
    let mut weights = vec![0; samples.len()];
    tree.evaluate(field, &derivative, &mut weights)?;
    field.batch_inv(&mut weights)?;
    for (weight, &(_, y)) in weights.iter_mut().zip(samples) {
        *weight = field.mul(*weight, y);
    }
    let p = tree.combine(field, &weights)?;
    Some((tree.modulus, p))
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
        symrs_core::check_cancelled().ok()?;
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

pub(super) fn evaluate(field: Zp64, coefficients: &[u64], x: u64) -> u64 {
    coefficients
        .iter()
        .rev()
        .fold(0, |acc, &value| field.add(field.mul(acc, x), value))
}

struct ProductTree {
    modulus: Vec<u64>,
    children: Option<Box<[ProductTree; 2]>>,
}

impl ProductTree {
    fn build(field: Zp64, samples: &[(u64, u64)]) -> Option<Self> {
        if let [(x, _)] = samples {
            return Some(Self {
                modulus: vec![field.neg(*x), 1],
                children: None,
            });
        }
        let (left, right) = samples.split_at(samples.len() / 2);
        let children = Box::new([Self::build(field, left)?, Self::build(field, right)?]);
        let modulus = half_gcd::multiply(field, &children[0].modulus, &children[1].modulus).ok()?;
        Some(Self {
            modulus,
            children: Some(children),
        })
    }

    fn evaluate(&self, field: Zp64, p: &[u64], values: &mut [u64]) -> Option<()> {
        let Some([left, right]) = self.children.as_deref() else {
            values[0] = p.first().copied().unwrap_or(0);
            return Some(());
        };
        let (a, b) = values.split_at_mut(values.len() / 2);
        for (child, output) in [(left, a), (right, b)] {
            let (_, r) = half_gcd::divide_remainder(field, p.to_vec(), &child.modulus).ok()?;
            child.evaluate(field, &r, output)?;
        }
        Some(())
    }

    fn combine(&self, field: Zp64, weights: &[u64]) -> Option<Vec<u64>> {
        let Some([left, right]) = self.children.as_deref() else {
            return Some(vec![weights[0]]);
        };
        let (a, b) = weights.split_at(weights.len() / 2);
        let row = [left.combine(field, a)?, right.combine(field, b)?];
        half_gcd::linear_combination(field, &row, &right.modulus, &left.modulus).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::large_primes;

    #[test]
    fn thiele_matches_bounded_reconstruction_and_handles_degenerate_differences() {
        let f = crate::modular::large_prime_fields(1).next().unwrap();
        let point = |x| {
            (
                x,
                f.div(f.add(f.pow(x, 3), 7), f.add(f.pow(x, 2), 5)).unwrap(),
            )
        };
        let samples: Vec<_> = (1..=8).map(point).collect();
        let expected = reconstruct_univariate_rational_zp64(f, &samples, 3, 2, point(11));
        assert!(expected.is_some());
        assert_eq!(thiele(f, &samples, point(11)), expected);
        assert!(thiele(f, &samples, (11, 0)).is_none());
        let repeated = [(0, 0), (1, 0), (2, 2), (3, 6)];
        assert_eq!(
            interpolate_line(f, &repeated, (4, 12)),
            Some((vec![0, f.neg(1), 1], vec![1]))
        );
    }

    #[test]
    fn product_tree_and_bounded_reduction_match_newton_on_dense_samples() {
        let field = crate::modular::large_prime_fields(1).next().unwrap();
        let (n, d) = (vec![1; 105], {
            let mut p = vec![0; 151];
            p[0] = 3;
            p[150] = 1;
            p
        });
        let sample = |x| {
            (
                x,
                field
                    .div(evaluate(field, &n, x), evaluate(field, &d, x))
                    .unwrap(),
            )
        };
        let mut samples: Vec<_> = (0..287).map(sample).collect();
        let probe = sample(1000);
        assert_eq!(
            interpolation_data(field, &samples, probe),
            newton_polynomials(field, &samples)
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, &samples, 104, 150, probe),
            Some((n.clone(), d.clone()))
        );
        assert_eq!(
            interpolate_rational_adaptive(field, &samples, probe),
            Some((n, d))
        );
        assert!(reconstruct_univariate_rational_zp64(field, &samples, 103, 150, probe).is_none());
        samples[207] = samples[45];
        assert!(reconstruct_univariate_rational_zp64(field, &samples, 104, 150, probe).is_none());
    }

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
