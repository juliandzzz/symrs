//! Shared integer images, exact division and certified prime lifting for Z[x] and Q[x].

use std::ops::ControlFlow;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Cancelled, check_cancelled};

use crate::modular::half_gcd;
use crate::modular::{
    CrtPrimeStep, KernelError, KernelResult, WangReconstruction, Zp64, ff_kernel,
    large_prime_fields,
};
use crate::{integer_gcd, integer_lcm};

/// Work and integer-height limits supplied by a PRS caller. Implementations
/// must propagate cancellation from `step`, including for batched charges.
pub trait PrsMeter {
    type Error: From<Cancelled>;

    fn step(&mut self, count: usize) -> Result<(), Self::Error>;
    fn check_bits(&self, bits: u64) -> Result<(), Self::Error>;

    /// Whether intermediate coefficients have a finite height budget.
    fn height_bounded(&self) -> bool;
}

// Infallible conversions and exact division do not poll. All fallible
// entry points use the interruptible specialization.
pub(super) struct UnboundedMeter<const POLL: bool>;

impl<const POLL: bool> PrsMeter for UnboundedMeter<POLL> {
    type Error = Cancelled;

    fn step(&mut self, _: usize) -> Result<(), Cancelled> {
        if POLL {
            check_cancelled()?;
        }
        Ok(())
    }

    fn height_bounded(&self) -> bool {
        false
    }

    fn check_bits(&self, _: u64) -> Result<(), Cancelled> {
        Ok(())
    }
}

// Below this crossover the fixed cost of clearing denominators and lifting
// images can outweigh the savings from avoiding coefficient growth.
pub(super) fn use_images(left: usize, right: usize) -> bool {
    left.min(right) > 1 && left.max(right) > 32
}

// PRS and Bézout callers with a cancellation-only contract can still compute
// the exact answer without a modular workspace. Never retry cancellation.
pub(super) fn optional_image<T>(image: KernelResult<T>) -> Result<Option<T>, Cancelled> {
    match image {
        Ok(value) => Ok(Some(value)),
        Err(KernelError::Cancelled(reason)) => Err(reason),
        Err(_) => Ok(None),
    }
}

pub(super) fn rational_parts(
    a: &[BigRational],
    b: &[BigRational],
) -> KernelResult<[Vec<BigInt>; 3]> {
    let mut meter = UnboundedMeter::<true>;
    let (_, a) = integer_image(a, &mut meter)?;
    let (_, b) = integer_image(b, &mut meter)?;
    gcd_with_cofactors(a, b)
}

/// The exact divisions certifying the image also give the coprime inputs
/// for Bézout lifting. A constant image certifies coprimality immediately.
pub(super) fn gcd_with_cofactors(a: Vec<BigInt>, b: Vec<BigInt>) -> KernelResult<[Vec<BigInt>; 3]> {
    let mut cofactors = None;
    let d = try_gcd_image(&a, &b, large_prime_fields(usize::MAX), |candidate, _| {
        let mut meter = UnboundedMeter::<true>;
        let Some(u) = exact_div(&a, candidate, &mut meter)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let Some(v) = exact_div(&b, candidate, &mut meter)? else {
            return Ok(ControlFlow::Continue(()));
        };
        cofactors = Some((u, v));
        Ok(ControlFlow::Break(true))
    })?
    .expect("exhausted univariate gcd primes");
    let (u, v) = cofactors.unwrap_or((a, b));
    Ok([d, u, v])
}

/// For nonzero integer inputs, lift a primitive candidate at the smallest
/// image degree seen. `verify(candidate, modulus_bits)` must prove exact
/// divisibility before breaking with true; false stops a budgeted attempt.
pub(crate) fn try_gcd_image(
    left: &[BigInt],
    right: &[BigInt],
    fields: impl Iterator<Item = Zp64>,
    mut verify: impl FnMut(&[BigInt], u64) -> Result<ControlFlow<bool>, Cancelled>,
) -> KernelResult<Option<Vec<BigInt>>> {
    let limit = left.len().min(right.len());
    if limit == 1 {
        return Ok(Some(vec![BigInt::one()]));
    }
    // The true primitive gcd has lead dividing gamma. Thus gamma times
    // its monic associate is integral, and cannot lose degree at good primes.
    let gamma = integer_gcd(left.last().unwrap(), right.last().unwrap());
    let mut row = CrtRow::new(0);
    for field in fields {
        check_cancelled()?;
        let scale = field.reduce_bigint(&gamma);
        if scale == 0 {
            continue;
        }
        let image = half_gcd::gcd_owned(
            field,
            ff_kernel::from_integers(field, left),
            ff_kernel::from_integers(field, right),
        )?;
        if image == [1] {
            return Ok(Some(vec![BigInt::one()]));
        }
        let degree = image.len() - 1;
        if degree >= limit || (!row.residues.is_empty() && degree > row.residues.len()) {
            continue;
        }
        if degree != row.residues.len() {
            row = CrtRow::new(degree);
        }
        if !row.merge(field, image[..degree].iter().map(|&x| field.mul(x, scale)))? {
            return Ok(None);
        }
        let mut candidate = row.centered();
        candidate.push(gamma.clone());
        if !gamma.is_one() {
            remove_content(&mut candidate, &mut UnboundedMeter::<true>)?;
        }
        if let ControlFlow::Break(accepted) = verify(&candidate, row.modulus.bits())? {
            return Ok(accepted.then_some(candidate));
        }
    }
    Ok(None)
}

pub(super) fn resultant(left: &[BigInt], right: &[BigInt]) -> KernelResult<BigInt> {
    // Hadamard on the Sylvester rows: |Res|² <= ||a||₂^(2n) ||b||₂^(2m).
    // Stop only once twice this absolute bound fits in the CRT modulus.
    let norm_bits = |p: &[BigInt]| u128::from(p.iter().map(|x| x * x).sum::<BigInt>().bits());
    let squared_bits =
        norm_bits(left) * (right.len() - 1) as u128 + norm_bits(right) * (left.len() - 1) as u128;
    let mut residue = BigInt::zero();
    let mut modulus = BigInt::one();
    for field in large_prime_fields(usize::MAX) {
        check_cancelled()?;
        let Some((u, v)) = images(field, left, right) else {
            continue;
        };
        let value = half_gcd::resultant(field, &u, &v)?;
        // Avoid lifting a genuine zero all the way to the height bound.
        if modulus.is_one()
            && value == 0
            && gcd_with_cofactors(left.to_vec(), right.to_vec())?[0].len() > 1
        {
            return Ok(BigInt::zero());
        }
        let step = CrtPrimeStep::new(&modulus, field).expect("distinct primes");
        residue = step.merge(&residue, value);
        modulus = step.combined_modulus();
        if u128::from(modulus.bits()) > squared_bits.div_ceil(2) + 1 {
            if residue > &modulus >> 1 {
                residue -= modulus;
            }
            return Ok(residue);
        }
    }
    unreachable!("exhausted resultant primes")
}

pub(super) fn coprime_witness(
    a: &[BigInt],
    b: &[BigInt],
    scale: &BigRational,
) -> KernelResult<Vec<BigRational>> {
    let (m, n) = (a.len() - 1, b.len() - 1);
    let norm_bits = a.iter().chain(b).map(Signed::abs).sum::<BigInt>().bits();
    let mut row = CrtRow::new(n + m);
    let mut next_attempt = 1;
    for field in large_prime_fields(usize::MAX) {
        check_cancelled()?;
        let Some((u, v)) = images(field, a, b) else {
            continue;
        };
        let (d, mut s, mut t) = half_gcd::extended_gcd_half_gcd(field, &u, &v)?;
        if d != [1] {
            continue;
        }
        // The degree bounds make this row unique, including vanished terms.
        assert!(s.len() <= n && t.len() <= m);
        s.resize(n, 0);
        t.resize(m, 0);
        assert!(row.merge(field, s.into_iter().chain(t))?, "distinct primes");
        if row.modulus.bits() < next_attempt {
            continue;
        }
        if let Some((numerators, denominator)) = row.certified_bezout(norm_bits)? {
            let denominator = denominator * scale.denom();
            let mut witness = Vec::with_capacity(n);
            for x in numerators.into_iter().take(n) {
                check_cancelled()?;
                witness.push(BigRational::new(x * scale.numer(), denominator.clone()));
            }
            return Ok(witness);
        }
        next_attempt = row.modulus.bits().saturating_mul(2);
    }
    unreachable!("exhausted Bézout primes")
}

/// Clear rational denominators and strip positive content without changing sign.
pub(super) fn integer_image<M: PrsMeter>(
    p: &[BigRational],
    meter: &mut M,
) -> Result<(BigInt, Vec<BigInt>), M::Error> {
    let mut denominator = BigInt::one();
    for c in p {
        meter.step(1)?;
        denominator = integer_lcm(&denominator, c.denom());
        meter.check_bits(denominator.bits())?;
    }
    let mut coefficients = Vec::with_capacity(p.len());
    for c in p {
        meter.step(1)?;
        let value = c.numer() * (&denominator / c.denom());
        meter.check_bits(value.bits())?;
        coefficients.push(value);
    }
    let content = remove_content(&mut coefficients, meter)?;
    Ok((content, coefficients))
}

pub(super) fn monic(p: &[BigInt]) -> Vec<BigRational> {
    let Some(lead) = p.last() else {
        return Vec::new();
    };
    p.iter()
        .map(|x| BigRational::new(x.clone(), lead.clone()))
        .collect()
}

pub(super) fn content(p: &[BigInt]) -> BigInt {
    p.iter()
        .try_fold(BigInt::zero(), |gcd, c| {
            let next = integer_gcd(&gcd, c);
            (!next.is_one()).then_some(next)
        })
        .unwrap_or_else(BigInt::one)
}

pub(super) fn remove_content<M: PrsMeter>(
    p: &mut [BigInt],
    meter: &mut M,
) -> Result<BigInt, M::Error> {
    meter.step(p.len())?;
    let content = content(p);
    if !content.is_one() {
        meter.step(p.len())?;
        p.iter_mut().for_each(|c| *c /= &content);
    }
    Ok(content)
}

pub(super) fn exact_div<M: PrsMeter>(
    dividend: &[BigInt],
    divisor: &[BigInt],
    meter: &mut M,
) -> Result<Option<Vec<BigInt>>, M::Error> {
    let Some((lead, tail)) = divisor.split_last() else {
        return Ok(None);
    };
    if dividend.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if dividend.len() < divisor.len() {
        return Ok(None);
    }
    let mut remainder = dividend.to_vec();
    let mut quotient = vec![BigInt::zero(); remainder.len() - tail.len()];
    for (offset, q) in quotient.iter_mut().enumerate().rev() {
        meter.step(1)?;
        let pivot = remainder.pop().expect("quotient length matches degree gap");
        if pivot.is_zero() {
            continue;
        }
        *q = &pivot / lead;
        meter.check_bits(q.bits())?;
        if &*q * lead != pivot {
            return Ok(None);
        }
        for (r, c) in remainder[offset..].iter_mut().zip(tail) {
            meter.step(1)?;
            *r -= &*q * c;
            meter.check_bits(r.bits())?;
        }
    }
    Ok(remainder.iter().all(Zero::is_zero).then_some(quotient))
}

fn images(field: Zp64, a: &[BigInt], b: &[BigInt]) -> Option<(Vec<u64>, Vec<u64>)> {
    let left = ff_kernel::from_integers(field, a);
    let right = ff_kernel::from_integers(field, b);
    (left.len() == a.len() && right.len() == b.len()).then_some((left, right))
}

struct CrtRow {
    modulus: BigInt,
    residues: Vec<BigInt>,
}

impl CrtRow {
    fn new(len: usize) -> Self {
        Self {
            modulus: BigInt::one(),
            residues: vec![BigInt::zero(); len],
        }
    }

    fn merge(&mut self, field: Zp64, image: impl Iterator<Item = u64>) -> Result<bool, Cancelled> {
        let Some(step) = CrtPrimeStep::new(&self.modulus, field) else {
            return Ok(false);
        };
        for (residue, x) in self.residues.iter_mut().zip(image) {
            check_cancelled()?;
            if x != 0 || !residue.is_zero() {
                *residue = step.merge(residue, x);
            }
        }
        self.modulus = step.combined_modulus();
        Ok(true)
    }

    fn centered(&self) -> Vec<BigInt> {
        let half = &self.modulus >> 1;
        self.residues
            .iter()
            .map(|x| {
                if x > &half {
                    x - &self.modulus
                } else {
                    x.clone()
                }
            })
            .collect()
    }

    fn certified_bezout(&self, norm_bits: u64) -> Result<Option<(Vec<BigInt>, BigInt)>, Cancelled> {
        let wang = WangReconstruction::new(&self.modulus).expect("positive CRT modulus");
        let mut denominator = BigInt::one();
        let mut numerators: Vec<BigInt> = Vec::with_capacity(self.residues.len());
        let half = &self.modulus >> 1;
        let scaled = |r: &BigInt, d: &BigInt| {
            let mut x = (r * d) % &self.modulus;
            if x > half {
                x -= &self.modulus;
            }
            x
        };
        let mut stale_prefix = 0;
        for r in &self.residues {
            check_cancelled()?;
            // Once D clears a prefix of the row, Wang on D*x usually needs
            // no Euclidean steps: the next scaled coordinate is integral.
            let x = scaled(r, &denominator);
            if x.bits() < self.modulus.bits().div_ceil(2) {
                numerators.push(x);
                continue;
            }
            let Some(fraction) = wang.recover(&x) else {
                check_cancelled()?;
                return Ok(None);
            };
            let (numerator, factor) = fraction.into_raw();
            denominator *= &factor;
            if denominator.bits() > self.modulus.bits().div_ceil(2) {
                return Ok(None);
            }
            if !factor.is_one() {
                stale_prefix = numerators.len();
            }
            numerators.push(numerator);
        }
        // The denominator may grow at every coordinate. Recompute the
        // affected prefix once, not after each change of scale.
        for (x, r) in numerators[..stale_prefix].iter_mut().zip(&self.residues) {
            check_cancelled()?;
            *x = scaled(r, &denominator);
        }
        // Each coefficient of S*a + T*b - D is a multiple of M. If its
        // absolute bound max(|S|,|T|)*(||a||₁+||b||₁) + D is < M it is zero.
        let height = numerators.iter().map(BigInt::bits).max().unwrap_or(0);
        let bound = norm_bits.saturating_add(height).max(denominator.bits());
        Ok((bound.saturating_add(1) < self.modulus.bits()).then_some((numerators, denominator)))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::rational::univariate::UniPolynomial;
    use crate::rational::univariate_prs::{self as prs, IntUniPoly, primitive_gcd};

    fn q(value: impl Into<BigInt>) -> BigRational {
        BigRational::from_integer(value.into())
    }

    #[test]
    fn wide_nonmonic_gcd_survives_degree_loss_and_a_spurious_factor() {
        let mut primes = large_prime_fields(2).map(|p| BigInt::from(p.characteristic()));
        let (p, r) = (primes.next().unwrap(), primes.next().unwrap());
        let mut common: Vec<_> = (1..=128).map(BigInt::from).collect();
        common[1] = -(BigInt::one() << 201usize) - 3;
        common.push(p.clone());
        let common = IntUniPoly::from_coefficients(common);
        let d = common.to_uni_polynomial();
        // The gcd loses degree modulo p. Modulo r the two cofactors coincide.
        let u = UniPolynomial::from_coefficients([q(1), q(6)]);
        let v = UniPolynomial::from_coefficients([q(1 + 6 * &r), q(6)]);
        let a = u.mul(&d).scale(&BigRational::new((-7).into(), 11.into()));
        let b = v.mul(&d).scale(&BigRational::new(13.into(), 17.into()));
        let left = IntUniPoly::try_from_uni_polynomial(&a).unwrap();
        let right = IntUniPoly::try_from_uni_polynomial(&b).unwrap();
        assert_eq!(primitive_gcd(&left, &right).unwrap(), common);
        assert_eq!(prs::resultant(&left, &right).unwrap(), BigInt::zero());
        assert_eq!(a.gcd(&b), common.to_monic());
        let (gcd, witness) = a.extended_gcd_witness(&b).unwrap();
        assert_eq!(gcd, common.to_monic());
        assert_eq!(
            witness,
            UniPolynomial::constant(BigRational::new(11.into(), 42 * p * r))
        );
        assert_eq!(a.extended_gcd_witness(&d).unwrap().1, UniPolynomial::zero());
        assert_eq!(
            d.extended_gcd_witness(&a).unwrap().1,
            UniPolynomial::constant(d.leading_coefficient().unwrap().recip())
        );
    }

    #[test]
    fn plausible_small_first_witness_and_zero_resultant_image_are_not_proofs() {
        let p = BigInt::from(large_prime_fields(1).next().unwrap().characteristic());
        let x = UniPolynomial::monomial(1, q(1));
        let power = UniPolynomial::monomial(127, q(1));
        let b = power.add(&UniPolynomial::constant(q(&p + 1)));
        let inverse = x.inverse_mod(&b).unwrap().unwrap();
        assert_eq!(
            inverse,
            UniPolynomial::monomial(126, BigRational::new((-1).into(), &p + 1))
        );
        let unlucky = power.add(&UniPolynomial::constant(q(p.clone())));
        let a = IntUniPoly::try_from_uni_polynomial(&x).unwrap();
        let b = IntUniPoly::try_from_uni_polynomial(&unlucky).unwrap();
        assert_eq!(prs::resultant(&a, &b).unwrap(), p);
    }

    #[test]
    fn dense_half_gcd_row_has_a_growing_common_denominator() {
        // a(0)=2 and an odd linear term force denominator 2^(k+1) in
        // [x^k] 1/a. The leading term vanishes in the first prime image.
        let n = 129usize;
        let first = large_prime_fields(1).next().unwrap().characteristic();
        let mut seed = 41;
        let a = UniPolynomial::from_coefficients((0..n).map(|i| match i {
            0 => q(2),
            1 => q(3),
            i if i == n - 1 => q(first),
            _ => q(ff_kernel::splitmix64(&mut seed) % 7),
        }));
        let b = UniPolynomial::monomial(n, q(1));
        let s = a.inverse_mod(&b).unwrap().unwrap();
        assert_eq!(s.degree(), Some(n - 1));
        for (i, coefficient) in s.coefficients().iter().enumerate() {
            assert_eq!(coefficient.denom(), &(BigInt::one() << (i + 1)));
        }
        assert_eq!(a.mul(&s).residue(&b), Some(UniPolynomial::one()));
    }

    #[test]
    fn high_degree_witness_and_dense_resultant_scale_with_exact_certificates() {
        let u = UniPolynomial::from_coefficients([q(-2), q(1)]);
        for n in [128usize, 256, 512] {
            let v = UniPolynomial::monomial(n, q(1)).add(&UniPolynomial::one());
            let start = Instant::now();
            let (gcd, witness) = u.extended_gcd_witness(&v).unwrap();
            let bezout_time = start.elapsed();
            assert_eq!(gcd, UniPolynomial::one());
            // (x-2)*S = 1 - (x^n+1)/(2^n+1).
            let denominator = (BigInt::one() << n) + 1u8;
            assert_eq!(witness.degree(), Some(n - 1));
            for (i, coefficient) in witness.coefficients().iter().enumerate() {
                assert_eq!(coefficient.numer(), &-(BigInt::one() << (n - 1 - i)));
                assert_eq!(coefficient.denom(), &denominator);
            }

            let mut state = 0xcafe_f00d_u64;
            let a = IntUniPoly::from_coefficients((0..=n + 1).map(|i| match i {
                0 => BigInt::from(-6),
                i if i == n + 1 => BigInt::from(2),
                _ => BigInt::from(
                    2 * (i64::try_from(ff_kernel::splitmix64(&mut state) % 7).unwrap() - 3),
                ),
            }));
            let mut b = vec![BigInt::zero(); n + 4];
            b[n + 3] = BigInt::from(-5);
            let b = IntUniPoly::from_coefficients(b);
            let start = Instant::now();
            assert_eq!(
                primitive_gcd(&a, &b).unwrap(),
                IntUniPoly::from_coefficients([1.into()])
            );
            let gcd_time = start.elapsed();
            let start = Instant::now();
            let value = prs::resultant(&a, &b).unwrap();
            let resultant_time = start.elapsed();
            // Res(A,c*x^m) = (-1)^(m*deg A) c^deg A A(0)^m.
            let expected = -num_traits::pow(BigInt::from(-5), n + 1)
                * num_traits::pow(BigInt::from(-6), n + 3);
            assert_eq!(value, expected);
            eprintln!(
                "degree={n} gcd={gcd_time:?} bezout={bezout_time:?} resultant={resultant_time:?}"
            );
        }
    }

    #[test]
    fn modular_univariate_gcd_bezout_and_resultant_preserve_exact_answers() {
        let p = UniPolynomial::monomial(128, q(1)).add(&UniPolynomial::one());
        let a = IntUniPoly::try_from_uni_polynomial(&p).unwrap();
        assert_eq!(primitive_gcd(&a, &a).unwrap(), a);
        assert_eq!(prs::resultant(&a, &a).unwrap(), BigInt::zero());
        let (gcd, witness) = p.extended_gcd_witness(&p).unwrap();
        assert_eq!(gcd, p);
        assert_eq!(
            witness.mul(&p).sub(&gcd).residue(&p),
            Some(UniPolynomial::zero())
        );
    }

    #[test]
    fn modular_dispatch_preserves_cancellation_and_step_only_budgets() {
        struct NoSteps;
        impl PrsMeter for NoSteps {
            type Error = Box<dyn std::error::Error>;

            fn height_bounded(&self) -> bool {
                false
            }
            fn step(&mut self, _: usize) -> Result<(), Self::Error> {
                Err("no steps".into())
            }
            fn check_bits(&self, _: u64) -> Result<(), Self::Error> {
                Ok(())
            }
        }
        let p = UniPolynomial::monomial(128, q(1)).add(&UniPolynomial::one());
        let a = IntUniPoly::try_from_uni_polynomial(&p).unwrap();
        assert!(prs::primitive_gcd_with_meter(&a, &a, &mut NoSteps).is_err());
        symrs_core::with_timeout(Duration::ZERO, || {
            assert!(primitive_gcd(&a, &a).is_err());
            assert!(prs::resultant(&a, &a).is_err());
            assert!(p.extended_gcd_witness(&p).is_err());
            assert_eq!(p.gcd(&p), p);
        });
    }
}
