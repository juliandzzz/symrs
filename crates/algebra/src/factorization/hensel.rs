use num_bigint::BigInt;
use num_traits::{One, ToPrimitive, Zero};

use super::dense::IntegerPolynomial;
use super::{FactorizationResource, InternalFailure, WorkFailure};
use crate::modular::{ff_kernel::FieldPolynomial, half_gcd};
use crate::{FiniteFieldError, FiniteFieldPolynomial, Zp64};

/// Invalid residual data or a failed prime-field operation during Hensel lifting.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum HenselError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error(transparent)]
    Field(#[from] FiniteFieldError),
    #[error("monic Hensel factor exceeds the requested degree bound")]
    DegreeLimit,
}

/// Lifts a coprime product to p^digits with ascending, canonical coefficients.
/// The first factor stays monic; the complement can gain degree up to the
/// target degree minus the first factor’s degree, even for nonmonic targets.
/// `max_factor_degree` applies to the monic factor; `usize::MAX` leaves it unbounded.
pub fn hensel_lift_pair(
    target: &[BigInt],
    monic: &FiniteFieldPolynomial,
    complement: &FiniteFieldPolynomial,
    digits: u32,
    max_factor_degree: usize,
) -> Result<(Vec<BigInt>, Vec<BigInt>), HenselError> {
    use HenselError::InvalidInput;
    if digits == 0 {
        return Err(InvalidInput("Hensel lifting requires at least one digit"));
    }
    let left_degree = monic
        .degree()
        .filter(|&degree| degree > 0)
        .ok_or(InvalidInput(
            "monic Hensel factor must have positive degree",
        ))?;
    if monic.leading_coefficient() != Some(1) {
        return Err(InvalidInput("first Hensel factor must be monic modulo p"));
    }
    let right_degree = complement
        .degree()
        .ok_or(InvalidInput("Hensel complement must be nonzero modulo p"))?;
    let right_len = target
        .len()
        .checked_sub(left_degree)
        .filter(|&len| len > right_degree)
        .ok_or(InvalidInput("Hensel factors exceed polynomial degree"))?;
    let image = FiniteFieldPolynomial::from_integer_coefficients(monic.field(), target)?;
    if monic.multiply(complement)? != image {
        return Err(InvalidInput(
            "Hensel factors do not reconstruct polynomial modulo p",
        ));
    }
    if left_degree > max_factor_degree {
        return Err(HenselError::DegreeLimit);
    }
    let inverse = complement
        .inverse_mod(monic)?
        .ok_or(InvalidInput("Hensel factors are not coprime modulo p"))?;
    let integers = |poly: &FiniteFieldPolynomial| {
        poly.coefficients()
            .iter()
            .copied()
            .map(BigInt::from)
            .collect::<Vec<_>>()
    };
    let mut right = integers(complement);
    right.resize(right_len, BigInt::ZERO);
    FactorSplit {
        left: LiftedFactor::leaf(integers(monic)),
        right: LiftedFactor::leaf(right),
        inverse_of_right: integers(&inverse),
    }
    .lift_pair(target, monic.field().characteristic(), digits)
}

pub(super) fn lift_to_bound(
    target: &[BigInt],
    modular_factors: &[FieldPolynomial],
    field: Zp64,
    coefficient_bound: &BigInt,
    max_modulus_bits: u64,
) -> Result<(Vec<IntegerPolynomial>, BigInt), InternalFailure> {
    let mut moduli = lift_moduli(field.characteristic(), coefficient_bound, max_modulus_bits)?;
    let modulus = moduli.pop().expect("at least the initial prime");
    if moduli.is_empty() {
        let factors = modular_factors
            .iter()
            .map(|factor| factor.iter().copied().map(BigInt::from).collect())
            .collect();
        return Ok((factors, modulus));
    }

    let mut tree = LiftedFactor::seed(field, modular_factors)?;
    let mut factors = Vec::with_capacity(modular_factors.len());
    let steps = &moduli[1..];
    let (word_steps, wide_steps) = steps.split_at(steps.partition_point(|m| m.bits() <= 64));
    for step in word_steps {
        symrs_core::check_cancelled()?;
        tree.lift(target, &WordMod(step.to_u64().unwrap()), true);
    }
    if let Some(word_modulus) = modulus.to_u64() {
        tree.lift(target, &WordMod(word_modulus), false);
        tree.append_factors(&mut factors, &BigInt::from);
    } else {
        let mut tree = tree.map(&BigInt::from);
        for step in wide_steps {
            symrs_core::check_cancelled()?;
            tree.lift(target, &WideMod(step), true);
        }
        tree.lift(target, &WideMod(&modulus), false);
        tree.append_factors(&mut factors, &|coefficient| coefficient);
    }
    Ok((factors, modulus))
}

/// Coefficients of f · g′/g modulo the lift modulus for a monic Hensel factor g.
pub(super) fn logarithmic_derivative(
    polynomial: &[BigInt],
    factor: &[BigInt],
    modulus: &BigInt,
) -> IntegerPolynomial {
    let ring = WideMod(modulus);
    let complement = exact_quotient_monic(&ring, polynomial.to_vec(), factor);
    let mut product = multiply(&ring, &complement, &super::dense::derivative(factor));
    for coefficient in &mut product {
        ring.normalize(coefficient);
    }
    product
}

fn lift_moduli(
    prime: u64,
    coefficient_bound: &BigInt,
    max_modulus_bits: u64,
) -> Result<Vec<BigInt>, WorkFailure> {
    let prime = BigInt::from(prime);
    let required = coefficient_bound << 1usize;
    let limit = WorkFailure {
        resource: FactorizationResource::LiftModulusBits,
        limit: max_modulus_bits,
    };
    if prime.bits() > max_modulus_bits || required.bits() > max_modulus_bits {
        return Err(limit);
    }

    let mut moduli = vec![prime.clone()];
    while let Some(current) = moduli.last().filter(|&m| m <= &required) {
        let mut remaining = &required / current;
        if &remaining >= current {
            moduli.push(current * current);
            continue;
        }

        // Use the cached p^(2^k) to take the smallest last step that crosses 2B,
        // preserving the final p-power (and bit budget) of the linear lift.
        let mut step = prime;
        for power in moduli[..moduli.len() - 1].iter().rev() {
            if power <= &remaining {
                remaining /= power;
                step *= power;
            }
        }
        let last = current * step;
        if last.bits() > max_modulus_bits {
            return Err(limit);
        }
        moduli.push(last);
        break;
    }
    Ok(moduli)
}

struct LiftedFactor<C> {
    polynomial: Vec<C>,
    split: Option<Box<FactorSplit<C>>>,
}

struct FactorSplit<C> {
    left: LiftedFactor<C>,
    right: LiftedFactor<C>,
    inverse_of_right: Vec<C>,
}

impl<C> LiftedFactor<C> {
    fn leaf(polynomial: Vec<C>) -> Self {
        Self {
            polynomial,
            split: None,
        }
    }
}

impl LiftedFactor<u64> {
    fn seed(field: Zp64, factors: &[FieldPolynomial]) -> Result<Self, InternalFailure> {
        symrs_core::check_cancelled()?;
        if let [factor] = factors {
            return Ok(Self::leaf(factor.clone()));
        }
        let (left, right) = factors.split_at(factors.len() / 2);
        let left = Self::seed(field, left)?;
        let right = Self::seed(field, right)?;
        let (gcd, inverse_of_right, _) =
            half_gcd::extended_gcd_half_gcd(field, &right.polynomial, &left.polynomial)?;
        if gcd != [1] {
            return Err(InternalFailure::Invariant("noncoprime Hensel factors"));
        }
        Ok(Self {
            polynomial: half_gcd::multiply(field, &left.polynomial, &right.polynomial)?,
            split: Some(Box::new(FactorSplit {
                left,
                right,
                inverse_of_right,
            })),
        })
    }
}

impl<C: Clone + One + Zero> LiftedFactor<C> {
    fn lift<R: ResidueRing<Coefficient = C>>(
        &mut self,
        target: &[BigInt],
        ring: &R,
        keep_inverse: bool,
    ) {
        let polynomial = target.iter().map(|value| ring.reduce(value)).collect();
        self.lift_subtree(polynomial, ring, keep_inverse);
    }

    fn lift_subtree<R: ResidueRing<Coefficient = C>>(
        &mut self,
        polynomial: Vec<C>,
        ring: &R,
        keep_inverse: bool,
    ) {
        if let Some(split) = &mut self.split {
            split.lift(&polynomial, ring, keep_inverse);
        }
        self.polynomial = polynomial;
    }

    fn map<D>(self, convert: &impl Fn(C) -> D) -> LiftedFactor<D> {
        LiftedFactor {
            polynomial: self.polynomial.into_iter().map(convert).collect(),
            split: self.split.map(|split| {
                Box::new(FactorSplit {
                    left: split.left.map(convert),
                    right: split.right.map(convert),
                    inverse_of_right: split.inverse_of_right.into_iter().map(convert).collect(),
                })
            }),
        }
    }

    fn append_factors<D>(self, factors: &mut Vec<Vec<D>>, convert: &impl Fn(C) -> D) {
        if let Some(split) = self.split {
            split.left.append_factors(factors, convert);
            split.right.append_factors(factors, convert);
        } else {
            factors.push(self.polynomial.into_iter().map(convert).collect());
        }
    }
}

impl<C: Clone + One + Zero> FactorSplit<C> {
    fn lift<R: ResidueRing<Coefficient = C>>(
        &mut self,
        target: &[C],
        ring: &R,
        keep_inverse: bool,
    ) {
        let left = &self.left.polynomial;
        let right = &self.right.polynomial;
        let inverse = &self.inverse_of_right;

        // The error is a multiple of the old modulus m, so h*s = 1 mod (g,m)
        // suffices to solve g*delta_h + h*delta_g = error modulo any M | m^2.
        let mut error = target.to_vec();
        subtract_product(ring, &mut error, left, right);
        // Keep the high coefficient: only the left factor must be monic.
        for coefficient in &mut error {
            ring.normalize(coefficient);
        }
        let delta_left = remainder_monic(ring, multiply(ring, &error, inverse), left);
        subtract_product(ring, &mut error, right, &delta_left);
        let delta_right = exact_quotient_monic(ring, error, left);

        let left = add_correction(ring, left, &delta_left);
        let right = add_correction(ring, right, &delta_right);
        if keep_inverse {
            // Newton cancels the inverse defect D modulo M since D is a multiple of m.
            let mut defect = remainder_monic(ring, multiply(ring, &right, inverse), &left);
            let one = C::one();
            defect[0] = ring.subtract(&one, &defect[0]);
            for coefficient in &mut defect[1..] {
                *coefficient = ring.subtract(&C::zero(), coefficient);
            }
            let correction = remainder_monic(ring, multiply(ring, inverse, &defect), &left);
            self.inverse_of_right = add_correction(ring, &correction, inverse);
        }
        self.left.lift_subtree(left, ring, keep_inverse);
        self.right.lift_subtree(right, ring, keep_inverse);
    }
}

impl FactorSplit<BigInt> {
    fn lift_pair(
        mut self,
        target: &[BigInt],
        prime: u64,
        digits: u32,
    ) -> Result<(Vec<BigInt>, Vec<BigInt>), HenselError> {
        let prime = BigInt::from(prime);
        let mut known = 1;
        while known < digits {
            symrs_core::check_cancelled().map_err(FiniteFieldError::from)?;
            known += known.min(digits - known);
            let modulus = prime.pow(known);
            let ring = WideMod(&modulus);
            let reduced: Vec<_> = target.iter().map(|value| ring.reduce(value)).collect();
            self.lift(&reduced, &ring, known < digits);
        }
        Ok((self.left.polynomial, self.right.polynomial))
    }
}

fn add_correction<R: ResidueRing>(
    ring: &R,
    polynomial: &[R::Coefficient],
    correction: &[R::Coefficient],
) -> Vec<R::Coefficient> {
    let mut result = polynomial.to_vec();
    debug_assert!(correction.len() <= result.len());
    for (coefficient, digit) in result.iter_mut().zip(correction) {
        *coefficient = ring.add(coefficient, digit);
    }
    result
}

fn subtract_product<R: ResidueRing>(
    ring: &R,
    result: &mut [R::Coefficient],
    left: &[R::Coefficient],
    right: &[R::Coefficient],
) {
    for (offset, a) in left.iter().enumerate().filter(|(_, a)| !a.is_zero()) {
        for (slot, b) in result[offset..].iter_mut().zip(right) {
            ring.subtract_product(slot, a, b);
        }
    }
}

fn multiply<R: ResidueRing>(
    ring: &R,
    left: &[R::Coefficient],
    right: &[R::Coefficient],
) -> Vec<R::Coefficient> {
    let mut result = vec![R::Coefficient::zero(); left.len() + right.len() - 1];
    for (offset, a) in left.iter().enumerate().filter(|(_, a)| !a.is_zero()) {
        for (slot, b) in result[offset..].iter_mut().zip(right) {
            ring.add_product(slot, a, b);
        }
    }
    result
}

fn remainder_monic<R: ResidueRing>(
    ring: &R,
    mut dividend: Vec<R::Coefficient>,
    divisor: &[R::Coefficient],
) -> Vec<R::Coefficient> {
    reduce_monic(ring, &mut dividend, divisor, |_, _| {});
    for coefficient in &mut dividend {
        ring.normalize(coefficient);
    }
    dividend.resize(divisor.len() - 1, R::Coefficient::zero());
    dividend
}

fn exact_quotient_monic<R: ResidueRing>(
    ring: &R,
    mut dividend: Vec<R::Coefficient>,
    divisor: &[R::Coefficient],
) -> Vec<R::Coefficient> {
    let mut quotient = vec![R::Coefficient::zero(); dividend.len() + 1 - divisor.len()];
    reduce_monic(ring, &mut dividend, divisor, |power, digit| {
        quotient[power] = digit;
    });
    debug_assert!(dividend.iter_mut().all(|coefficient| {
        ring.normalize(coefficient);
        coefficient.is_zero()
    }));
    quotient
}

fn reduce_monic<R: ResidueRing>(
    ring: &R,
    dividend: &mut Vec<R::Coefficient>,
    divisor: &[R::Coefficient],
    mut record: impl FnMut(usize, R::Coefficient),
) {
    let tail = &divisor[..divisor.len() - 1];
    while dividend.len() > tail.len() {
        let mut digit = dividend.pop().unwrap();
        ring.normalize(&mut digit);
        let offset = dividend.len() - tail.len();
        if !digit.is_zero() {
            for (slot, coefficient) in dividend[offset..].iter_mut().zip(tail) {
                ring.subtract_product(slot, &digit, coefficient);
            }
        }
        record(offset, digit);
    }
}

trait ResidueRing {
    type Coefficient: Clone + One + Zero;

    fn reduce(&self, value: &BigInt) -> Self::Coefficient;
    fn add(&self, a: &Self::Coefficient, b: &Self::Coefficient) -> Self::Coefficient;
    fn subtract(&self, a: &Self::Coefficient, b: &Self::Coefficient) -> Self::Coefficient;
    fn add_product(
        &self,
        acc: &mut Self::Coefficient,
        a: &Self::Coefficient,
        b: &Self::Coefficient,
    );
    fn subtract_product(
        &self,
        acc: &mut Self::Coefficient,
        a: &Self::Coefficient,
        b: &Self::Coefficient,
    );
    fn normalize(&self, value: &mut Self::Coefficient);
}

struct WordMod(u64);

impl ResidueRing for WordMod {
    type Coefficient = u64;

    fn reduce(&self, value: &BigInt) -> u64 {
        if let Some(word) = value.to_i128() {
            return word.rem_euclid(i128::from(self.0)) as u64;
        }
        let word_modulus = u128::from(self.0);
        let residue = value.iter_u64_digits().rev().fold(0_u128, |residue, limb| {
            ((residue << 64) | u128::from(limb)) % word_modulus
        }) as u64;
        if value.sign() == num_bigint::Sign::Minus {
            self.subtract(&0, &residue)
        } else {
            residue
        }
    }

    fn add(&self, a: &u64, b: &u64) -> u64 {
        let gap = self.0 - b;
        if *a >= gap { a - gap } else { a + b }
    }

    fn subtract(&self, a: &u64, b: &u64) -> u64 {
        if a >= b { a - b } else { self.0 - (b - a) }
    }

    fn add_product(&self, acc: &mut u64, a: &u64, b: &u64) {
        // Even at a full-width modulus, (m-1)^2 + (m-1) fits in u128.
        let total = u128::from(*acc) + u128::from(*a) * u128::from(*b);
        *acc = (total % u128::from(self.0)) as u64;
    }

    fn subtract_product(&self, acc: &mut u64, a: &u64, b: &u64) {
        let product = (u128::from(*a) * u128::from(*b) % u128::from(self.0)) as u64;
        *acc = self.subtract(acc, &product);
    }

    fn normalize(&self, _: &mut u64) {}
}

struct WideMod<'a>(&'a BigInt);

impl ResidueRing for WideMod<'_> {
    type Coefficient = BigInt;

    fn reduce(&self, value: &BigInt) -> BigInt {
        positive_remainder(value % self.0, self.0)
    }

    fn add(&self, a: &BigInt, b: &BigInt) -> BigInt {
        let mut sum = a + b;
        if &sum >= self.0 {
            sum -= self.0;
        }
        sum
    }

    fn subtract(&self, a: &BigInt, b: &BigInt) -> BigInt {
        positive_remainder(a - b, self.0)
    }

    fn add_product(&self, acc: &mut BigInt, a: &BigInt, b: &BigInt) {
        *acc += a * b;
    }

    fn subtract_product(&self, acc: &mut BigInt, a: &BigInt, b: &BigInt) {
        *acc -= a * b;
    }

    fn normalize(&self, value: &mut BigInt) {
        // BigInt can accumulate a whole coefficient before paying for division.
        if value.sign() == num_bigint::Sign::Minus || &*value >= self.0 {
            *value %= self.0;
            if value.sign() == num_bigint::Sign::Minus {
                *value += self.0;
            }
        }
    }
}

fn positive_remainder(mut remainder: BigInt, modulus: &BigInt) -> BigInt {
    if remainder.sign() == num_bigint::Sign::Minus {
        remainder += modulus;
    }
    remainder
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifts_coprime_factors_past_the_coefficient_bound() {
        let target = [2, 1, 3, 1, 1].map(BigInt::from);
        let factors = vec![vec![1, 0, 1], vec![2, 1, 1]];
        let bound = BigInt::from(128);
        let (lifted, modulus) =
            lift_to_bound(&target, &factors, Zp64::new(3).unwrap(), &bound, 1024)
                .expect("bounded Hensel lift");
        assert!(modulus > 2 * &bound);
        assert!(products_congruent(&lifted, &target, &modulus));
        assert_eq!(
            lifted.iter().map(|factor| factor.len() - 1).sum::<usize>(),
            4
        );
    }

    #[test]
    fn single_modular_factor_lifts_without_changing_degree() {
        let target = [1, 1, 1].map(BigInt::from);
        let factors = vec![vec![1, 1, 1]];
        let bound = BigInt::from(16);
        let (lifted, modulus) =
            lift_to_bound(&target, &factors, Zp64::new(2).unwrap(), &bound, 128)
                .expect("one-factor lift");
        assert!(modulus > 2 * bound);
        assert!(products_congruent(&lifted, &target, &modulus));
        assert_eq!(
            lifted,
            vec![vec![BigInt::one(), BigInt::one(), BigInt::one()]]
        );
    }

    #[test]
    fn lifts_signed_factors_over_a_full_width_prime() {
        let field = Zp64::new(18_446_744_073_709_551_557).unwrap();
        let target = [-2, 1, 1].map(BigInt::from);
        let factors = vec![vec![field.neg(1), 1], vec![2, 1]];
        let bound = BigInt::from(field.characteristic());
        let (lifted, modulus) = lift_to_bound(&target, &factors, field, &bound, 128).unwrap();
        assert!(modulus > bound * 2);
        assert!(products_congruent(&lifted, &target, &modulus));
        assert_eq!(
            lifted,
            vec![
                vec![modulus - 1, BigInt::one()],
                vec![2.into(), BigInt::one()]
            ]
        );
    }

    #[test]
    fn reports_modulus_limit_before_claiming_a_lift() {
        let target = [2, 1, 3, 1, 1].map(BigInt::from);
        let factors = vec![vec![1, 0, 1], vec![2, 1, 1]];
        let outcome = lift_to_bound(
            &target,
            &factors,
            Zp64::new(3).unwrap(),
            &BigInt::from(128),
            2,
        );
        assert!(matches!(
            outcome,
            Err(InternalFailure::Resource(WorkFailure {
                resource: FactorizationResource::LiftModulusBits,
                limit: 2,
            }))
        ));
    }

    #[test]
    fn lifts_multiple_mixed_degree_factors_through_word_and_wide_steps() {
        let field = Zp64::new(5).unwrap();
        let p = BigInt::from(field.characteristic());
        let large = p.pow(36) + p.pow(17) + p.pow(7) + p.pow(2);
        let expected = vec![
            vec![-&large - 1, 1.into()],
            vec![2 - &large, 1.into()],
            vec![&large + 2, p.pow(11), 1.into()],
            vec![&large + 1, 1.into()],
        ];
        let target = exact_product(&expected);
        let factors = expected
            .iter()
            .map(|factor| crate::modular::ff_kernel::from_integers(field, factor))
            .collect::<Vec<_>>();
        let bound = p.pow(40);
        assert_eq!(
            lift_moduli(field.characteristic(), &bound, p.pow(41).bits()).unwrap(),
            [1, 2, 4, 8, 16, 32, 41].map(|power| p.pow(power)),
        );
        let (lifted, modulus) =
            lift_to_bound(&target, &factors, field, &bound, p.pow(41).bits()).unwrap();
        assert_eq!(modulus, p.pow(41));
        assert!(p.pow(16).bits() <= 64 && p.pow(32).bits() > 64);
        assert!(products_congruent(&lifted, &target, &modulus));
        let residues = expected
            .iter()
            .map(|factor| {
                factor
                    .iter()
                    .map(|value| ((value % &modulus) + &modulus) % &modulus)
                    .collect()
            })
            .collect::<Vec<IntegerPolynomial>>();
        assert_eq!(lifted, residues);
    }

    #[test]
    fn residue_budget_allows_clipped_final_step_but_not_the_next_full_square() {
        let field = Zp64::new(3).unwrap();
        let target = [2, 1, 3, 1, 1].map(BigInt::from);
        let factors = vec![vec![1, 0, 1], vec![2, 1, 1]];
        let bound = BigInt::from(128);
        let (lifted, modulus) = lift_to_bound(&target, &factors, field, &bound, 10).unwrap();
        assert_eq!(modulus, 729.into());
        assert!(products_congruent(&lifted, &target, &modulus));
        assert!(matches!(
            lift_to_bound(&target, &factors, field, &bound, 9),
            Err(InternalFailure::Resource(WorkFailure {
                resource: FactorizationResource::LiftModulusBits,
                limit: 9,
            })),
        ));
    }

    #[test]
    fn full_word_modular_arithmetic_matches_wide_arithmetic() {
        let modulus = u64::MAX;
        let ring = WordMod(modulus);
        let large: BigInt = (BigInt::one() << 201usize) - 13;
        for value in [large.clone(), -large] {
            let expected = ((&value % modulus) + modulus) % modulus;
            assert_eq!(BigInt::from(ring.reduce(&value)), expected);
        }
        let a = modulus - 1;
        let mut acc = a;
        ring.add_product(&mut acc, &a, &a);
        assert_eq!(acc, 0);
        ring.subtract_product(&mut acc, &a, &a);
        assert_eq!(acc, a);
    }

    #[test]
    fn precision_schedule_matches_linear_lift_at_prime_power_boundaries() {
        for prime in [2, 3, 257, 18_446_744_073_709_551_557] {
            let p = BigInt::from(prime);
            for exponent in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17] {
                let center = p.pow(exponent) >> 1usize;
                for bound in [&center - 1, center.clone(), &center + 1] {
                    if bound.sign() == num_bigint::Sign::Minus {
                        continue;
                    }
                    let mut expected = p.clone();
                    while expected <= 2 * &bound {
                        expected *= prime;
                    }
                    let moduli = lift_moduli(prime, &bound, expected.bits()).unwrap();
                    assert_eq!(moduli.last(), Some(&expected));
                    assert!(moduli.windows(2).all(|pair| pair[1] > pair[0]));
                    for pair in moduli.windows(2).take(moduli.len().saturating_sub(2)) {
                        assert_eq!(pair[1], &pair[0] * &pair[0]);
                    }
                    assert!(matches!(
                        lift_moduli(prime, &bound, expected.bits() - 1),
                        Err(WorkFailure {
                            resource: FactorizationResource::LiftModulusBits,
                            ..
                        }),
                    ));
                }
            }
        }
    }

    fn products_congruent(
        factors: &[IntegerPolynomial],
        target: &[BigInt],
        modulus: &BigInt,
    ) -> bool {
        let product = exact_product(factors);
        product.len() == target.len()
            && product
                .iter()
                .zip(target)
                .all(|(a, b)| ((a - b) % modulus).is_zero())
    }

    fn exact_product(factors: &[IntegerPolynomial]) -> IntegerPolynomial {
        factors.iter().fold(vec![BigInt::one()], |product, factor| {
            super::super::dense::multiply(&product, factor, u64::MAX).unwrap()
        })
    }
}
