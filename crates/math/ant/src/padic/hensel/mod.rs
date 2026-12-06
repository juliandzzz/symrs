//! Precision-targeted Hensel lifting for integer polynomials.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE};
use symrs_algebra::rational::univariate::UniPolynomial;

use super::{Padic, PadicField, canonical, remove_prime, residue_error, unit_inverse};
use crate::{AntError, Result};

impl PadicField {
    /// Lifts an integer seed to an integral root with absolute precision `digits`.
    ///
    /// Coefficients are in ascending degree order. If `s = v_p(f'(seed))`,
    /// the seed must satisfy `v_p(f(seed)) > 2s`; this certifies a unique root
    /// congruent to the seed modulo `p^(s+1)`. A zero result residue is not
    /// a claim that the root is exactly zero.
    ///
    /// # Errors
    ///
    /// Rejects constant/zero polynomials, zero digits and nonconvergent seeds.
    /// An unresolved derivative valuation or a lifting modulus outside the
    /// configured work limits is reported as a resource limit.
    pub fn hensel_lift_root(
        self,
        polynomial: &[BigInt],
        seed: &BigInt,
        digits: u32,
    ) -> Result<Padic> {
        self.check_lift_digits(digits)?;
        self.check_integer(seed)?;
        let polynomial = self.polynomial(polynomial)?;
        if polynomial.len() == 1 {
            return Err(AntError::InvalidInput(
                "Hensel root lifting requires a nonconstant polynomial",
            ));
        }
        let prime = BigInt::from(self.prime());
        let order = self.hensel_derivative_order(polynomial, seed, &prime)?;
        if digits > order + 1 {
            self.check_digits(add_digits(digits, order)?)?;
        }
        let root = lift_convergent_root(polynomial, seed, &prime, digits, order);
        Padic::from_scaled(self.prime(), root, 0, digits)
    }

    /// Lifts two coprime factors of an integer polynomial modulo `p^digits`.
    ///
    /// `monic` must have positive degree and be monic modulo `p`. The
    /// nonzero `complement` may have smaller degree modulo `p` than its
    /// lift. The inputs and the two canonical coefficient vectors returned
    /// are in ascending degree order. The first lift is monic of the same
    /// degree; the second has space through `deg(polynomial) - deg(monic)`.
    ///
    /// # Errors
    ///
    /// Rejects zero digits, incorrect or noncoprime factorizations, and inputs
    /// exceeding the configured limits or the residue-field kernel degree bound.
    pub fn hensel_lift_factors(
        self,
        polynomial: &[BigInt],
        monic: &[u64],
        complement: &[u64],
        digits: u32,
    ) -> Result<(Vec<BigInt>, Vec<BigInt>)> {
        self.check_lift_digits(digits)?;
        let polynomial = self.polynomial(polynomial)?;
        let monic = FiniteFieldPolynomial::from_coefficients(self.residue_field, monic)
            .map_err(residue_error)?;
        let complement = FiniteFieldPolynomial::from_coefficients(self.residue_field, complement)
            .map_err(residue_error)?;
        let left_degree =
            monic
                .degree()
                .filter(|&degree| degree > 0)
                .ok_or(AntError::InvalidInput(
                    "monic Hensel factor must have positive degree",
                ))?;
        if monic.leading_coefficient() != Some(1) {
            return Err(AntError::InvalidInput(
                "first Hensel factor must be monic modulo p",
            ));
        }
        let right_degree = complement.degree().ok_or(AntError::InvalidInput(
            "Hensel complement must be nonzero modulo p",
        ))?;
        let degree = polynomial.len() - 1;
        if left_degree > degree || right_degree > degree - left_degree {
            return Err(AntError::InvalidInput(
                "Hensel factors exceed polynomial degree",
            ));
        }
        let image =
            FiniteFieldPolynomial::from_integer_coefficients(self.residue_field, polynomial)
                .map_err(residue_error)?;
        if monic.multiply(&complement).map_err(residue_error)? != image {
            return Err(AntError::InvalidInput(
                "Hensel factors do not reconstruct polynomial modulo p",
            ));
        }
        self.lift_pair(polynomial, &monic, &complement, digits)
    }

    pub(super) fn check_lift_digits(self, digits: u32) -> Result<()> {
        if digits == 0 {
            return Err(AntError::InvalidInput(
                "Hensel lifting requires at least one digit",
            ));
        }
        self.check_digits(digits)
    }

    fn hensel_derivative_order(
        self,
        polynomial: &[BigInt],
        seed: &BigInt,
        prime: &BigInt,
    ) -> Result<u32> {
        let max_digits = self.limits.max_digits;
        let mut probe_digits = 1_u32;
        loop {
            let modulus = prime.pow(probe_digits);
            let (value, derivative) = evaluate_mod(polynomial, &(seed % &modulus), &modulus);
            if !derivative.is_zero() {
                let (order, _) = remove_prime(derivative, prime);
                let order = u32::try_from(order).expect("bounded by derivative modulus digits");
                let convergence_digits = add_digits(add_digits(order, order)?, 1)?;
                let value = if convergence_digits <= probe_digits {
                    value % prime.pow(convergence_digits)
                } else if value.is_zero() {
                    self.check_digits(convergence_digits)?;
                    let modulus = prime.pow(convergence_digits);
                    evaluate_mod(polynomial, &(seed % &modulus), &modulus).0
                } else {
                    break;
                };
                if value.is_zero() {
                    return Ok(order);
                }
                break;
            }
            if !value.is_zero() {
                break;
            }
            if probe_digits == max_digits {
                return Err(AntError::ResourceLimit(
                    "Hensel derivative valuation not resolved within digit limit",
                ));
            }
            probe_digits = probe_digits.saturating_mul(2).min(max_digits);
        }
        Err(AntError::InvalidInput(
            "Hensel seed does not satisfy v_p(f(seed)) > 2 v_p(f'(seed))",
        ))
    }

    pub(super) fn lift_pair(
        self,
        polynomial: &[BigInt],
        monic: &FiniteFieldPolynomial,
        complement: &FiniteFieldPolynomial,
        digits: u32,
    ) -> Result<(Vec<BigInt>, Vec<BigInt>)> {
        let degree = polynomial.len() - 1;
        let left_degree = monic.degree().expect("a monic factor has positive degree");
        // The largest auxiliary product multiplies two polynomials of degree < left_degree.
        if left_degree > MAX_FINITE_FIELD_DEGREE / 2 + 1 {
            return Err(AntError::ResourceLimit(
                "Hensel factor degree exceeds residue-field kernel bound",
            ));
        }
        let inverse = complement
            .inverse_mod(monic)
            .map_err(residue_error)?
            .ok_or(AntError::InvalidInput(
                "Hensel factors are not coprime modulo p",
            ))?;

        let mut left: Vec<_> = monic
            .coefficients()
            .iter()
            .copied()
            .map(BigInt::from)
            .collect();
        let mut right: Vec<_> = complement
            .coefficients()
            .iter()
            .copied()
            .map(BigInt::from)
            .collect();
        right.resize(degree - left_degree + 1, BigInt::ZERO);
        let target = integer_polynomial(polynomial);
        let prime = BigInt::from(self.prime());
        let mut modulus = prime.clone();
        for _ in 1..digits {
            let discrepancy =
                target.sub(&integer_polynomial(&left).mul(&integer_polynomial(&right)));
            let error: Vec<_> = discrepancy
                .coefficients()
                .iter()
                .map(|value| value.numer() / &modulus)
                .collect();
            let error =
                FiniteFieldPolynomial::from_integer_coefficients(self.residue_field, &error)
                    .map_err(residue_error)?;
            let delta_left = error
                .remainder(monic)
                .map_err(residue_error)?
                .multiply(&inverse)
                .map_err(residue_error)?
                .remainder(monic)
                .map_err(residue_error)?;
            let delta_right = error
                .subtract(&delta_left.multiply(complement).map_err(residue_error)?)
                .map_err(residue_error)?
                .div_rem(monic)
                .map_err(residue_error)?
                .0;
            add_digit(&mut left, &delta_left, &modulus);
            add_digit(&mut right, &delta_right, &modulus);
            modulus *= &prime;
        }
        Ok((left, right))
    }
}

pub(super) fn lift_convergent_root(
    polynomial: &[BigInt],
    seed: &BigInt,
    prime: &BigInt,
    digits: u32,
    order: u32,
) -> BigInt {
    let derivative_scale = prime.pow(order);
    let mut known = order + 1;
    let mut root = canonical(seed.clone(), &prime.pow(known.min(digits)));
    while known < digits {
        let next = known + (known - order).min(digits - known);
        let modulus = prime.pow(next);
        let (value, derivative) = evaluate_mod(polynomial, &root, &(&modulus * &derivative_scale));
        let slope_inverse = unit_inverse(&(derivative / &derivative_scale), &modulus);
        root = canonical(root - value / &derivative_scale * slope_inverse, &modulus);
        known = next;
    }
    root
}

fn evaluate_mod(polynomial: &[BigInt], seed: &BigInt, modulus: &BigInt) -> (BigInt, BigInt) {
    let mut value = BigInt::ZERO;
    let mut derivative = BigInt::ZERO;
    for coefficient in polynomial.iter().rev() {
        derivative = (derivative * seed + &value) % modulus;
        value = (value * seed + coefficient) % modulus;
    }
    (value, derivative)
}

fn add_digits(left: u32, right: u32) -> Result<u32> {
    left.checked_add(right)
        .ok_or(AntError::ResourceLimit("Hensel modulus exponent range"))
}

fn integer_polynomial(coefficients: &[BigInt]) -> UniPolynomial {
    UniPolynomial::from_coefficients(coefficients.iter().cloned().map(BigRational::from_integer))
}

fn add_digit(target: &mut [BigInt], correction: &FiniteFieldPolynomial, modulus: &BigInt) {
    for (value, &digit) in target.iter_mut().zip(correction.coefficients()) {
        *value += modulus * digit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::padic::{PadicLimits, PadicValuation};

    #[test]
    fn root_lifts_simple_seed_and_certifies_singular_residue_when_newton_converges() {
        for (prime, seed, target) in [(7_u64, 3_i32, 2_i32), (2, 1, 17)] {
            let field = PadicField::new(prime).unwrap();
            let polynomial = [-target, 0, 1].map(BigInt::from);
            let root = field
                .hensel_lift_root(&polynomial, &seed.into(), 15)
                .unwrap();
            let representative = root.unit_residue().unwrap();
            let modulus = BigInt::from(prime).pow(15);
            assert!(((representative * representative - target) % &modulus).is_zero());
            let seed_modulus = if prime == 2 { 4 } else { prime };
            assert!(((representative - seed) % seed_modulus).is_zero());
        }
    }

    #[test]
    fn root_rejects_nonconvergence_and_respects_required_modulus_precision() {
        let field = PadicField::with_limits(2, PadicLimits::default().with_max_digits(6)).unwrap();
        let polynomial = [-5, 0, 1].map(BigInt::from);
        assert!(matches!(
            field.hensel_lift_root(&polynomial, &1.into(), 6),
            Err(AntError::InvalidInput(_))
        ));
        let polynomial = [-17, 0, 1].map(BigInt::from);
        assert!(matches!(
            field.hensel_lift_root(&polynomial, &1.into(), 6),
            Err(AntError::ResourceLimit(_))
        ));
        let polynomial = [0, 1].map(BigInt::from);
        let root = field.hensel_lift_root(&polynomial, &0.into(), 6).unwrap();
        assert_eq!(root.valuation(), PadicValuation::AtLeast(6));
        let polynomial = [0, 0, 1].map(BigInt::from);
        assert!(matches!(
            field.hensel_lift_root(&polynomial, &0.into(), 6),
            Err(AntError::ResourceLimit(_))
        ));
    }

    #[test]
    fn coprime_lifts_reconstruct_target_when_complement_degree_rises() {
        let field = PadicField::new(5).unwrap();
        let polynomial = [19, 5, 1, 5].map(BigInt::from);
        let (left, right) = field
            .hensel_lift_factors(&polynomial, &[1, 1], &[4, 1], 7)
            .unwrap();
        assert_eq!(left[1], BigInt::from(1));
        assert_eq!(right.len(), 3);
        let discrepancy = integer_polynomial(&polynomial)
            .sub(&integer_polynomial(&left).mul(&integer_polynomial(&right)));
        let modulus = BigInt::from(5).pow(7);
        assert!(
            discrepancy
                .coefficients()
                .iter()
                .all(|value| (value.numer() % &modulus).is_zero())
        );
    }

    #[test]
    fn coprime_lift_requires_correct_product_and_disjoint_residual_factors() {
        let field = PadicField::new(5).unwrap();
        let square = [1, 2, 1].map(BigInt::from);
        assert!(matches!(
            field.hensel_lift_factors(&square, &[1, 1], &[2, 1], 3),
            Err(AntError::InvalidInput(_))
        ));
        assert!(matches!(
            field.hensel_lift_factors(&square, &[1, 1], &[1, 1], 3),
            Err(AntError::InvalidInput(_))
        ));
    }
}
