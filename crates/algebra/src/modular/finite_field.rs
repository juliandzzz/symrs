//! Exact arithmetic over prime fields and univariate polynomials over them.
//!
//! Polynomial coefficients are stored in ascending degree order.

use num_bigint::BigInt;
use thiserror::Error;

use crate::number_theory::is_prime_u64;

use super::ff_kernel as factorization_kernel;

/// Maximum characteristic accepted by the reusable field and polynomial API.
///
/// The existing dense finite-field kernel performs canonical coefficient sums
/// in u64; this bound ensures those sums cannot overflow.
pub const MAX_FINITE_FIELD_CHARACTERISTIC: u64 = u64::MAX / 2;

/// Maximum degree accepted for dense finite-field polynomials.
pub const MAX_FINITE_FIELD_DEGREE: usize = 256;

/// Maximum degree accepted by square-free monic Berlekamp factorization.
pub const MAX_SQUAREFREE_FACTOR_DEGREE: usize = 64;

/// Maximum characteristic accepted by square-free monic Berlekamp factorization.
pub const MAX_SQUAREFREE_FACTOR_CHARACTERISTIC: u64 = 31;

/// Errors returned by prime-field arithmetic and finite-field polynomials.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FiniteFieldError {
    /// The requested modulus is less than two or is composite.
    #[error("modulus {modulus} is not prime")]
    InvalidModulus { modulus: u64 },
    /// The prime exceeds the safe bound of the current dense polynomial kernel.
    #[error("prime modulus {modulus} exceeds the supported maximum {max}")]
    UnsupportedModulus { modulus: u64, max: u64 },
    /// A field division or polynomial division used zero as its denominator.
    #[error("division by zero in a finite field")]
    DivisionByZero,
    /// Polynomial modular inversion was requested modulo a constant.
    #[error("polynomial modular inverse requires a positive-degree modulus")]
    ConstantPolynomialModulus,
    /// Polynomial operands have different prime-field characteristics.
    #[error("finite-field polynomials belong to different fields")]
    DifferentFields,
    /// A coefficient vector exceeds the configured dense degree bound.
    #[error("finite-field polynomial degree exceeds the limit {max_degree}")]
    PolynomialDegreeLimit { max_degree: usize },
    /// Square-free factorization was requested for the zero polynomial.
    #[error("the zero polynomial has no finite factorization")]
    ZeroPolynomial,
    /// Square-free factorization requires a monic input.
    #[error("square-free finite-field factorization requires a monic polynomial")]
    NotMonic,
    /// The factorization input exceeds the configured degree bound.
    #[error("square-free factorization degree exceeds the limit {max_degree}")]
    FactorizationDegreeLimit { max_degree: usize },
    /// The factorization input exceeds the configured characteristic bound.
    #[error("square-free factorization characteristic exceeds the limit {max_characteristic}")]
    FactorizationCharacteristicLimit { max_characteristic: u64 },
    /// An invariant of the existing exact finite-field kernel failed.
    #[error("internal finite-field algorithm invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// A prime field F_p with exact u64 representatives.
///
/// Scalar arithmetic accepts arbitrary u64 representatives and reduces each
/// input modulo p. Every returned representative is canonical in [0, p).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PrimeField {
    characteristic: u64,
}

impl PrimeField {
    /// Constructs F_p after deterministic primality and implementation-bound checks.
    ///
    /// # Errors
    ///
    /// Returns InvalidModulus if characteristic is less than two or composite.
    /// Returns UnsupportedModulus for a prime larger than
    /// MAX_FINITE_FIELD_CHARACTERISTIC.
    pub fn new(characteristic: u64) -> Result<Self, FiniteFieldError> {
        if !is_prime_u64(characteristic) {
            return Err(FiniteFieldError::InvalidModulus {
                modulus: characteristic,
            });
        }
        if characteristic > MAX_FINITE_FIELD_CHARACTERISTIC {
            return Err(FiniteFieldError::UnsupportedModulus {
                modulus: characteristic,
                max: MAX_FINITE_FIELD_CHARACTERISTIC,
            });
        }
        Ok(Self { characteristic })
    }

    /// Returns the prime characteristic p.
    #[must_use]
    pub const fn characteristic(self) -> u64 {
        self.characteristic
    }

    /// Reduces an unsigned integer representative into [0, p).
    #[must_use]
    pub const fn normalize(self, value: u64) -> u64 {
        value % self.characteristic
    }

    /// Adds two residue representatives modulo p.
    #[must_use]
    pub fn add(self, left: u64, right: u64) -> u64 {
        ((u128::from(self.normalize(left)) + u128::from(self.normalize(right)))
            % u128::from(self.characteristic)) as u64
    }

    /// Subtracts two residue representatives modulo p.
    #[must_use]
    pub fn subtract(self, left: u64, right: u64) -> u64 {
        let left = self.normalize(left);
        let right = self.normalize(right);
        if left >= right {
            left - right
        } else {
            self.characteristic - (right - left)
        }
    }

    /// Negates a residue representative modulo p.
    #[must_use]
    pub fn negate(self, value: u64) -> u64 {
        let value = self.normalize(value);
        if value == 0 {
            0
        } else {
            self.characteristic - value
        }
    }

    /// Multiplies two residue representatives modulo p.
    #[must_use]
    pub fn multiply(self, left: u64, right: u64) -> u64 {
        ((u128::from(self.normalize(left)) * u128::from(self.normalize(right)))
            % u128::from(self.characteristic)) as u64
    }

    /// Raises a residue representative to a nonnegative integer power modulo p.
    ///
    /// The exponent zero returns the multiplicative identity, including 0^0.
    #[must_use]
    pub fn pow(self, base: u64, mut exponent: u64) -> u64 {
        let mut power = self.normalize(base);
        let mut result = 1;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.multiply(result, power);
            }
            exponent >>= 1;
            if exponent != 0 {
                power = self.multiply(power, power);
            }
        }
        result
    }

    /// Returns the multiplicative inverse of a nonzero residue.
    ///
    /// # Errors
    ///
    /// Returns DivisionByZero if value is congruent to zero modulo p.
    pub fn inverse(self, value: u64) -> Result<u64, FiniteFieldError> {
        let value = self.normalize(value);
        if value == 0 {
            return Err(FiniteFieldError::DivisionByZero);
        }
        Ok(self.pow(value, self.characteristic - 2))
    }

    /// Divides two residue representatives modulo p.
    ///
    /// # Errors
    ///
    /// Returns DivisionByZero if the denominator is congruent to zero modulo p.
    pub fn divide(self, numerator: u64, denominator: u64) -> Result<u64, FiniteFieldError> {
        Ok(self.multiply(numerator, self.inverse(denominator)?))
    }
}

/// A dense univariate polynomial over a specific prime field.
///
/// Coefficients are canonical residues in ascending degree order. The zero
/// polynomial has an empty coefficient vector; nonzero polynomials have no
/// trailing zero coefficients.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct FiniteFieldPolynomial {
    field: PrimeField,
    coefficients: Vec<u64>,
}

/// A nonzero univariate factorization: a unit times powers of distinct monic irreducibles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteFieldFactorization {
    unit: u64,
    factors: Vec<(FiniteFieldPolynomial, usize)>,
}

impl FiniteFieldFactorization {
    /// The nonzero leading coefficient of the input.
    pub fn unit(&self) -> u64 {
        self.unit
    }

    /// Monic irreducible factors and positive multiplicities.
    pub fn factors(&self) -> &[(FiniteFieldPolynomial, usize)] {
        &self.factors
    }
}

impl FiniteFieldPolynomial {
    /// Constructs the zero polynomial over field.
    #[must_use]
    pub const fn zero(field: PrimeField) -> Self {
        Self {
            field,
            coefficients: Vec::new(),
        }
    }

    /// Constructs the constant polynomial one over field.
    #[must_use]
    pub fn one(field: PrimeField) -> Self {
        Self {
            field,
            coefficients: vec![1],
        }
    }

    /// Constructs the indeterminate x over field.
    #[must_use]
    pub fn indeterminate(field: PrimeField) -> Self {
        Self {
            field,
            coefficients: vec![0, 1],
        }
    }

    /// Constructs a polynomial from u64 coefficients in ascending degree order.
    ///
    /// Coefficients are reduced modulo the characteristic before storage.
    ///
    /// # Errors
    ///
    /// Returns PolynomialDegreeLimit if the input contains more than
    /// MAX_FINITE_FIELD_DEGREE + 1 coefficients.
    pub fn from_coefficients(
        field: PrimeField,
        coefficients: &[u64],
    ) -> Result<Self, FiniteFieldError> {
        if coefficients.len() > MAX_FINITE_FIELD_DEGREE + 1 {
            return Err(FiniteFieldError::PolynomialDegreeLimit {
                max_degree: MAX_FINITE_FIELD_DEGREE,
            });
        }
        let coefficients = coefficients
            .iter()
            .map(|coefficient| field.normalize(*coefficient))
            .collect();
        Ok(Self::from_canonical(field, coefficients))
    }

    /// Constructs a polynomial from arbitrary signed integer coefficients.
    ///
    /// Coefficients are reduced modulo the characteristic before storage.
    ///
    /// # Errors
    ///
    /// Returns PolynomialDegreeLimit if the input contains more than
    /// MAX_FINITE_FIELD_DEGREE + 1 coefficients.
    pub fn from_integer_coefficients(
        field: PrimeField,
        coefficients: &[BigInt],
    ) -> Result<Self, FiniteFieldError> {
        if coefficients.len() > MAX_FINITE_FIELD_DEGREE + 1 {
            return Err(FiniteFieldError::PolynomialDegreeLimit {
                max_degree: MAX_FINITE_FIELD_DEGREE,
            });
        }
        let coefficients =
            factorization_kernel::from_integer_coefficients(coefficients, field.characteristic);
        Ok(Self::from_canonical(field, coefficients))
    }

    /// Returns the prime field of this polynomial.
    #[must_use]
    pub const fn field(&self) -> PrimeField {
        self.field
    }

    /// Returns canonical coefficients in ascending degree order.
    #[must_use]
    pub fn coefficients(&self) -> &[u64] {
        &self.coefficients
    }

    /// Returns true exactly for the zero polynomial.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// Returns the degree, or None for the zero polynomial.
    #[must_use]
    pub fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }

    /// Returns the leading coefficient, or None for the zero polynomial.
    #[must_use]
    pub fn leading_coefficient(&self) -> Option<u64> {
        self.coefficients.last().copied()
    }

    /// Adds polynomials over the same prime field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different characteristics.
    pub fn add(&self, other: &Self) -> Result<Self, FiniteFieldError> {
        self.require_same_field(other)?;
        let mut coefficients = vec![0; self.coefficients.len().max(other.coefficients.len())];
        for (index, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient = self.field.add(
                self.coefficients.get(index).copied().unwrap_or(0),
                other.coefficients.get(index).copied().unwrap_or(0),
            );
        }
        Ok(Self::from_canonical(self.field, coefficients))
    }

    /// Subtracts polynomials over the same prime field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different characteristics.
    pub fn subtract(&self, other: &Self) -> Result<Self, FiniteFieldError> {
        self.require_same_field(other)?;
        Ok(Self::from_canonical(
            self.field,
            factorization_kernel::subtract(
                &self.coefficients,
                &other.coefficients,
                self.field.characteristic,
            ),
        ))
    }

    /// Multiplies polynomials over the same prime field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different characteristics,
    /// or PolynomialDegreeLimit if the product degree would exceed the bound.
    pub fn multiply(&self, other: &Self) -> Result<Self, FiniteFieldError> {
        self.require_same_field(other)?;
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(self.field));
        }
        let product_degree = self.degree().unwrap_or(0) + other.degree().unwrap_or(0);
        if product_degree > MAX_FINITE_FIELD_DEGREE {
            return Err(FiniteFieldError::PolynomialDegreeLimit {
                max_degree: MAX_FINITE_FIELD_DEGREE,
            });
        }
        Ok(Self::from_canonical(
            self.field,
            factorization_kernel::multiply(
                &self.coefficients,
                &other.coefficients,
                self.field.characteristic,
            ),
        ))
    }

    /// Divides polynomials over the same prime field, returning quotient and remainder.
    ///
    /// The result satisfies dividend = quotient * divisor + remainder, and the
    /// nonzero remainder has degree lower than the divisor.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields for operands from different fields and
    /// DivisionByZero if the divisor is the zero polynomial.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), FiniteFieldError> {
        self.require_same_field(divisor)?;
        if divisor.is_zero() {
            return Err(FiniteFieldError::DivisionByZero);
        }
        let (quotient, remainder) = factorization_kernel::divide_remainder(
            &self.coefficients,
            &divisor.coefficients,
            self.field.characteristic,
        )
        .ok_or(FiniteFieldError::InvariantViolation(
            "division by a nonzero polynomial failed",
        ))?;
        Ok((
            Self::from_canonical(self.field, quotient),
            Self::from_canonical(self.field, remainder),
        ))
    }

    /// Returns the polynomial remainder after division by divisor.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields for operands from different fields and
    /// DivisionByZero if divisor is the zero polynomial.
    pub fn remainder(&self, divisor: &Self) -> Result<Self, FiniteFieldError> {
        self.div_rem(divisor).map(|(_, remainder)| remainder)
    }

    /// Returns the inverse modulo a positive-degree polynomial, if it exists.
    ///
    /// A value is invertible modulo m exactly when it is coprime to m.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields for operands from different fields,
    /// DivisionByZero for a zero modulus, and ConstantPolynomialModulus for a
    /// nonzero constant modulus. A non-coprime value returns Ok(None).
    pub fn inverse_mod(&self, modulus: &Self) -> Result<Option<Self>, FiniteFieldError> {
        self.require_same_field(modulus)?;
        if modulus.is_zero() {
            return Err(FiniteFieldError::DivisionByZero);
        }
        if modulus.degree() == Some(0) {
            return Err(FiniteFieldError::ConstantPolynomialModulus);
        }
        let Some(inverse) = factorization_kernel::inverse_mod(
            &self.coefficients,
            &modulus.coefficients,
            self.field.characteristic,
        ) else {
            return Ok(None);
        };
        Ok(Some(Self::from_canonical(self.field, inverse)))
    }

    /// Returns the monic polynomial gcd over the shared prime field.
    ///
    /// gcd(0, 0) is zero; every nonzero gcd is normalized to leading coefficient one.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different characteristics.
    pub fn gcd(&self, other: &Self) -> Result<Self, FiniteFieldError> {
        self.require_same_field(other)?;
        let gcd = factorization_kernel::gcd(
            &self.coefficients,
            &other.coefficients,
            self.field.characteristic,
        )
        .ok_or(FiniteFieldError::InvariantViolation(
            "Euclidean polynomial gcd failed over a validated prime field",
        ))?;
        Ok(Self::from_canonical(self.field, gcd))
    }

    /// Returns the formal derivative over the same prime field.
    #[must_use]
    pub fn derivative(&self) -> Self {
        let coefficients =
            factorization_kernel::derivative(&self.coefficients, self.field.characteristic);
        Self::from_canonical(self.field, coefficients)
    }

    /// Factors a nonzero polynomial over its prime field, including multiplicities.
    ///
    /// # Errors
    /// Returns `ZeroPolynomial` for zero and the same resource errors as
    /// [`Self::factor_squarefree_monic`] for nonconstant inputs.
    pub fn factor(&self) -> Result<FiniteFieldFactorization, FiniteFieldError> {
        let unit = self
            .leading_coefficient()
            .ok_or(FiniteFieldError::ZeroPolynomial)?;
        let mut factors = Vec::new();
        if self.coefficients.len() > 1 {
            self.check_factorization_bounds(self.coefficients.len() - 1)?;
            let inverse = self.field.inverse(unit)?;
            let monic = Self::from_canonical(
                self.field,
                self.coefficients
                    .iter()
                    .map(|&c| self.field.multiply(c, inverse))
                    .collect(),
            );
            monic.factor_monic(1, &mut factors)?;
            factors.sort_unstable_by(|(a, _), (b, _)| {
                a.coefficients
                    .len()
                    .cmp(&b.coefficients.len())
                    .then_with(|| a.coefficients.cmp(&b.coefficients))
            });
        }
        Ok(FiniteFieldFactorization { unit, factors })
    }

    /// Factors a monic square-free polynomial using the bounded Berlekamp kernel.
    ///
    /// A non-square-free polynomial returns Ok(None), allowing callers to run
    /// square-free decomposition separately. A constant one returns Some with
    /// an empty factor list. Factors are monic, irreducible, and sorted by degree
    /// then ascending coefficient vector.
    ///
    /// # Errors
    ///
    /// Returns ZeroPolynomial for zero, NotMonic for nonmonic input,
    /// FactorizationDegreeLimit above MAX_SQUAREFREE_FACTOR_DEGREE, or
    /// FactorizationCharacteristicLimit above
    /// MAX_SQUAREFREE_FACTOR_CHARACTERISTIC. InvariantViolation reports a
    /// failed exact-kernel invariant.
    pub fn factor_squarefree_monic(&self) -> Result<Option<Vec<Self>>, FiniteFieldError> {
        if self.is_zero() {
            return Err(FiniteFieldError::ZeroPolynomial);
        }
        if self.leading_coefficient() != Some(1) {
            return Err(FiniteFieldError::NotMonic);
        }
        let degree = self.degree().unwrap_or(0);
        if degree == 0 {
            return Ok(Some(Vec::new()));
        }
        self.check_factorization_bounds(degree)?;
        let Some(factors) =
            factorization_kernel::factor_squarefree(&self.coefficients, self.field.characteristic)
                .map_err(FiniteFieldError::InvariantViolation)?
        else {
            return Ok(None);
        };
        let factors = factors
            .into_iter()
            .map(|factor| Self::from_canonical(self.field, factor))
            .collect();
        Ok(Some(factors))
    }

    fn factor_monic(
        &self,
        multiplicity_scale: usize,
        factors: &mut Vec<(Self, usize)>,
    ) -> Result<(), FiniteFieldError> {
        let mut repeated = self.gcd(&self.derivative())?;
        let mut square_free = self.factorization_quotient(&repeated)?;
        let mut multiplicity = 1;
        while square_free.coefficients.len() > 1 {
            let overlap = square_free.gcd(&repeated)?;
            let component = square_free.factorization_quotient(&overlap)?;
            let atoms = component.factor_squarefree_monic()?.ok_or(
                FiniteFieldError::InvariantViolation(
                    "square-free component contains a repeated factor",
                ),
            )?;
            factors.extend(
                atoms
                    .into_iter()
                    .map(|factor| (factor, multiplicity * multiplicity_scale)),
            );
            repeated = repeated.factorization_quotient(&overlap)?;
            square_free = overlap;
            multiplicity += 1;
        }
        if repeated.coefficients.len() > 1 {
            // The residual has zero derivative, hence is a p-th power over F_p.
            let characteristic = self.field.characteristic as usize;
            debug_assert!(repeated.derivative().is_zero());
            let root = Self::from_canonical(
                self.field,
                repeated
                    .coefficients
                    .into_iter()
                    .step_by(characteristic)
                    .collect(),
            );
            root.factor_monic(multiplicity_scale * characteristic, factors)?;
        }
        Ok(())
    }

    fn factorization_quotient(&self, divisor: &Self) -> Result<Self, FiniteFieldError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if !remainder.is_zero() {
            return Err(FiniteFieldError::InvariantViolation(
                "factorization quotient is not exact",
            ));
        }
        Ok(quotient)
    }

    fn check_factorization_bounds(&self, degree: usize) -> Result<(), FiniteFieldError> {
        if degree > MAX_SQUAREFREE_FACTOR_DEGREE {
            return Err(FiniteFieldError::FactorizationDegreeLimit {
                max_degree: MAX_SQUAREFREE_FACTOR_DEGREE,
            });
        }
        if self.field.characteristic > MAX_SQUAREFREE_FACTOR_CHARACTERISTIC {
            return Err(FiniteFieldError::FactorizationCharacteristicLimit {
                max_characteristic: MAX_SQUAREFREE_FACTOR_CHARACTERISTIC,
            });
        }
        Ok(())
    }

    fn require_same_field(&self, other: &Self) -> Result<(), FiniteFieldError> {
        if self.field == other.field {
            Ok(())
        } else {
            Err(FiniteFieldError::DifferentFields)
        }
    }

    fn from_canonical(field: PrimeField, mut coefficients: Vec<u64>) -> Self {
        factorization_kernel::trim(&mut coefficients);
        debug_assert!(coefficients.len() <= MAX_FINITE_FIELD_DEGREE + 1);
        Self {
            field,
            coefficients,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Polynomial};

    #[test]
    fn prime_field_operations_satisfy_field_axioms_exhaustively_for_small_primes() {
        for characteristic in [2, 3, 5, 7] {
            let field = PrimeField::new(characteristic).expect("prime characteristic");
            for a in 0..characteristic {
                assert_eq!(field.add(a, 0), a);
                assert_eq!(field.add(a, field.negate(a)), 0);
                assert_eq!(field.multiply(a, 1), a);
                if a != 0 {
                    assert_eq!(field.multiply(a, field.inverse(a).unwrap()), 1);
                } else {
                    assert_eq!(field.inverse(a), Err(FiniteFieldError::DivisionByZero));
                }
                for b in 0..characteristic {
                    assert_eq!(field.add(a, b), field.add(b, a));
                    assert_eq!(field.multiply(a, b), field.multiply(b, a));
                    for c in 0..characteristic {
                        assert_eq!(field.add(field.add(a, b), c), field.add(a, field.add(b, c)));
                        assert_eq!(
                            field.multiply(field.multiply(a, b), c),
                            field.multiply(a, field.multiply(b, c))
                        );
                        assert_eq!(
                            field.multiply(a, field.add(b, c)),
                            field.add(field.multiply(a, b), field.multiply(a, c))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn field_constructor_rejects_composites_and_overlarge_primes() {
        for modulus in [0, 1, 4, 9, 15, 561, 341_550_071_728_321, u64::MAX] {
            assert!(matches!(
                PrimeField::new(modulus),
                Err(FiniteFieldError::InvalidModulus { modulus: rejected }) if rejected == modulus
            ));
        }
        assert_eq!(
            PrimeField::new(18_446_744_073_709_551_557),
            Err(FiniteFieldError::UnsupportedModulus {
                modulus: 18_446_744_073_709_551_557,
                max: MAX_FINITE_FIELD_CHARACTERISTIC,
            })
        );
    }

    #[test]
    fn polynomial_division_gcd_and_canonical_representatives_are_exact() {
        let field = PrimeField::new(5).expect("prime characteristic");
        let dividend = FiniteFieldPolynomial::from_coefficients(field, &[1, 0, 1])
            .expect("bounded polynomial");
        let divisor =
            FiniteFieldPolynomial::from_coefficients(field, &[1, 1]).expect("bounded polynomial");
        let (quotient, remainder) = dividend.div_rem(&divisor).expect("nonzero divisor");
        assert_eq!(quotient.coefficients(), &[4, 1]);
        assert_eq!(remainder.coefficients(), &[2]);
        assert_eq!(
            quotient
                .multiply(&divisor)
                .unwrap()
                .add(&remainder)
                .unwrap(),
            dividend
        );
        assert!(matches!(
            dividend.div_rem(&FiniteFieldPolynomial::zero(field)),
            Err(FiniteFieldError::DivisionByZero)
        ));
        let invertible = FiniteFieldPolynomial::from_coefficients(field, &[1, 1]).unwrap();
        let modulus = FiniteFieldPolynomial::from_coefficients(field, &[2, 0, 1]).unwrap();
        let inverse = invertible.inverse_mod(&modulus).unwrap().unwrap();
        assert_eq!(
            invertible
                .multiply(&inverse)
                .unwrap()
                .remainder(&modulus)
                .unwrap(),
            FiniteFieldPolynomial::one(field)
        );
        let shared_factor_modulus =
            FiniteFieldPolynomial::from_coefficients(field, &[2, 3, 1]).unwrap();
        assert_eq!(
            invertible.inverse_mod(&shared_factor_modulus).unwrap(),
            None
        );
        assert!(matches!(
            invertible.inverse_mod(&FiniteFieldPolynomial::zero(field)),
            Err(FiniteFieldError::DivisionByZero)
        ));
        assert!(matches!(
            invertible.inverse_mod(&FiniteFieldPolynomial::one(field)),
            Err(FiniteFieldError::ConstantPolynomialModulus)
        ));

        let left = FiniteFieldPolynomial::from_coefficients(field, &[2, 3, 1]).unwrap();
        let right = FiniteFieldPolynomial::from_coefficients(field, &[3, 4, 1]).unwrap();
        let gcd = left.gcd(&right).expect("same field");
        assert_eq!(gcd.coefficients(), &[1, 1]);
        assert_eq!(left.remainder(&gcd).unwrap().coefficients(), &[]);
        assert_eq!(right.remainder(&gcd).unwrap().coefficients(), &[]);
        assert_eq!(
            FiniteFieldPolynomial::zero(field)
                .gcd(&right)
                .unwrap()
                .coefficients(),
            &[3, 4, 1]
        );
        assert!(
            FiniteFieldPolynomial::zero(field)
                .gcd(&FiniteFieldPolynomial::zero(field))
                .unwrap()
                .is_zero()
        );

        let other_field = PrimeField::new(3).unwrap();
        let foreign = FiniteFieldPolynomial::one(other_field);
        assert!(matches!(
            left.add(&foreign),
            Err(FiniteFieldError::DifferentFields)
        ));
    }

    #[test]
    fn prime_field_factorization_handles_frobenius_multiplicities_and_units() {
        let field = PrimeField::new(3).unwrap();
        let quartic = FiniteFieldPolynomial::from_coefficients(field, &[1, 0, 0, 0, 1]).unwrap();
        let minus = FiniteFieldPolynomial::from_coefficients(field, &[2, 2, 1]).unwrap();
        let plus = FiniteFieldPolynomial::from_coefficients(field, &[2, 1, 1]).unwrap();
        assert_eq!(
            quartic.factor().unwrap().factors(),
            &[(plus, 1), (minus, 1)]
        );
        let unit = FiniteFieldPolynomial::from_coefficients(field, &[2]).unwrap();
        let x = FiniteFieldPolynomial::indeterminate(field);
        let x_plus_one = x.add(&FiniteFieldPolynomial::one(field)).unwrap();
        let input = unit
            .multiply(&x)
            .unwrap()
            .multiply(&x)
            .unwrap()
            .multiply(&x_plus_one)
            .unwrap()
            .multiply(&x_plus_one)
            .unwrap()
            .multiply(&x_plus_one)
            .unwrap();
        let factored = input.factor().unwrap();
        assert_eq!(factored.unit(), 2);
        assert_eq!(factored.factors(), &[(x, 2), (x_plus_one, 3)]);
    }

    #[test]
    fn squarefree_finite_field_factors_reconstruct_and_match_rational_factorization() {
        let field = PrimeField::new(3).unwrap();
        // (x^2 + 1)(x^2 + x + 2) over F_3.
        let polynomial = FiniteFieldPolynomial::from_coefficients(field, &[2, 1, 0, 1, 1])
            .expect("bounded polynomial");
        let factors = polynomial
            .factor_squarefree_monic()
            .unwrap()
            .expect("square-free input");
        assert_eq!(
            factors
                .iter()
                .map(FiniteFieldPolynomial::coefficients)
                .collect::<Vec<_>>(),
            vec![&[1, 0, 1][..], &[2, 1, 1][..]]
        );
        let reconstructed = factors
            .iter()
            .try_fold(FiniteFieldPolynomial::one(field), |product, factor| {
                product.multiply(factor)
            })
            .unwrap();
        assert_eq!(reconstructed, polynomial);
        assert_eq!(factors[0].gcd(&factors[1]).unwrap().coefficients(), &[1]);

        let raw_factors = factorization_kernel::factor_squarefree(polynomial.coefficients(), 3)
            .unwrap()
            .unwrap();
        assert_eq!(
            factors
                .iter()
                .map(|factor| factor.coefficients().to_vec())
                .collect::<Vec<_>>(),
            raw_factors
        );

        let x = Expr::symbol("x");
        let rational_expression = Expr::add([
            Expr::pow(x.clone(), 4).unwrap(),
            Expr::pow(x.clone(), 3).unwrap(),
            Expr::mul([Expr::integer(3), Expr::pow(x.clone(), 2).unwrap()]),
            x,
            Expr::integer(2),
        ]);
        let rational_polynomial = Polynomial::from_expr(&rational_expression).unwrap();
        let crate::FactorizationOutcome::Complete(rational_factors) =
            crate::factor_univariate_polynomial(&rational_polynomial).unwrap()
        else {
            panic!("the rational factorization should complete");
        };
        let reductions = rational_factors
            .factors()
            .iter()
            .map(|factor| {
                let polynomial = factor.polynomial();
                let mut coefficients = vec![BigInt::from(0); 3];
                for (powers, coefficient) in polynomial.terms() {
                    assert_eq!(powers.len(), 1);
                    assert_eq!(coefficient.denom(), &BigInt::from(1));
                    coefficients[usize::try_from(powers[0]).unwrap()] = coefficient.numer().clone();
                }
                FiniteFieldPolynomial::from_integer_coefficients(field, &coefficients).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(reductions, factors);
    }

    #[test]
    fn factorization_reports_squarefree_and_resource_boundaries() {
        let binary = PrimeField::new(2).unwrap();
        let repeated = FiniteFieldPolynomial::from_coefficients(binary, &[1, 0, 1]).unwrap();
        assert_eq!(repeated.factor_squarefree_monic().unwrap(), None);
        assert!(matches!(
            FiniteFieldPolynomial::zero(binary).factor_squarefree_monic(),
            Err(FiniteFieldError::ZeroPolynomial)
        ));

        let too_large_field = PrimeField::new(101).unwrap();
        let polynomial =
            FiniteFieldPolynomial::from_coefficients(too_large_field, &[1, 1]).unwrap();
        assert!(matches!(
            polynomial.factor_squarefree_monic(),
            Err(FiniteFieldError::FactorizationCharacteristicLimit { .. })
        ));
        let mut coefficients = vec![0; MAX_SQUAREFREE_FACTOR_DEGREE + 2];
        *coefficients.last_mut().unwrap() = 1;
        let high_degree = FiniteFieldPolynomial::from_coefficients(binary, &coefficients).unwrap();
        assert!(matches!(
            high_degree.factor_squarefree_monic(),
            Err(FiniteFieldError::FactorizationDegreeLimit { .. })
        ));
    }

    #[test]
    fn integer_coefficients_reduce_signed_bigints_canonically() {
        let field = PrimeField::new(5).unwrap();
        let polynomial = FiniteFieldPolynomial::from_integer_coefficients(
            field,
            &[BigInt::from(-1), BigInt::from(10), BigInt::from(7)],
        )
        .unwrap();
        assert_eq!(polynomial.coefficients(), &[4, 0, 2]);
    }
}
