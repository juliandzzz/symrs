//! Exact arithmetic over prime fields and univariate polynomials over them.
//!
//! Polynomial coefficients are stored in ascending degree order.

use num_bigint::BigInt;
use thiserror::Error;

use super::Zp64;

use super::ff_kernel as factorization_kernel;
pub use crate::finite_field_factorization::{FiniteFieldFactorization, prime_field_roots};

/// Maximum characteristic accepted by the reusable field and polynomial API.
pub const MAX_FINITE_FIELD_CHARACTERISTIC: u64 = u64::MAX / 2;

/// Conservative sizing default for downstream dense algorithms. This is
/// not a degree limit on `FiniteFieldPolynomial` arithmetic.
pub const MAX_FINITE_FIELD_DEGREE: usize = 256;

/// The dense Berlekamp matrix uses one u64 per entry. Bound its storage
/// to one GiB without restricting ordinary polynomial arithmetic.
pub const MAX_SQUAREFREE_FACTOR_DEGREE: usize = ((1usize << 30) / size_of::<u64>()).isqrt();

/// Square-free factorization supports every accepted prime field.
pub const MAX_SQUAREFREE_FACTOR_CHARACTERISTIC: u64 = MAX_FINITE_FIELD_CHARACTERISTIC;

/// Errors returned by prime-field arithmetic and finite-field polynomials.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FiniteFieldError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The allocator could not reserve temporary polynomial storage.
    #[error("unable to allocate finite-field polynomial workspace")]
    AllocationFailed,
    /// The requested modulus is less than two or is composite.
    #[error("modulus {modulus} is not prime")]
    InvalidModulus { modulus: u64 },
    /// The prime exceeds the supported field characteristic.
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
    /// The deterministic Cantor–Zassenhaus samples did not separate every factor.
    #[error("finite-field factorization exhausted {max_trials} Cantor–Zassenhaus trials")]
    FactorizationSplitLimit { max_trials: usize },
    /// An invariant of the existing exact finite-field kernel failed.
    #[error("internal finite-field algorithm invariant failed: {0}")]
    InvariantViolation(&'static str),
}

impl From<factorization_kernel::KernelError> for FiniteFieldError {
    fn from(error: factorization_kernel::KernelError) -> Self {
        use factorization_kernel::KernelError;
        match error {
            KernelError::Invariant(reason) => Self::InvariantViolation(reason),
            KernelError::SplitLimit { max_trials } => Self::FactorizationSplitLimit { max_trials },
            KernelError::Allocation => Self::AllocationFailed,
            KernelError::Cancelled(error) => Self::Cancelled(error),
        }
    }
}

/// A prime field F_p with exact u64 representatives.
///
/// Scalar arithmetic accepts arbitrary u64 representatives and reduces each
/// input modulo p. Every returned representative is canonical in [0, p).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PrimeField {
    zp: Zp64,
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
        let zp = Zp64::new(characteristic).ok_or(FiniteFieldError::InvalidModulus {
            modulus: characteristic,
        })?;
        if characteristic > MAX_FINITE_FIELD_CHARACTERISTIC {
            return Err(FiniteFieldError::UnsupportedModulus {
                modulus: characteristic,
                max: MAX_FINITE_FIELD_CHARACTERISTIC,
            });
        }
        Ok(Self { zp })
    }

    pub(crate) const fn residues(self) -> Zp64 {
        self.zp
    }

    /// Returns the prime characteristic p.
    #[must_use]
    pub const fn characteristic(self) -> u64 {
        self.zp.characteristic()
    }

    /// Reduces an unsigned integer representative into [0, p).
    #[must_use]
    pub const fn normalize(self, value: u64) -> u64 {
        self.zp.normalize(value)
    }

    /// Adds two residue representatives modulo p.
    #[must_use]
    pub fn add(self, left: u64, right: u64) -> u64 {
        self.zp.add(self.normalize(left), self.normalize(right))
    }

    /// Subtracts two residue representatives modulo p.
    #[must_use]
    pub fn subtract(self, left: u64, right: u64) -> u64 {
        self.zp.sub(self.normalize(left), self.normalize(right))
    }

    /// Negates a residue representative modulo p.
    #[must_use]
    pub fn negate(self, value: u64) -> u64 {
        self.zp.neg(self.normalize(value))
    }

    /// Multiplies two residue representatives modulo p.
    #[must_use]
    pub fn multiply(self, left: u64, right: u64) -> u64 {
        self.zp.mul(self.normalize(left), self.normalize(right))
    }

    /// Raises a residue representative to a nonnegative integer power modulo p.
    ///
    /// The exponent zero returns the multiplicative identity, including 0^0.
    #[must_use]
    pub fn pow(self, base: u64, exponent: u64) -> u64 {
        self.zp.pow(self.normalize(base), exponent)
    }

    /// Returns the multiplicative inverse of a nonzero residue.
    ///
    /// # Errors
    ///
    /// Returns DivisionByZero if value is congruent to zero modulo p.
    pub fn inverse(self, value: u64) -> Result<u64, FiniteFieldError> {
        self.zp
            .inv(self.normalize(value))
            .ok_or(FiniteFieldError::DivisionByZero)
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
    /// Returns `Cancelled` if the active computation has been cancelled.
    pub fn from_coefficients(
        field: PrimeField,
        coefficients: &[u64],
    ) -> Result<Self, FiniteFieldError> {
        symrs_core::check_cancelled()?;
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
    /// Returns `Cancelled` if the active computation has been cancelled.
    pub fn from_integer_coefficients(
        field: PrimeField,
        coefficients: &[BigInt],
    ) -> Result<Self, FiniteFieldError> {
        symrs_core::check_cancelled()?;
        let coefficients = factorization_kernel::from_integers(field.zp, coefficients);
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
            factorization_kernel::subtract(self.field.zp, &self.coefficients, &other.coefficients),
        ))
    }

    /// Multiplies polynomials over the same prime field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different characteristics,
    /// or `AllocationFailed` if the product buffer cannot be reserved.
    pub fn multiply(&self, other: &Self) -> Result<Self, FiniteFieldError> {
        self.require_same_field(other)?;
        symrs_core::check_cancelled()?;
        Ok(Self::from_canonical(
            self.field,
            factorization_kernel::multiply(self.field.zp, &self.coefficients, &other.coefficients)?,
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
            self.field.zp,
            self.coefficients.clone(),
            &divisor.coefficients,
        )?;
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
        self.require_same_field(divisor)?;
        if divisor.is_zero() {
            return Err(FiniteFieldError::DivisionByZero);
        }
        let remainder = factorization_kernel::remainder(
            self.field.zp,
            self.coefficients.clone(),
            &divisor.coefficients,
        )?;
        Ok(Self::from_canonical(self.field, remainder))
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
            self.field.zp,
            &self.coefficients,
            &modulus.coefficients,
        )?
        else {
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
        let gcd =
            factorization_kernel::gcd(self.field.zp, &self.coefficients, &other.coefficients)?;
        Ok(Self::from_canonical(self.field, gcd))
    }

    /// Returns the formal derivative over the same prime field.
    #[must_use]
    pub fn derivative(&self) -> Self {
        let coefficients = factorization_kernel::derivative(self.field.zp, &self.coefficients);
        Self::from_canonical(self.field, coefficients)
    }

    /// Raises a polynomial to the characteristic in the quotient by `modulus`.
    pub fn frobenius_mod(&self, modulus: &Self) -> Result<Self, FiniteFieldError> {
        self.pow_mod_digits(std::iter::once(self.field.characteristic()), modulus)
    }

    /// Raises a polynomial modulo a positive-degree polynomial in the same field.
    pub fn pow_mod(
        &self,
        exponent: &num_bigint::BigUint,
        modulus: &Self,
    ) -> Result<Self, FiniteFieldError> {
        self.pow_mod_digits(exponent.iter_u64_digits(), modulus)
    }

    fn pow_mod_digits(
        &self,
        exponent: impl DoubleEndedIterator<Item = u64>,
        modulus: &Self,
    ) -> Result<Self, FiniteFieldError> {
        self.require_same_field(modulus)?;
        if modulus.is_zero() {
            return Err(FiniteFieldError::DivisionByZero);
        }
        if modulus.degree() == Some(0) {
            return Err(FiniteFieldError::ConstantPolynomialModulus);
        }
        let coefficients = factorization_kernel::pow_mod(
            self.field.zp,
            &self.coefficients,
            &modulus.coefficients,
            exponent,
        )?;
        Ok(Self::from_canonical(self.field, coefficients))
    }

    pub(crate) fn into_monic(mut self) -> Result<Self, FiniteFieldError> {
        let leading = self
            .leading_coefficient()
            .ok_or(FiniteFieldError::ZeroPolynomial)?;
        if leading != 1 {
            let inverse = self.field.inverse(leading)?;
            for coefficient in &mut self.coefficients {
                symrs_core::check_cancelled()?;
                *coefficient = self.field.multiply(*coefficient, inverse);
            }
        }
        Ok(self)
    }

    pub(crate) fn is_irreducible(&self) -> Result<bool, FiniteFieldError> {
        let Some(degree) = self.degree() else {
            return Ok(false);
        };
        let x = Self::indeterminate(self.field);
        let mut frobenius = x.clone();
        // Each reducible polynomial has a factor of degree d <= n/2,
        // and each degree-d irreducible divides x^(p^d) - x.
        for _ in 1..=degree / 2 {
            symrs_core::check_cancelled()?;
            frobenius = frobenius.frobenius_mod(self)?;
            let divisor = self.gcd(&frobenius.subtract(&x)?)?;
            if divisor.coefficients.len() > 1 {
                return Ok(false);
            }
        }
        Ok(degree > 0)
    }

    fn require_same_field(&self, other: &Self) -> Result<(), FiniteFieldError> {
        if self.field == other.field {
            Ok(())
        } else {
            Err(FiniteFieldError::DifferentFields)
        }
    }

    pub(crate) fn from_canonical(field: PrimeField, mut coefficients: Vec<u64>) -> Self {
        factorization_kernel::trim(&mut coefficients);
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

        let raw_factors = crate::finite_field_factorization::factor_squarefree(
            polynomial.coefficients(),
            Zp64::new(3).unwrap(),
        )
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
    fn cantor_zassenhaus_handles_mixed_degrees_multiplicities_and_units_over_f101() {
        let field = PrimeField::new(101).unwrap();
        let poly = |coefficients: &[u64]| {
            FiniteFieldPolynomial::from_coefficients(field, coefficients).unwrap()
        };
        let linear = poly(&[1, 1]);
        let quadratic = poly(&[99, 0, 1]); // 2 is a nonsquare modulo 101.
        let product = linear.multiply(&quadratic).unwrap();
        assert_eq!(
            product.factor_squarefree_monic().unwrap(),
            Some(vec![linear.clone(), quadratic.clone()])
        );
        let repeated = product.multiply(&quadratic).unwrap();
        assert_eq!(repeated.factor_squarefree_monic().unwrap(), None);
        let factorization = repeated.multiply(&poly(&[7])).unwrap().factor().unwrap();
        assert_eq!(factorization.unit(), 7);
        assert_eq!(factorization.factors(), &[(linear, 1), (quadratic, 2)]);
    }

    #[test]
    fn squarefree_splitting_scales_across_the_prime_cutover() {
        for (prime, count) in [(31, 8), (37, 16), (101, 65), ((1_u64 << 61) - 1, 64)] {
            let field = PrimeField::new(prime).unwrap();
            let expected: Vec<_> = (0..count)
                .map(|constant| {
                    FiniteFieldPolynomial::from_coefficients(field, &[constant, 1]).unwrap()
                })
                .collect();
            let product = expected
                .iter()
                .fold(FiniteFieldPolynomial::one(field), |acc, factor| {
                    acc.multiply(factor).unwrap()
                });
            assert_eq!(
                product.factor_squarefree_monic().unwrap(),
                Some(expected),
                "p = {prime}"
            );
        }
    }

    #[test]
    fn frobenius_test_matches_factorization_for_small_monic_polynomials() {
        for p in [2, 3, 5] {
            let field = PrimeField::new(p).unwrap();
            for degree in 1..=4 {
                for mut encoding in 0..p.pow(degree) {
                    let mut coefficients: Vec<_> = (0..degree)
                        .map(|_| {
                            let coefficient = encoding % p;
                            encoding /= p;
                            coefficient
                        })
                        .collect();
                    coefficients.push(1);
                    let f = FiniteFieldPolynomial::from_coefficients(field, &coefficients).unwrap();
                    let irreducible = f
                        .factor_squarefree_monic()
                        .unwrap()
                        .is_some_and(|factors| factors.len() == 1);
                    assert_eq!(f.is_irreducible().unwrap(), irreducible, "{f:?}");
                }
            }
        }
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

        assert!(matches!(
            FiniteFieldPolynomial::check_factorization_degree(MAX_SQUAREFREE_FACTOR_DEGREE + 1),
            Err(FiniteFieldError::FactorizationDegreeLimit { .. })
        ));
    }

    #[test]
    fn dense_arithmetic_and_multiplicities_exceed_the_downstream_sizing_default() {
        let binary = PrimeField::new(2).unwrap();
        let mut coefficients = vec![0; 257];
        coefficients[256] = 1;
        let power = FiniteFieldPolynomial::from_coefficients(binary, &coefficients).unwrap();
        let square = power.multiply(&power).unwrap();
        assert_eq!(square.degree(), Some(512));
        let round_trip =
            FiniteFieldPolynomial::from_coefficients(binary, square.coefficients()).unwrap();
        assert_eq!(round_trip, square);
        assert_eq!(
            square.factor().unwrap().factors(),
            &[(FiniteFieldPolynomial::indeterminate(binary), 512)]
        );
    }

    #[test]
    fn factorization_propagates_cancellation() {
        let x = FiniteFieldPolynomial::indeterminate(PrimeField::new(3).unwrap());
        let result =
            symrs_core::with_timeout(std::time::Duration::ZERO, || x.factor_squarefree_monic());
        assert_eq!(
            result,
            Err(FiniteFieldError::Cancelled(symrs_core::Cancelled::timeout()))
        );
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
