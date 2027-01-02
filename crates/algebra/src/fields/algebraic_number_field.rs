//! Certified algebraic number fields with exact rational coordinates.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::finite_field::{FiniteFieldError, FiniteFieldPolynomial, PrimeField};
use crate::linear::{dense_modular, normal_forms::DenseMatrix};
use crate::univariate::UniPolynomial;

/// Largest defining degree that leaves room for an unreduced product.
pub const MAX_ALGEBRAIC_FIELD_DEGREE: usize = (isize::MAX as usize / size_of::<BigRational>()) / 2;

/// Leave room for the bit length of a product of two defining coefficients.
pub const MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS: u64 = (isize::MAX as u64).saturating_mul(8) / 2;

/// Largest degree representable in a dense rational coefficient vector.
pub const MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE: usize =
    isize::MAX as usize / size_of::<BigRational>() - 1;

/// Default search bound; some irreducible polynomials have no irreducible reduction.
pub const MAX_IRREDUCIBILITY_CERTIFICATE_PRIME: u64 = 8_191;

#[derive(Clone, Debug, Eq, PartialEq)]
struct AlgebraicNumberFieldData {
    defining_polynomial: Box<[BigInt]>,
    modulus: UniPolynomial,
    irreducibility_prime: u64,
}

/// An exact field Q(alpha) presented by a certified irreducible polynomial.
///
/// The defining polynomial is monic over the integers, with coefficients stored
/// in ascending degree order. Construction requires an irreducible reduction
/// modulo one of the documented candidate primes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlgebraicNumberField {
    data: Arc<AlgebraicNumberFieldData>,
}

/// Exact algebraic-field failures, including uncertified inputs and inverses.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicNumberError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The defining polynomial degree is below the supported minimum.
    #[error("defining polynomial degree {degree} is below minimum {minimum}")]
    DegreeTooSmall { degree: usize, minimum: usize },
    /// The defining polynomial degree exceeds the supported maximum.
    #[error("defining polynomial degree {degree} exceeds maximum {maximum}")]
    DegreeLimitExceeded { degree: usize, maximum: usize },
    /// The leading coefficient must be one.
    #[error("defining polynomial is not monic; leading coefficient is {leading_coefficient}")]
    DefiningPolynomialNotMonic { leading_coefficient: BigInt },
    /// A defining-polynomial coefficient exceeds the configured bit bound.
    #[error("defining coefficient {index} has {bits} bits, exceeding limit {limit}")]
    DefiningCoefficientBitLimit { index: usize, bits: u64, limit: u64 },
    /// None of the bounded modular reductions certified irreducibility.
    #[error("irreducibility was not certified by any of {primes_checked} candidate primes")]
    IrreducibilityNotCertified { primes_checked: usize },
    /// Element conversion exceeds the polynomial degree bound.
    #[error("element polynomial degree {degree} exceeds limit {maximum}")]
    ElementPolynomialDegreeLimit { degree: usize, maximum: usize },
    /// Arithmetic operands use different defining polynomials.
    #[error("algebraic numbers belong to different defining fields")]
    DifferentFields,
    /// The exact polynomial gcd has positive degree, so the element is not invertible.
    #[error("element is not invertible; polynomial gcd has degree {gcd_degree}")]
    NonInvertibleElement { gcd_degree: usize },
    /// A computed Bézout witness failed exact verification.
    #[error("computed algebraic inverse certificate failed exact verification")]
    InverseCertificateVerificationFailed,
    /// Exact linear algebra failed to produce an expected field invariant.
    #[error("exact algebraic linear algebra failed: {reason}")]
    LinearAlgebraFailure { reason: &'static str },
    /// An existing exact finite-field operation failed during certification.
    #[error(transparent)]
    FiniteField(#[from] FiniteFieldError),
}

impl AlgebraicNumberField {
    /// Constructs Q(alpha) after certifying that the defining polynomial is irreducible.
    ///
    /// Supply monic integer coefficients in ascending degree order (degree at least two).
    /// An irreducible reduction through `MAX_IRREDUCIBILITY_CERTIFICATE_PRIME`
    /// proves irreducibility. Failure to find one does not prove reducibility.
    ///
    /// # Errors
    ///
    /// Returns an error for a degree, monicity, or coefficient-bound violation,
    /// when irreducibility cannot be certified, or if the finite-field checker
    /// reports an exact arithmetic failure.
    pub fn new(defining_polynomial: Vec<BigInt>) -> Result<Self, AlgebraicNumberError> {
        Self::new_with_certificate_bound(defining_polynomial, MAX_IRREDUCIBILITY_CERTIFICATE_PRIME)
    }

    /// Searches primes up to and including `max_prime` for an irreducible reduction.
    /// Returns the same construction errors as [`Self::new`].
    pub fn new_with_certificate_bound(
        defining_polynomial: Vec<BigInt>,
        max_prime: u64,
    ) -> Result<Self, AlgebraicNumberError> {
        symrs_core::check_cancelled()?;
        let degree = defining_polynomial.len().saturating_sub(1);
        if degree < 2 {
            return Err(AlgebraicNumberError::DegreeTooSmall { degree, minimum: 2 });
        }
        if degree > MAX_ALGEBRAIC_FIELD_DEGREE {
            return Err(AlgebraicNumberError::DegreeLimitExceeded {
                degree,
                maximum: MAX_ALGEBRAIC_FIELD_DEGREE,
            });
        }
        let leading_coefficient = defining_polynomial[degree].clone();
        if leading_coefficient != BigInt::one() {
            return Err(AlgebraicNumberError::DefiningPolynomialNotMonic {
                leading_coefficient,
            });
        }
        for (index, coefficient) in defining_polynomial.iter().enumerate() {
            let bits = coefficient.bits();
            if bits > MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS {
                return Err(AlgebraicNumberError::DefiningCoefficientBitLimit {
                    index,
                    bits,
                    limit: MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS,
                });
            }
        }

        let irreducibility_prime = find_certificate_prime(&defining_polynomial, max_prime)?;

        Ok(Self {
            data: Arc::new(AlgebraicNumberFieldData {
                modulus: UniPolynomial::from_coefficients(
                    defining_polynomial
                        .iter()
                        .cloned()
                        .map(BigRational::from_integer),
                ),
                defining_polynomial: defining_polynomial.into_boxed_slice(),
                irreducibility_prime,
            }),
        })
    }

    /// Returns the extension degree.
    pub fn degree(&self) -> usize {
        self.data.defining_polynomial.len() - 1
    }

    /// Returns the monic defining polynomial in ascending degree order.
    pub fn defining_polynomial(&self) -> &[BigInt] {
        &self.data.defining_polynomial
    }

    /// Returns the prime whose irreducible reduction certifies the field.
    pub fn irreducibility_certificate_prime(&self) -> u64 {
        self.data.irreducibility_prime
    }

    /// Rechecks the stored prime-reduction irreducibility certificate exactly.
    pub fn verify_irreducibility_certificate(&self) -> Result<bool, AlgebraicNumberError> {
        has_irreducible_reduction(
            &self.data.defining_polynomial,
            PrimeField::new(self.data.irreducibility_prime)?,
        )
    }

    /// Returns the zero element in the canonical power basis.
    pub fn zero(&self) -> AlgebraicNumber {
        self.element_from_reduced(vec![BigRational::zero()])
    }

    /// Returns the multiplicative identity in the canonical power basis.
    pub fn one(&self) -> AlgebraicNumber {
        self.from_rational(BigRational::one())
    }

    /// Returns the residue class alpha of the polynomial indeterminate.
    pub fn generator(&self) -> AlgebraicNumber {
        let mut coefficients = vec![BigRational::zero(); self.degree()];
        coefficients[1] = BigRational::one();
        self.element_from_reduced(coefficients)
    }

    /// Embeds a rational number as a constant field element.
    pub fn from_rational(&self, value: BigRational) -> AlgebraicNumber {
        self.element_from_reduced(vec![value])
    }

    /// Reduces a rational-coefficient polynomial to the canonical power basis.
    ///
    /// The input vector is in ascending degree order. Trailing zero coefficients
    /// are ignored before enforcing MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE.
    ///
    /// # Errors
    ///
    /// Returns ElementPolynomialDegreeLimit when the trimmed input degree exceeds
    /// MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE.
    pub fn from_coefficients(
        &self,
        coefficients: impl Into<Vec<BigRational>>,
    ) -> Result<AlgebraicNumber, AlgebraicNumberError> {
        let polynomial = UniPolynomial::from_coefficients(coefficients.into());
        let degree = polynomial.degree().unwrap_or(0);
        if degree > MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE {
            return Err(AlgebraicNumberError::ElementPolynomialDegreeLimit {
                degree,
                maximum: MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE,
            });
        }
        self.reduce(polynomial)
    }

    fn element_from_reduced(&self, mut coefficients: Vec<BigRational>) -> AlgebraicNumber {
        debug_assert!(coefficients.len() <= self.degree());
        coefficients.resize(self.degree(), BigRational::zero());
        AlgebraicNumber {
            field: self.clone(),
            coefficients: coefficients.into_boxed_slice(),
        }
    }

    fn reduce(&self, polynomial: UniPolynomial) -> Result<AlgebraicNumber, AlgebraicNumberError> {
        let residue = polynomial
            .try_residue(&self.data.modulus)?
            .expect("nonzero defining polynomial");
        Ok(self.element_from_reduced(residue.into_coefficients()))
    }
}

/// An element represented by its unique degree-bounded rational power-basis vector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlgebraicNumber {
    field: AlgebraicNumberField,
    coefficients: Box<[BigRational]>,
}

impl AlgebraicNumber {
    /// Returns the defining field of this element.
    pub fn field(&self) -> &AlgebraicNumberField {
        &self.field
    }

    /// Returns the canonical coefficients of 1, alpha, ..., alpha^(n-1).
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Returns true exactly for the additive identity.
    pub fn is_zero(&self) -> bool {
        self.coefficients.iter().all(Zero::is_zero)
    }

    /// Returns the field trace, computed as the trace of multiplication by this element.
    pub fn trace(&self) -> Result<BigRational, AlgebraicNumberError> {
        let matrix = self.multiplication_matrix()?;
        Ok((0..matrix.rows()).fold(BigRational::zero(), |sum, index| {
            sum + &matrix[(index, index)]
        }))
    }

    /// Returns the field norm, computed as the determinant of multiplication by this element.
    pub fn norm(&self) -> Result<BigRational, AlgebraicNumberError> {
        dense_modular::determinant_rational(&self.multiplication_matrix()?)?.ok_or(
            AlgebraicNumberError::LinearAlgebraFailure {
                reason: "could not certify multiplication determinant",
            },
        )
    }

    /// Returns the monic minimal polynomial in ascending degree order.
    ///
    /// Powers are tested for exact linear dependence over Q, up to the supported
    /// extension degree. The first dependence gives the minimal polynomial.
    pub fn minimal_polynomial(&self) -> Result<Vec<BigRational>, AlgebraicNumberError> {
        let degree = self.field.degree();
        let mut powers = Vec::with_capacity(degree + 1);
        powers.push(self.field.one());
        for power in 1..=degree {
            symrs_core::check_cancelled()?;
            let next = powers[power - 1].multiply(self)?;
            powers.push(next);
            let relation = dependence_coefficients(&powers)?;
            if let Some(mut coefficients) = relation {
                coefficients.push(BigRational::one());
                return Ok(coefficients);
            }
        }
        Err(AlgebraicNumberError::LinearAlgebraFailure {
            reason: "powers exceeded the field dimension without a dependence",
        })
    }

    fn multiplication_matrix(&self) -> Result<DenseMatrix<BigRational>, AlgebraicNumberError> {
        let degree = self.field.degree();
        let mut matrix = rational_workspace(degree, degree)?;
        for column in 0..degree {
            symrs_core::check_cancelled()?;
            let mut basis = vec![BigRational::zero(); degree];
            basis[column] = BigRational::one();
            let basis_element = self.field.element_from_reduced(basis);
            let image = self.multiply(&basis_element)?;
            for (row, coefficient) in image.coefficients.iter().enumerate() {
                matrix[(row, column)] = coefficient.clone();
            }
        }
        Ok(matrix)
    }

    /// Returns the rational value when all nonconstant power-basis coefficients vanish.
    pub fn as_rational(&self) -> Option<&BigRational> {
        self.coefficients[1..]
            .iter()
            .all(Zero::is_zero)
            .then(|| &self.coefficients[0])
    }

    /// Adds elements from the same defining field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different defining polynomials.
    pub fn add(&self, other: &Self) -> Result<Self, AlgebraicNumberError> {
        self.require_same_field(other)?;
        let coefficients = self
            .coefficients
            .iter()
            .zip(other.coefficients.iter())
            .map(|(left, right)| left + right)
            .collect();
        Ok(Self {
            field: self.field.clone(),
            coefficients,
        })
    }

    /// Subtracts elements from the same defining field.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different defining polynomials.
    pub fn subtract(&self, other: &Self) -> Result<Self, AlgebraicNumberError> {
        self.require_same_field(other)?;
        let coefficients = self
            .coefficients
            .iter()
            .zip(other.coefficients.iter())
            .map(|(left, right)| left - right)
            .collect();
        Ok(Self {
            field: self.field.clone(),
            coefficients,
        })
    }

    /// Multiplies and reduces elements modulo the defining polynomial.
    ///
    /// # Errors
    ///
    /// Returns DifferentFields if the operands have different defining polynomials.
    pub fn multiply(&self, other: &Self) -> Result<Self, AlgebraicNumberError> {
        self.require_same_field(other)?;
        let product = UniPolynomial::product_with(
            self.coefficients(),
            other.coefficients(),
            symrs_core::check_cancelled,
        )?;
        self.field.reduce(product)
    }

    /// Returns the inverse together with an exact Bézout witness modulo the field polynomial.
    ///
    /// The extended Euclidean algorithm computes s(x) such that
    /// s(x) * self(x) is congruent to one modulo the defining polynomial. The
    /// witness is reduced to the same canonical power basis as the inverse.
    ///
    /// # Errors
    ///
    /// Returns NonInvertibleElement when the polynomial gcd is nonconstant, or
    /// InverseCertificateVerificationFailed if the returned witness does not
    /// verify exactly.
    pub fn inverse_with_certificate(
        &self,
    ) -> Result<AlgebraicInverseCertificate, AlgebraicNumberError> {
        let representative = UniPolynomial::from_coefficients(self.coefficients.iter().cloned());
        let (gcd, bezout) = representative.extended_gcd_witness(&self.field.data.modulus)?;
        let gcd_degree = gcd.degree().expect("nonzero field modulus");
        if gcd_degree != 0 {
            return Err(AlgebraicNumberError::NonInvertibleElement { gcd_degree });
        }
        let inverse = self.field.reduce(bezout)?;
        let certificate = AlgebraicInverseCertificate {
            original: self.clone(),
            bezout_witness: inverse.coefficients.clone(),
            inverse,
        };
        if !certificate.try_verify()? {
            return Err(AlgebraicNumberError::InverseCertificateVerificationFailed);
        }
        Ok(certificate)
    }

    /// Returns the exact inverse, discarding the verifiable Bézout certificate.
    pub fn inverse(&self) -> Result<Self, AlgebraicNumberError> {
        Ok(self.inverse_with_certificate()?.inverse.clone())
    }

    fn require_same_field(&self, other: &Self) -> Result<(), AlgebraicNumberError> {
        if self.field == other.field {
            Ok(())
        } else {
            Err(AlgebraicNumberError::DifferentFields)
        }
    }
}

/// A checkable certificate that an algebraic element and its inverse multiply to one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlgebraicInverseCertificate {
    original: AlgebraicNumber,
    inverse: AlgebraicNumber,
    bezout_witness: Box<[BigRational]>,
}

impl AlgebraicInverseCertificate {
    /// Returns the element whose inverse was certified.
    pub fn original(&self) -> &AlgebraicNumber {
        &self.original
    }

    /// Returns the certified inverse element.
    pub fn inverse(&self) -> &AlgebraicNumber {
        &self.inverse
    }

    /// Returns the canonical coefficients of the Bézout polynomial witness.
    pub fn bezout_witness_coefficients(&self) -> &[BigRational] {
        &self.bezout_witness
    }

    /// Verifies that the witness represents the inverse and its product is one.
    pub fn verify(&self) -> bool {
        self.try_verify().unwrap_or(false)
    }

    fn try_verify(&self) -> Result<bool, AlgebraicNumberError> {
        if self.original.field != self.inverse.field
            || self.bezout_witness != self.inverse.coefficients
        {
            return Ok(false);
        }
        Ok(self.original.multiply(&self.inverse)? == self.original.field.one())
    }
}

fn find_certificate_prime(
    defining_polynomial: &[BigInt],
    max_prime: u64,
) -> Result<u64, AlgebraicNumberError> {
    let mut primes_checked = 0usize;
    for candidate in 2..=max_prime {
        symrs_core::check_cancelled()?;
        let field = match PrimeField::new(candidate) {
            Ok(field) => field,
            Err(FiniteFieldError::InvalidModulus { .. }) => continue,
            Err(error) => return Err(error.into()),
        };
        primes_checked = primes_checked.saturating_add(1);
        if has_irreducible_reduction(defining_polynomial, field)? {
            return Ok(candidate);
        }
    }
    Err(AlgebraicNumberError::IrreducibilityNotCertified { primes_checked })
}

fn has_irreducible_reduction(
    defining_polynomial: &[BigInt],
    field: PrimeField,
) -> Result<bool, AlgebraicNumberError> {
    let reduction = FiniteFieldPolynomial::from_integer_coefficients(field, defining_polynomial)?;
    Ok(reduction.is_irreducible()?)
}

fn rational_workspace(
    rows: usize,
    columns: usize,
) -> Result<DenseMatrix<BigRational>, AlgebraicNumberError> {
    symrs_core::check_cancelled()?;
    let row_bytes = columns
        .saturating_mul(size_of::<BigRational>())
        .saturating_add(size_of::<Vec<BigRational>>());
    if rows.saturating_mul(row_bytes) > 256 << 20 {
        return Err(AlgebraicNumberError::LinearAlgebraFailure {
            reason: "dense rational matrix exceeds 256 MiB",
        });
    }
    Ok(
        DenseMatrix::from_fn(rows, columns, |_, _| BigRational::zero())
            .expect("rational workspace size checked above"),
    )
}

fn dependence_coefficients(
    powers: &[AlgebraicNumber],
) -> Result<Option<Vec<BigRational>>, AlgebraicNumberError> {
    let degree = powers.len() - 1;
    let mut matrix = rational_workspace(powers[0].coefficients.len(), powers.len())?;
    for (column, power) in powers.iter().enumerate() {
        for (row, coefficient) in power.coefficients.iter().enumerate() {
            matrix[(row, column)] = coefficient.clone();
        }
    }
    let reduced = dense_modular::rref_rational(&matrix)?.ok_or(
        AlgebraicNumberError::LinearAlgebraFailure {
            reason: "could not certify power dependence",
        },
    )?;
    // The first dependence has all earlier powers as pivots, and the last power free.
    if !reduced.pivots.into_iter().eq(0..degree) {
        return Ok(None);
    }
    let mut coefficients = vec![BigRational::zero(); degree];
    for (row, column, value) in reduced.entries {
        if column == degree {
            coefficients[row] = -value;
        }
    }
    Ok(Some(coefficients))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{AlgebraicNumberError, AlgebraicNumberField, MAX_IRREDUCIBILITY_CERTIFICATE_PRIME};

    fn polynomial(coefficients: &[i64]) -> Vec<BigInt> {
        coefficients.iter().copied().map(BigInt::from).collect()
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn square_root_two_field() -> AlgebraicNumberField {
        AlgebraicNumberField::new(polynomial(&[-2, 0, 1])).expect("x^2 - 2 is irreducible")
    }

    #[test]
    fn dense_field_matrix_size_is_checked_before_allocation() {
        assert!(matches!(
            super::rational_workspace(usize::MAX, 2),
            Err(AlgebraicNumberError::LinearAlgebraFailure { .. })
        ));
    }

    #[test]
    fn construction_requires_a_monic_and_certified_polynomial() {
        let field = square_root_two_field();
        assert_eq!(field.irreducibility_certificate_prime(), 3);
        assert!(field.irreducibility_certificate_prime() <= MAX_IRREDUCIBILITY_CERTIFICATE_PRIME);
        assert!(field.verify_irreducibility_certificate().unwrap());
        assert_eq!(field.defining_polynomial(), polynomial(&[-2, 0, 1]));

        assert!(matches!(
            AlgebraicNumberField::new(Vec::new()),
            Err(AlgebraicNumberError::DegreeTooSmall { .. })
        ));
        assert_eq!(
            AlgebraicNumberField::new(polynomial(&[0, 0, 2])),
            Err(AlgebraicNumberError::DefiningPolynomialNotMonic {
                leading_coefficient: BigInt::from(2)
            })
        );
        assert!(matches!(
            AlgebraicNumberField::new(polynomial(&[-1, 0, 1])),
            Err(AlgebraicNumberError::IrreducibilityNotCertified { .. })
        ));
    }

    #[test]
    fn large_defining_polynomial_and_high_degree_element_reduce_exactly() {
        let c = (BigInt::from(5) << 257usize) + BigInt::from(2);
        let mut polynomial = vec![BigInt::zero(); 33];
        polynomial[0] = -&c;
        polynomial[32] = BigInt::one();
        let field = AlgebraicNumberField::new(polynomial).unwrap();
        assert_eq!(field.degree(), 32);
        assert!(field.verify_irreducibility_certificate().unwrap());
        let mut input = vec![BigRational::zero(); 289];
        input[288] = BigRational::one();
        assert_eq!(
            field.from_coefficients(input).unwrap(),
            field.from_rational(BigRational::from_integer(c.pow(9)))
        );
    }

    #[test]
    fn certificate_search_observes_cancellation() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            AlgebraicNumberField::new_with_certificate_bound(polynomial(&[1, 0, 0, 0, 1]), u64::MAX)
        });
        assert_eq!(
            result,
            Err(AlgebraicNumberError::Cancelled(
                symrs_core::Cancelled::requested()
            ))
        );
    }

    #[test]
    fn higher_degree_fields_certify_beyond_31_and_support_exact_arithmetic() {
        // x^n - c reduces to x^n at every smaller prime; the last case
        // gives x² − 712 modulo 1009, beyond the former search ceiling.
        for (degree, prime, multiplier) in [(8, 37, 2), (16, 61, 1), (24, 109, 6), (2, 1009, 1)] {
            let c = (2..prime)
                .filter(|&p| crate::number_theory::is_prime_u64(p))
                .fold(BigInt::from(multiplier), |product, p| product * p);
            let mut defining = vec![BigInt::zero(); degree + 1];
            defining[0] = -&c;
            defining[degree] = BigInt::one();
            let field = AlgebraicNumberField::new(defining).unwrap();
            assert_eq!(field.degree(), degree);
            assert_eq!(field.irreducibility_certificate_prime(), prime);
            assert!(field.verify_irreducibility_certificate().unwrap());
            let alpha = field.generator();
            let power = (0..degree).fold(field.one(), |value, _| value.multiply(&alpha).unwrap());
            assert_eq!(power, field.from_rational(BigRational::from_integer(c)));
            assert!(alpha.inverse_with_certificate().unwrap().verify());
        }
    }

    #[test]
    fn absence_of_an_irreducible_reduction_reports_the_exact_search_budget() {
        // x^4 + 1 is irreducible over Q but has no irreducible prime reduction.
        assert_eq!(
            AlgebraicNumberField::new_with_certificate_bound(polynomial(&[1, 0, 0, 0, 1]), 997),
            Err(AlgebraicNumberError::IrreducibilityNotCertified {
                primes_checked: 168
            }),
        );
    }

    #[test]
    fn canonical_reduction_and_exact_quadratic_arithmetic() {
        let field = square_root_two_field();
        let alpha = field.generator();
        let alpha_squared = alpha.multiply(&alpha).unwrap();
        assert_eq!(
            alpha_squared,
            field.from_rational(BigRational::from_integer(2.into()))
        );

        let reduced = field
            .from_coefficients(vec![
                BigRational::one(),
                BigRational::zero(),
                BigRational::one(),
            ])
            .unwrap();
        assert_eq!(
            reduced,
            field.from_rational(BigRational::from_integer(3.into()))
        );
        assert_eq!(
            reduced.as_rational(),
            Some(&BigRational::from_integer(3.into()))
        );
        assert_eq!(reduced.coefficients().len(), field.degree());

        let half = field.from_rational(rational(1, 2));
        let three_quarters_alpha = alpha
            .multiply(&field.from_rational(rational(3, 4)))
            .unwrap();
        let value = half.add(&three_quarters_alpha).unwrap();
        assert_eq!(value.coefficients(), &[rational(1, 2), rational(3, 4)]);

        let one_plus_alpha = field.one().add(&alpha).unwrap();
        assert_eq!(
            value.add(&one_plus_alpha).unwrap().coefficients(),
            &[rational(3, 2), rational(7, 4)]
        );
        assert_eq!(
            value.multiply(&one_plus_alpha).unwrap().coefficients(),
            &[rational(2, 1), rational(5, 4)]
        );
    }

    #[test]
    fn exact_field_operations_satisfy_sampled_ring_laws() {
        let field = square_root_two_field();
        let samples = (-1..=1)
            .flat_map(|constant| {
                let field = field.clone();
                (-1..=1).map(move |linear| {
                    field
                        .from_coefficients(vec![
                            BigRational::from_integer(BigInt::from(constant)),
                            BigRational::from_integer(BigInt::from(linear)),
                        ])
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        for left in &samples {
            for right in &samples {
                assert_eq!(left.add(right).unwrap(), right.add(left).unwrap());
                assert_eq!(left.multiply(right).unwrap(), right.multiply(left).unwrap());
                for third in &samples {
                    assert_eq!(
                        left.add(right).unwrap().add(third).unwrap(),
                        left.add(&right.add(third).unwrap()).unwrap()
                    );
                    assert_eq!(
                        left.multiply(right).unwrap().multiply(third).unwrap(),
                        left.multiply(&right.multiply(third).unwrap()).unwrap()
                    );
                    assert_eq!(
                        left.multiply(&right.add(third).unwrap()).unwrap(),
                        left.multiply(right)
                            .unwrap()
                            .add(&left.multiply(third).unwrap())
                            .unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_returns_a_verified_bezout_certificate_and_rejects_zero() {
        let field = square_root_two_field();
        let alpha = field.generator();
        let value = field.one().add(&alpha).unwrap();
        let certificate = value.inverse_with_certificate().unwrap();
        let expected = alpha.subtract(&field.one()).unwrap();
        assert_eq!(certificate.original(), &value);
        assert_eq!(certificate.inverse(), &expected);
        assert!(certificate.verify());
        assert_eq!(value.multiply(certificate.inverse()).unwrap(), field.one());
        assert_eq!(value.inverse().unwrap(), expected);

        let mut invalid_certificate = certificate.clone();
        invalid_certificate.bezout_witness[0] += BigRational::one();
        assert!(!invalid_certificate.verify());

        for element in (-1..=1)
            .flat_map(|constant| (-1..=1).map(move |linear| (constant, linear)))
            .map(|(constant, linear)| {
                field
                    .from_coefficients(vec![
                        BigRational::from_integer(BigInt::from(constant)),
                        BigRational::from_integer(BigInt::from(linear)),
                    ])
                    .unwrap()
            })
            .filter(|element| !element.is_zero())
        {
            let certificate = element.inverse_with_certificate().unwrap();
            assert!(certificate.verify());
        }

        assert_eq!(
            field.zero().inverse(),
            Err(AlgebraicNumberError::NonInvertibleElement { gcd_degree: 2 })
        );
    }

    #[test]
    fn different_defining_fields_cannot_be_mixed() {
        let square_root_two = square_root_two_field();
        let square_root_three =
            AlgebraicNumberField::new(polynomial(&[-3, 0, 1])).expect("x^2 - 3 is irreducible");
        assert!(
            square_root_three
                .verify_irreducibility_certificate()
                .unwrap()
        );
        assert_eq!(
            square_root_two
                .generator()
                .add(&square_root_three.generator()),
            Err(AlgebraicNumberError::DifferentFields)
        );
    }

    #[test]
    fn certified_cubic_field_reduces_and_inverts_exactly() {
        let field = AlgebraicNumberField::new(polynomial(&[-2, 0, 0, 1]))
            .expect("x^3 - 2 has an irreducible reduction modulo 7");
        assert_eq!(field.irreducibility_certificate_prime(), 7);
        let alpha = field.generator();
        let alpha_cubed = alpha.multiply(&alpha).unwrap().multiply(&alpha).unwrap();
        assert_eq!(
            alpha_cubed,
            field.from_rational(BigRational::from_integer(2.into()))
        );

        let inverse = alpha.inverse_with_certificate().unwrap();
        assert!(inverse.verify());
        assert_eq!(
            inverse.inverse().coefficients(),
            &[BigRational::zero(), BigRational::zero(), rational(1, 2)]
        );
    }

    #[test]
    fn exact_trace_norm_and_minimal_polynomials() {
        let field = square_root_two_field();
        let alpha = field.generator();
        let one_plus_alpha = field.one().add(&alpha).unwrap();
        assert_eq!(alpha.trace().unwrap(), rational(0, 1));
        assert_eq!(alpha.norm().unwrap(), rational(-2, 1));
        assert_eq!(one_plus_alpha.trace().unwrap(), rational(2, 1));
        assert_eq!(one_plus_alpha.norm().unwrap(), rational(-1, 1));
        assert_eq!(
            one_plus_alpha.minimal_polynomial().unwrap(),
            vec![rational(-1, 1), rational(-2, 1), rational(1, 1)]
        );

        let rational_value = field.from_rational(rational(3, 2));
        assert_eq!(
            rational_value.minimal_polynomial().unwrap(),
            vec![rational(-3, 2), rational(1, 1)]
        );

        let cubic = AlgebraicNumberField::new(polynomial(&[-2, 0, 0, 1])).unwrap();
        let cubic_alpha = cubic.generator();
        assert_eq!(cubic_alpha.trace().unwrap(), rational(0, 1));
        assert_eq!(cubic_alpha.norm().unwrap(), rational(2, 1));
        assert_eq!(
            cubic_alpha.minimal_polynomial().unwrap(),
            vec![
                rational(-2, 1),
                rational(0, 1),
                rational(0, 1),
                rational(1, 1)
            ]
        );
    }

    #[test]
    fn trace_and_norm_respect_addition_multiplication_and_inverse() {
        let field = square_root_two_field();
        let alpha = field.generator();
        let left = field.one().add(&alpha).unwrap();
        let right = field.one().subtract(&alpha).unwrap();
        assert_eq!(
            left.add(&right).unwrap().trace().unwrap(),
            left.trace().unwrap() + right.trace().unwrap()
        );
        assert_eq!(
            left.multiply(&right).unwrap().norm().unwrap(),
            left.norm().unwrap() * right.norm().unwrap()
        );
        let inverse = left.inverse().unwrap();
        assert_eq!(
            inverse.norm().unwrap(),
            BigRational::one() / left.norm().unwrap()
        );
    }
}
