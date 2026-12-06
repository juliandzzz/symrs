//! Bounded algebraic number fields with exact rational coordinates.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::finite_field::{FiniteFieldError, FiniteFieldPolynomial, PrimeField};

/// Maximum degree accepted for a defining polynomial.
pub const MAX_ALGEBRAIC_FIELD_DEGREE: usize = 6;

/// Maximum bit length of an integer coefficient in a defining polynomial.
pub const MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS: u64 = 256;

/// Maximum degree of a polynomial accepted by element conversion.
pub const MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE: usize = 256;

/// Largest prime considered for a modular irreducibility certificate.
pub const MAX_IRREDUCIBILITY_CERTIFICATE_PRIME: u64 = 31;

const IRREDUCIBILITY_CERTIFICATE_PRIMES: [u64; 11] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];

#[derive(Clone, Debug, Eq, PartialEq)]
struct AlgebraicNumberFieldData {
    defining_polynomial: Box<[BigInt]>,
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
    /// Coefficients are supplied in ascending degree order. The supported degree
    /// is 2 through MAX_ALGEBRAIC_FIELD_DEGREE, the polynomial must be monic with
    /// integer coefficients of at most MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS,
    /// and at least one prime reduction from 2 through 31 must be irreducible.
    /// The latter is checked using the existing exact finite-field factorizer.
    ///
    /// # Errors
    ///
    /// Returns an error for a degree, monicity, or coefficient-bound violation,
    /// when irreducibility cannot be certified, or if the finite-field checker
    /// reports an exact arithmetic failure.
    pub fn new(defining_polynomial: Vec<BigInt>) -> Result<Self, AlgebraicNumberError> {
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

        let mut irreducibility_prime = None;
        for prime in IRREDUCIBILITY_CERTIFICATE_PRIMES {
            if has_irreducible_reduction(&defining_polynomial, prime)? {
                irreducibility_prime = Some(prime);
                break;
            }
        }
        let Some(irreducibility_prime) = irreducibility_prime else {
            return Err(AlgebraicNumberError::IrreducibilityNotCertified {
                primes_checked: IRREDUCIBILITY_CERTIFICATE_PRIMES.len(),
            });
        };

        Ok(Self {
            data: Arc::new(AlgebraicNumberFieldData {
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
            self.data.irreducibility_prime,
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
        let mut coefficients = coefficients.into();
        trim_rational_polynomial(&mut coefficients);
        let degree = coefficients.len().saturating_sub(1);
        if degree > MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE {
            return Err(AlgebraicNumberError::ElementPolynomialDegreeLimit {
                degree,
                maximum: MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE,
            });
        }
        Ok(self.element_from_reduced(coefficients))
    }

    fn element_from_reduced(&self, coefficients: Vec<BigRational>) -> AlgebraicNumber {
        AlgebraicNumber {
            field: self.clone(),
            coefficients: self.reduce_coefficients(coefficients),
        }
    }

    fn rational_modulus(&self) -> Vec<BigRational> {
        self.data
            .defining_polynomial
            .iter()
            .cloned()
            .map(BigRational::from_integer)
            .collect()
    }

    fn reduce_coefficients(&self, mut polynomial: Vec<BigRational>) -> Box<[BigRational]> {
        let degree = self.degree();
        while polynomial.len() > degree {
            let high_index = polynomial.len() - 1;
            let leading = polynomial.pop().expect("nonempty polynomial");
            if leading.is_zero() {
                continue;
            }
            let shift = high_index - degree;
            for (index, coefficient) in self
                .data
                .defining_polynomial
                .iter()
                .take(degree)
                .enumerate()
            {
                polynomial[shift + index] -=
                    &leading * BigRational::from_integer(coefficient.clone());
            }
        }
        polynomial.resize(degree, BigRational::zero());
        debug_assert_eq!(polynomial.len(), degree);
        polynomial.into_boxed_slice()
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
        Ok((0..matrix.len()).fold(BigRational::zero(), |sum, index| {
            sum + &matrix[index][index]
        }))
    }

    /// Returns the field norm, computed as the determinant of multiplication by this element.
    pub fn norm(&self) -> Result<BigRational, AlgebraicNumberError> {
        determinant(self.multiplication_matrix()?)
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
            let next = powers[power - 1].multiply(self)?;
            powers.push(next);
            let relation = dependence_coefficients(&powers)?;
            if let Some(mut coefficients) = relation {
                coefficients.push(BigRational::one());
                trim_rational_polynomial(&mut coefficients);
                return Ok(coefficients);
            }
        }
        Err(AlgebraicNumberError::LinearAlgebraFailure {
            reason: "powers exceeded the field dimension without a dependence",
        })
    }

    fn multiplication_matrix(&self) -> Result<Vec<Vec<BigRational>>, AlgebraicNumberError> {
        let degree = self.field.degree();
        let mut matrix = vec![vec![BigRational::zero(); degree]; degree];
        for column in 0..degree {
            let mut basis = vec![BigRational::zero(); degree];
            basis[column] = BigRational::one();
            let basis_element = self.field.element_from_reduced(basis);
            let image = self.multiply(&basis_element)?;
            for (row, coefficient) in image.coefficients.iter().enumerate() {
                matrix[row][column] = coefficient.clone();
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
        let degree = self.field.degree();
        let mut product = vec![BigRational::zero(); degree * 2 - 1];
        for (left_degree, left) in self.coefficients.iter().enumerate() {
            for (right_degree, right) in other.coefficients.iter().enumerate() {
                product[left_degree + right_degree] += left * right;
            }
        }
        Ok(self.field.element_from_reduced(product))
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
        let (mut gcd, bezout, _) =
            extended_gcd(self.coefficients.to_vec(), self.field.rational_modulus());
        trim_rational_polynomial(&mut gcd);
        if gcd.len() != 1 {
            return Err(AlgebraicNumberError::NonInvertibleElement {
                gcd_degree: gcd.len().saturating_sub(1),
            });
        }

        let scale = BigRational::one() / gcd[0].clone();
        let bezout = scale_polynomial(bezout, &scale);
        let witness = self.field.reduce_coefficients(bezout);
        let inverse = AlgebraicNumber {
            field: self.field.clone(),
            coefficients: witness.clone(),
        };
        let certificate = AlgebraicInverseCertificate {
            original: self.clone(),
            inverse,
            bezout_witness: witness,
        };
        if !certificate.verify() {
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
        if self.original.field != self.inverse.field {
            return false;
        }
        let witness = AlgebraicNumber {
            field: self.original.field.clone(),
            coefficients: self
                .original
                .field
                .reduce_coefficients(self.bezout_witness.to_vec()),
        };
        if witness != self.inverse {
            return false;
        }
        match self.original.multiply(&witness) {
            Ok(product) => product == self.original.field.one(),
            Err(_) => false,
        }
    }
}

fn has_irreducible_reduction(
    defining_polynomial: &[BigInt],
    prime: u64,
) -> Result<bool, AlgebraicNumberError> {
    let field = PrimeField::new(prime)?;
    let reduction = FiniteFieldPolynomial::from_integer_coefficients(field, defining_polynomial)?;
    let Some(factors) = reduction.factor_squarefree_monic()? else {
        return Ok(false);
    };
    Ok(factors.len() == 1 && factors[0] == reduction)
}

fn determinant(mut matrix: Vec<Vec<BigRational>>) -> Result<BigRational, AlgebraicNumberError> {
    let size = matrix.len();
    if matrix.iter().any(|row| row.len() != size) {
        return Err(AlgebraicNumberError::LinearAlgebraFailure {
            reason: "determinant matrix is not square",
        });
    }
    let mut determinant = BigRational::one();
    for column in 0..size {
        let Some(pivot) = (column..size).find(|&row| !matrix[row][column].is_zero()) else {
            return Ok(BigRational::zero());
        };
        if pivot != column {
            matrix.swap(pivot, column);
            determinant = -determinant;
        }
        let pivot_value = matrix[column][column].clone();
        determinant *= &pivot_value;
        for row in (column + 1)..size {
            if matrix[row][column].is_zero() {
                continue;
            }
            let factor = &matrix[row][column] / &pivot_value;
            for entry in (column + 1)..size {
                let adjustment = &factor * &matrix[column][entry];
                matrix[row][entry] -= adjustment;
            }
            matrix[row][column] = BigRational::zero();
        }
    }
    Ok(determinant)
}

fn dependence_coefficients(
    powers: &[AlgebraicNumber],
) -> Result<Option<Vec<BigRational>>, AlgebraicNumberError> {
    let variable_count = powers.len() - 1;
    let row_count = powers[0].coefficients.len();
    let mut augmented = vec![vec![BigRational::zero(); variable_count + 1]; row_count];
    for (column, power) in powers[..variable_count].iter().enumerate() {
        for (row, coefficient) in power.coefficients.iter().enumerate() {
            augmented[row][column] = coefficient.clone();
        }
    }
    for (row, coefficient) in powers[variable_count].coefficients.iter().enumerate() {
        augmented[row][variable_count] = -coefficient;
    }

    let mut pivot_rows = vec![None; variable_count];
    let mut pivot_row = 0;
    for column in 0..variable_count {
        let Some(selected) = (pivot_row..row_count).find(|&row| !augmented[row][column].is_zero())
        else {
            continue;
        };
        augmented.swap(pivot_row, selected);
        let pivot = augmented[pivot_row][column].clone();
        for value in augmented[pivot_row].iter_mut().skip(column) {
            *value /= &pivot;
        }
        let pivot_values = augmented[pivot_row].clone();
        for (row, row_values) in augmented.iter_mut().enumerate() {
            if row == pivot_row || row_values[column].is_zero() {
                continue;
            }
            let factor = row_values[column].clone();
            for (entry, value) in row_values.iter_mut().enumerate().skip(column) {
                *value -= &factor * &pivot_values[entry];
            }
        }
        pivot_rows[column] = Some(pivot_row);
        pivot_row += 1;
        if pivot_row == row_count {
            break;
        }
    }

    if augmented.iter().any(|row| {
        row[..variable_count].iter().all(Zero::is_zero) && !row[variable_count].is_zero()
    }) {
        return Ok(None);
    }
    if pivot_rows.iter().any(Option::is_none) {
        return Ok(None);
    }
    Ok(Some(
        pivot_rows
            .into_iter()
            .map(|row| augmented[row.expect("all pivots checked")][variable_count].clone())
            .collect(),
    ))
}

fn trim_rational_polynomial(polynomial: &mut Vec<BigRational>) {
    while polynomial.last().is_some_and(Zero::is_zero) {
        polynomial.pop();
    }
}

fn subtract_polynomials(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    let mut result = Vec::with_capacity(left.len().max(right.len()));
    for index in 0..left.len().max(right.len()) {
        let left = left.get(index).cloned().unwrap_or_else(BigRational::zero);
        let right = right.get(index).cloned().unwrap_or_else(BigRational::zero);
        result.push(left - right);
    }
    trim_rational_polynomial(&mut result);
    result
}

fn multiply_polynomials(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    if left.is_empty() || right.is_empty() {
        return Vec::new();
    }
    let mut result = vec![BigRational::zero(); left.len() + right.len() - 1];
    for (left_degree, left_coefficient) in left.iter().enumerate() {
        for (right_degree, right_coefficient) in right.iter().enumerate() {
            result[left_degree + right_degree] += left_coefficient * right_coefficient;
        }
    }
    trim_rational_polynomial(&mut result);
    result
}

fn divide_polynomials(
    numerator: &[BigRational],
    denominator: &[BigRational],
) -> (Vec<BigRational>, Vec<BigRational>) {
    debug_assert!(!denominator.is_empty());
    let quotient_length = numerator.len().saturating_sub(denominator.len()) + 1;
    let mut quotient = vec![BigRational::zero(); quotient_length];
    let mut remainder = numerator.to_vec();
    trim_rational_polynomial(&mut remainder);
    while !remainder.is_empty() && remainder.len() >= denominator.len() {
        let shift = remainder.len() - denominator.len();
        let factor = remainder.last().expect("nonempty remainder")
            / denominator.last().expect("nonzero denominator");
        quotient[shift] += factor.clone();
        for (index, coefficient) in denominator.iter().enumerate() {
            remainder[shift + index] -= &factor * coefficient;
        }
        trim_rational_polynomial(&mut remainder);
    }
    trim_rational_polynomial(&mut quotient);
    (quotient, remainder)
}

fn extended_gcd(
    left: Vec<BigRational>,
    right: Vec<BigRational>,
) -> (Vec<BigRational>, Vec<BigRational>, Vec<BigRational>) {
    let mut old_remainder = left;
    let mut remainder = right;
    trim_rational_polynomial(&mut old_remainder);
    trim_rational_polynomial(&mut remainder);
    let mut old_left_bezout = vec![BigRational::one()];
    let mut left_bezout = Vec::new();
    let mut old_right_bezout = Vec::new();
    let mut right_bezout = vec![BigRational::one()];

    while !remainder.is_empty() {
        let (quotient, next_remainder) = divide_polynomials(&old_remainder, &remainder);
        let next_left_bezout = subtract_polynomials(
            &old_left_bezout,
            &multiply_polynomials(&quotient, &left_bezout),
        );
        let next_right_bezout = subtract_polynomials(
            &old_right_bezout,
            &multiply_polynomials(&quotient, &right_bezout),
        );
        old_remainder = remainder;
        remainder = next_remainder;
        old_left_bezout = left_bezout;
        left_bezout = next_left_bezout;
        old_right_bezout = right_bezout;
        right_bezout = next_right_bezout;
    }
    (old_remainder, old_left_bezout, old_right_bezout)
}

fn scale_polynomial(polynomial: Vec<BigRational>, scale: &BigRational) -> Vec<BigRational> {
    let mut result = polynomial
        .into_iter()
        .map(|coefficient| coefficient * scale)
        .collect::<Vec<_>>();
    trim_rational_polynomial(&mut result);
    result
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{
        AlgebraicNumberError, AlgebraicNumberField, MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE,
        MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS, MAX_ALGEBRAIC_FIELD_DEGREE,
        MAX_IRREDUCIBILITY_CERTIFICATE_PRIME,
    };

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
    fn construction_requires_a_monic_bounded_and_certified_polynomial() {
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
        let mut too_high_degree = vec![BigInt::zero(); MAX_ALGEBRAIC_FIELD_DEGREE + 2];
        *too_high_degree.last_mut().unwrap() = BigInt::one();
        assert!(matches!(
            AlgebraicNumberField::new(too_high_degree),
            Err(AlgebraicNumberError::DegreeLimitExceeded { .. })
        ));
        let too_large = BigInt::one() << (MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS as usize + 1);
        assert!(matches!(
            AlgebraicNumberField::new(vec![-too_large, BigInt::zero(), BigInt::one()]),
            Err(AlgebraicNumberError::DefiningCoefficientBitLimit { .. })
        ));
        assert!(matches!(
            AlgebraicNumberField::new(polynomial(&[-1, 0, 1])),
            Err(AlgebraicNumberError::IrreducibilityNotCertified { .. })
        ));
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

        let mut too_large = vec![BigRational::zero(); MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE + 2];
        *too_large.last_mut().unwrap() = BigRational::one();
        assert!(matches!(
            field.from_coefficients(too_large),
            Err(AlgebraicNumberError::ElementPolynomialDegreeLimit { .. })
        ));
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
