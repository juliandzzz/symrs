//! Small exact helpers for the univariate polynomial algorithms in Math.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::polynomial::Monomial;
use crate::{Polynomial, RationalFunction, RationalFunctionError, Symbol};

/// A dense polynomial over Q, stored in increasing degree order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UniPolynomial {
    coefficients: Vec<BigRational>,
}

/// An active indeterminate different from the one selected for conversion.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error("unexpected polynomial variable {0}")]
pub struct VariableMismatch(pub String);

/// Why a sparse polynomial cannot be converted to the bounded dense form.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum PolynomialConversionError {
    #[error(transparent)]
    VariableMismatch(VariableMismatch),
    #[error("polynomial degree {degree} exceeds the conversion limit {maximum}")]
    DegreeLimit { degree: usize, maximum: usize },
}

impl UniPolynomial {
    pub fn from_coefficients(coefficients: impl IntoIterator<Item = BigRational>) -> Self {
        let mut polynomial = Self {
            coefficients: coefficients.into_iter().collect(),
        };
        polynomial.trim();
        polynomial
    }

    pub fn zero() -> Self {
        Self {
            coefficients: Vec::new(),
        }
    }

    pub fn one() -> Self {
        Self::constant(BigRational::one())
    }

    pub fn constant(value: BigRational) -> Self {
        if value.is_zero() {
            Self::zero()
        } else {
            Self {
                coefficients: vec![value],
            }
        }
    }

    pub fn monomial(degree: usize, coefficient: BigRational) -> Self {
        if coefficient.is_zero() {
            return Self::zero();
        }
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        coefficients[degree] = coefficient;
        Self { coefficients }
    }

    pub fn from_polynomial(
        polynomial: &Polynomial,
        variable: &Symbol,
        maximum_degree: usize,
    ) -> Result<Self, PolynomialConversionError> {
        let degree = Self::sparse_degree(polynomial, variable)
            .map_err(PolynomialConversionError::VariableMismatch)?;
        if let Some(degree) = degree {
            let maximum_degree = maximum_degree.min(usize::MAX - 1);
            if degree > maximum_degree {
                return Err(PolynomialConversionError::DegreeLimit {
                    degree,
                    maximum: maximum_degree,
                });
            }
        }

        let coefficient_count = degree.map_or(0, |degree| degree + 1);
        let mut coefficients = vec![BigRational::zero(); coefficient_count];
        let variable_index = polynomial
            .variables()
            .iter()
            .position(|symbol| symbol == variable);
        for (exponents, coefficient) in polynomial.terms() {
            let degree = variable_index.map_or(0, |index| exponents[index] as usize);
            coefficients[degree] += coefficient;
        }
        let mut result = Self { coefficients };
        result.trim();
        Ok(result)
    }

    /// Inspects a sparse polynomial without allocating a dense coefficient vector.
    pub fn sparse_degree(
        polynomial: &Polynomial,
        variable: &Symbol,
    ) -> Result<Option<usize>, VariableMismatch> {
        let variable_index = polynomial
            .variables()
            .iter()
            .position(|symbol| symbol == variable);
        let mut maximum_degree = None;
        for (exponents, _) in polynomial.terms() {
            for (index, exponent) in exponents.iter().enumerate() {
                if Some(index) != variable_index && *exponent != 0 {
                    return Err(VariableMismatch(
                        polynomial.variables()[index].name().to_owned(),
                    ));
                }
            }
            let degree = variable_index.map_or(0, |index| exponents[index] as usize);
            maximum_degree =
                Some(maximum_degree.map_or(degree, |current: usize| current.max(degree)));
        }
        Ok(maximum_degree)
    }

    pub fn to_polynomial(&self, variable: &Symbol) -> Polynomial {
        if self.is_zero() {
            return Polynomial::zero();
        }
        let uses_variable = self.coefficients.len() > 1;
        let variables = if uses_variable {
            vec![variable.clone()]
        } else {
            Vec::new()
        };
        let mut terms = BTreeMap::new();
        for (degree, coefficient) in self.coefficients.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let exponents = if uses_variable {
                vec![degree as u32]
            } else {
                Vec::new()
            };
            terms.insert(Monomial(exponents.into_boxed_slice()), coefficient.clone());
        }
        Polynomial { variables, terms }
    }

    pub fn to_rational_function(
        &self,
        denominator: &Self,
        variable: &Symbol,
    ) -> Result<RationalFunction, RationalFunctionError> {
        RationalFunction::new(
            self.to_polynomial(variable),
            denominator.to_polynomial(variable),
        )
    }

    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    pub fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }

    pub fn coefficient(&self, degree: usize) -> BigRational {
        self.coefficients
            .get(degree)
            .cloned()
            .unwrap_or_else(BigRational::zero)
    }

    pub fn leading_coefficient(&self) -> Option<&BigRational> {
        self.coefficients.last()
    }

    /// Borrowed coefficient slice in increasing degree order (no trailing zeros).
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut coefficients =
            vec![BigRational::zero(); self.coefficients.len().max(other.coefficients.len())];
        for (index, coefficient) in self.coefficients.iter().enumerate() {
            coefficients[index] += coefficient;
        }
        for (index, coefficient) in other.coefficients.iter().enumerate() {
            coefficients[index] += coefficient;
        }
        let mut result = Self { coefficients };
        result.trim();
        result
    }

    pub fn sub(&self, other: &Self) -> Self {
        let mut coefficients =
            vec![BigRational::zero(); self.coefficients.len().max(other.coefficients.len())];
        for (index, coefficient) in self.coefficients.iter().enumerate() {
            coefficients[index] += coefficient;
        }
        for (index, coefficient) in other.coefficients.iter().enumerate() {
            coefficients[index] -= coefficient;
        }
        let mut result = Self { coefficients };
        result.trim();
        result
    }

    pub fn neg(&self) -> Self {
        Self {
            coefficients: self
                .coefficients
                .iter()
                .map(|coefficient| -coefficient)
                .collect(),
        }
    }

    pub fn scale(&self, scalar: &BigRational) -> Self {
        if scalar.is_zero() || self.is_zero() {
            return Self::zero();
        }
        let mut result = Self {
            coefficients: self
                .coefficients
                .iter()
                .map(|coefficient| coefficient * scalar)
                .collect(),
        };
        result.trim();
        result
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut coefficients =
            vec![BigRational::zero(); self.coefficients.len() + other.coefficients.len() - 1];
        for (left_degree, left) in self.coefficients.iter().enumerate() {
            for (right_degree, right) in other.coefficients.iter().enumerate() {
                coefficients[left_degree + right_degree] += left * right;
            }
        }
        let mut result = Self { coefficients };
        result.trim();
        result
    }

    /// Returns the exact quotient and remainder over Q[x].
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        let divisor_degree = divisor.degree()?;
        let divisor_leading = divisor.leading_coefficient()?.clone();
        let mut remainder = self.clone();
        let mut quotient = vec![BigRational::zero(); self.coefficients.len()];
        while let Some(remainder_degree) = remainder.degree() {
            if remainder_degree < divisor_degree {
                break;
            }
            let shift = remainder_degree - divisor_degree;
            let factor = remainder.coefficient(remainder_degree) / &divisor_leading;
            quotient[shift] = factor.clone();
            for (degree, coefficient) in divisor.coefficients.iter().enumerate() {
                remainder.coefficients[degree + shift] -= &factor * coefficient;
            }
            remainder.trim();
        }
        let mut quotient = Self {
            coefficients: quotient,
        };
        quotient.trim();
        Some((quotient, remainder))
    }

    pub fn exact_quotient(&self, divisor: &Self) -> Option<Self> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        remainder.is_zero().then_some(quotient)
    }

    pub fn gcd(&self, other: &Self) -> Self {
        let mut left = self.clone();
        let mut right = other.clone();
        while !right.is_zero() {
            let remainder = left
                .div_rem(&right)
                .map(|(_, remainder)| remainder)
                .unwrap_or_else(Self::zero);
            left = right;
            right = remainder;
        }
        match left.leading_coefficient() {
            Some(leading) => left.scale(&(BigRational::one() / leading)),
            None => Self::zero(),
        }
    }

    pub fn shift(&self, amount: i64) -> Self {
        let amount = BigRational::from_integer(BigInt::from(amount));
        let mut result = Self::zero();
        for coefficient in self.coefficients.iter().rev() {
            let mut next = vec![BigRational::zero(); result.coefficients.len() + 1];
            for (degree, previous) in result.coefficients.iter().enumerate() {
                next[degree] += previous * &amount;
                next[degree + 1] += previous;
            }
            next[0] += coefficient;
            result = Self { coefficients: next };
            result.trim();
        }
        result
    }

    pub fn derivative(&self) -> Self {
        if self.coefficients.len() < 2 {
            return Self::zero();
        }
        let coefficients = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(degree, coefficient)| {
                coefficient * BigRational::from_integer(BigInt::from(degree))
            })
            .collect();
        let mut result = Self { coefficients };
        result.trim();
        result
    }

    pub fn evaluate(&self, value: &BigRational) -> BigRational {
        self.coefficients
            .iter()
            .rev()
            .fold(BigRational::zero(), |result, coefficient| {
                result * value + coefficient
            })
    }

    #[allow(clippy::result_unit_err)]
    pub fn has_integer_root_in_interval(
        &self,
        lower: &BigInt,
        upper: &BigInt,
        exact_scan_limit: usize,
    ) -> Result<Option<BigInt>, ()> {
        if self.degree().is_none_or(|degree| degree == 0) || lower > upper {
            return Ok(None);
        }
        let lower_value = BigRational::from_integer(lower.clone());
        let upper_value = BigRational::from_integer(upper.clone());
        if self.evaluate(&lower_value).is_zero() {
            return Ok(Some(lower.clone()));
        }
        if self.evaluate(&upper_value).is_zero() {
            return Ok(Some(upper.clone()));
        }
        let span = upper - lower;
        if span <= BigInt::from(exact_scan_limit) {
            let mut point = lower + BigInt::one();
            while point < *upper {
                if self
                    .evaluate(&BigRational::from_integer(point.clone()))
                    .is_zero()
                {
                    return Ok(Some(point));
                }
                point += BigInt::one();
            }
            return Ok(None);
        }
        if !self.has_real_root_between(&lower_value, &upper_value) {
            Ok(None)
        } else {
            // A real root need not be an integer; decline rather than infer a
            // pointwise domain fact from a rational-function identity.
            Err(())
        }
    }

    fn has_real_root_between(&self, lower: &BigRational, upper: &BigRational) -> bool {
        let derivative = self.derivative();
        if derivative.is_zero() {
            return false;
        }
        let mut sequence = vec![self.clone(), derivative];
        loop {
            let count = sequence.len();
            let remainder = sequence[count - 2]
                .div_rem(&sequence[count - 1])
                .map(|(_, remainder)| remainder)
                .unwrap_or_else(Self::zero);
            if remainder.is_zero() {
                break;
            }
            sequence.push(remainder.neg());
        }
        let left_variations = sign_variations(&sequence, lower);
        let right_variations = sign_variations(&sequence, upper);
        left_variations != right_variations
    }

    pub fn coefficient_bits(&self) -> u64 {
        self.coefficients
            .iter()
            .map(|coefficient| coefficient.numer().bits().max(coefficient.denom().bits()))
            .max()
            .unwrap_or(0)
    }

    fn trim(&mut self) {
        while self.coefficients.last().is_some_and(Zero::is_zero) {
            self.coefficients.pop();
        }
    }
}

fn sign_variations(sequence: &[UniPolynomial], value: &BigRational) -> usize {
    let mut previous_sign = None;
    let mut variations = 0;
    for polynomial in sequence {
        let sign = polynomial.evaluate(value).cmp(&BigRational::zero());
        if sign.is_eq() {
            continue;
        }
        if previous_sign.is_some_and(|previous| previous != sign) {
            variations += 1;
        }
        previous_sign = Some(sign);
    }
    variations
}

impl Default for UniPolynomial {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::ops::Index<usize> for UniPolynomial {
    type Output = BigRational;

    fn index(&self, degree: usize) -> &Self::Output {
        &self.coefficients[degree]
    }
}

impl std::iter::FromIterator<BigRational> for UniPolynomial {
    fn from_iter<T: IntoIterator<Item = BigRational>>(iter: T) -> Self {
        Self::from_coefficients(iter)
    }
}

impl std::ops::Neg for &UniPolynomial {
    type Output = UniPolynomial;

    fn neg(self) -> UniPolynomial {
        UniPolynomial::neg(self)
    }
}

impl std::ops::Neg for UniPolynomial {
    type Output = UniPolynomial;

    fn neg(mut self) -> UniPolynomial {
        for coefficient in &mut self.coefficients {
            *coefficient = -coefficient.clone();
        }
        self
    }
}

impl std::ops::Add<&UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn add(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::add(self, rhs)
    }
}

impl std::ops::Add<UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn add(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::add(&self, &rhs)
    }
}

impl std::ops::Add<&UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn add(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::add(&self, rhs)
    }
}

impl std::ops::Add<UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn add(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::add(self, &rhs)
    }
}

impl std::ops::Sub<&UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn sub(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::sub(self, rhs)
    }
}

impl std::ops::Sub<UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn sub(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::sub(&self, &rhs)
    }
}

impl std::ops::Sub<&UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn sub(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::sub(&self, rhs)
    }
}

impl std::ops::Sub<UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn sub(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::sub(self, &rhs)
    }
}

impl std::ops::Mul<&UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn mul(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::mul(self, rhs)
    }
}

impl std::ops::Mul<UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn mul(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::mul(&self, &rhs)
    }
}

impl std::ops::Mul<&UniPolynomial> for UniPolynomial {
    type Output = UniPolynomial;

    fn mul(self, rhs: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::mul(&self, rhs)
    }
}

impl std::ops::Mul<UniPolynomial> for &UniPolynomial {
    type Output = UniPolynomial;

    fn mul(self, rhs: UniPolynomial) -> UniPolynomial {
        UniPolynomial::mul(self, &rhs)
    }
}

impl std::ops::AddAssign<&UniPolynomial> for UniPolynomial {
    fn add_assign(&mut self, rhs: &UniPolynomial) {
        *self = UniPolynomial::add(self, rhs);
    }
}

impl std::ops::AddAssign<UniPolynomial> for UniPolynomial {
    fn add_assign(&mut self, rhs: UniPolynomial) {
        *self = UniPolynomial::add(self, &rhs);
    }
}

impl std::ops::SubAssign<&UniPolynomial> for UniPolynomial {
    fn sub_assign(&mut self, rhs: &UniPolynomial) {
        *self = UniPolynomial::sub(self, rhs);
    }
}

impl std::ops::SubAssign<UniPolynomial> for UniPolynomial {
    fn sub_assign(&mut self, rhs: UniPolynomial) {
        *self = UniPolynomial::sub(self, &rhs);
    }
}

impl std::ops::MulAssign<&UniPolynomial> for UniPolynomial {
    fn mul_assign(&mut self, rhs: &UniPolynomial) {
        *self = UniPolynomial::mul(self, rhs);
    }
}

impl std::ops::MulAssign<UniPolynomial> for UniPolynomial {
    fn mul_assign(&mut self, rhs: UniPolynomial) {
        *self = UniPolynomial::mul(self, &rhs);
    }
}

impl std::iter::Sum<UniPolynomial> for UniPolynomial {
    fn sum<I: Iterator<Item = UniPolynomial>>(iter: I) -> Self {
        iter.fold(Self::zero(), |acc, item| UniPolynomial::add(&acc, &item))
    }
}

impl<'a> std::iter::Sum<&'a UniPolynomial> for UniPolynomial {
    fn sum<I: Iterator<Item = &'a UniPolynomial>>(iter: I) -> Self {
        iter.fold(Self::zero(), |acc, item| UniPolynomial::add(&acc, item))
    }
}

impl std::iter::Product<UniPolynomial> for UniPolynomial {
    fn product<I: Iterator<Item = UniPolynomial>>(iter: I) -> Self {
        iter.fold(Self::one(), |acc, item| UniPolynomial::mul(&acc, &item))
    }
}

impl<'a> std::iter::Product<&'a UniPolynomial> for UniPolynomial {
    fn product<I: Iterator<Item = &'a UniPolynomial>>(iter: I) -> Self {
        iter.fold(Self::one(), |acc, item| UniPolynomial::mul(&acc, item))
    }
}
