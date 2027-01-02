//! Dense exact univariate arithmetic over the rational numbers.

use std::collections::BTreeMap;
use std::convert::Infallible;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use super::univariate_images;
use crate::polynomial::Monomial;
use crate::{Expr, Polynomial, PolynomialError, RationalFunction, RationalFunctionError, Symbol};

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

/// Failure while lowering an expression or converting its sparse polynomial to dense form.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum UniPolynomialExprError {
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Conversion(#[from] PolynomialConversionError),
}

const MAX_DENSE_DEGREE: usize = crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigRational>() - 1;

impl From<Cancelled> for UniPolynomialExprError {
    fn from(reason: Cancelled) -> Self {
        PolynomialError::Cancelled(reason).into()
    }
}

fn check_conversion_degree(
    degree: usize,
    maximum_degree: usize,
) -> Result<(), PolynomialConversionError> {
    for maximum in [maximum_degree, MAX_DENSE_DEGREE] {
        if degree > maximum {
            return Err(PolynomialConversionError::DegreeLimit { degree, maximum });
        }
    }
    Ok(())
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

    /// Lowers an exact polynomial expression into ascending powers of `variable`.
    ///
    /// # Errors
    /// Rejects restricted or nonpolynomial expressions, other active variables,
    /// and results exceeding `maximum_degree` or the dense workspace budget.
    pub fn from_expr(
        expression: &Expr,
        variable: &Symbol,
        maximum_degree: usize,
    ) -> Result<Self, UniPolynomialExprError> {
        let polynomial = Polynomial::lower_checked(
            expression,
            |variables, terms, power| -> Result<(), UniPolynomialExprError> {
                if let Some(other) = variables.iter().find(|symbol| *symbol != variable) {
                    return Err(
                        PolynomialConversionError::VariableMismatch(VariableMismatch(
                            other.name().to_owned(),
                        ))
                        .into(),
                    );
                }
                // One variable: lexicographic order is degree order.
                if let Some(&degree) = terms.last_key_value().and_then(|(m, _)| m.0.first()) {
                    let degree = (degree as usize)
                        .checked_mul(power as usize)
                        .ok_or(PolynomialError::ExponentOverflow)?;
                    check_conversion_degree(degree, maximum_degree)?;
                }
                Ok(())
            },
        )?;
        Ok(Self::from_polynomial(
            &polynomial,
            variable,
            maximum_degree,
        )?)
    }

    /// Converts sparse support to dense coefficients. A single coefficient
    /// vector larger than 512 MiB is rejected even with an unlimited degree.
    pub fn from_polynomial(
        polynomial: &Polynomial,
        variable: &Symbol,
        maximum_degree: usize,
    ) -> Result<Self, PolynomialConversionError> {
        let degree = Self::sparse_degree(polynomial, variable)
            .map_err(PolynomialConversionError::VariableMismatch)?;
        let Some(degree) = degree else {
            return Ok(Self::zero());
        };
        check_conversion_degree(degree, maximum_degree)?;
        let coefficient_count = degree + 1;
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
                vec![u32::try_from(degree).expect("polynomial degree fits u32")]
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
        let Ok(product) = Self::product_with(self.coefficients(), other.coefficients(), || {
            Ok::<_, Infallible>(())
        });
        product
    }

    /// Interruptible multiplication with the same workspace bound as dense conversion.
    ///
    /// # Errors
    /// Returns an error on cancellation, degree overflow or workspace exhaustion.
    pub fn try_mul(&self, other: &Self) -> Result<Self, PolynomialError> {
        check_cancelled()?;
        let (Some(left), Some(right)) = (self.degree(), other.degree()) else {
            return Ok(Self::zero());
        };
        Self::check_dense_degree(left.checked_add(right))?;
        Ok(Self::product_with(
            self.coefficients(),
            other.coefficients(),
            check_cancelled,
        )?)
    }

    /// Raises a polynomial to a nonnegative power by repeated squaring.
    ///
    /// # Errors
    /// Returns an error on cancellation, degree overflow or workspace exhaustion.
    pub fn try_pow(&self, exponent: usize) -> Result<Self, PolynomialError> {
        check_cancelled()?;
        if exponent == 0 {
            return Ok(Self::one());
        }
        let Some(degree) = self.degree() else {
            return Ok(Self::zero());
        };
        Self::check_dense_degree(degree.checked_mul(exponent))?;
        let mut result = self.clone();
        for bit in (0..exponent.ilog2()).rev() {
            result = result.try_mul(&result)?;
            if exponent & (1 << bit) != 0 {
                result = result.try_mul(self)?;
            }
        }
        Ok(result)
    }

    /// Returns the exact quotient and remainder over Q[x], or `None` for a zero divisor.
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        let Ok(result) = self
            .clone()
            .divide_with(divisor, || Ok::<_, Infallible>(()));
        result
    }

    /// Interruptible division, reusing the dividend as remainder storage.
    ///
    /// # Errors
    /// Returns an error on cancellation, or `Ok(None)` for a zero divisor.
    pub fn try_div_rem(self, divisor: &Self) -> Result<Option<(Self, Self)>, Cancelled> {
        check_cancelled()?;
        self.divide_with(divisor, check_cancelled)
    }

    /// Reduces in place, without allocating a quotient. A zero modulus has no residue.
    pub fn residue(self, modulus: &Self) -> Option<Self> {
        let Ok(result) = self.reduce_with(modulus, |_, _| Ok::<_, Infallible>(()));
        result
    }

    /// Interruptible version of [`Self::residue`].
    pub fn try_residue(self, modulus: &Self) -> Result<Option<Self>, Cancelled> {
        check_cancelled()?;
        self.reduce_with(modulus, |_, _| check_cancelled())
    }

    /// Returns the monic gcd `d` and a Bézout witness `s` such that
    /// `s * self ≡ d (mod modulus)`. For two zero inputs both outputs are zero.
    pub fn extended_gcd_witness(&self, modulus: &Self) -> Result<(Self, Self), Cancelled> {
        check_cancelled()?;
        if univariate_images::use_images(self.coefficients.len(), modulus.coefficients.len())
            && let Some(answer) = univariate_images::optional_image(self.image_witness(modulus))?
        {
            return Ok(answer);
        }
        let (a, s) = gcd_witness_with::<_, Cancelled>(
            modulus.clone(),
            self.clone(),
            (Self::zero(), Self::one()),
            Self::degree,
            |a, b| Ok(a.divide_with(b, check_cancelled)?.expect("nonzero divisor")),
            |s, q, t| {
                Ok(s.sub(&Self::product_with(
                    q.coefficients(),
                    t.coefficients(),
                    check_cancelled,
                )?))
            },
        )?;
        let Some(leading) = a.leading_coefficient() else {
            return Ok((Self::zero(), Self::zero()));
        };
        let unit = leading.recip();
        Ok((a.scale(&unit), s.scale(&unit)))
    }

    fn image_witness(&self, modulus: &Self) -> crate::modular::KernelResult<(Self, Self)> {
        let [d, u, v] =
            univariate_images::rational_parts(self.coefficients(), modulus.coefficients())?;
        let d = Self::from_coefficients(univariate_images::monic(&d));
        let lead = self.leading_coefficient().expect("nonzero input");
        if u.len() == 1 {
            return Ok((d, Self::constant(lead.recip())));
        }
        if v.len() == 1 {
            return Ok((d, Self::zero()));
        }
        // self = d * u * lc(self)/lc(u). Only this scale affects the witness.
        let scale = BigRational::from_integer(u.last().unwrap().clone()) / lead;
        let s = univariate_images::coprime_witness(&u, &v, &scale)?;
        Ok((d, Self::from_coefficients(s)))
    }

    /// Returns the canonical inverse, or `None` for a non-unit or a modulus
    /// of nonpositive degree. The modulus need not be irreducible or monic.
    pub fn inverse_mod(&self, modulus: &Self) -> Result<Option<Self>, Cancelled> {
        if modulus.degree() <= Some(0) {
            return Ok(None);
        }
        let (gcd, witness) = self.extended_gcd_witness(modulus)?;
        if gcd.degree() != Some(0) {
            return Ok(None);
        }
        witness.try_residue(modulus)
    }

    pub fn exact_quotient(&self, divisor: &Self) -> Option<Self> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        remainder.is_zero().then_some(quotient)
    }

    pub fn gcd(&self, other: &Self) -> Self {
        // The infallible API can finish without a modular workspace or polling.
        if univariate_images::use_images(self.coefficients.len(), other.coefficients.len())
            && let Ok([gcd, _, _]) =
                univariate_images::rational_parts(self.coefficients(), other.coefficients())
        {
            return Self::from_coefficients(univariate_images::monic(&gcd));
        }
        let mut left = self.clone();
        let mut right = other.clone();
        while !right.is_zero() {
            let remainder = left.residue(&right).expect("nonzero divisor");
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

    pub fn coefficient_bits(&self) -> u64 {
        self.coefficients
            .iter()
            .map(|coefficient| coefficient.numer().bits().max(coefficient.denom().bits()))
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn into_coefficients(self) -> Vec<BigRational> {
        self.coefficients
    }

    pub(crate) fn product_with<E>(
        left: &[BigRational],
        right: &[BigRational],
        mut poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, E> {
        if left.is_empty() || right.is_empty() {
            return Ok(Self::zero());
        }
        let mut product = vec![BigRational::zero(); left.len() + right.len() - 1];
        for (i, a) in left.iter().enumerate() {
            poll()?;
            if a.is_zero() {
                continue;
            }
            for (j, b) in right.iter().enumerate().filter(|(_, b)| !b.is_zero()) {
                product[i + j] += a * b;
            }
        }
        Ok(Self::from_coefficients(product))
    }

    fn check_dense_degree(degree: Option<usize>) -> Result<(), PolynomialError> {
        let degree = degree.ok_or(PolynomialError::ExponentOverflow)?;
        if degree > MAX_DENSE_DEGREE {
            return Err(PolynomialError::ResourceLimit(format!(
                "dense polynomial degree {degree} exceeds workspace limit {MAX_DENSE_DEGREE}"
            )));
        }
        Ok(())
    }

    fn divide_with<E>(
        self,
        divisor: &Self,
        mut poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<(Self, Self)>, E> {
        let Some(degree) = divisor.degree() else {
            return Ok(None);
        };
        let mut quotient =
            vec![BigRational::zero(); self.coefficients.len().saturating_sub(degree)];
        let remainder = self.reduce_with(divisor, |shift, factor| {
            poll()?;
            quotient[shift] = factor;
            Ok(())
        })?;
        Ok(remainder.map(|r| {
            (
                Self {
                    coefficients: quotient,
                },
                r,
            )
        }))
    }

    fn reduce_with<E>(
        mut self,
        divisor: &Self,
        mut emit: impl FnMut(usize, BigRational) -> Result<(), E>,
    ) -> Result<Option<Self>, E> {
        let Some((leading, lower)) = divisor.coefficients.split_last() else {
            return Ok(None);
        };
        while self.coefficients.len() > lower.len() {
            let top = self.coefficients.pop().expect("nonempty dividend");
            let shift = self.coefficients.len() - lower.len();
            let factor = if leading.is_one() { top } else { top / leading };
            for (entry, coefficient) in self.coefficients[shift..].iter_mut().zip(lower) {
                if !coefficient.is_zero() {
                    *entry -= &factor * coefficient;
                }
            }
            emit(shift, factor)?;
            self.trim();
        }
        Ok(Some(self))
    }

    fn trim(&mut self) {
        while self.coefficients.last().is_some_and(Zero::is_zero) {
            self.coefficients.pop();
        }
    }
}

// Return the last nonzero remainder and its coefficient of the input value,
// without normalizing the leading unit. The caller supplies (zero, one) in
// its coefficient field; r = value * t (mod modulus) at every iteration.
pub(crate) fn gcd_witness_with<P, E: From<Cancelled>>(
    mut previous: P,
    mut r: P,
    (mut s, mut t): (P, P),
    degree: impl Fn(&P) -> Option<usize>,
    divide: impl Fn(P, &P) -> Result<(P, P), E>,
    subtract_product: impl Fn(&P, &P, &P) -> Result<P, E>,
) -> Result<(P, P), E> {
    if degree(&r).is_none() {
        return Ok((previous, s));
    }
    while degree(&r) != Some(0) {
        check_cancelled()?;
        let (q, next) = divide(previous, &r)?;
        if degree(&next).is_none() {
            break;
        }
        let update = subtract_product(&s, &q, &t)?;
        (previous, r) = (r, next);
        (s, t) = (t, update);
    }
    Ok((r, t))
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

#[cfg(test)]
mod tests {
    use super::*;
    fn q(coefficients: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(
            coefficients
                .iter()
                .map(|&n| BigRational::from_integer(n.into())),
        )
    }

    #[test]
    fn dense_lowering_rejects_high_compound_power_before_expansion() {
        let input = Expr::pow(
            Expr::add([Expr::symbol("x"), Expr::integer(1)]),
            1_000_000_000,
        )
        .unwrap();
        assert_eq!(
            UniPolynomial::from_expr(&input, &Symbol::new("x"), 4),
            Err(UniPolynomialExprError::Conversion(
                PolynomialConversionError::DegreeLimit {
                    degree: 1_000_000_000,
                    maximum: 4
                }
            ))
        );
    }

    #[test]
    fn expression_conversion_expands_powers_and_checks_dense_support() {
        let x = Symbol::new("x");
        let expression = Expr::pow(Expr::add([Expr::symbol("x"), Expr::integer(2)]), 3).unwrap();
        assert_eq!(
            UniPolynomial::from_expr(&expression, &x, 3).unwrap(),
            q(&[8, 12, 6, 1])
        );
        assert_eq!(
            UniPolynomial::from_expr(&expression, &x, 2),
            Err(UniPolynomialExprError::Conversion(
                PolynomialConversionError::DegreeLimit {
                    degree: 3,
                    maximum: 2
                }
            ))
        );
        assert_eq!(
            UniPolynomial::from_expr(&Expr::symbol("y"), &x, usize::MAX),
            Err(UniPolynomialExprError::Conversion(
                PolynomialConversionError::VariableMismatch(VariableMismatch("y".to_owned()))
            ))
        );
    }

    #[test]
    fn expression_conversion_preserves_domain_restrictions() {
        let x = Expr::symbol("x");
        let guarded = x
            .clone()
            .with_conditions([crate::DomainCondition::NonZero(x)]);
        assert_eq!(
            UniPolynomial::from_expr(&guarded, &Symbol::new("x"), 1),
            Err(UniPolynomialExprError::Polynomial(
                PolynomialError::DomainRestricted
            ))
        );
    }

    #[test]
    fn checked_arithmetic_rejects_unrepresentable_degree_before_expanding() {
        assert_eq!(
            q(&[0, 0, 1]).try_pow(usize::MAX),
            Err(PolynomialError::ExponentOverflow)
        );
        assert!(matches!(
            q(&[0, 1]).try_pow(usize::MAX),
            Err(PolynomialError::ResourceLimit(_))
        ));
    }

    #[test]
    fn dense_arithmetic_honors_cancellation() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            let p = q(&[1, 2]);
            assert!(matches!(p.try_pow(4), Err(PolynomialError::Cancelled(_))));
            assert!(matches!(p.try_mul(&p), Err(PolynomialError::Cancelled(_))));
            assert!(p.clone().try_div_rem(&p).is_err());
        });
    }

    #[test]
    fn dense_power_handles_zero_and_full_width_exponents() {
        assert_eq!(
            UniPolynomial::zero().try_pow(0).unwrap(),
            UniPolynomial::one()
        );
        assert_eq!(
            UniPolynomial::zero().try_pow(1).unwrap(),
            UniPolynomial::zero()
        );
        let minus_one = UniPolynomial::from_coefficients([-BigRational::one()]);
        assert_eq!(minus_one.try_pow(usize::MAX).unwrap(), minus_one);
        assert_eq!(
            minus_one.try_pow(usize::MAX - 1).unwrap(),
            UniPolynomial::one()
        );
    }

    #[test]
    fn repeated_quadratic_powers_support_exact_reduction() {
        let quadratic = UniPolynomial::from_coefficients([
            BigRational::one(),
            BigRational::zero(),
            BigRational::one(),
        ]);
        for exponent in [16_usize, 31, 64] {
            let power = quadratic.try_pow(exponent).unwrap();
            assert_eq!(power.degree(), Some(2 * exponent));
            assert_eq!(
                power.evaluate(&BigRational::one()),
                BigRational::from_integer(BigInt::one() << exponent)
            );
            let reduced = power.exact_quotient(&quadratic).unwrap();
            assert_eq!(reduced, quadratic.try_pow(exponent - 1).unwrap());
            let factor = BigRational::from_integer(BigInt::from(exponent));
            assert_eq!(
                power.derivative(),
                reduced
                    .try_mul(&quadratic.derivative())
                    .unwrap()
                    .scale(&factor)
            );
        }
    }

    #[test]
    fn division_and_residue_agree_for_nonmonic_sparse_divisors() {
        let modulus = q(&[-2, 0, 2]);
        for polynomial in [q(&[]), q(&[2]), q(&[1, 0, 0, 0, 0, 3]), q(&[1, 2, 3, 4])] {
            let (quotient, residue) = polynomial.div_rem(&modulus).unwrap();
            assert_eq!(quotient.mul(&modulus).add(&residue), polynomial);
            assert!(residue.degree() < modulus.degree());
            assert_eq!(polynomial.residue(&modulus), Some(residue));
        }
        assert_eq!(modulus.clone().residue(&q(&[])), None);
        assert_eq!(modulus.div_rem(&q(&[])), None);
    }

    #[test]
    fn bezout_witness_certifies_nonunits_and_normalizes_inverses() {
        let modulus = q(&[2, -4, 2]);
        for (value, expected_gcd) in [
            (q(&[]), q(&[1, -2, 1])),
            (q(&[-3, 3]), q(&[-1, 1])),
            (q(&[2, 0, 0, 3]), q(&[1])),
        ] {
            let (gcd, witness) = value.extended_gcd_witness(&modulus).unwrap();
            assert_eq!(gcd, expected_gcd);
            assert!(
                value
                    .mul(&witness)
                    .sub(&gcd)
                    .exact_quotient(&modulus)
                    .is_some()
            );
            let inverse = value.inverse_mod(&modulus).unwrap();
            assert_eq!(inverse.is_some(), gcd == q(&[1]));
            if let Some(inverse) = inverse {
                assert!(inverse.degree() < modulus.degree());
                assert_eq!(value.mul(&inverse).residue(&modulus), Some(q(&[1])));
            }
        }
        assert_eq!(
            q(&[]).extended_gcd_witness(&q(&[])).unwrap(),
            (q(&[]), q(&[]))
        );
        assert_eq!(q(&[1]).inverse_mod(&q(&[1])).unwrap(), None);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(symrs_core::with_cancellation(&token, || q(&[1]).inverse_mod(&modulus)).is_err());
    }

    #[test]
    fn dense_conversion_distinguishes_degree_budget_from_workspace_exhaustion() {
        let x = Symbol::new("x");
        let sparse = Polynomial {
            variables: vec![x.clone()],
            terms: BTreeMap::from([(Monomial(Box::new([u32::MAX])), BigRational::one())]),
        };
        let convert = |maximum| UniPolynomial::from_polynomial(&sparse, &x, maximum);
        assert_eq!(
            convert(4096),
            Err(PolynomialConversionError::DegreeLimit {
                degree: u32::MAX as usize,
                maximum: 4096
            })
        );
        assert!(matches!(
            convert(usize::MAX),
            Err(PolynomialConversionError::DegreeLimit { maximum, .. }) if maximum > 4096
        ));
    }
}
