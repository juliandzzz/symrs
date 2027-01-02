//! Dense univariate polynomials in x over the exact coefficient field Q(parameters).
//!
//! Coefficients are canonical RationalFunction values. Other symbols than the
//! selected indeterminate are therefore algebraically independent parameters.

use crate::polynomial::ExprLowerer;
use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use super::sparse::split_variable;
use crate::univariate::gcd_witness_with;
use crate::{
    Expr, ExprError, FactorizationError, FactorizationOutcome, Polynomial, RationalFunction,
    RationalFunctionError, Symbol, UniPolynomial, factor_univariate_polynomial,
};

/// Errors from exact parameterized polynomial arithmetic.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ParametricPolynomialError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The expression is not a polynomial in the selected indeterminate.
    #[error("expression is not a polynomial in {0}")]
    NotPolynomial(String),
    /// Division by the zero polynomial.
    #[error("division by the zero polynomial")]
    ZeroDivisor,
    /// A constant does not define a positive-degree residue ring.
    #[error("constant polynomial modulus")]
    ConstantModulus,
    /// The dense coefficient vector cannot be represented or allocated.
    #[error("cannot allocate dense polynomial coefficients")]
    DenseAllocation,
    /// A requested exact quotient has nonzero remainder.
    #[error("polynomial division is not exact")]
    NonExactDivision,
    /// An exact coefficient-field operation failed.
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
    /// Expression construction failed during exact conversion.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Multiplicity cannot be represented by the public u32 field.
    #[error("square-free multiplicity exceeds u32")]
    MultiplicityOverflow,
    /// A Euclidean/Yun invariant failed.
    #[error("parameterized polynomial invariant failed: {0}")]
    Invariant(&'static str),
    /// The existing exact Q-factorizer reported an invariant failure.
    #[error(transparent)]
    RationalFactorization(#[from] FactorizationError),
}

/// Dense polynomial in one selected variable, with coefficients in Q(parameters).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricPolynomial {
    variable: Symbol,
    coefficients: Vec<RationalFunction>,
}

impl ParametricPolynomial {
    /// Interprets an expression as a polynomial in variable over Q(other symbols).
    /// Negative powers or non-rational function nodes involving variable are rejected.
    pub fn from_expr(
        expression: &Expr,
        variable: &Symbol,
    ) -> Result<Self, ParametricPolynomialError> {
        let dependent = super::symbolic::dependent_nodes(expression, |node| {
            node.as_symbol() == Some(variable)
                || super::polynomial_utilities::domain_condition_mentions(node, variable)
        })?;
        ParameterRing {
            variable,
            dependent,
        }
        .lower(expression)
    }

    /// Convert a sparse polynomial directly, without rebuilding an expression.
    /// Dense storage is proportional to the degree in `variable`; use
    /// [`split_variable`] directly when gaps should remain sparse. A dense vector
    /// larger than the crate workspace budget is rejected before allocation.
    pub fn from_polynomial(
        polynomial: &Polynomial,
        variable: &Symbol,
    ) -> Result<Self, ParametricPolynomialError> {
        let groups = split_variable::<u32>(polynomial, variable)?;
        let Some((&degree, _)) = groups.last_key_value() else {
            return Ok(Self::zero(variable.clone()));
        };
        let len = dense_len(Some(degree as usize))?;
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(len)
            .map_err(|_| ParametricPolynomialError::DenseAllocation)?;
        let zero = RationalFunction::zero();
        for (power, coefficient) in groups {
            symrs_core::check_cancelled()?;
            while coefficients.len() < power as usize {
                symrs_core::check_cancelled()?;
                coefficients.push(zero.clone());
            }
            coefficients.push(RationalFunction::from_polynomial(coefficient));
        }
        Ok(Self::new(variable.clone(), coefficients))
    }

    /// Construct from increasing powers, rejecting coefficients that depend on the indeterminate.
    pub fn from_coefficients(
        variable: Symbol,
        coefficients: Vec<RationalFunction>,
    ) -> Result<Self, ParametricPolynomialError> {
        for coefficient in &coefficients {
            symrs_core::check_cancelled()?;
            for part in [coefficient.numerator(), coefficient.denominator()] {
                if let Ok(axis) = part.variables().binary_search(&variable)
                    && part.terms().any(|(powers, _)| powers[axis] != 0)
                {
                    return Err(ParametricPolynomialError::NotPolynomial(
                        variable.name().to_owned(),
                    ));
                }
            }
        }
        Ok(Self::new(variable, coefficients))
    }

    /// Coefficients in order of increasing powers, without trailing zeros.
    pub fn coefficients(&self) -> &[RationalFunction] {
        &self.coefficients
    }

    /// Consume the polynomial and reuse its dense coefficient storage.
    pub fn into_coefficients(self) -> Vec<RationalFunction> {
        self.coefficients
    }

    /// Converts to a strict Expr using exact coefficient expressions.
    pub fn to_expr(&self) -> Result<Expr, ParametricPolynomialError> {
        let mut terms = Vec::with_capacity(self.coefficients.len());
        for (degree, coefficient) in self.coefficients.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if coefficient.is_zero() {
                continue;
            }
            let mut term = coefficient.to_expr()?;
            if degree > 0 {
                let power = Expr::pow(Expr::symbol(self.variable.name()), BigInt::from(degree))?;
                term *= power;
            }
            terms.push(term);
        }
        Ok(Expr::add(terms))
    }

    /// Zero polynomial in the given indeterminate.
    pub fn zero(variable: Symbol) -> Self {
        Self {
            variable,
            coefficients: Vec::new(),
        }
    }
    /// Unit polynomial in the given indeterminate.
    pub fn one(variable: Symbol) -> Self {
        Self::constant(variable, RationalFunction::one())
    }
    /// Constant polynomial.
    pub fn constant(variable: Symbol, value: RationalFunction) -> Self {
        Self::new(variable, vec![value])
    }
    /// The selected indeterminate itself.
    pub fn indeterminate(variable: Symbol) -> Self {
        Self::new(
            variable,
            vec![RationalFunction::zero(), RationalFunction::one()],
        )
    }
    /// Degree, with zero having no degree.
    pub fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }
    /// True exactly for the zero polynomial.
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }
    /// Returns the selected indeterminate.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }
    /// Returns a coefficient, defaulting to zero beyond the degree.
    pub fn coefficient(&self, degree: usize) -> RationalFunction {
        self.coefficients
            .get(degree)
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
    }
    /// Returns the leading coefficient, or None for zero.
    pub fn leading_coefficient(&self) -> Option<&RationalFunction> {
        self.coefficients.last()
    }
    /// Content over the coefficient field Q(parameters), defined as the leading coefficient.
    ///
    /// Since this polynomial ring has a field as its coefficient domain, every
    /// nonzero scalar is a unit and the monic associate is the canonical primitive part.
    pub fn content(&self) -> RationalFunction {
        self.leading_coefficient()
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
    }
    /// Canonical primitive part over Q(parameters), normalized to be monic.
    pub fn primitive_part(&self) -> Result<Self, ParametricPolynomialError> {
        self.monic()
    }
    /// Returns the monic associate; zero remains zero.
    pub fn monic(&self) -> Result<Self, ParametricPolynomialError> {
        let Some(lc) = self.leading_coefficient() else {
            return Ok(self.clone());
        };
        let inverse = lc.reciprocal()?;
        self.scale(&inverse)
    }
    /// Adds polynomials in the same selected indeterminate.
    pub fn add(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        let mut coefficients =
            Vec::with_capacity(self.coefficients.len().max(other.coefficients.len()));
        for i in 0..self.coefficients.len().max(other.coefficients.len()) {
            symrs_core::check_cancelled()?;
            coefficients.push(self.coefficient(i).add(&other.coefficient(i))?);
        }
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Additive inverse in the same indeterminate.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            variable: self.variable.clone(),
            coefficients: self
                .coefficients
                .iter()
                .map(RationalFunction::neg)
                .collect(),
        }
    }
    /// Subtracts polynomials in the same selected indeterminate.
    pub fn sub(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        let mut coefficients =
            Vec::with_capacity(self.coefficients.len().max(other.coefficients.len()));
        for i in 0..self.coefficients.len().max(other.coefficients.len()) {
            symrs_core::check_cancelled()?;
            coefficients.push(self.coefficient(i).sub(&other.coefficient(i))?);
        }
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Multiplies polynomials in the same selected indeterminate.
    pub fn mul(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        let coefficients = coeff_mul(&self.coefficients, &other.coefficients)?;
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Euclidean division over Q(parameters), returning quotient and remainder.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), ParametricPolynomialError> {
        self.ensure_variable(divisor)?;
        let Some(divisor_degree) = divisor.degree() else {
            return Err(ParametricPolynomialError::ZeroDivisor);
        };
        if self.coefficients.len() <= divisor_degree {
            return Ok((Self::zero(self.variable.clone()), self.clone()));
        }
        let mut remainder = self.clone();
        let mut quotient = vec![RationalFunction::zero(); self.coefficients.len() - divisor_degree];
        let inverse_lc = divisor
            .leading_coefficient()
            .ok_or(ParametricPolynomialError::Invariant(
                "divisor leading coefficient",
            ))?
            .reciprocal()?;
        let tail = divisor.coefficients[..divisor_degree]
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .collect::<Vec<_>>();
        while let Some(rd) = remainder.degree() {
            symrs_core::check_cancelled()?;
            if rd < divisor_degree {
                break;
            }
            let shift = rd - divisor_degree;
            let factor = remainder
                .coefficients
                .pop()
                .expect("nonzero remainder")
                .mul(&inverse_lc)?;
            for &(i, coefficient) in &tail {
                symrs_core::check_cancelled()?;
                let product = factor.mul(coefficient)?;
                remainder.coefficients[i + shift] =
                    remainder.coefficients[i + shift].sub(&product)?;
            }
            quotient[shift] = factor;
            remainder.trim();
        }
        Ok((Self::new(self.variable.clone(), quotient), remainder))
    }
    /// Exact quotient; returns NonExactDivision unless the remainder is zero.
    pub fn exact_quotient(&self, divisor: &Self) -> Result<Self, ParametricPolynomialError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            Err(ParametricPolynomialError::NonExactDivision)
        }
    }
    /// The unique reduced inverse in `Q(parameters)[x]` modulo `modulus`.
    /// Returns `Ok(None)` when the two polynomials have a nonconstant gcd.
    ///
    /// # Errors
    /// Rejects different indeterminates, zero or constant moduli, cancellation,
    /// and failed exact arithmetic in the coefficient field.
    pub fn inverse_mod(&self, modulus: &Self) -> Result<Option<Self>, ParametricPolynomialError> {
        symrs_core::check_cancelled()?;
        self.ensure_variable(modulus)?;
        match modulus.degree() {
            None => return Err(ParametricPolynomialError::ZeroDivisor),
            Some(0) => return Err(ParametricPolynomialError::ConstantModulus),
            Some(_) => {}
        }
        let (gcd, witness) = gcd_witness_with(
            modulus.clone(),
            self.div_rem(modulus)?.1,
            (
                Self::zero(self.variable.clone()),
                Self::one(self.variable.clone()),
            ),
            Self::degree,
            |a, b| a.div_rem(b),
            |s, q, t| s.sub(&q.mul(t)?),
        )?;
        if gcd.degree() != Some(0) {
            return Ok(None);
        }
        Ok(Some(witness.exact_quotient(&gcd)?))
    }

    /// Monic greatest common divisor over Q(parameters); gcd(0,0) is zero.
    pub fn gcd(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        if self.is_zero() && other.is_zero() {
            return Ok(Self::zero(self.variable.clone()));
        }
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            symrs_core::check_cancelled()?;
            let (_, r) = a.div_rem(&b)?;
            a = b;
            b = r;
        }
        let gcd = a.monic()?;
        // Certify the Euclidean invariant before claiming a GCD result.
        self.exact_quotient(&gcd)?;
        other.exact_quotient(&gcd)?;
        Ok(gcd)
    }

    /// Factors exactly when all coefficients lie in Q, using the existing certified Q-factorizer.
    ///
    /// Parameter-dependent coefficients are returned as Unsupported rather than
    /// treating a square-free decomposition as an irreducible factorization.
    pub fn factor(&self) -> Result<ParametricFactorizationOutcome, ParametricPolynomialError> {
        symrs_core::check_cancelled()?;
        if self.is_zero() {
            return Ok(ParametricFactorizationOutcome::Zero);
        }
        let mut rational_coefficients = Vec::with_capacity(self.coefficients.len());
        for coefficient in &self.coefficients {
            let Some(value) = coefficient.as_rational() else {
                return Ok(ParametricFactorizationOutcome::Unsupported(
                    ParametricFactorizationUnsupported::ParameterCoefficients,
                ));
            };
            rational_coefficients.push(value);
        }
        let dense = UniPolynomial::from_coefficients(rational_coefficients);
        let sparse = dense.to_polynomial(&self.variable);
        match factor_univariate_polynomial(&sparse)? {
            FactorizationOutcome::Zero => Ok(ParametricFactorizationOutcome::Zero),
            FactorizationOutcome::Complete(factorization) => {
                let factors = factorization
                    .factors()
                    .iter()
                    .map(|factor| {
                        let dense = UniPolynomial::from_polynomial(
                            factor.polynomial(),
                            &self.variable,
                            usize::MAX,
                        )
                        .map_err(|_| ParametricPolynomialError::Invariant("Q factor conversion"))?;
                        let coefficients = (0..=dense.degree().unwrap_or(0))
                            .map(|i| RationalFunction::from_rational(dense.coefficient(i)))
                            .collect();
                        Ok(ParametricFactor {
                            factor: Self::new(self.variable.clone(), coefficients),
                            multiplicity: factor.multiplicity(),
                        })
                    })
                    .collect::<Result<Vec<_>, ParametricPolynomialError>>()?;
                let result = ParametricFactorization {
                    unit: RationalFunction::from_rational(factorization.unit().clone()),
                    factors,
                };
                let mut reconstructed = Self::constant(self.variable.clone(), result.unit.clone());
                for factor in &result.factors {
                    let mut power = Self::one(self.variable.clone());
                    for _ in 0..factor.multiplicity {
                        power = power.mul(&factor.factor)?;
                    }
                    reconstructed = reconstructed.mul(&power)?;
                }
                if reconstructed != *self {
                    return Err(ParametricPolynomialError::Invariant(
                        "factorization reconstruction",
                    ));
                }
                Ok(ParametricFactorizationOutcome::Complete(result))
            }
            FactorizationOutcome::Unsupported(_) | FactorizationOutcome::ResourceExhausted(_) => {
                Ok(ParametricFactorizationOutcome::Unsupported(
                    ParametricFactorizationUnsupported::QFactorizerIncomplete,
                ))
            }
        }
    }

    /// Scales every coefficient by an exact element of Q(parameters).
    pub fn scale_by(&self, scalar: &RationalFunction) -> Result<Self, ParametricPolynomialError> {
        self.scale(scalar)
    }

    /// Multiplies by x^amount without changing coefficient-field values.
    pub(crate) fn shift_degrees(&self, amount: usize) -> Self {
        if self.is_zero() {
            return Self::zero(self.variable.clone());
        }
        let mut coefficients = vec![RationalFunction::zero(); amount];
        coefficients.extend(self.coefficients.iter().cloned());
        Self::new(self.variable.clone(), coefficients)
    }
    /// Yun square-free decomposition into pairwise coprime monic factors.
    pub fn square_free_factorization(
        &self,
    ) -> Result<ParametricSquareFreeFactorization, ParametricPolynomialError> {
        symrs_core::check_cancelled()?;
        if self.is_zero() {
            return Ok(ParametricSquareFreeFactorization {
                unit: RationalFunction::zero(),
                factors: vec![],
            });
        }
        let unit =
            self.leading_coefficient()
                .cloned()
                .ok_or(ParametricPolynomialError::Invariant(
                    "nonzero leading coefficient",
                ))?;
        if self.degree() == Some(0) {
            return Ok(ParametricSquareFreeFactorization {
                unit,
                factors: vec![],
            });
        }
        let monic = self.monic()?;
        let derivative = monic.derivative()?;
        let mut repeated = monic.gcd(&derivative)?;
        let mut remaining = monic.exact_quotient(&repeated)?;
        let mut multiplicity = 1u32;
        let mut factors = Vec::new();
        while remaining.degree().is_some_and(|degree| degree > 0) {
            symrs_core::check_cancelled()?;
            let overlap = remaining.gcd(&repeated)?;
            let component = remaining.exact_quotient(&overlap)?;
            if component.degree().is_some_and(|degree| degree > 0) {
                factors.push(ParametricSquareFreeFactor {
                    factor: component.monic()?,
                    multiplicity,
                });
            }
            remaining = overlap;
            repeated = repeated.exact_quotient(&remaining)?;
            multiplicity = multiplicity
                .checked_add(1)
                .ok_or(ParametricPolynomialError::MultiplicityOverflow)?;
        }
        let mut reconstructed = Self::constant(self.variable.clone(), unit.clone());
        for (index, factor) in factors.iter().enumerate() {
            let derivative = factor.factor.derivative()?;
            if factor.factor.gcd(&derivative)?.degree() != Some(0) {
                return Err(ParametricPolynomialError::Invariant(
                    "Yun component is not square-free",
                ));
            }
            for previous in &factors[..index] {
                if factor.factor.gcd(&previous.factor)?.degree() != Some(0) {
                    return Err(ParametricPolynomialError::Invariant(
                        "Yun components are not pairwise coprime",
                    ));
                }
            }
            let mut power = Self::one(self.variable.clone());
            for _ in 0..factor.multiplicity {
                power = power.mul(&factor.factor)?;
            }
            reconstructed = reconstructed.mul(&power)?;
        }
        if reconstructed != *self {
            return Err(ParametricPolynomialError::Invariant("Yun reconstruction"));
        }
        Ok(ParametricSquareFreeFactorization { unit, factors })
    }
    /// Formal derivative with respect to the selected indeterminate.
    pub fn derivative(&self) -> Result<Self, ParametricPolynomialError> {
        if self.coefficients.len() < 2 {
            return Ok(Self::zero(self.variable.clone()));
        }
        let coefficients = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(degree, value)| {
                value.mul(&RationalFunction::from_rational(BigRational::from_integer(
                    degree.into(),
                )))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    fn scale(&self, scalar: &RationalFunction) -> Result<Self, ParametricPolynomialError> {
        Ok(Self::new(
            self.variable.clone(),
            self.coefficients
                .iter()
                .map(|c| c.mul(scalar))
                .collect::<Result<Vec<_>, _>>()?,
        ))
    }
    fn new(variable: Symbol, coefficients: Vec<RationalFunction>) -> Self {
        let mut value = Self {
            variable,
            coefficients,
        };
        value.trim();
        value
    }
    fn trim(&mut self) {
        while self
            .coefficients
            .last()
            .is_some_and(RationalFunction::is_zero)
        {
            self.coefficients.pop();
        }
    }
    pub(crate) fn ensure_variable(&self, other: &Self) -> Result<(), ParametricPolynomialError> {
        if self.variable == other.variable {
            Ok(())
        } else {
            Err(ParametricPolynomialError::NotPolynomial(
                self.variable.name().to_owned(),
            ))
        }
    }
}

/// One monic square-free parameterized polynomial and its multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricSquareFreeFactor {
    pub factor: ParametricPolynomial,
    pub multiplicity: u32,
}
/// Unit times monic square-free factors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricSquareFreeFactorization {
    pub unit: RationalFunction,
    pub factors: Vec<ParametricSquareFreeFactor>,
}

/// Complete exact factorization in the coefficient domains currently supported.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricFactorization {
    /// Unit multiplying the monic irreducible factors.
    pub unit: RationalFunction,
    /// Monic factors in deterministic order.
    pub factors: Vec<ParametricFactor>,
}
/// A monic irreducible factor and exact multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricFactor {
    /// Monic factor.
    pub factor: ParametricPolynomial,
    /// Positive exponent in the input.
    pub multiplicity: u32,
}
/// Reason complete factorization was not available.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParametricFactorizationUnsupported {
    /// Coefficients depend nontrivially on parameters; no complete function-field factorizer is available.
    ParameterCoefficients,
    /// The bounded certified Q-factorizer could not establish completeness.
    QFactorizerIncomplete,
}
/// Complete, zero, or explicitly unsupported factorization result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParametricFactorizationOutcome {
    /// Complete factorization with exact reconstruction.
    Complete(ParametricFactorization),
    /// The input is zero.
    Zero,
    /// No completeness claim was made.
    Unsupported(ParametricFactorizationUnsupported),
}

struct ParameterRing<'a> {
    variable: &'a Symbol,
    dependent: std::collections::HashSet<usize>,
}

impl ExprLowerer for ParameterRing<'_> {
    type Value = ParametricPolynomial;
    type Error = ParametricPolynomialError;
    type Power = u32;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, Self::Error> {
        if node.as_symbol() == Some(self.variable) {
            return Ok(Some(ParametricPolynomial::indeterminate(
                self.variable.clone(),
            )));
        }
        if self.dependent.contains(&node.value_node_id()) {
            return Ok(None);
        }
        let value = RationalFunction::from_expr_algebraic(node)?;
        Ok(Some(ParametricPolynomial::constant(
            self.variable.clone(),
            value,
        )))
    }

    fn unsupported(&self, _: &Expr) -> Self::Error {
        ParametricPolynomialError::NotPolynomial(self.variable.name().to_owned())
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        terms.into_iter().try_fold(
            ParametricPolynomial::zero(self.variable.clone()),
            |sum, term| sum.add(&term),
        )
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        factors.into_iter().try_fold(
            ParametricPolynomial::one(self.variable.clone()),
            |product, factor| product.mul(&factor),
        )
    }

    fn power(
        &mut self,
        base: Self::Value,
        power: u32,
        _: bool,
    ) -> Result<Self::Value, Self::Error> {
        if let Some(degree) = base.degree() {
            dense_len(degree.checked_mul(power as usize))?;
        }
        crate::series::pow_by(
            ParametricPolynomial::one(self.variable.clone()),
            base,
            power as usize,
            ParametricPolynomial::mul,
        )
    }
}

fn dense_len(degree: Option<usize>) -> Result<usize, ParametricPolynomialError> {
    degree
        .and_then(|n| n.checked_add(1))
        .filter(|&n| n <= crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<RationalFunction>())
        .ok_or(ParametricPolynomialError::DenseAllocation)
}

fn coeff_mul(
    a: &[RationalFunction],
    b: &[RationalFunction],
) -> Result<Vec<RationalFunction>, ParametricPolynomialError> {
    if a.is_empty() || b.is_empty() {
        return Ok(vec![]);
    }
    let len = dense_len((a.len() - 1).checked_add(b.len() - 1))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| ParametricPolynomialError::DenseAllocation)?;
    out.resize(len, RationalFunction::zero());
    for (i, x) in a.iter().enumerate() {
        symrs_core::check_cancelled()?;
        if x.is_zero() {
            continue;
        }
        for (j, y) in b.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            symrs_core::check_cancelled()?;
            out[i + j] = out[i + j].add(&x.mul(y)?)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn x() -> Symbol {
        Symbol::new("x")
    }
    fn e_add(a: Expr, b: Expr) -> Expr {
        Expr::add([a, b])
    }
    fn e_mul(a: Expr, b: Expr) -> Expr {
        Expr::mul([a, b])
    }
    fn e_pow(a: Expr, n: i32) -> Expr {
        Expr::pow(a, n).unwrap()
    }
    fn poly(e: Expr) -> ParametricPolynomial {
        ParametricPolynomial::from_expr(&e, &x()).unwrap()
    }
    fn factor_x_minus(name: &str) -> Expr {
        e_add(
            Expr::symbol("x"),
            e_mul(Expr::integer(-1), Expr::symbol(name)),
        )
    }
    #[test]
    fn sparse_and_dense_conversions_preserve_the_coefficient_field() {
        let value = e_add(
            e_mul(Expr::symbol("a"), e_pow(Expr::symbol("x"), 4)),
            Expr::symbol("b"),
        );
        let sparse = Polynomial::from_expr(&value).unwrap();
        let dense = ParametricPolynomial::from_polynomial(&sparse, &x()).unwrap();
        assert_eq!(dense, poly(value));
        assert_eq!(dense.coefficients().len(), 5);
        let mut coefficients = dense.into_coefficients();
        coefficients.push(RationalFunction::zero());
        let rebuilt = ParametricPolynomial::from_coefficients(x(), coefficients).unwrap();
        assert_eq!(rebuilt.degree(), Some(4));
        assert!(rebuilt.coefficient(3).is_zero());
        assert!(matches!(
            ParametricPolynomial::from_coefficients(x(), vec![RationalFunction::variable(x())]),
            Err(ParametricPolynomialError::NotPolynomial(_))
        ));
    }

    #[test]
    fn dense_conversion_rejects_an_oversized_sparse_gap_before_allocation() {
        let high = Expr::pow(Expr::symbol("x"), u32::MAX).unwrap();
        assert_eq!(
            ParametricPolynomial::from_expr(&high, &x()),
            Err(ParametricPolynomialError::DenseAllocation)
        );
        let sparse = Polynomial {
            variables: vec![x()],
            terms: std::collections::BTreeMap::from([(
                crate::Monomial(Box::new([u32::MAX])),
                BigRational::from_integer(1.into()),
            )]),
        };
        assert_eq!(
            ParametricPolynomial::from_polynomial(&sparse, &x()),
            Err(ParametricPolynomialError::DenseAllocation)
        );
        assert_eq!(
            split_variable::<u64>(&sparse, &x()).unwrap()[&u64::from(u32::MAX)],
            Polynomial::one()
        );
    }

    #[test]
    fn inverse_is_reduced_and_certified_over_parameters() {
        let modulus = poly(e_pow(factor_x_minus("a"), 2));
        let value = poly(e_add(e_pow(Expr::symbol("x"), 3), Expr::integer(1)));
        let inverse = value.inverse_mod(&modulus).unwrap().unwrap();
        assert!(inverse.degree() < modulus.degree());
        assert_eq!(
            value.mul(&inverse).unwrap().div_rem(&modulus).unwrap().1,
            ParametricPolynomial::one(x())
        );
        assert_eq!(
            poly(factor_x_minus("a")).inverse_mod(&modulus).unwrap(),
            None
        );
        assert_eq!(
            ParametricPolynomial::zero(x())
                .inverse_mod(&modulus)
                .unwrap(),
            None
        );
        assert_eq!(
            value.inverse_mod(&ParametricPolynomial::zero(x())),
            Err(ParametricPolynomialError::ZeroDivisor)
        );
        assert_eq!(
            value.inverse_mod(&ParametricPolynomial::one(x())),
            Err(ParametricPolynomialError::ConstantModulus)
        );
        assert!(matches!(
            value.inverse_mod(&ParametricPolynomial::indeterminate(Symbol::new("y"))),
            Err(ParametricPolynomialError::NotPolynomial(_))
        ));
        assert_eq!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || value.inverse_mod(&modulus)),
            Err(ParametricPolynomialError::Cancelled(
                symrs_core::Cancelled::timeout()
            ))
        );
    }

    #[test]
    fn parameter_coefficients_expand_and_have_exact_degree() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let source = e_mul(factor_x_minus("a"), factor_x_minus("b"));
        let p = poly(source);
        assert_eq!(p.degree(), Some(2));
        let expected = e_add(
            e_add(
                e_pow(Expr::symbol("x"), 2),
                e_mul(
                    Expr::integer(-1),
                    e_mul(Expr::add([a.clone(), b.clone()]), Expr::symbol("x")),
                ),
            ),
            e_mul(a, b),
        );
        assert_eq!(poly(p.to_expr().unwrap()), poly(expected));
    }
    #[test]
    fn euclidean_gcd_and_yun_are_exact() {
        let xa = factor_x_minus("a");
        let xb = factor_x_minus("b");
        let f = poly(e_mul(e_pow(xa.clone(), 2), xb.clone()));
        let g = poly(e_mul(xa.clone(), e_pow(xb.clone(), 2)));
        let common = poly(e_mul(xa.clone(), xb.clone()));
        assert_eq!(f.gcd(&g).unwrap(), common);
        assert!(
            ParametricPolynomial::zero(x())
                .gcd(&ParametricPolynomial::zero(x()))
                .unwrap()
                .is_zero()
        );
        let sf = f.square_free_factorization().unwrap();
        assert_eq!(
            sf.factors
                .iter()
                .map(|f| f.multiplicity)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(sf.factors[0].factor, poly(xb));
        assert_eq!(sf.factors[1].factor, poly(xa));
        let reconstructed = sf
            .factors
            .iter()
            .try_fold(
                ParametricPolynomial::constant(x(), sf.unit.clone()),
                |acc, f| {
                    let mut power = ParametricPolynomial::one(x());
                    for _ in 0..f.multiplicity {
                        power = power.mul(&f.factor)?;
                    }
                    acc.mul(&power)
                },
            )
            .unwrap();
        assert_eq!(reconstructed, f);
    }
    #[test]
    fn division_and_non_univariate_forms() {
        let source = e_add(
            e_add(
                e_pow(Expr::symbol("x"), 3),
                e_mul(Expr::integer(2), Expr::symbol("x")),
            ),
            Expr::integer(3),
        );
        let divisor = e_add(e_pow(Expr::symbol("x"), 2), Expr::integer(1));
        let (q, r) = poly(source).div_rem(&poly(divisor)).unwrap();
        assert_eq!(q, poly(Expr::symbol("x")));
        assert_eq!(r, poly(e_add(Expr::symbol("x"), Expr::integer(3))));
        assert!(r.add(&r.neg()).unwrap().is_zero());
        assert!(
            ParametricPolynomial::from_expr(&Expr::apply("sin", [Expr::symbol("x")]), &x())
                .is_err()
        );
        assert_eq!(
            ParametricPolynomial::zero(x()).div_rem(&poly(Expr::integer(0))),
            Err(ParametricPolynomialError::ZeroDivisor)
        );
        assert_eq!(
            poly(Expr::symbol("x"))
                .exact_quotient(&poly(e_add(Expr::symbol("x"), Expr::integer(1)))),
            Err(ParametricPolynomialError::NonExactDivision)
        );
    }

    #[test]
    fn content_primitive_and_q_factorization_fail_closed() {
        let indeterminate = ParametricPolynomial::indeterminate(x());
        let negative = indeterminate
            .scale_by(&RationalFunction::from_rational(BigRational::from_integer(
                (-1).into(),
            )))
            .unwrap();
        assert!(indeterminate.add(&negative).unwrap().is_zero());
        let p = poly(e_mul(
            Expr::integer(2),
            e_add(Expr::symbol("x"), Expr::integer(1)),
        ));
        assert_eq!(
            p.content().as_rational(),
            Some(BigRational::from_integer(2.into()))
        );
        assert_eq!(
            p.primitive_part().unwrap(),
            poly(e_add(Expr::symbol("x"), Expr::integer(1)))
        );
        let rational = poly(e_add(e_pow(Expr::symbol("x"), 2), Expr::integer(-1)));
        match rational.factor().unwrap() {
            ParametricFactorizationOutcome::Complete(result) => {
                assert_eq!(result.factors.len(), 2);
                assert_eq!(result.unit, RationalFunction::one());
            }
            other => panic!("expected complete Q factorization, got {other:?}"),
        }
        assert_eq!(
            poly(factor_x_minus("a")).factor().unwrap(),
            ParametricFactorizationOutcome::Unsupported(
                ParametricFactorizationUnsupported::ParameterCoefficients
            )
        );
        assert_eq!(
            ParametricPolynomial::zero(x()).factor().unwrap(),
            ParametricFactorizationOutcome::Zero
        );
    }
}
