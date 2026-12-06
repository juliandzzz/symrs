//! Dense univariate polynomials in x over the exact coefficient field Q(parameters).
//!
//! Coefficients are canonical RationalFunction values. Other symbols than the
//! selected indeterminate are therefore algebraically independent parameters.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use thiserror::Error;

use crate::{
    Expr, ExprError, ExprView, FactorizationError, FactorizationOutcome, RationalFunction,
    RationalFunctionError, Symbol, UniPolynomial, factor_univariate_polynomial,
};

/// Errors from exact parameterized polynomial arithmetic.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ParametricPolynomialError {
    /// The expression is not a polynomial in the selected indeterminate.
    #[error("expression is not a polynomial in {0}")]
    NotPolynomial(String),
    /// Division by the zero polynomial.
    #[error("division by the zero polynomial")]
    ZeroDivisor,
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
        let coefficients = parse_expr(expression, variable)?;
        Ok(Self::new(variable.clone(), coefficients))
    }

    /// Converts to a strict Expr using exact coefficient expressions.
    pub fn to_expr(&self) -> Result<Expr, ParametricPolynomialError> {
        let mut terms = Vec::with_capacity(self.coefficients.len());
        for (degree, coefficient) in self.coefficients.iter().enumerate() {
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
            coefficients.push(self.coefficient(i).add(&other.coefficient(i))?);
        }
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Subtracts polynomials in the same selected indeterminate.
    pub fn sub(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        let mut coefficients =
            Vec::with_capacity(self.coefficients.len().max(other.coefficients.len()));
        for i in 0..self.coefficients.len().max(other.coefficients.len()) {
            coefficients.push(self.coefficient(i).sub(&other.coefficient(i))?);
        }
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Multiplies polynomials in the same selected indeterminate.
    pub fn mul(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(self.variable.clone()));
        }
        let mut coefficients =
            vec![RationalFunction::zero(); self.coefficients.len() + other.coefficients.len() - 1];
        for (i, a) in self.coefficients.iter().enumerate() {
            for (j, b) in other.coefficients.iter().enumerate() {
                coefficients[i + j] = coefficients[i + j].add(&a.mul(b)?)?;
            }
        }
        Ok(Self::new(self.variable.clone(), coefficients))
    }
    /// Euclidean division over Q(parameters), returning quotient and remainder.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), ParametricPolynomialError> {
        self.ensure_variable(divisor)?;
        let Some(divisor_degree) = divisor.degree() else {
            return Err(ParametricPolynomialError::ZeroDivisor);
        };
        let mut remainder = self.clone();
        let mut quotient =
            vec![RationalFunction::zero(); self.coefficients.len().saturating_sub(divisor_degree)];
        let inverse_lc = divisor
            .leading_coefficient()
            .ok_or(ParametricPolynomialError::Invariant(
                "divisor leading coefficient",
            ))?
            .reciprocal()?;
        while let Some(rd) = remainder.degree() {
            if rd < divisor_degree {
                break;
            }
            let shift = rd - divisor_degree;
            let factor = remainder.coefficient(rd).mul(&inverse_lc)?;
            quotient[shift] = factor.clone();
            for i in 0..=divisor_degree {
                let product = factor.mul(&divisor.coefficient(i))?;
                remainder.coefficients[i + shift] =
                    remainder.coefficients[i + shift].sub(&product)?;
            }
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
    /// Monic greatest common divisor over Q(parameters); gcd(0,0) is zero.
    pub fn gcd(&self, other: &Self) -> Result<Self, ParametricPolynomialError> {
        self.ensure_variable(other)?;
        if self.is_zero() && other.is_zero() {
            return Ok(Self::zero(self.variable.clone()));
        }
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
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

fn parse_expr(
    expr: &Expr,
    variable: &Symbol,
) -> Result<Vec<RationalFunction>, ParametricPolynomialError> {
    if !expr.contains_symbol(variable) {
        return Ok(vec![RationalFunction::from_expr_algebraic(expr)?]);
    }
    match expr.view() {
        ExprView::Symbol(symbol) if symbol == variable => {
            Ok(vec![RationalFunction::zero(), RationalFunction::one()])
        }
        ExprView::Add(terms) => {
            let mut result = vec![RationalFunction::zero()];
            for term in terms {
                result = coeff_add(&result, &parse_expr(term, variable)?)?;
            }
            Ok(result)
        }
        ExprView::Mul(factors) => {
            let mut result = vec![RationalFunction::one()];
            for factor in factors {
                result = coeff_mul(&result, &parse_expr(factor, variable)?)?;
            }
            Ok(result)
        }
        ExprView::Pow { base, exponent } if !exponent.is_negative() => {
            let power = exponent.to_u32().ok_or_else(|| {
                ParametricPolynomialError::NotPolynomial(variable.name().to_owned())
            })?;
            let base = parse_expr(base, variable)?;
            let mut result = vec![RationalFunction::one()];
            for _ in 0..power {
                result = coeff_mul(&result, &base)?;
            }
            Ok(result)
        }
        _ => Err(ParametricPolynomialError::NotPolynomial(
            variable.name().to_owned(),
        )),
    }
}
fn coeff_add(
    a: &[RationalFunction],
    b: &[RationalFunction],
) -> Result<Vec<RationalFunction>, ParametricPolynomialError> {
    let mut out = Vec::with_capacity(a.len().max(b.len()));
    for i in 0..a.len().max(b.len()) {
        out.push(
            a.get(i)
                .cloned()
                .unwrap_or_else(RationalFunction::zero)
                .add(&b.get(i).cloned().unwrap_or_else(RationalFunction::zero))?,
        );
    }
    Ok(out)
}
fn coeff_mul(
    a: &[RationalFunction],
    b: &[RationalFunction],
) -> Result<Vec<RationalFunction>, ParametricPolynomialError> {
    if a.is_empty() || b.is_empty() {
        return Ok(vec![]);
    }
    let mut out = vec![RationalFunction::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = out[i + j].add(&x.mul(y)?)?;
        }
    }
    Ok(out)
}

// The parameterized subresultant API lives in the subresultant module.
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
