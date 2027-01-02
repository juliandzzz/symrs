//! Reusable univariate polynomial queries over exact symbolic expressions.
//!
//! Selected-variable queries treat every subexpression independent of that
//! variable as a coefficient. Division specializes these coefficients to the
//! existing rational-function field over Q in the other symbols.

use std::collections::{BTreeMap, HashSet};

use super::symbolic::dependent_nodes;
use crate::polynomial::ExprLowerer;
use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_core::TryFold;
use thiserror::Error;

use crate::{
    DomainCondition, Expr, ExprError, ExprView, Polynomial, PolynomialError, RationalFunction,
    RationalFunctionError, Symbol,
};

/// Result of a polynomial query or an operation requiring polynomial input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PolynomialUtilityOutcome<T> {
    /// The requested property or value was established exactly.
    Value(T),
    /// The expression is known not to be a polynomial in the requested sense.
    NotPolynomial,
    /// The current representation cannot establish the requested result.
    Unsupported(PolynomialUtilityUnsupported),
}

/// A reason a polynomial utility could not establish a result.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum PolynomialUtilityUnsupported {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// A domain restriction prevents treating the expression as a plain Q-polynomial.
    #[error("domain-restricted expression is outside the plain Q-polynomial representation")]
    DomainRestricted,
    /// A domain condition depends on the selected polynomial variable.
    #[error("domain restriction depends on the selected polynomial variable")]
    DomainConditionDependsOnVariable,
    /// The degree exceeds the sparse polynomial representation's u32 exponent range.
    #[error("polynomial degree exceeds the supported u32 range")]
    DegreeOverflow,
    /// Exact coefficient arithmetic or polynomial expansion exceeds the work bound.
    #[error("polynomial coefficient expansion exceeds the supported resource bound")]
    ExpansionLimit,
    /// A division coefficient is not in the exact rational-function field over Q.
    #[error("division coefficient is outside the exact rational-function field over Q")]
    CoefficientDomain,
    /// Coefficient form is not a symbol or a nonnegative power of one symbol.
    #[error("coefficient form is outside the supported variable-monomial forms")]
    CoefficientForm,
}

/// Errors from polynomial quotient/remainder operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PolynomialUtilityError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The divisor is the zero polynomial in the selected variable.
    #[error("cannot divide by the zero polynomial")]
    DivisionByZero,
    /// Exact expression construction failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact rational-function coefficient arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// A polynomial division invariant failed despite exact coefficient arithmetic.
    #[error("polynomial division invariant failed: {0}")]
    DivisionInvariant(&'static str),
}

/// Exact quotient and remainder from univariate Euclidean division.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialDivision {
    quotient: Expr,
    remainder: Expr,
}

impl PolynomialDivision {
    /// Returns the quotient, whose coefficients may be rational functions in
    /// symbols other than the selected variable.
    pub fn quotient(&self) -> &Expr {
        &self.quotient
    }

    /// Returns the remainder, with degree strictly less than the divisor's
    /// degree (or zero when the divisor is a nonzero constant).
    pub fn remainder(&self) -> &Expr {
        &self.remainder
    }
}

/// Tests whether an expression is a polynomial over Q in all of its symbols,
/// returning its total degree. The zero polynomial has no degree (None).
pub fn polynomial_in_all_variables(expression: &Expr) -> PolynomialUtilityOutcome<Option<u32>> {
    if !expression.domain_conditions().is_empty() {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::DomainRestricted,
        );
    }

    match unambiguous_degree(expression, None) {
        Ok(Some(degree)) => return PolynomialUtilityOutcome::Value(Some(degree)),
        Err(reason) => return PolynomialUtilityOutcome::Unsupported(reason),
        Ok(None) => {}
    }
    expanded_degree(expression)
}

fn expanded_degree(expression: &Expr) -> PolynomialUtilityOutcome<Option<u32>> {
    // The full multivariate fallback expands powers even when only their
    // leading terms might cancel. Keep large powers of compound bases factored.
    if expression.subexprs().any(|node| {
        matches!(node.view(), ExprView::Pow { base, exponent }
            if !matches!(base.view(), ExprView::Symbol(_))
                && exponent.to_u32().is_some_and(|n| n > 65_536))
    }) {
        return PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::ExpansionLimit);
    }

    let polynomial = match Polynomial::from_expr(expression) {
        Ok(polynomial) => polynomial,
        Err(PolynomialError::Cancelled(reason)) => {
            return PolynomialUtilityOutcome::Unsupported(reason.into());
        }
        Err(PolynomialError::DomainRestricted) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainRestricted,
            );
        }
        Err(PolynomialError::ExponentOverflow) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DegreeOverflow,
            );
        }
        Err(PolynomialError::UnsupportedExpression(_)) => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
        Err(PolynomialError::ResourceLimit(_)) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::ExpansionLimit,
            );
        }
        Err(PolynomialError::MissingValue(_)) => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
    };

    let mut degree = None;
    for (exponents, _) in polynomial.terms() {
        let Some(total) = exponents
            .iter()
            .try_fold(0u32, |total, exponent| total.checked_add(*exponent))
        else {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DegreeOverflow,
            );
        };
        degree = Some(degree.map_or(total, |current: u32| current.max(total)));
    }
    PolynomialUtilityOutcome::Value(degree)
}

/// Returns whether an expression is a polynomial in every symbol it contains.
pub fn polynomial_q(expression: &Expr) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_all_variables(expression) {
        PolynomialUtilityOutcome::Value(_) => PolynomialUtilityOutcome::Value(true),
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Tests whether an expression is polynomial in variable, returning its degree
/// in that variable. Any x-free subexpression is allowed as a coefficient;
/// consequently this can be true even when the expression is not a Q-polynomial
/// in all symbols. The zero polynomial has degree None.
pub fn polynomial_in_variable(
    expression: &Expr,
    variable: &Symbol,
) -> PolynomialUtilityOutcome<Option<u32>> {
    match unambiguous_degree(expression, Some(variable)) {
        Ok(Some(_)) if domain_condition_mentions(expression, variable) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
            );
        }
        Ok(Some(degree)) => return PolynomialUtilityOutcome::Value(Some(degree)),
        Err(reason) => return PolynomialUtilityOutcome::Unsupported(reason),
        Ok(None) => {}
    }
    match leading_term(expression, variable) {
        PolynomialUtilityOutcome::Value(term) => {
            PolynomialUtilityOutcome::Value(term.map(|(degree, _)| degree))
        }
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Returns whether an expression is polynomial in variable.
pub fn polynomial_q_in(expression: &Expr, variable: &Symbol) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(_) => PolynomialUtilityOutcome::Value(true),
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Tests whether an expression is polynomial in variable with degree at most
/// maximum_degree. The zero polynomial satisfies every nonnegative bound.
pub fn polynomial_q_in_degree_at_most(
    expression: &Expr,
    variable: &Symbol,
    maximum_degree: u32,
) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(degree) => {
            PolynomialUtilityOutcome::Value(degree.is_none_or(|degree| degree <= maximum_degree))
        }
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Extracts the exact coefficient of variable^degree.
///
/// Coefficients may be arbitrary expressions independent of variable, and are
/// returned as expressions. Input domain conditions are preserved; a condition
/// involving the selected variable is reported as unsupported.
pub fn coefficient_in_variable(
    expression: &Expr,
    variable: &Symbol,
    degree: u32,
) -> PolynomialUtilityOutcome<Expr> {
    let mut coefficients = match coefficients_up_to(expression, variable, degree) {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return PolynomialUtilityOutcome::Unsupported(reason);
        }
    };
    let coefficient = coefficients
        .remove(&degree)
        .unwrap_or_else(|| Expr::integer(0));
    PolynomialUtilityOutcome::Value(
        coefficient.with_conditions(expression.domain_conditions().iter().cloned()),
    )
}

/// Extracts the coefficient of a variable form. Supported forms are a symbol
/// or a positive integer power of one symbol; other forms are explicit
/// Unsupported outcomes rather than guessed coefficients.
pub fn coefficient_of_form(expression: &Expr, form: &Expr) -> PolynomialUtilityOutcome<Expr> {
    if !form.domain_conditions().is_empty() {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::CoefficientForm,
        );
    }
    match form.view() {
        ExprView::Symbol(variable) => coefficient_in_variable(expression, variable, 1),
        ExprView::Pow { base, exponent } => {
            let ExprView::Symbol(variable) = base.view() else {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientForm,
                );
            };
            if exponent.is_negative() {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientForm,
                );
            }
            let Some(degree) = exponent.to_u32() else {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::DegreeOverflow,
                );
            };
            coefficient_in_variable(expression, variable, degree)
        }
        _ => PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientForm),
    }
}

/// Extracts the leading coefficient in variable; the zero polynomial has
/// leading coefficient zero.
pub fn leading_coefficient_in_variable(
    expression: &Expr,
    variable: &Symbol,
) -> PolynomialUtilityOutcome<Expr> {
    match leading_term(expression, variable) {
        PolynomialUtilityOutcome::Value(term) => {
            let coefficient = term.map_or_else(|| Expr::integer(0), |(_, coefficient)| coefficient);
            PolynomialUtilityOutcome::Value(
                coefficient.with_conditions(expression.domain_conditions().iter().cloned()),
            )
        }
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Divides dividend by divisor as polynomials in variable over the field
/// Q(other symbols). Thus the remainder has lower degree in variable; the
/// quotient and remainder may contain guarded rational-function coefficients.
///
/// Expressions with a non-polynomial selected-variable part are reported as
/// NotPolynomial. Division supports rational-function coefficients over Q;
/// coefficients involving functions outside that field are Unsupported.
pub fn polynomial_quotient_remainder(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<PolynomialDivision>, PolynomialUtilityError> {
    symrs_core::check_cancelled()?;
    let dividend_degree = match polynomial_in_variable(dividend, variable) {
        PolynomialUtilityOutcome::Value(degree) => degree,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let divisor_degree = match polynomial_in_variable(divisor, variable) {
        PolynomialUtilityOutcome::Value(degree) => degree,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    if divisor_degree.is_none() {
        return Err(PolynomialUtilityError::DivisionByZero);
    }

    let dividend_coefficients = match field_coefficients(dividend, variable, dividend_degree)? {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let divisor_coefficients = match field_coefficients(divisor, variable, divisor_degree)? {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let Some((divisor_leading_degree, divisor_leading_coefficient)) =
        divisor_coefficients.last_key_value()
    else {
        return Err(PolynomialUtilityError::DivisionByZero);
    };

    let mut remainder = dividend_coefficients.clone();
    let quotient = super::symbolic::divide_sparse(
        &mut remainder,
        &divisor_coefficients,
        |value| Ok(Some(value.div(divisor_leading_coefficient)?)),
        |terms, degree, scale, value| add_field_coefficient(terms, degree, scale.mul(value)?.neg()),
    )?;

    if !reconstructs_exactly(
        &dividend_coefficients,
        &divisor_coefficients,
        &quotient,
        &remainder,
    )? {
        return Err(PolynomialUtilityError::DivisionInvariant(
            "quotient and remainder do not reconstruct the dividend",
        ));
    }
    if remainder
        .last_key_value()
        .is_some_and(|(degree, _)| degree >= divisor_leading_degree)
    {
        return Err(PolynomialUtilityError::DivisionInvariant(
            "remainder degree is not below divisor degree",
        ));
    }

    let mut conditions = dividend.domain_conditions().to_vec();
    conditions.extend(divisor.domain_conditions().iter().cloned());
    let quotient =
        field_polynomial_to_expr(&quotient, variable)?.with_conditions(conditions.clone());
    let remainder = field_polynomial_to_expr(&remainder, variable)?.with_conditions(conditions);
    Ok(PolynomialUtilityOutcome::Value(PolynomialDivision {
        quotient,
        remainder,
    }))
}

/// Returns the quotient from exact polynomial division.
pub fn polynomial_quotient(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<Expr>, PolynomialUtilityError> {
    Ok(
        match polynomial_quotient_remainder(dividend, divisor, variable)? {
            PolynomialUtilityOutcome::Value(division) => {
                PolynomialUtilityOutcome::Value(division.quotient)
            }
            PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
            PolynomialUtilityOutcome::Unsupported(reason) => {
                PolynomialUtilityOutcome::Unsupported(reason)
            }
        },
    )
}

/// Returns the remainder from exact polynomial division.
pub fn polynomial_remainder(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<Expr>, PolynomialUtilityError> {
    Ok(
        match polynomial_quotient_remainder(dividend, divisor, variable)? {
            PolynomialUtilityOutcome::Value(division) => {
                PolynomialUtilityOutcome::Value(division.remainder)
            }
            PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
            PolynomialUtilityOutcome::Unsupported(reason) => {
                PolynomialUtilityOutcome::Unsupported(reason)
            }
        },
    )
}

#[derive(Clone, Copy)]
enum CoefficientOrder {
    Ascending,
    Descending,
}

// In descending order keys are offsets from the structural degree bound.
// Products add offsets, and only sums need to align their different bounds.
#[derive(Clone)]
struct CoefficientWindow {
    bound: u32,
    terms: BTreeMap<u32, Expr>,
}

impl CoefficientWindow {
    fn constant(value: Expr) -> Self {
        let terms = if is_exact_zero(&value) {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, value)])
        };
        Self { bound: 0, terms }
    }

    fn add(&mut self, mut other: Self, order: CoefficientOrder, limit: u32) {
        if self.bound < other.bound {
            std::mem::swap(self, &mut other);
        }
        let offset = match order {
            CoefficientOrder::Ascending => 0,
            CoefficientOrder::Descending => self.bound - other.bound,
        };
        for (index, coefficient) in other.terms {
            if let Some(key) = index.checked_add(offset).filter(|&key| key <= limit) {
                add_expression_coefficient(&mut self.terms, key, coefficient);
            }
        }
    }
}

// A unique highest-degree summand cannot cancel. In particular, powers need
// only multiply degrees, not construct exponentially larger rational coefficients.
fn unambiguous_degree(
    expression: &Expr,
    variable: Option<&Symbol>,
) -> Result<Option<u32>, PolynomialUtilityUnsupported> {
    let dependent = variable
        .map(|x| dependent_nodes(expression, |node| node.as_symbol() == Some(x)))
        .transpose()?;
    DegreeQuery {
        variable,
        dependent,
    }
    .try_fold(expression)
}

struct DegreeQuery<'a> {
    variable: Option<&'a Symbol>,
    dependent: Option<HashSet<usize>>,
}

impl TryFold for DegreeQuery<'_> {
    type Output = Option<u32>;
    type Error = PolynomialUtilityUnsupported;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<Self::Output>, Self::Error> {
        if self
            .dependent
            .as_ref()
            .is_some_and(|ids| !ids.contains(&node.value_node_id()))
        {
            return Ok(Some((!is_exact_zero(node)).then_some(0)));
        }
        Ok(match node.view() {
            ExprView::Function { .. } | ExprView::RationalPow { .. } => Some(None),
            ExprView::Pow { exponent, .. } if exponent.is_negative() => Some(None),
            _ => None,
        })
    }

    fn fold(
        &mut self,
        node: &Expr,
        degrees: Vec<Self::Output>,
    ) -> Result<Self::Output, Self::Error> {
        use PolynomialUtilityUnsupported::DegreeOverflow;
        match node.view() {
            ExprView::Rational(value) => Ok((!value.is_zero()).then_some(0)),
            ExprView::Symbol(_) => Ok(Some(1)),
            ExprView::Mul(_) => {
                let mut total = 0u32;
                for d in degrees {
                    let Some(d) = d else {
                        return Ok(None);
                    };
                    total = total.checked_add(d).ok_or(DegreeOverflow)?;
                }
                Ok(Some(total))
            }
            ExprView::Pow { base, exponent } => {
                let power = exponent.to_u32().ok_or(DegreeOverflow)?;
                // Resolve a tie on the base, never by expanding its outer power.
                let degree = if let Some(d) = degrees[0] {
                    d
                } else if let Some(x) = self.variable {
                    match leading_term(base, x) {
                        PolynomialUtilityOutcome::Value(Some((d, _))) => d,
                        PolynomialUtilityOutcome::Unsupported(reason) => return Err(reason),
                        _ => return Ok(None),
                    }
                } else {
                    match expanded_degree(base) {
                        PolynomialUtilityOutcome::Value(Some(d)) => d,
                        PolynomialUtilityOutcome::Unsupported(reason) => return Err(reason),
                        _ => return Ok(None),
                    }
                };
                Ok(Some(degree.checked_mul(power).ok_or(DegreeOverflow)?))
            }
            ExprView::Add(_) => {
                let mut highest = None;
                let mut tied = false;
                for degree in degrees {
                    let Some(next) = degree else {
                        return Ok(None);
                    };
                    if Some(next) >= highest {
                        tied = Some(next) == highest;
                        highest = Some(next);
                    }
                }
                Ok(if tied { None } else { highest })
            }
            _ => Ok(None),
        }
    }
}

fn leading_term(
    expression: &Expr,
    variable: &Symbol,
) -> PolynomialUtilityOutcome<Option<(u32, Expr)>> {
    // Double the prefix only if the leading coefficients cancel. In particular,
    // (x+1)^n - x^n needs just two coefficients, even for large n.
    let mut limit = 0;
    loop {
        match coefficient_window(expression, variable, CoefficientOrder::Descending, limit) {
            PolynomialUtilityOutcome::Value(mut window) => {
                if let Some((offset, coefficient)) = window.terms.pop_first() {
                    return PolynomialUtilityOutcome::Value(Some((
                        window.bound - offset,
                        coefficient,
                    )));
                }
                if limit >= window.bound {
                    return PolynomialUtilityOutcome::Value(None);
                }
                limit = limit.saturating_mul(2).saturating_add(1).min(window.bound);
            }
            PolynomialUtilityOutcome::NotPolynomial => {
                return PolynomialUtilityOutcome::NotPolynomial;
            }
            PolynomialUtilityOutcome::Unsupported(reason) => {
                return PolynomialUtilityOutcome::Unsupported(reason);
            }
        }
    }
}

fn coefficients_up_to(
    expression: &Expr,
    variable: &Symbol,
    maximum_degree: u32,
) -> PolynomialUtilityOutcome<BTreeMap<u32, Expr>> {
    match coefficient_window(
        expression,
        variable,
        CoefficientOrder::Ascending,
        maximum_degree,
    ) {
        PolynomialUtilityOutcome::Value(window) => PolynomialUtilityOutcome::Value(window.terms),
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

fn coefficient_window(
    expression: &Expr,
    variable: &Symbol,
    order: CoefficientOrder,
    limit: u32,
) -> PolynomialUtilityOutcome<CoefficientWindow> {
    let dependent = match dependent_nodes(expression, |node| node.as_symbol() == Some(variable)) {
        Ok(nodes) => nodes,
        Err(reason) => return PolynomialUtilityOutcome::Unsupported(reason.into()),
    };
    let mut ring = WindowRing {
        dependent,
        order,
        limit,
    };
    match ring.lower(expression) {
        Ok(_) if domain_condition_mentions(expression, variable) => {
            PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
            )
        }
        Ok(window) => PolynomialUtilityOutcome::Value(window),
        Err(WindowError::NotPolynomial) => PolynomialUtilityOutcome::NotPolynomial,
        Err(WindowError::Unsupported(reason)) => PolynomialUtilityOutcome::Unsupported(reason),
    }
}

struct WindowRing {
    dependent: HashSet<usize>,
    order: CoefficientOrder,
    limit: u32,
}

enum WindowError {
    NotPolynomial,
    Unsupported(PolynomialUtilityUnsupported),
}

impl From<symrs_core::Cancelled> for WindowError {
    fn from(reason: symrs_core::Cancelled) -> Self {
        Self::Unsupported(reason.into())
    }
}

impl ExprLowerer for WindowRing {
    type Value = CoefficientWindow;
    type Error = WindowError;
    type Power = u32;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, Self::Error> {
        if !self.dependent.contains(&node.value_node_id()) {
            return Ok(Some(CoefficientWindow::constant(node.clone())));
        }
        if node.as_symbol().is_none() {
            return Ok(None);
        }
        let key = match self.order {
            CoefficientOrder::Ascending => 1,
            CoefficientOrder::Descending => 0,
        };
        let mut terms = BTreeMap::new();
        if key <= self.limit {
            terms.insert(key, Expr::integer(1));
        }
        Ok(Some(CoefficientWindow { bound: 1, terms }))
    }

    fn unsupported(&self, _: &Expr) -> Self::Error {
        WindowError::NotPolynomial
    }
    fn overflow(&self, _: &Expr) -> Self::Error {
        WindowError::Unsupported(PolynomialUtilityUnsupported::DegreeOverflow)
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut sum = CoefficientWindow::constant(Expr::integer(0));
        for term in terms {
            symrs_core::check_cancelled()?;
            sum.add(term, self.order, self.limit);
        }
        Ok(sum)
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut product = CoefficientWindow::constant(Expr::integer(1));
        for factor in factors {
            product.bound =
                product
                    .bound
                    .checked_add(factor.bound)
                    .ok_or(WindowError::Unsupported(
                        PolynomialUtilityUnsupported::DegreeOverflow,
                    ))?;
            product.terms = multiply_expression_maps(&product.terms, &factor.terms, self.limit)
                .map_err(WindowError::Unsupported)?;
        }
        Ok(product)
    }

    fn power(
        &mut self,
        base: Self::Value,
        power: u32,
        _: bool,
    ) -> Result<Self::Value, Self::Error> {
        let bound = base
            .bound
            .checked_mul(power)
            .ok_or(WindowError::Unsupported(
                PolynomialUtilityUnsupported::DegreeOverflow,
            ))?;
        let terms = power_expression_map(base.terms, power, self.limit)
            .map_err(WindowError::Unsupported)?;
        Ok(CoefficientWindow { bound, terms })
    }
}

fn power_expression_map(
    base: BTreeMap<u32, Expr>,
    remaining: u32,
    maximum_degree: u32,
) -> Result<BTreeMap<u32, Expr>, PolynomialUtilityUnsupported> {
    // The two endpoint coefficients have no cross terms, so their size can
    // be rejected before constructing any part of a wide coefficient window.
    for (&index, coefficient) in base
        .first_key_value()
        .into_iter()
        .chain(base.last_key_value())
    {
        if index
            .checked_mul(remaining)
            .is_some_and(|i| i <= maximum_degree)
            && oversized_coefficient(coefficient, remaining)
        {
            return Err(PolynomialUtilityUnsupported::ExpansionLimit);
        }
    }
    crate::series::pow_by(
        BTreeMap::from([(0, Expr::integer(1))]),
        base,
        remaining as usize,
        |a, b| multiply_expression_maps(a, b, maximum_degree),
    )
}

fn multiply_expression_maps(
    left: &BTreeMap<u32, Expr>,
    right: &BTreeMap<u32, Expr>,
    maximum_degree: u32,
) -> Result<BTreeMap<u32, Expr>, PolynomialUtilityUnsupported> {
    let mut result = BTreeMap::new();
    let mut work = 0usize;
    for (left_degree, left_coefficient) in left {
        symrs_core::check_cancelled()?;
        let Some(bound) = maximum_degree.checked_sub(*left_degree) else {
            break;
        };
        for (right_degree, right_coefficient) in right.range(..=bound) {
            work += 1;
            if work > 16_777_216 {
                return Err(PolynomialUtilityUnsupported::ExpansionLimit);
            }
            let degree = left_degree + right_degree;
            add_expression_coefficient(
                &mut result,
                degree,
                Expr::mul([left_coefficient.clone(), right_coefficient.clone()]),
            );
        }
    }
    if result.values().any(|c| oversized_coefficient(c, 1)) {
        return Err(PolynomialUtilityUnsupported::ExpansionLimit);
    }
    Ok(result)
}

fn oversized_coefficient(expression: &Expr, power: u32) -> bool {
    // A b-bit integer raised to n has at least n(b-1)+1 bits.
    match expression.view() {
        ExprView::Rational(r) => {
            let bits = r.numer().bits().max(r.denom().bits());
            (bits - 1).saturating_mul(u64::from(power)) >= 16_777_216
        }
        ExprView::Mul(factors) => factors.iter().any(|f| oversized_coefficient(f, power)),
        _ => false,
    }
}

fn add_expression_coefficient(
    coefficients: &mut BTreeMap<u32, Expr>,
    degree: u32,
    coefficient: Expr,
) {
    let combined = match coefficients.remove(&degree) {
        Some(previous) => Expr::add([previous, coefficient]),
        None => coefficient,
    };
    if !is_exact_zero(&combined) {
        coefficients.insert(degree, combined);
    }
}

fn field_coefficients(
    expression: &Expr,
    variable: &Symbol,
    degree: Option<u32>,
) -> Result<PolynomialUtilityOutcome<BTreeMap<u32, RationalFunction>>, PolynomialUtilityError> {
    let Some(degree) = degree else {
        return Ok(PolynomialUtilityOutcome::Value(BTreeMap::new()));
    };
    let coefficients = match coefficients_up_to(expression, variable, degree) {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let mut field = BTreeMap::new();
    for (degree, coefficient) in coefficients {
        symrs_core::check_cancelled()?;
        match RationalFunction::from_expr_algebraic(&coefficient) {
            Ok(value) if !value.is_zero() => {
                field.insert(degree, value);
            }
            Ok(_) => {}
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientDomain,
                ));
            }
            Err(RationalFunctionError::ExponentOverflow)
            | Err(RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow)) => {
                return Ok(PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::DegreeOverflow,
                ));
            }
            Err(error) => return Err(PolynomialUtilityError::RationalFunction(error)),
        }
    }
    Ok(PolynomialUtilityOutcome::Value(field))
}

fn add_field_coefficient(
    coefficients: &mut BTreeMap<u32, RationalFunction>,
    degree: u32,
    value: RationalFunction,
) -> Result<(), PolynomialUtilityError> {
    let combined = match coefficients.remove(&degree) {
        Some(previous) => previous.add(&value)?,
        None => value,
    };
    if !combined.is_zero() {
        coefficients.insert(degree, combined);
    }
    Ok(())
}

fn reconstructs_exactly(
    dividend: &BTreeMap<u32, RationalFunction>,
    divisor: &BTreeMap<u32, RationalFunction>,
    quotient: &BTreeMap<u32, RationalFunction>,
    remainder: &BTreeMap<u32, RationalFunction>,
) -> Result<bool, PolynomialUtilityError> {
    let mut reconstructed = BTreeMap::new();
    for (quotient_degree, quotient_coefficient) in quotient {
        symrs_core::check_cancelled()?;
        for (divisor_degree, divisor_coefficient) in divisor {
            let Some(degree) = quotient_degree.checked_add(*divisor_degree) else {
                return Ok(false);
            };
            let coefficient = quotient_coefficient.mul(divisor_coefficient)?;
            add_field_coefficient(&mut reconstructed, degree, coefficient)?;
        }
    }
    for (degree, coefficient) in remainder {
        add_field_coefficient(&mut reconstructed, *degree, coefficient.clone())?;
    }
    Ok(&reconstructed == dividend)
}

fn field_polynomial_to_expr(
    coefficients: &BTreeMap<u32, RationalFunction>,
    variable: &Symbol,
) -> Result<Expr, PolynomialUtilityError> {
    let variable = Expr::symbol(variable.name());
    let mut terms = Vec::with_capacity(coefficients.len());
    for (degree, coefficient) in coefficients {
        let coefficient = coefficient.to_expr()?;
        if *degree == 0 {
            terms.push(coefficient);
        } else {
            let power = Expr::pow(variable.clone(), BigInt::from(*degree))?;
            terms.push(Expr::mul([coefficient, power]));
        }
    }
    Ok(Expr::add(terms))
}

pub(super) fn domain_condition_mentions(expression: &Expr, variable: &Symbol) -> bool {
    expression
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::NonZero(value) => value.contains_symbol(variable),
            DomainCondition::Predicate { args, .. } => args
                .iter()
                .any(|argument| argument.contains_symbol(variable)),
        })
}

fn is_exact_zero(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(value) => value.is_zero(),
        ExprView::Add(_) | ExprView::Mul(_) | ExprView::Pow { .. } => {
            small_polynomial_cost(expression).is_some()
                && Polynomial::from_expr(&expression.without_conditions())
                    .is_ok_and(|p| p.is_zero())
        }
        _ => false,
    }
}

// Charge at least two per leaf so the bound limits both expanded term count
// and the size of monomial products, including powers of a single term.
fn small_polynomial_cost(expression: &Expr) -> Option<u32> {
    let cost = match expression.view() {
        ExprView::Rational(r) if r.numer().bits().max(r.denom().bits()) <= 256 => 2,
        ExprView::Symbol(_) => 2,
        ExprView::Add(terms) => terms.iter().try_fold(0u32, |sum, term| {
            sum.checked_add(small_polynomial_cost(term)?)
        })?,
        ExprView::Mul(factors) => factors.iter().try_fold(1u32, |product, factor| {
            product.checked_mul(small_polynomial_cost(factor)?)
        })?,
        ExprView::Pow { base, exponent } => {
            small_polynomial_cost(base)?.checked_pow(exponent.to_u32()?)?
        }
        _ => return None,
    };
    (cost <= 256).then_some(cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_expr() -> Expr {
        Expr::symbol("x")
    }

    fn y_expr() -> Expr {
        Expr::symbol("y")
    }

    fn poly_sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::add(terms)
    }

    fn term(coefficient: i64, powers: &[(&str, u32)]) -> Expr {
        if coefficient == 0 {
            return Expr::integer(0);
        }
        let mut factors = vec![Expr::integer(coefficient)];
        for (symbol, degree) in powers {
            if *degree == 0 {
                continue;
            } else if *degree == 1 {
                factors.push(Expr::symbol(symbol));
            } else {
                factors.push(
                    Expr::pow(Expr::symbol(symbol), BigInt::from(*degree))
                        .expect("nonnegative symbol power"),
                );
            }
        }
        Expr::mul(factors)
    }

    fn expected_polynomial(coefficients: &[i64]) -> Polynomial {
        let expression = poly_sum(
            coefficients
                .iter()
                .enumerate()
                .filter(|(_, coefficient)| **coefficient != 0)
                .map(|(degree, coefficient)| term(*coefficient, &[("x", degree as u32)])),
        );
        Polynomial::from_expr(&expression).expect("rational polynomial")
    }

    #[test]
    fn all_variable_and_selected_variable_queries_are_distinct() {
        let x = Symbol::new("x");
        let expression = poly_sum([Expr::apply("Sin", [y_expr()]), x_expr()]);
        assert_eq!(
            polynomial_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Some(1)),
        );
        assert_eq!(
            polynomial_q(&expression),
            PolynomialUtilityOutcome::Value(false),
        );
        assert_eq!(
            polynomial_q_in(&expression, &x),
            PolynomialUtilityOutcome::Value(true),
        );
        assert_eq!(
            polynomial_q_in_degree_at_most(&expression, &x, 0),
            PolynomialUtilityOutcome::Value(false),
        );
        assert_eq!(
            polynomial_q_in(&Expr::apply("Sin", [x_expr()]), &x),
            PolynomialUtilityOutcome::Value(false),
        );
    }

    #[test]
    fn zero_constants_rational_coefficients_and_total_degree_are_exact() {
        let x = Symbol::new("x");
        assert_eq!(
            polynomial_in_all_variables(&Expr::integer(0)),
            PolynomialUtilityOutcome::Value(None),
        );
        assert_eq!(
            polynomial_q_in_degree_at_most(&Expr::integer(0), &x, 0),
            PolynomialUtilityOutcome::Value(true),
        );
        assert_eq!(
            polynomial_in_all_variables(&Expr::rational(1, 3).expect("rational")),
            PolynomialUtilityOutcome::Value(Some(0)),
        );
        let xy = Expr::mul([x_expr(), y_expr()]);
        assert_eq!(
            polynomial_in_all_variables(&poly_sum([xy, Expr::integer(1)])),
            PolynomialUtilityOutcome::Value(Some(2)),
        );
    }

    #[test]
    fn coefficient_extraction_handles_multivariate_rational_and_missing_powers() {
        let x = Symbol::new("x");
        let expression = poly_sum([
            Expr::mul([
                Expr::rational(2, 3).expect("rational coefficient"),
                Expr::pow(x_expr(), 2).expect("square"),
                y_expr(),
            ]),
            Expr::mul([Expr::integer(3), x_expr(), y_expr()]),
            Expr::pow(y_expr(), 2).expect("square"),
        ]);
        assert_eq!(
            coefficient_in_variable(&expression, &x, 2),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::rational(2, 3).expect("rational"),
                y_expr()
            ]),),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &x, 1),
            PolynomialUtilityOutcome::Value(Expr::mul([Expr::integer(3), y_expr()])),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &x, 8),
            PolynomialUtilityOutcome::Value(Expr::integer(0)),
        );
        assert_eq!(
            leading_coefficient_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::rational(2, 3).expect("rational"),
                y_expr()
            ]),),
        );
    }

    #[test]
    fn degree_and_lead_ignore_canceled_high_powers_in_unexpanded_products() {
        let x = Symbol::new("x");
        let difference = poly_sum([
            Expr::mul([
                poly_sum([x_expr(), Expr::integer(1)]),
                poly_sum([x_expr(), Expr::integer(-1)]),
            ]),
            term(-1, &[("x", 2)]),
        ]);
        assert_eq!(
            polynomial_in_variable(&difference, &x),
            PolynomialUtilityOutcome::Value(Some(0))
        );
        assert_eq!(
            polynomial_q_in_degree_at_most(&difference, &x, 0),
            PolynomialUtilityOutcome::Value(true)
        );
        assert_eq!(
            leading_coefficient_in_variable(&difference, &x),
            PolynomialUtilityOutcome::Value(Expr::integer(-1))
        );
        assert_eq!(
            coefficient_in_variable(&difference, &x, 2),
            PolynomialUtilityOutcome::Value(Expr::integer(0))
        );

        let zero = poly_sum([difference.clone(), Expr::integer(1)]);
        assert_eq!(
            polynomial_in_variable(&zero, &x),
            PolynomialUtilityOutcome::Value(None)
        );
        assert_eq!(
            leading_coefficient_in_variable(&zero, &x),
            PolynomialUtilityOutcome::Value(Expr::integer(0))
        );
        assert_eq!(
            polynomial_quotient_remainder(&x_expr(), &zero, &x),
            Err(PolynomialUtilityError::DivisionByZero)
        );

        let coefficient = Expr::apply("Sin", [y_expr()]);
        let nested = Expr::mul([
            coefficient.clone(),
            x_expr(),
            Expr::pow(difference, 2).unwrap(),
        ]);
        assert_eq!(
            polynomial_in_variable(&nested, &x),
            PolynomialUtilityOutcome::Value(Some(1))
        );
        assert_eq!(
            leading_coefficient_in_variable(&nested, &x),
            PolynomialUtilityOutcome::Value(coefficient)
        );
    }

    #[test]
    fn degree_queries_do_not_materialize_huge_numeric_powers() {
        let x = Symbol::new("x");
        let n = 1u32 << 30;
        let base = poly_sum([term(2, &[("x", 1)]), Expr::integer(1)]);
        let power = Expr::pow(base, n).unwrap();
        assert_eq!(
            polynomial_in_variable(&power, &x),
            PolynomialUtilityOutcome::Value(Some(n))
        );
        assert_eq!(
            polynomial_in_all_variables(&power),
            PolynomialUtilityOutcome::Value(Some(n))
        );
        let nested = poly_sum([Expr::mul([x_expr(), power]), Expr::apply("Sin", [y_expr()])]);
        assert_eq!(
            polynomial_q_in_degree_at_most(&nested, &x, n),
            PolynomialUtilityOutcome::Value(false)
        );
        let guarded = nested.with_domain_condition(DomainCondition::NonZero(x_expr()));
        assert_eq!(
            polynomial_in_variable(&guarded, &x),
            PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
            )
        );
    }

    #[test]
    fn large_power_fallbacks_reject_oversized_coefficients_and_degree_overflow() {
        use PolynomialUtilityOutcome::Unsupported;
        use PolynomialUtilityUnsupported::{DegreeOverflow, ExpansionLimit};

        let x = Symbol::new("x");
        let power = |degree, constant| {
            let base = poly_sum([term(2, &[("x", degree)]), Expr::integer(constant)]);
            Expr::pow(base, 1u32 << 30).unwrap()
        };
        let first = power(1, 1);
        assert_eq!(
            leading_coefficient_in_variable(&first, &x),
            Unsupported(ExpansionLimit)
        );
        assert_eq!(
            coefficient_in_variable(&first, &x, 1u32 << 30),
            Unsupported(ExpansionLimit)
        );
        let tied = poly_sum([first, Expr::mul([Expr::integer(-1), power(1, 3)])]);
        assert_eq!(
            polynomial_in_variable(&tied, &x),
            Unsupported(ExpansionLimit)
        );
        assert_eq!(
            polynomial_in_all_variables(&tied),
            Unsupported(ExpansionLimit)
        );
        let overflow = power(5, 1);
        assert_eq!(
            polynomial_in_variable(&overflow, &x),
            Unsupported(DegreeOverflow)
        );
        assert_eq!(
            polynomial_in_all_variables(&overflow),
            Unsupported(DegreeOverflow)
        );
    }

    #[test]
    fn symbolic_zero_check_does_not_expand_large_coefficients() {
        let coefficient = Expr::pow(poly_sum([y_expr(), Expr::integer(1)]), 1u32 << 30).unwrap();
        let expression = Expr::mul([coefficient.clone(), x_expr()]);
        assert_eq!(
            leading_coefficient_in_variable(&expression, &Symbol::new("x")),
            PolynomialUtilityOutcome::Value(coefficient)
        );
    }

    #[test]
    fn small_polynomial_identities_cancel_symbolic_leading_coefficients() {
        let x = Symbol::new("x");
        let zero = poly_sum([
            Expr::mul([
                poly_sum([y_expr(), Expr::integer(1)]),
                poly_sum([y_expr(), Expr::integer(-1)]),
            ]),
            term(-1, &[("y", 2)]),
            Expr::integer(1),
        ]);
        let expression = poly_sum([Expr::mul([zero, term(1, &[("x", 2)])]), x_expr()]);
        assert_eq!(
            polynomial_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Some(1))
        );
        assert_eq!(
            leading_coefficient_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::integer(1))
        );
        assert_eq!(
            coefficient_in_variable(&expression, &x, 2),
            PolynomialUtilityOutcome::Value(Expr::integer(0))
        );
    }

    #[test]
    fn high_degree_cancellation_only_needs_a_short_leading_prefix() {
        let x = Symbol::new("x");
        let expression = poly_sum([
            Expr::pow(poly_sum([x_expr(), Expr::integer(1)]), 1_000_000).unwrap(),
            term(-1, &[("x", 1_000_000)]),
        ]);
        assert_eq!(
            polynomial_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Some(999_999))
        );
        assert_eq!(
            leading_coefficient_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::integer(1_000_000))
        );
    }

    #[test]
    fn coefficient_extraction_is_truncated_for_large_powers() {
        let expression = Expr::pow(
            Expr::add([x_expr(), Expr::integer(1)]),
            BigInt::from(1_000_000),
        )
        .expect("positive power");
        assert_eq!(
            coefficient_in_variable(&expression, &Symbol::new("x"), 0),
            PolynomialUtilityOutcome::Value(Expr::integer(1)),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &Symbol::new("x"), 1),
            PolynomialUtilityOutcome::Value(Expr::integer(1_000_000)),
        );
    }

    #[test]
    fn rubi_coefficient_helper_extracts_symbolic_coefficient() {
        // Rubi's Coeff[expr_,form_] definition is cited at
        // IntegrationUtilityFunctions.m:1246 in the local inventory.
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let expression = Expr::pow(Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]), 3)
            .expect("positive power");
        assert_eq!(
            coefficient_of_form(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::integer(3),
                Expr::pow(a, 2).expect("square"),
                b,
            ])),
        );
        assert_eq!(
            coefficient_of_form(&expression, &Expr::apply("Sin", [x])),
            PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientForm,),
        );
    }

    #[test]
    fn nonpolynomial_and_selected_variable_domain_conditions_are_explicit() {
        let x = Symbol::new("x");
        let inverse = Expr::pow(x_expr(), -1).expect("symbolic inverse");
        assert_eq!(
            polynomial_in_variable(&inverse, &x),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        assert_eq!(
            coefficient_in_variable(&inverse, &x, 0),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        let guarded_constant = Expr::mul([x_expr(), inverse.clone()]);
        assert_eq!(
            polynomial_in_variable(&guarded_constant, &x),
            PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
            ),
        );
    }

    #[test]
    fn exact_univariate_division_reconstructs_and_bounds_remainder() {
        let x = Symbol::new("x");
        let dividend = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
        let divisor = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
        else {
            panic!("expected complete polynomial division");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("Q[x] quotient"),
            expected_polynomial(&[0, 1]),
        );
        assert_eq!(
            Polynomial::from_expr(division.remainder()).expect("Q[x] remainder"),
            expected_polynomial(&[3, 1]),
        );
        assert_eq!(
            polynomial_in_variable(division.remainder(), &x),
            PolynomialUtilityOutcome::Value(Some(1)),
        );
        let q = Polynomial::from_expr(division.quotient()).expect("quotient polynomial");
        let g = Polynomial::from_expr(&divisor).expect("divisor polynomial");
        let r = Polynomial::from_expr(division.remainder()).expect("remainder polynomial");
        let f = Polynomial::from_expr(&dividend).expect("dividend polynomial");
        assert_eq!(q.mul(&g).expect("product") + r, f);
        assert_eq!(
            polynomial_quotient(&dividend, &divisor, &x).expect("quotient operation"),
            PolynomialUtilityOutcome::Value(division.quotient().clone()),
        );
        assert_eq!(
            polynomial_remainder(&dividend, &divisor, &x).expect("remainder operation"),
            PolynomialUtilityOutcome::Value(division.remainder().clone()),
        );
    }

    #[test]
    fn zero_and_constant_division_have_exact_remainders() {
        let x = Symbol::new("x");
        let zero_division = polynomial_quotient_remainder(&Expr::integer(0), &Expr::integer(2), &x)
            .expect("zero dividend division");
        let PolynomialUtilityOutcome::Value(zero_division) = zero_division else {
            panic!("expected zero polynomial division");
        };
        assert_eq!(zero_division.quotient(), &Expr::integer(0));
        assert_eq!(zero_division.remainder(), &Expr::integer(0));

        let dividend = Expr::add([x_expr(), Expr::integer(1)]);
        let division = polynomial_quotient_remainder(&dividend, &Expr::integer(2), &x)
            .expect("constant divisor division");
        let PolynomialUtilityOutcome::Value(division) = division else {
            panic!("expected constant divisor division");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("rational quotient"),
            Polynomial::from_expr(&Expr::add([
                Expr::mul([Expr::rational(1, 2).expect("half"), x_expr()]),
                Expr::rational(1, 2).expect("half"),
            ]))
            .expect("expected rational quotient"),
        );
        assert_eq!(division.remainder(), &Expr::integer(0));
    }

    #[test]
    fn multivariate_division_uses_rational_function_coefficients_and_guards() {
        let x = Symbol::new("x");
        let dividend = poly_sum([
            term(1, &[("x", 2)]),
            term(1, &[("x", 1), ("y", 1)]),
            Expr::integer(1),
        ]);
        let divisor = poly_sum([term(1, &[("x", 1), ("y", 1)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
        else {
            panic!("expected rational-function coefficient division");
        };
        let quotient = RationalFunction::from_expr_algebraic(division.quotient())
            .expect("rational-function quotient");
        let remainder = RationalFunction::from_expr_algebraic(division.remainder())
            .expect("rational-function remainder");
        let expected_q = RationalFunction::from_expr_algebraic(&poly_sum([
            Expr::mul([Expr::pow(y_expr(), -1).expect("inverse y"), x_expr()]),
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(y_expr(), -2).expect("inverse square"),
            ]),
        ]))
        .expect("expected quotient");
        let expected_r = RationalFunction::from_expr_algebraic(
            &Expr::pow(y_expr(), -2).expect("inverse square"),
        )
        .expect("expected remainder");
        assert_eq!(quotient, expected_q);
        assert_eq!(remainder, expected_r);
        assert!(division.quotient().domain_conditions().iter().any(
            |condition| matches!(condition, DomainCondition::NonZero(value) if value == &y_expr())
        ));
        let quotient_times_divisor = quotient
            .mul(&RationalFunction::from_expr_algebraic(&divisor).expect("divisor field value"))
            .expect("multiply");
        assert_eq!(
            quotient_times_divisor
                .add(&remainder)
                .expect("add remainder"),
            RationalFunction::from_expr_algebraic(&dividend).expect("dividend field value"),
        );
        assert_eq!(
            polynomial_in_variable(division.remainder(), &x),
            PolynomialUtilityOutcome::Value(Some(0)),
        );
    }

    #[test]
    fn division_rejects_zero_divisors_nonpolynomials_and_other_coefficient_fields() {
        let x = Symbol::new("x");
        assert_eq!(
            polynomial_quotient_remainder(&x_expr(), &Expr::integer(0), &x),
            Err(PolynomialUtilityError::DivisionByZero),
        );
        assert_eq!(
            polynomial_quotient_remainder(
                &Expr::pow(x_expr(), -1).expect("inverse"),
                &Expr::integer(1),
                &x,
            )
            .expect("non-polynomial outcome"),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        let function_coefficient = Expr::mul([Expr::apply("Sin", [y_expr()]), x_expr()]);
        assert_eq!(
            polynomial_quotient_remainder(
                &function_coefficient,
                &Expr::add([x_expr(), Expr::integer(1)]),
                &x,
            )
            .expect("unsupported coefficient outcome"),
            PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientDomain,),
        );
    }

    #[test]
    fn rubi_polyq_and_binomial_quotient_remainder_cases_evaluate_exactly() {
        // The Rubi inventory cites PolyQ[P,x] in P(x)^p.m:13 and the
        // quotient/remainder form in 1.1.3.7 P(x) (a+b x^n)^p.m:13.
        // Instantiate P=x^3+2x+3, a=b=1, and n=2 (so the scale is 1).
        let x = Symbol::new("x");
        let polynomial = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
        assert_eq!(
            polynomial_q_in(&polynomial, &x),
            PolynomialUtilityOutcome::Value(true),
        );
        let binomial = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&polynomial, &binomial, &x).expect("Rubi division")
        else {
            panic!("expected Rubi polynomial quotient and remainder");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("Rubi quotient"),
            expected_polynomial(&[0, 1]),
        );
        assert_eq!(
            Polynomial::from_expr(division.remainder()).expect("Rubi remainder"),
            expected_polynomial(&[3, 1]),
        );
        assert_eq!(
            polynomial_quotient(&polynomial, &binomial, &x).expect("Rubi quotient API"),
            PolynomialUtilityOutcome::Value(division.quotient().clone()),
        );
        assert_eq!(
            polynomial_remainder(&polynomial, &binomial, &x).expect("Rubi remainder API"),
            PolynomialUtilityOutcome::Value(division.remainder().clone()),
        );

        // The quadratic-rule inventory also cites PolynomialRemainder[Px,x,x].
        assert_eq!(
            polynomial_remainder(&polynomial, &x_expr(), &x).expect("remainder by x"),
            PolynomialUtilityOutcome::Value(Expr::integer(3)),
        );
    }
}
