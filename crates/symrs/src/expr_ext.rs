//! Fluent mathematical operations on the core expression type.

use std::{borrow::Borrow, collections::HashMap};

use num_rational::BigRational;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial,
};
use symrs_algebra::{
    FactorizationError, FactorizationOutcome, FactorizationResourceLimit, Polynomial,
    PolynomialError, factor_univariate_polynomial,
};
use symrs_core::{Expr, ExprError, IntoSymbol, expand, substitute};
use thiserror::Error;

use crate::math::{
    DifferentiationError, ElementarySimplifyError, GeneralLimitOutcome, LimitError, LimitLimits,
    LimitTarget, NativeIntegrationFailure, OptimizationError, OptimizedProgram, SeriesError,
    TaylorSeries, differentiate, integrate_native, limit_at,
    optimize_for_evaluation_with_variables, simplify_elementary, taylor_series_with_center,
};
use crate::simplification::simplify_full;

/// Why a rational polynomial expression could not be factored.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FactorExprError {
    /// The expression could not be converted to a rational polynomial.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The univariate factorization failed an exact arithmetic check.
    #[error(transparent)]
    Univariate(#[from] FactorizationError),
    /// The multivariate factorization failed an exact arithmetic check.
    #[error(transparent)]
    Multivariate(#[from] MultivariateFactorizationError),
    /// The univariate factorization exhausted its default work budget.
    #[error("univariate factorization exceeded the {0:?} limit")]
    UnivariateResource(FactorizationResourceLimit),
    /// The multivariate factorization exhausted its default work budget.
    #[error("multivariate factorization exceeded the {0:?} limit")]
    MultivariateResource(MultivariateFactorizationResourceLimit),
}

/// Why the formal Taylor expansion at a requested point failed.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SeriesAtPointError {
    /// The point must be an unguarded exact rational number.
    #[error("Taylor expansion center must be an unguarded exact rational number")]
    InvalidCenter,
    /// The formal Taylor engine cannot compute the requested exact coefficients.
    #[error(transparent)]
    Series(#[from] SeriesError),
}

/// Mathematical operations available as methods on [`Expr`].
pub trait ExprExt {
    /// Differentiates exactly with respect to a symbol or its name.
    fn diff(&self, variable: impl IntoSymbol) -> Result<Expr, DifferentiationError>;

    /// Distributes products and positive integer powers, preserving definedness.
    fn expand(&self) -> Result<Expr, ExprError>;

    /// Factors a rational polynomial over ℚ with default limits, retaining domain guards.
    /// Zero and constants are returned as expressions; incomplete factorizations are errors.
    fn factor(&self) -> Result<Expr, FactorExprError>;

    /// Applies bounded exact elementary rewrite rules to a fixed point.
    fn simplify(&self) -> Result<Expr, ElementarySimplifyError>;

    /// Applies bounded, cost-guided simplification without extra assumptions.
    #[must_use]
    fn simplify_full(&self) -> Expr;

    /// Replaces subexpressions simultaneously, including in domain conditions.
    fn substitute(&self, replacements: &HashMap<Expr, Expr>) -> Result<Expr, ExprError>;

    /// Replaces subexpressions simultaneously from `(old, new)` pairs, including in domain conditions.
    ///
    /// Expressions can be owned or borrowed; integer values are converted exactly.
    /// If a key occurs more than once, its last replacement wins.
    fn subs<I, K, V>(&self, replacements: I) -> Result<Expr, ExprError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<Expr>,
        V: Into<Expr>;

    /// Computes a real limit at a rational point or infinity with default limits.
    fn limit(
        &self,
        variable: impl IntoSymbol,
        target: LimitTarget,
    ) -> Result<GeneralLimitOutcome, LimitError>;

    /// Computes a formal Taylor series through `order` at an exact rational point.
    ///
    /// The same grammar and bounds as [`crate::taylor_series`] apply in the local
    /// coordinate `x - point`. The result has rational coefficients; compositions
    /// requiring non-rational coefficients are rejected.
    fn series(
        &self,
        variable: impl IntoSymbol,
        point: impl Borrow<Expr>,
        order: usize,
    ) -> Result<TaylorSeries, SeriesAtPointError>;

    /// Computes a guarded antiderivative with the bounded native and rational backends.
    fn integrate(&self, variable: impl IntoSymbol) -> Result<Expr, NativeIntegrationFailure>;

    /// Compiles an optimized binary64 program with the given positional variables.
    ///
    /// Domain conditions and unsupported operations produce a compilation error.
    fn compile<I, S>(&self, variables: I) -> Result<OptimizedProgram, OptimizationError>
    where
        I: IntoIterator<Item = S>,
        S: IntoSymbol;
}

/// Differentiates exactly with respect to a symbol or its name.
///
/// See [`differentiate`] for supported operations and domain conditions.
pub fn diff(expression: &Expr, variable: impl IntoSymbol) -> Result<Expr, DifferentiationError> {
    differentiate(expression, &variable.into_symbol())
}

/// Compiles an optimized binary64 program in the supplied positional variable order.
///
/// See [`optimize_for_evaluation_with_variables`] for compilation errors.
pub fn compile<I, S>(expression: &Expr, variables: I) -> Result<OptimizedProgram, OptimizationError>
where
    I: IntoIterator<Item = S>,
    S: IntoSymbol,
{
    let variables: Vec<_> = variables.into_iter().map(IntoSymbol::into_symbol).collect();
    optimize_for_evaluation_with_variables(expression, &variables)
}

impl ExprExt for Expr {
    fn diff(&self, variable: impl IntoSymbol) -> Result<Expr, DifferentiationError> {
        diff(self, variable)
    }

    fn expand(&self) -> Result<Expr, ExprError> {
        expand(self)
    }

    fn factor(&self) -> Result<Expr, FactorExprError> {
        let polynomial = Polynomial::from_expr(&self.without_conditions())?;
        let factored = factor_polynomial(&polynomial)?;
        Ok(factored.with_conditions(self.domain_conditions().iter().cloned()))
    }

    fn simplify(&self) -> Result<Expr, ElementarySimplifyError> {
        simplify_elementary(self)
    }

    fn simplify_full(&self) -> Expr {
        simplify_full(self, None)
    }

    fn substitute(&self, replacements: &HashMap<Expr, Expr>) -> Result<Expr, ExprError> {
        substitute(self, replacements)
    }

    fn subs<I, K, V>(&self, replacements: I) -> Result<Expr, ExprError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<Expr>,
        V: Into<Expr>,
    {
        let replacements = replacements
            .into_iter()
            .map(|(old, new)| (old.into(), new.into()));
        self.substitute(&replacements.collect())
    }

    fn limit(
        &self,
        variable: impl IntoSymbol,
        target: LimitTarget,
    ) -> Result<GeneralLimitOutcome, LimitError> {
        limit_at(
            self,
            &variable.into_symbol(),
            target,
            LimitLimits::default(),
        )
    }

    fn series(
        &self,
        variable: impl IntoSymbol,
        point: impl Borrow<Expr>,
        order: usize,
    ) -> Result<TaylorSeries, SeriesAtPointError> {
        let point = point.borrow();
        let center = point
            .as_rational()
            .filter(|_| point.domain_conditions().is_empty())
            .ok_or(SeriesAtPointError::InvalidCenter)?;
        Ok(taylor_series_with_center(
            self,
            &variable.into_symbol(),
            center.clone(),
            order,
        )?)
    }

    fn integrate(&self, variable: impl IntoSymbol) -> Result<Expr, NativeIntegrationFailure> {
        Ok(integrate_native(self, &variable.into_symbol())
            .into_outcome()?
            .into_expression())
    }

    fn compile<I, S>(&self, variables: I) -> Result<OptimizedProgram, OptimizationError>
    where
        I: IntoIterator<Item = S>,
        S: IntoSymbol,
    {
        compile(self, variables)
    }
}

fn factor_polynomial(polynomial: &Polynomial) -> Result<Expr, FactorExprError> {
    match factor_univariate_polynomial(polynomial)? {
        FactorizationOutcome::Complete(result) => Ok(factor_product(
            result.unit(),
            result
                .factors()
                .iter()
                .map(|factor| (factor.polynomial(), factor.multiplicity())),
        )),
        FactorizationOutcome::Zero => Ok(Expr::integer(0)),
        FactorizationOutcome::ResourceExhausted(limit) => {
            Err(FactorExprError::UnivariateResource(limit))
        }
        FactorizationOutcome::Unsupported(_) => match factor_multivariate_polynomial(polynomial)? {
            MultivariateFactorizationOutcome::Complete(result) => Ok(factor_product(
                result.unit(),
                result
                    .factors()
                    .iter()
                    .map(|factor| (factor.polynomial(), factor.multiplicity())),
            )),
            MultivariateFactorizationOutcome::Zero => Ok(Expr::integer(0)),
            MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
                Err(FactorExprError::MultivariateResource(limit))
            }
        },
    }
}

fn factor_product<'a>(
    unit: &BigRational,
    factors: impl Iterator<Item = (&'a Polynomial, u32)>,
) -> Expr {
    let powers = factors.map(|(factor, multiplicity)| {
        Expr::pow(factor.to_expr(), multiplicity).expect("factor multiplicities are positive")
    });
    Expr::mul(std::iter::once(Expr::from_normalized_rational(unit.clone())).chain(powers))
}
