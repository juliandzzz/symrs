//! Exact definite integrals and bounded one-sided Laplace transforms.
//!
//! Definite integration uses exact antiderivative certificates and proves the
//! rational denominator is root-free on the closed rational interval before
//! applying the fundamental theorem of calculus. The transform API supports
//! finite sums of rational polynomials times exp(rate*t), with its convergence
//! half-plane carried as an expression guard.

use num_rational::BigRational;
use thiserror::Error;

use crate::math::{
    AssumptionError, ElementarySimplifyError, IntegrationError, IntegrationReductionLimits,
    IntegrationReductionResource, LimitError, RealAlgebraicError, RealAlgebraicLimits,
};
use crate::{DomainCondition, Expr, ExprError, Polynomial, Symbol};

mod bounds;
mod domain;
mod evaluation;
mod integral;
mod inverse_laplace;
mod laplace;
mod primitive;
mod work;

pub use self::bounds::definite_integral_with_bounds;

use self::integral::definite_integral_inner;
use self::inverse_laplace::inverse_laplace_inner;
use self::laplace::laplace_transform_inner;
use self::work::{ComputationFailure, WorkMeter};

/// An exact real endpoint or a signed infinity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DefiniteIntegralBound<'a> {
    /// A finite endpoint independent of the integration variable.
    Finite(&'a Expr),
    /// Negative real infinity.
    NegativeInfinity,
    /// Positive real infinity.
    PositiveInfinity,
}

/// Failure to establish an exact finite value on the requested interval.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DefiniteIntegralError {
    /// The integral is proved divergent.
    #[error(transparent)]
    Divergent(#[from] DefiniteIntegralDivergence),
    /// The interval, primitive, domain, or limit is outside the supported class.
    #[error(transparent)]
    Unsupported(#[from] DefiniteIntegralUnsupported),
    /// An exact computation exhausted its finite budget.
    #[error(transparent)]
    ResourceLimit(#[from] DefiniteIntegralResourceLimit),
    /// The domain guards and supplied assumptions could not be combined.
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    /// Exact endpoint substitution failed.
    #[error(transparent)]
    EndpointEvaluation(#[from] ExprError),
    /// The exact limit engine could not perform the coordinate change.
    #[error(transparent)]
    Limit(#[from] LimitError),
    /// Exact endpoint simplification failed.
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
}

/// Predicate meaning Re(s) is strictly greater than the supplied rational rate.
pub const LAPLACE_CONVERGENCE_DOMAIN_PREDICATE: &str = "symrs::math::laplace_re_part_greater_than";
/// Predicate meaning the one-sided inverse Laplace result is used for t >= 0.
pub const LAPLACE_TIME_DOMAIN_PREDICATE: &str = "symrs::math::laplace_time_nonnegative";

/// Finite bounds for antiderivative checking, exact evaluation, and pole isolation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DefiniteIntegralLimits {
    /// Existing native and rational antiderivative bounds, including input nodes/work.
    pub integration: IntegrationReductionLimits,
    /// Exact Sturm-root isolation and algebraic comparison bounds.
    pub real_algebraic: RealAlgebraicLimits,
}

/// Why an exact finite result could not be established inside the supported class.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum DefiniteIntegralUnsupported {
    /// The lower endpoint is not strictly less than the upper endpoint.
    #[error("definite integration requires a strictly increasing interval")]
    InvalidInterval,
    /// The integrand contains a symbol other than the requested variable.
    #[error("definite integration supports one variable at a time")]
    OtherVariables,
    /// No exact antiderivative strategy in this module handles the integrand.
    #[error("integrand is outside the supported definite-integration class")]
    Integrand,
    /// The rational denominator is not handled by the existing backend or arctangent family.
    #[error("rational denominator is outside the supported integration families")]
    RationalDenominator,
    /// A domain predicate could not be proved throughout the closed interval.
    #[error("integrand domain condition is not certified on the interval")]
    UncertifiedDomain,
    /// The antiderivative contains a value that this exact endpoint evaluator cannot represent.
    #[error("antiderivative endpoint value is outside the exact evaluator")]
    EndpointValue,
    /// An endpoint is not a supported real expression.
    #[error("definite integration requires exact real bounds")]
    Bounds,
    /// A finite endpoint depends on the variable being integrated.
    #[error("definite integration bounds must not depend on the integration variable")]
    VariableInBound,
    /// The antiderivative limit could not be established.
    #[error("antiderivative limit at the {endpoint} endpoint could not be established")]
    EndpointLimit { endpoint: DefiniteIntegralEndpoint },
    /// An exact derivative or transform round-trip check failed.
    #[error("exact integration certificate did not match the source")]
    CertificateMismatch,
    /// The requested expression is not a polynomial-times-exponential Laplace input.
    #[error("Laplace input must be a finite sum of rational polynomials times exp(rate*t)")]
    LaplaceInput,
    /// The requested inverse is outside the exact one-pole image supported here.
    #[error("inverse Laplace input is outside the certifiable one-pole image")]
    InverseLaplaceInput,
    /// Time and frequency variables must be distinct symbols.
    #[error("Laplace time and frequency variables must be distinct")]
    LaplaceVariables,
}

/// Resource-limit provenance for a definite integral or Laplace operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum DefiniteIntegralResourceLimit {
    /// The input or generated expression exceeded the configured node bound.
    #[error("expression node limit {limit}")]
    ExpressionNodes { limit: usize },
    /// The expression exceeded the configured depth bound.
    #[error("expression depth limit {limit}")]
    ExpressionDepth { limit: usize },
    /// Module-level exact evaluation or checking exhausted its work budget.
    #[error("exact evaluation work limit {limit}")]
    Work { limit: usize },
    /// A delegated rational integration resource limit was reached.
    #[error(transparent)]
    RationalIntegration(IntegrationError),
    /// The exact limit engine exhausted its work budget.
    #[error("antiderivative limit work exhausted at the {endpoint} endpoint")]
    EndpointLimit { endpoint: DefiniteIntegralEndpoint },
    /// A real-root isolation or algebraic-comparison resource limit was reached.
    #[error(transparent)]
    RealAlgebraic(RealAlgebraicError),
    /// A native integration resource limit was reached.
    #[error("native integration resource limit {0}")]
    IntegrationReduction(IntegrationReductionResource),
}

/// Why a finite integral does not exist.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DefiniteIntegralDivergence {
    /// A non-removable rational pole lies strictly inside the interval.
    #[error("rational integrand has an interior pole")]
    InteriorPole,
    /// A non-removable rational pole occurs at one endpoint.
    #[error("rational integrand has a pole at the {endpoint} endpoint")]
    EndpointBlowup { endpoint: DefiniteIntegralEndpoint },
    /// The exact antiderivative has no finite limit at an infinite endpoint.
    #[error("definite integral diverges at the {endpoint} infinite endpoint")]
    InfiniteEndpoint { endpoint: DefiniteIntegralEndpoint },
}

/// Endpoint of the integration interval.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DefiniteIntegralEndpoint {
    /// Lower endpoint.
    #[error("lower")]
    Lower,
    /// Upper endpoint.
    #[error("upper")]
    Upper,
}

/// Exact antiderivative route used by the certificate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DefiniteIntegralMethod {
    /// Existing exact rational-function integration and derivative certificate.
    RationalBackend,
    /// Existing checked native antiderivative and reduction evidence.
    NativeAntiderivative,
    /// The checked derivative identity for 1/(1+x^2) = D(ArcTan(x)).
    ArctangentFamily,
}

/// Auditable data showing the antiderivative, endpoints, and guards checked by the FTC.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DefiniteIntegralCertificate {
    antiderivative: Expr,
    lower: BigRational,
    upper: BigRational,
    method: DefiniteIntegralMethod,
    validity_conditions: Vec<DomainCondition>,
}

impl DefiniteIntegralCertificate {
    /// Exact antiderivative whose derivative was checked against the integrand.
    pub fn antiderivative(&self) -> &Expr {
        &self.antiderivative
    }

    /// Lower endpoint used in the exact endpoint evaluation.
    pub fn lower(&self) -> &BigRational {
        &self.lower
    }

    /// Upper endpoint used in the exact endpoint evaluation.
    pub fn upper(&self) -> &BigRational {
        &self.upper
    }

    /// Exact integration route whose derivative check succeeded.
    pub fn method(&self) -> DefiniteIntegralMethod {
        self.method
    }

    /// Domain conditions proved on the closed interval before using the FTC.
    pub fn validity_conditions(&self) -> &[DomainCondition] {
        &self.validity_conditions
    }
}

/// An exact finite definite-integral value together with its FTC certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteDefiniteIntegral {
    value: Expr,
    certificate: DefiniteIntegralCertificate,
}

impl FiniteDefiniteIntegral {
    /// Exact endpoint difference F(upper)-F(lower).
    pub fn value(&self) -> &Expr {
        &self.value
    }

    /// Exact antiderivative, interval, route, and verified domain guards.
    pub fn certificate(&self) -> &DefiniteIntegralCertificate {
        &self.certificate
    }
}

/// Typed outcome of proper definite integration on a finite rational interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DefiniteIntegralOutcome {
    /// Exact finite result with an auditable antiderivative certificate.
    Finite(FiniteDefiniteIntegral),
    /// A real rational pole prevents a proper finite integral.
    Divergent(DefiniteIntegralDivergence),
    /// The requested class or domain could not be certified exactly.
    Unsupported(DefiniteIntegralUnsupported),
    /// A configured finite work bound was exhausted.
    ResourceLimit(DefiniteIntegralResourceLimit),
}

/// Forward or inverse direction recorded by a Laplace certificate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaplaceTransformDirection {
    /// Forward one-sided transform from time to frequency.
    Forward,
    /// Inverse of a constant numerator over one repeated linear pole.
    InverseOnePole,
}

/// One polynomial-times-exponential term certified by a Laplace transform.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaplaceTermCertificate {
    polynomial: Polynomial,
    rate: BigRational,
}

impl LaplaceTermCertificate {
    /// Rational-coefficient polynomial in the time variable.
    pub fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Rational exponential rate a in exp(a*t).
    pub fn rate(&self) -> &BigRational {
        &self.rate
    }
}

/// Exact class, direction, and convergence/time guard used by a transform result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaplaceTransformCertificate {
    direction: LaplaceTransformDirection,
    terms: Vec<LaplaceTermCertificate>,
    domain_condition: Option<DomainCondition>,
}

impl LaplaceTransformCertificate {
    /// Forward or inverse direction.
    pub fn direction(&self) -> LaplaceTransformDirection {
        self.direction
    }

    /// Polynomial/exponential terms represented by the exact formula.
    pub fn terms(&self) -> &[LaplaceTermCertificate] {
        &self.terms
    }

    /// Explicit convergence half-plane or one-sided time-domain condition.
    pub fn domain_condition(&self) -> Option<&DomainCondition> {
        self.domain_condition.as_ref()
    }
}

/// Exact Laplace expression together with its convergence or time-domain guard.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaplaceTransformValue {
    expression: Expr,
    certificate: LaplaceTransformCertificate,
}

impl LaplaceTransformValue {
    /// Exact transformed expression. Forward results carry Re(s)>a in its guards.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Exact family and convergence guard used to construct this result.
    pub fn certificate(&self) -> &LaplaceTransformCertificate {
        &self.certificate
    }
}

/// Typed outcome of the bounded one-sided Laplace transform and inverse slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LaplaceTransformOutcome {
    /// Exact formula with an explicit domain condition and transformation certificate.
    Exact(LaplaceTransformValue),
    /// The expression or inverse shape is outside the certified family.
    Unsupported(DefiniteIntegralUnsupported),
    /// A configured finite work bound was exhausted.
    ResourceLimit(DefiniteIntegralResourceLimit),
}

/// Integrates an expression exactly over a strictly increasing finite rational interval.
pub fn definite_integral(
    integrand: &Expr,
    variable: &Symbol,
    lower: BigRational,
    upper: BigRational,
) -> DefiniteIntegralOutcome {
    definite_integral_with_limits(
        integrand,
        variable,
        lower,
        upper,
        DefiniteIntegralLimits::default(),
    )
}

/// Limit-aware exact definite integration.
pub fn definite_integral_with_limits(
    integrand: &Expr,
    variable: &Symbol,
    lower: BigRational,
    upper: BigRational,
    limits: DefiniteIntegralLimits,
) -> DefiniteIntegralOutcome {
    match definite_integral_inner(integrand, variable, &lower, &upper, limits) {
        Ok(finite) => DefiniteIntegralOutcome::Finite(finite),
        Err(ComputationFailure::Divergent(reason)) => DefiniteIntegralOutcome::Divergent(reason),
        Err(ComputationFailure::Unsupported(reason)) => {
            DefiniteIntegralOutcome::Unsupported(reason)
        }
        Err(ComputationFailure::ResourceLimit(resource)) => {
            DefiniteIntegralOutcome::ResourceLimit(resource)
        }
    }
}

/// Computes the one-sided Laplace transform of a finite sum of rational p(t)exp(a*t) terms.
pub fn laplace_transform(
    integrand: &Expr,
    time: &Symbol,
    frequency: &Symbol,
) -> LaplaceTransformOutcome {
    laplace_transform_with_limits(
        integrand,
        time,
        frequency,
        DefiniteIntegralLimits::default(),
    )
}

/// Limit-aware one-sided Laplace transform. The result always carries Re(s)>max(a).
pub fn laplace_transform_with_limits(
    integrand: &Expr,
    time: &Symbol,
    frequency: &Symbol,
    limits: DefiniteIntegralLimits,
) -> LaplaceTransformOutcome {
    if time == frequency {
        return LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::LaplaceVariables);
    }
    let mut meter = WorkMeter::new(limits.integration.max_work);
    match laplace_transform_inner(integrand, time, frequency, limits, &mut meter) {
        Ok(value) => LaplaceTransformOutcome::Exact(value),
        Err(ComputationFailure::Unsupported(reason)) => {
            LaplaceTransformOutcome::Unsupported(reason)
        }
        Err(ComputationFailure::ResourceLimit(resource)) => {
            LaplaceTransformOutcome::ResourceLimit(resource)
        }
        Err(ComputationFailure::Divergent(_)) => {
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::LaplaceInput)
        }
    }
}

/// Inverts only c/(s-a)^n, a shape whose forward transform is checked symbolically.
pub fn inverse_laplace_transform(
    expression: &Expr,
    frequency: &Symbol,
    time: &Symbol,
) -> LaplaceTransformOutcome {
    inverse_laplace_transform_with_limits(
        expression,
        frequency,
        time,
        DefiniteIntegralLimits::default(),
    )
}

/// Limit-aware inverse of a constant numerator over one repeated rational pole.
pub fn inverse_laplace_transform_with_limits(
    expression: &Expr,
    frequency: &Symbol,
    time: &Symbol,
    limits: DefiniteIntegralLimits,
) -> LaplaceTransformOutcome {
    if frequency == time {
        return LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::LaplaceVariables);
    }
    let mut meter = WorkMeter::new(limits.integration.max_work);
    match inverse_laplace_inner(expression, frequency, time, limits, &mut meter) {
        Ok(value) => LaplaceTransformOutcome::Exact(value),
        Err(ComputationFailure::Unsupported(reason)) => {
            LaplaceTransformOutcome::Unsupported(reason)
        }
        Err(ComputationFailure::ResourceLimit(resource)) => {
            LaplaceTransformOutcome::ResourceLimit(resource)
        }
        Err(ComputationFailure::Divergent(_)) => {
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput)
        }
    }
}

#[cfg(test)]
mod tests;
