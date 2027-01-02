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
#[cfg(test)]
mod continuation_tests;
mod domain;
mod evaluation;
mod integral;
mod interval;
mod inverse_laplace;
mod laplace;
mod periodic;
mod pieces;
#[cfg(test)]
mod power_tests;
mod primitive;
mod work;

pub use self::bounds::definite_integral_with_bounds;
pub use self::interval::{IntervalError, integrate_interval};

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

/// Optional bounds for antiderivative checking, exact evaluation, and pole isolation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DefiniteIntegralLimits {
    /// Existing native and rational antiderivative bounds, including input nodes/work.
    pub integration: IntegrationReductionLimits,
    /// Exact Sturm-root isolation and algebraic comparison bounds.
    pub real_algebraic: RealAlgebraicLimits,
}

impl DefiniteIntegralLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            integration: IntegrationReductionLimits::unbounded(),
            real_algebraic: RealAlgebraicLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_integration(mut self, value: IntegrationReductionLimits) -> Self {
        self.integration = value;
        self
    }

    #[must_use]
    pub const fn with_real_algebraic(mut self, value: RealAlgebraicLimits) -> Self {
        self.real_algebraic = value;
        self
    }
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
    /// The caller interrupted exact integration or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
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
    /// Exact order-zero linear DiracDelta sifting against a polynomial weight.
    DiracDeltaSifting,
}

/// Auditable data showing the antiderivative, endpoints, and guards checked by the FTC.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DefiniteIntegralCertificate {
    antiderivative: Expr,
    lower: BigRational,
    upper: BigRational,
    method: DefiniteIntegralMethod,
    validity_conditions: Vec<DomainCondition>,
    branch_jumps: Vec<(crate::math::RootOf, Expr)>,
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

    /// Isolated chart transitions and the additive correction at each one.
    pub fn branch_jumps(&self) -> &[(crate::math::RootOf, Expr)] {
        &self.branch_jumps
    }

    /// Guard obligations, including local chart restrictions at repaired points.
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
mod tests {
    use super::*;
    use crate::ExprView;
    use crate::RationalFunction;
    use crate::math::differentiate;
    use num_bigint::BigInt;
    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn finite(outcome: DefiniteIntegralOutcome) -> FiniteDefiniteIntegral {
        match outcome {
            DefiniteIntegralOutcome::Finite(value) => value,
            other => panic!("expected a finite result, got {other:?}"),
        }
    }

    #[test]
    fn polynomial_integral_has_exact_endpoint_value_and_derivative_certificate() {
        let x = Symbol::new("x");
        let result = finite(definite_integral(
            &Expr::symbol("x"),
            &x,
            rational(0, 1),
            rational(2, 1),
        ));

        assert_eq!(result.value(), &Expr::integer(2));
        let derivative = differentiate(result.certificate().antiderivative(), &x)
            .expect("differentiate the certificate antiderivative");
        assert_eq!(derivative, Expr::symbol("x"));
        assert_eq!(result.certificate().lower(), &rational(0, 1));
        assert_eq!(result.certificate().upper(), &rational(2, 1));
    }

    #[test]
    fn checked_arctangent_family_returns_exact_inverse_trigonometric_value() {
        let x = Symbol::new("x");
        let denominator = Expr::add([
            Expr::integer(1),
            Expr::pow(Expr::symbol("x"), 2).expect("square"),
        ]);
        let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");
        let result = finite(definite_integral(
            &integrand,
            &x,
            rational(0, 1),
            rational(1, 1),
        ));

        assert_eq!(
            result.certificate().method(),
            DefiniteIntegralMethod::ArctangentFamily
        );
        assert_eq!(result.value(), &Expr::arctan(Expr::integer(1)));
    }

    #[test]
    fn rational_logarithmic_integral_is_finite_away_from_its_pole() {
        let x = Symbol::new("x");
        let integrand = Expr::pow(Expr::symbol("x"), -1).expect("nonzero reciprocal");
        let result = finite(definite_integral(
            &integrand,
            &x,
            rational(1, 1),
            rational(3, 1),
        ));

        assert_eq!(
            result.certificate().method(),
            DefiniteIntegralMethod::RationalBackend
        );
        assert!(
            matches!(result.value().view(), ExprView::Function { function, .. } if function.name() == "log_abs")
        );
    }

    #[test]
    fn interior_rational_pole_is_never_integrated_across() {
        let x = Symbol::new("x");
        let denominator = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
        let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");

        assert_eq!(
            definite_integral(&integrand, &x, rational(0, 1), rational(2, 1)),
            DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::InteriorPole),
        );
    }

    #[test]
    fn irrational_denominator_roots_are_compared_exactly_to_rational_bounds() {
        let x = Symbol::new("x");
        let denominator = Expr::add([
            Expr::pow(Expr::symbol("x"), 2).expect("square"),
            Expr::integer(-2),
        ]);
        let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");

        assert_eq!(
            definite_integral(&integrand, &x, rational(1, 1), rational(2, 1)),
            DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::InteriorPole),
        );
    }

    #[test]
    fn endpoint_rational_poles_report_the_correct_endpoint() {
        let x = Symbol::new("x");
        let at_zero = Expr::pow(Expr::symbol("x"), -1).expect("nonzero reciprocal");
        assert_eq!(
            definite_integral(&at_zero, &x, rational(0, 1), rational(1, 1)),
            DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::EndpointBlowup {
                endpoint: DefiniteIntegralEndpoint::Lower,
            }),
        );

        let at_one = Expr::pow(Expr::add([Expr::symbol("x"), Expr::integer(-1)]), -1)
            .expect("nonzero reciprocal");
        assert_eq!(
            definite_integral(&at_one, &x, rational(0, 1), rational(1, 1)),
            DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::EndpointBlowup {
                endpoint: DefiniteIntegralEndpoint::Upper,
            }),
        );
    }

    #[test]
    fn invalid_intervals_and_work_exhaustion_are_typed() {
        let x = Symbol::new("x");
        assert_eq!(
            definite_integral(&Expr::integer(1), &x, rational(1, 1), rational(1, 1)),
            DefiniteIntegralOutcome::Unsupported(DefiniteIntegralUnsupported::InvalidInterval),
        );

        let mut limits = DefiniteIntegralLimits::default();
        limits.integration.max_work = 0;
        assert!(matches!(
            definite_integral_with_limits(
                &Expr::integer(1),
                &x,
                rational(0, 1),
                rational(1, 1),
                limits,
            ),
            DefiniteIntegralOutcome::ResourceLimit(DefiniteIntegralResourceLimit::Work {
                limit: 0
            }),
        ));
    }

    #[test]
    fn laplace_polynomial_exponential_has_exact_formula_and_convergence_guard() {
        let time = Symbol::new("t");
        let frequency = Symbol::new("s");
        let t = Expr::symbol("t");
        let exponential = Expr::apply("exp", [Expr::mul([Expr::integer(-2), t.clone()])]);
        let integrand = Expr::mul([t, exponential]);
        let LaplaceTransformOutcome::Exact(result) =
            laplace_transform(&integrand, &time, &frequency)
        else {
            panic!("expected exact Laplace transform");
        };

        let denominator = Expr::add([Expr::symbol("s"), Expr::integer(2)]);
        let expected = Expr::pow(denominator, -2).expect("one repeated pole");
        assert_eq!(
            RationalFunction::from_expr_algebraic(result.expression()).expect("rational formula"),
            RationalFunction::from_expr_algebraic(&expected).expect("expected rational formula"),
        );
        assert!(matches!(
            result.certificate().domain_condition(),
            Some(DomainCondition::Predicate { name, args })
                if name.as_ref() == LAPLACE_CONVERGENCE_DOMAIN_PREDICATE
                    && args.len() == 2
                    && args[0] == Expr::symbol("s")
                    && args[1] == Expr::integer(-2)
        ));
    }

    #[test]
    fn inverse_laplace_certifies_one_pole_round_trip_and_time_domain() {
        let frequency = Symbol::new("s");
        let time = Symbol::new("t");
        let source = Expr::mul([Expr::symbol("t"), Expr::apply("exp", [Expr::symbol("t")])]);
        let LaplaceTransformOutcome::Exact(forward) = laplace_transform(&source, &time, &frequency)
        else {
            panic!("expected exact forward transform");
        };
        let outcome = inverse_laplace_transform(forward.expression(), &frequency, &time);
        let LaplaceTransformOutcome::Exact(result) = outcome else {
            panic!("expected exact one-pole inverse, got {outcome:?}");
        };

        let expected = Expr::mul([Expr::symbol("t"), Expr::apply("exp", [Expr::symbol("t")])])
            .with_domain_condition(DomainCondition::predicate(
                LAPLACE_TIME_DOMAIN_PREDICATE,
                [Expr::symbol("t")],
            ));
        assert_eq!(result.expression(), &expected);
        assert_eq!(
            result.certificate().direction(),
            LaplaceTransformDirection::InverseOnePole,
        );
        assert!(matches!(
            result.certificate().domain_condition(),
            Some(DomainCondition::Predicate { name, args })
                if name.as_ref() == LAPLACE_TIME_DOMAIN_PREDICATE
                    && args.len() == 1
                    && args[0] == Expr::symbol("t")
        ));
    }

    #[test]
    fn inverse_laplace_rejects_shapes_outside_the_forward_image() {
        let frequency = Symbol::new("s");
        let time = Symbol::new("t");
        let denominator = Expr::add([
            Expr::pow(Expr::symbol("s"), 2).expect("square"),
            Expr::integer(1),
        ]);
        let input = Expr::pow(denominator, -1).expect("nonzero reciprocal");

        assert_eq!(
            inverse_laplace_transform(&input, &frequency, &time),
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
        );

        let linear_pole = Expr::add([Expr::symbol("s"), Expr::integer(-1)]);
        let unrelated_guard = Expr::pow(linear_pole, -2)
            .expect("one repeated pole")
            .with_domain_condition(DomainCondition::NonZero(Expr::add([
                Expr::symbol("s"),
                Expr::integer(-2),
            ])));
        assert_eq!(
            inverse_laplace_transform(&unrelated_guard, &frequency, &time),
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
        );

        let guarded_zero = Expr::integer(0).with_domain_condition(DomainCondition::predicate(
            "unrelated_condition",
            [Expr::symbol("s")],
        ));
        assert_eq!(
            inverse_laplace_transform(&guarded_zero, &frequency, &time),
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
        );
    }

    #[test]
    fn laplace_rejects_non_linear_exponential_rates() {
        let time = Symbol::new("t");
        let frequency = Symbol::new("s");
        let exponent = Expr::pow(Expr::symbol("t"), 2).expect("square");
        let input = Expr::apply("exp", [exponent]);

        assert_eq!(
            laplace_transform(&input, &time, &frequency),
            LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::LaplaceInput),
        );
    }

    #[test]
    fn multivariate_polynomial_and_separable_rational_definite_integrals_work() {
        let x = Expr::symbol("x");
        let u = Symbol::new("u");
        let u_expr = Expr::symbol("u");
        let integrand = Expr::mul([
            Expr::pow(x.clone(), 2).expect("x^2"),
            Expr::pow(u_expr.clone(), 2).expect("u^2"),
        ]);
        let result = finite(definite_integral(
            &integrand,
            &u,
            rational(-1, 1),
            rational(1, 1),
        ));
        assert_eq!(
            result.value(),
            &Expr::mul([
                Expr::rational(2, 3).expect("2/3"),
                Expr::pow(x.clone(), 2).expect("x^2"),
            ]),
        );

        // Separable univariate denominator with symbolic parameter in numerator
        let den = Expr::add([Expr::integer(1), Expr::pow(u_expr, 2).expect("u^2")]);
        let sep = Expr::mul([x.clone(), Expr::pow(den, -1).expect("reciprocal")]);
        let sep_res = finite(definite_integral(&sep, &u, rational(0, 1), rational(1, 1)));
        assert_eq!(
            sep_res.value(),
            &Expr::mul([x, Expr::arctan(Expr::integer(1))]),
        );
    }

    #[test]
    fn removable_endpoint_pole_in_rational_definite_integral_cancels() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let d = Expr::add([
            Expr::pow(x_expr.clone(), 2).expect("x^2"),
            Expr::integer(-1),
        ]);
        let integrand = Expr::mul([d.clone(), Expr::pow(d, -1).expect("1/(x^2-1)")]);
        let result = finite(definite_integral(
            &integrand,
            &x,
            rational(-1, 1),
            rational(1, 1),
        ));
        assert_eq!(result.value(), &Expr::integer(2));
    }

    #[test]
    fn symbolic_power_uses_the_positive_endpoint_fact_and_keeps_the_exceptional_exponent_guard() {
        use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE, real_power};
        use DefiniteIntegralBound::Finite;

        let t = Expr::symbol("t");
        let a = Expr::symbol("a");
        let upper = Expr::symbol("U");
        let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [upper.clone()]);
        let guarded_upper = upper.with_domain_condition(positive.clone());
        let one = Expr::integer(1);
        let source = &a * real_power(t.clone(), -&a);
        let result = definite_integral_with_bounds(
            &source,
            t.as_symbol().unwrap(),
            Finite(&one),
            Finite(&guarded_upper),
            &Assumptions::new(),
        )
        .unwrap();
        let shifted = one - &a;
        let coefficient = &a * Expr::pow(shifted.clone(), -1).unwrap();
        let expected = &coefficient * real_power(upper, shifted) - &coefficient;
        assert_eq!(result.without_conditions(), expected.without_conditions());
        assert!(result.domain_conditions().contains(&positive));
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(a - 1))
        );
    }

    #[test]
    fn symbolic_reciprocal_bound_retains_its_domain_even_without_an_ordering_fact() {
        use crate::math::Assumptions;
        use DefiniteIntegralBound::Finite;

        let t = Expr::symbol("t");
        let u = Expr::symbol("u");
        let upper = Expr::pow(u.clone(), -1).unwrap();
        let result = definite_integral_with_bounds(
            &t,
            t.as_symbol().unwrap(),
            Finite(&Expr::integer(0)),
            Finite(&upper),
            &Assumptions::new(),
        )
        .unwrap();
        let expected = Expr::rational(1, 2).unwrap() * Expr::pow(u.clone(), -2).unwrap();
        assert_eq!(result.without_conditions(), expected.without_conditions());
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(u))
        );
    }

    #[test]
    fn guarded_power_tail_certifies_parameter_decay_without_ignoring_nested_domain_guards() {
        use crate::math::{
            Assumptions, Predicate, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
            real_power,
        };
        use DefiniteIntegralBound::{Finite, PositiveInfinity};

        let t = Expr::symbol("t");
        let a = Expr::symbol("a");
        let upper = Expr::symbol("U");
        let parameter_marker = |symbol: &Expr| {
            DomainCondition::predicate("test.parameter_declaration", [symbol.clone()])
        };
        let guarded_t = t.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [t.clone()],
        ));
        let guarded_a = a.with_domain_condition(parameter_marker(&a));
        let guarded_upper = upper.with_domain_condition(parameter_marker(&upper));
        let exponent = -&guarded_a - Expr::integer(1);
        let source = &guarded_a * real_power(guarded_t.clone(), exponent.clone());
        let var = t.as_symbol().unwrap();
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::positive(upper.clone()), true)
            .unwrap();
        assert!(matches!(
            definite_integral_with_bounds(
                &source,
                var,
                Finite(&guarded_upper),
                PositiveInfinity,
                &facts
            ),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::EndpointLimit {
                    endpoint: DefiniteIntegralEndpoint::Upper,
                }
            ))
        ));
        facts.assume(Predicate::positive(a.clone()), true).unwrap();
        let value = definite_integral_with_bounds(
            &source,
            var,
            Finite(&guarded_upper),
            PositiveInfinity,
            &facts,
        )
        .unwrap();
        assert_eq!(
            value.without_conditions(),
            real_power(upper.clone(), -&a).without_conditions()
        );
        let guards = value.domain_conditions();
        assert!(guards.contains(&parameter_marker(&a)));
        assert!(guards.contains(&parameter_marker(&upper)));
        assert!(guards.iter().any(|guard| matches!(
            guard,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE
                    && args.iter().map(Expr::without_conditions).eq([upper.clone(), -&a])
        )));

        let opaque_dummy_guard = parameter_marker(&t);
        let opaque_source = guarded_a
            * real_power(
                guarded_t.with_domain_condition(opaque_dummy_guard.clone()),
                exponent,
            );
        assert!(
            opaque_source
                .domain_conditions()
                .contains(&opaque_dummy_guard)
        );
        assert!(matches!(
            definite_integral_with_bounds(
                &opaque_source,
                var,
                Finite(&guarded_upper),
                PositiveInfinity,
                &facts
            ),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain
            ))
        ));
    }

    #[test]
    fn signed_limits_handle_decay_at_each_endpoint_and_on_the_whole_line() {
        use crate::ExactConstant;
        use crate::math::Assumptions;
        use DefiniteIntegralBound::{Finite, NegativeInfinity, PositiveInfinity};

        let t = Expr::symbol("t");
        let var = t.as_symbol().unwrap();
        let zero = Expr::integer(0);
        let unit = Expr::integer(1);
        let facts = Assumptions::new();
        let negative_exp = Expr::apply("exp", [-&t]);
        let positive_exp = Expr::apply("exp", [t.clone()]);
        let cauchy = Expr::pow(&unit + Expr::pow(t.clone(), 2).unwrap(), -1).unwrap();
        assert_eq!(
            definite_integral_with_bounds(
                &negative_exp,
                var,
                Finite(&zero),
                PositiveInfinity,
                &facts
            )
            .unwrap(),
            unit
        );
        assert_eq!(
            definite_integral_with_bounds(
                &positive_exp,
                var,
                NegativeInfinity,
                Finite(&zero),
                &facts
            )
            .unwrap(),
            unit
        );
        assert_eq!(
            definite_integral_with_bounds(&cauchy, var, NegativeInfinity, PositiveInfinity, &facts)
                .unwrap(),
            Expr::exact_constant(ExactConstant::Pi)
        );
    }

    #[test]
    fn proved_tail_divergence_and_poles_are_distinct_from_unknown_domain() {
        use crate::math::Assumptions;
        use DefiniteIntegralBound::{Finite, NegativeInfinity, PositiveInfinity};

        let t = Expr::symbol("t");
        let var = t.as_symbol().unwrap();
        let upper = Expr::symbol("U");
        let facts = Assumptions::new();
        let one = Expr::integer(1);
        let reciprocal = Expr::pow(t.clone(), -1).unwrap();
        let positive_exp = Expr::apply("exp", [t.clone()]);
        assert!(matches!(
            definite_integral_with_bounds(
                &positive_exp,
                var,
                NegativeInfinity,
                PositiveInfinity,
                &facts
            ),
            Err(DefiniteIntegralError::Divergent(
                DefiniteIntegralDivergence::InfiniteEndpoint {
                    endpoint: DefiniteIntegralEndpoint::Upper
                }
            ))
        ));
        assert!(matches!(
            definite_integral_with_bounds(
                &reciprocal,
                var,
                NegativeInfinity,
                PositiveInfinity,
                &facts
            ),
            Err(DefiniteIntegralError::Divergent(
                DefiniteIntegralDivergence::InteriorPole
            ))
        ));
        assert!(matches!(
            definite_integral_with_bounds(&reciprocal, var, Finite(&one), Finite(&upper), &facts),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain
            ))
        ));
        assert!(matches!(
            definite_integral_with_bounds(&reciprocal, var, Finite(&one), PositiveInfinity, &facts),
            Err(DefiniteIntegralError::Divergent(
                DefiniteIntegralDivergence::InfiniteEndpoint {
                    endpoint: DefiniteIntegralEndpoint::Upper
                }
            ))
        ));
    }

    #[test]
    fn variable_dependent_guard_on_a_bound_is_rejected_after_value_cancellation() {
        use crate::math::Assumptions;
        use DefiniteIntegralBound::Finite;

        let t = Expr::symbol("t");
        let hidden_dependency =
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(t.clone()));
        assert!(matches!(
            definite_integral_with_bounds(
                &t,
                t.as_symbol().unwrap(),
                Finite(&Expr::integer(0)),
                Finite(&hidden_dependency),
                &Assumptions::new()
            ),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::VariableInBound
            ))
        ));
    }

    #[test]
    fn variable_domain_restriction_is_not_used_as_a_global_parameter_assumption() {
        use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE};
        use DefiniteIntegralBound::Finite;

        let t = Expr::symbol("t");
        let source = t.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [t.clone()],
        ));
        let facts = Assumptions::new();
        let var = t.as_symbol().unwrap();
        let one = Expr::integer(1);
        let three = Expr::integer(3);
        assert!(matches!(
            definite_integral_with_bounds(&source, var, Finite(&(-&one)), Finite(&one), &facts),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain
            ))
        ));
        assert_eq!(
            definite_integral_with_bounds(&source, var, Finite(&one), Finite(&three), &facts)
                .unwrap(),
            Expr::integer(4)
        );
    }

    #[test]
    fn integrates_linear_dirac_delta_sifting_and_rejects_endpoints() {
        use DefiniteIntegralBound::Finite;
        let k = Symbol::new("k");
        let ke = Expr::symbol("k");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let half = Expr::rational(1, 2).unwrap();
        let delta = Expr::apply("DiracDelta", [ke.clone() - half]);
        let integrand = (ke.clone() * delta)
            .with_domain_condition(DomainCondition::predicate("real", [ke.clone()]));
        let facts = crate::Assumptions::new();
        assert_eq!(
            definite_integral_with_bounds(&integrand, &k, Finite(&zero), Finite(&one), &facts)
                .unwrap(),
            Expr::rational(1, 2).unwrap()
        );
        // Scaled slope: integral_0^1 (k + 1) * DiracDelta(2*k - 1) dk = (3/2)/2 = 3/4.
        let scaled = (ke.clone() + Expr::integer(1))
            * Expr::apply(
                "DiracDelta",
                [Expr::integer(2) * ke.clone() - Expr::integer(1)],
            );
        assert_eq!(
            definite_integral_with_bounds(&scaled, &k, Finite(&zero), Finite(&one), &facts)
                .unwrap(),
            Expr::rational(3, 4).unwrap()
        );
        // Exterior root -> 0.
        let two = Expr::integer(2);
        assert_eq!(
            definite_integral_with_bounds(&integrand, &k, Finite(&one), Finite(&two), &facts)
                .unwrap(),
            Expr::integer(0)
        );
        // Endpoint root -> unsupported.
        let at_zero = ke.clone() * Expr::apply("DiracDelta", [ke]);
        assert!(matches!(
            definite_integral_with_bounds(&at_zero, &k, Finite(&zero), Finite(&one), &facts),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::Integrand
            ))
        ));
    }
}
