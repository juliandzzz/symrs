//! Certified composite transforms that combine exact factorization with calculus.
//!
//! This module deliberately implements one narrow class used by rational
//! integration: logarithmic derivatives of a ratio of two nonlinear
//! irreducible rational polynomials. It is not a general rewrite framework.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::{Expr, ExprError, Polynomial, RationalFunction, Symbol};

use crate::math::{
    DifferentiationError, FactorizationError, FactorizationOutcome, FactorizationResourceLimit,
    FactorizationUnsupported, PolynomialFactorization, differentiate, factor_univariate_polynomial,
};

/// A source-to-antiderivative certificate for one factored logarithmic ratio.
///
/// The certificate records the complete denominator factorization, the exact
/// rational scale, and the guarded source and target expressions. The only
/// supported value relation is
/// `c * (P'/P - Q'/Q)`, where the reduced source denominator factors into the
/// two distinct nonlinear irreducible polynomials `P` and `Q` over `Q`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FactoredLogRatioCertificate {
    source: Expr,
    target: Expr,
    variable: Symbol,
    scale: BigRational,
    denominator_factorization: PolynomialFactorization,
}

impl FactoredLogRatioCertificate {
    /// Original guarded integrand.
    pub fn source(&self) -> &Expr {
        &self.source
    }

    /// Guarded primitive `scale * (log_abs(P) - log_abs(Q))`, represented up to
    /// canonical commutative `Expr::add` normalization.
    ///
    /// Child order is canonical, not semantic: no addend position designates
    /// `P` or `Q`, so consumers must not infer roles by position. See audit record
    /// `transform.factored-log-ratio-term-order`.
    pub fn target(&self) -> &Expr {
        &self.target
    }

    /// Differentiation variable.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Exact rational multiplier of the logarithmic ratio.
    pub fn scale(&self) -> &BigRational {
        &self.scale
    }

    /// Complete exact factorization of the reduced source denominator.
    pub fn denominator_factorization(&self) -> &PolynomialFactorization {
        &self.denominator_factorization
    }
}

/// Typed reasons why the factored logarithmic-ratio transform was refused.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CompositeTransformError {
    /// The source is outside the exact rational-function fragment.
    #[error("source is not an exact rational function: {0}")]
    RationalFunction(#[from] crate::math::RationalFunctionError),
    /// The requested variable is not the only polynomial variable in the source.
    #[error("source is not univariate in {0}")]
    NotUnivariate(String),
    /// The denominator does not have exactly two distinct nonlinear factors.
    #[error("source denominator is not a product of exactly two nonlinear factors")]
    UnsupportedFactorShape,
    /// The denominator has no complete factorization under the factorizer's limits.
    #[error("denominator factorization stopped at the zero polynomial")]
    ZeroDenominator,
    /// The exact factorizer rejected the polynomial domain.
    #[error("denominator factorization is unsupported: {0}")]
    FactorizationUnsupported(#[from] FactorizationUnsupported),
    /// The exact factorizer reached a finite resource limit.
    #[error("denominator factorization reached a resource limit: {0:?}")]
    FactorizationResourceLimit(FactorizationResourceLimit),
    /// An exact factorization invariant failed.
    #[error("denominator factorization failed: {0}")]
    Factorization(#[from] FactorizationError),
    /// Exact differentiation could not represent the proposed primitive.
    #[error("primitive differentiation failed: {0}")]
    Differentiation(#[from] DifferentiationError),
    /// An expression constructor rejected an exact rational coefficient.
    #[error("primitive expression construction failed: {0}")]
    Expression(#[from] ExprError),
    /// The source does not equal a rational multiple of the two-factor log ratio derivative.
    #[error("source is not a rational multiple of P'/P - Q'/Q")]
    NotLogarithmicRatio,
    /// The source and target failed exact rational derivative verification.
    #[error("exact derivative did not reproduce the source rational function")]
    DerivativeMismatch,
    /// The supplied certificate does not recompute from its guarded source.
    #[error("factored logarithmic-ratio certificate does not verify")]
    CertificateMismatch,
}

/// Certifies an antiderivative for `c * (P'/P - Q'/Q)` after exact Q-factorization.
///
/// The reduced denominator must have exactly two distinct irreducible factors
/// over the rationals, each of degree at least two and multiplicity one. The
/// source must be a rational multiple of their logarithmic-derivative
/// difference. The result is `c * (log_abs(P) - log_abs(Q))`; source conditions
/// and both explicit nonzero-log guards remain attached to the target. This
/// uses `log_abs`, so no unproved positivity premise is introduced.
///
/// # Errors
/// Returns a typed refusal for inputs outside the supported class, factorizer
/// limits, unsupported expressions, or failed exact derivative verification.
pub fn certify_factored_logarithmic_ratio(
    source: &Expr,
    variable: &Symbol,
) -> Result<FactoredLogRatioCertificate, CompositeTransformError> {
    let source_value = RationalFunction::from_expr_algebraic(source)?;
    if !polynomial_uses_only_variable(source_value.numerator(), variable)
        || !polynomial_uses_only_variable(source_value.denominator(), variable)
        || source_value.denominator().variables().is_empty()
    {
        return Err(CompositeTransformError::NotUnivariate(
            variable.name().to_owned(),
        ));
    }

    let denominator_factorization = match factor_univariate_polynomial(source_value.denominator())?
    {
        FactorizationOutcome::Complete(factorization) => factorization,
        FactorizationOutcome::Zero => return Err(CompositeTransformError::ZeroDenominator),
        FactorizationOutcome::Unsupported(unsupported) => {
            return Err(CompositeTransformError::FactorizationUnsupported(
                unsupported,
            ));
        }
        FactorizationOutcome::ResourceExhausted(resource) => {
            return Err(CompositeTransformError::FactorizationResourceLimit(
                resource,
            ));
        }
    };

    let factors = denominator_factorization.factors();
    if !denominator_factorization.unit().is_one()
        || factors.len() != 2
        || factors.iter().any(|factor| {
            factor.multiplicity() != 1
                || polynomial_degree_in(factor.polynomial(), variable)
                    .is_none_or(|degree| degree < 2)
        })
    {
        return Err(CompositeTransformError::UnsupportedFactorShape);
    }

    let p = factors[0].polynomial();
    let q = factors[1].polynomial();
    let p_log_derivative = polynomial_log_derivative(p, variable)?;
    let q_log_derivative = polynomial_log_derivative(q, variable)?;
    let ratio_derivative = p_log_derivative.sub(&q_log_derivative)?;
    if ratio_derivative.is_zero() {
        return Err(CompositeTransformError::NotLogarithmicRatio);
    }
    let scale = source_value
        .div(&ratio_derivative)?
        .as_rational()
        .filter(|value| !value.is_zero())
        .ok_or(CompositeTransformError::NotLogarithmicRatio)?;

    let p_log = Expr::log_abs(p.to_expr());
    let q_log = Expr::log_abs(q.to_expr());
    let target = Expr::add([
        Expr::mul([Expr::from_rational(scale.clone())?, p_log]),
        Expr::mul([Expr::from_rational(-scale.clone())?, q_log]),
    ])
    .with_conditions(source.domain_conditions().iter().cloned());

    let derivative = differentiate(&target, variable)?;
    let derivative_value = RationalFunction::from_expr_algebraic(&derivative)?;
    if derivative_value != source_value {
        return Err(CompositeTransformError::DerivativeMismatch);
    }

    Ok(FactoredLogRatioCertificate {
        source: source.clone(),
        target,
        variable: variable.clone(),
        scale,
        denominator_factorization,
    })
}

/// Recomputes the factorization, guarded target, and exact derivative evidence.
///
/// # Errors
/// Returns a typed refusal if the source no longer belongs to the supported
/// class or if any recorded certificate field differs from recomputation.
pub fn verify_factored_logarithmic_ratio_certificate(
    certificate: &FactoredLogRatioCertificate,
) -> Result<(), CompositeTransformError> {
    let recomputed =
        certify_factored_logarithmic_ratio(&certificate.source, &certificate.variable)?;
    if recomputed == *certificate {
        Ok(())
    } else {
        Err(CompositeTransformError::CertificateMismatch)
    }
}

fn polynomial_uses_only_variable(polynomial: &Polynomial, variable: &Symbol) -> bool {
    polynomial
        .variables()
        .iter()
        .all(|symbol| symbol == variable)
}

fn polynomial_degree_in(polynomial: &Polynomial, variable: &Symbol) -> Option<u32> {
    if polynomial.is_zero()
        || polynomial.variables().len() != 1
        || polynomial.variables()[0] != *variable
    {
        return None;
    }
    polynomial
        .terms()
        .filter_map(|(powers, _)| powers.first().copied())
        .max()
}

fn polynomial_log_derivative(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<RationalFunction, CompositeTransformError> {
    let derivative = differentiate(&polynomial.to_expr(), variable)?;
    let derivative = RationalFunction::from_expr_algebraic(&derivative)?;
    let polynomial = RationalFunction::from_polynomial(polynomial.clone());
    Ok(derivative.div(&polynomial)?)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use crate::{
        DomainCondition, Expr, RationalFunction,
        math::{IntegrationError, differentiate, integrate_rational},
    };

    use super::{
        CompositeTransformError, certify_factored_logarithmic_ratio,
        verify_factored_logarithmic_ratio_certificate,
    };

    fn quadratic_log_ratio_source() -> (Expr, crate::Symbol) {
        let variable = crate::Symbol::new("x");
        let x = Expr::symbol(variable.name());
        let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square exponent");
        let p = Expr::add([x_squared.clone(), Expr::integer(1)]);
        let q = Expr::add([x_squared, Expr::integer(2)]);
        let two_x = Expr::mul([Expr::integer(2), x.clone()]);
        let p_term = Expr::mul([
            two_x.clone(),
            Expr::pow(p, BigInt::from(-1)).expect("nonzero quadratic inverse"),
        ]);
        let q_term = Expr::mul([
            Expr::integer(-1),
            two_x,
            Expr::pow(q, BigInt::from(-1)).expect("nonzero quadratic inverse"),
        ]);
        (Expr::add([p_term, q_term]), variable)
    }

    #[test]
    fn rational_backend_refusal_shape_uses_the_certified_nonlinear_log_ratio() {
        let (source, variable) = quadratic_log_ratio_source();

        // Reproduce and assert the backend's typed refusal before applying M08.
        let rational =
            RationalFunction::from_expr_algebraic(&source).expect("exact rational conversion");
        assert_eq!(
            integrate_rational(&rational, &variable),
            Err(IntegrationError::UnsupportedDenominator)
        );

        let certificate = certify_factored_logarithmic_ratio(&source, &variable)
            .expect("factorized log-ratio transform");
        assert_eq!(
            certificate.scale(),
            &BigRational::from_integer(BigInt::from(1))
        );
        assert_eq!(certificate.denominator_factorization().factors().len(), 2);
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|condition| certificate.target().domain_conditions().contains(condition))
        );
        verify_factored_logarithmic_ratio_certificate(&certificate)
            .expect("recompute exact certificate");

        let derivative =
            differentiate(certificate.target(), &variable).expect("differentiate target");
        assert_eq!(
            RationalFunction::from_expr_algebraic(&derivative).expect("rational derivative"),
            rational
        );

        let value = rational
            .evaluate(&HashMap::from([(
                variable,
                BigRational::from_integer(BigInt::from(1)),
            )]))
            .expect("exact rational value at x=1");
        assert_eq!(value, BigRational::new(BigInt::from(1), BigInt::from(3)));
    }

    #[test]
    fn transform_preserves_additional_source_guards() {
        let (source, variable) = quadratic_log_ratio_source();
        let extra_guard =
            DomainCondition::NonZero(Expr::add([Expr::symbol(variable.name()), Expr::integer(3)]));
        let guarded_source = source.with_domain_condition(extra_guard.clone());

        let certificate = certify_factored_logarithmic_ratio(&guarded_source, &variable)
            .expect("guarded transform");

        assert!(
            certificate
                .target()
                .domain_conditions()
                .contains(&extra_guard)
        );
        assert!(
            certificate
                .target()
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::add([
                    Expr::pow(Expr::symbol(variable.name()), BigInt::from(2))
                        .expect("square exponent"),
                    Expr::integer(1),
                ])))
        );
        assert!(
            certificate
                .target()
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::add([
                    Expr::pow(Expr::symbol(variable.name()), BigInt::from(2))
                        .expect("square exponent"),
                    Expr::integer(2),
                ])))
        );
    }

    #[test]
    fn transform_refuses_single_nonlinear_factor_with_typed_reason() {
        let variable = crate::Symbol::new("x");
        let x = Expr::symbol(variable.name());
        let denominator = Expr::add([
            Expr::pow(x, BigInt::from(2)).expect("square exponent"),
            Expr::integer(1),
        ]);
        let source = Expr::pow(denominator, BigInt::from(-1)).expect("inverse quadratic");

        assert_eq!(
            certify_factored_logarithmic_ratio(&source, &variable),
            Err(CompositeTransformError::UnsupportedFactorShape)
        );
    }

    #[test]
    fn transform_refuses_multivariate_sources_with_typed_reason() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let numerator = Expr::add([
            Expr::pow(x, BigInt::from(2)).expect("square exponent"),
            Expr::integer(1),
        ]);
        let denominator = Expr::add([
            Expr::pow(y, BigInt::from(2)).expect("square exponent"),
            Expr::integer(2),
        ]);
        let source = Expr::mul([
            numerator,
            Expr::pow(denominator, BigInt::from(-1)).expect("inverse quadratic"),
        ]);

        assert_eq!(
            certify_factored_logarithmic_ratio(&source, &crate::Symbol::new("x")),
            Err(CompositeTransformError::NotUnivariate("x".to_owned()))
        );
    }
}
