//! Local differential identities. Only proof constructors can bind a primitive
//! to its integrand, variable and guards. Interval continuity is separate.

use std::collections::BTreeMap;

use symrs_algebra::ball::{self, BallEvalLimits, ComplexBall, RealBall};
use symrs_algebra::{BinaryPrecision, ParametricPolynomialError};
use thiserror::Error;

use super::super::fast_path;
use super::super::rational::{IntegrationError, RationalIntegral};
use super::super::risch::{NonElementaryCertificate, RischError, RischUnsupported};
use super::super::structure;
use crate::math::simplify::field_bridge::{OpaquePolicy, normalize_opaque};
use crate::math::simplify::{BridgeError, BridgeOptions, ExprFieldBridge};
use crate::math::{
    DifferentiationError, DomainImplication, RationalFunctionError, differentiate,
    implies_condition,
};
use crate::{DomainCondition, Expr, ExprError, RationalFunction, Symbol};

/// Only `NonElementary` asserts nonexistence. All other variants mean that
/// the selected method could not certify a primitive.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ObstructionWitness {
    #[error("verified differential-field obstruction on the normalized domain")]
    NonElementary {
        certificate: Box<NonElementaryCertificate>,
        conditions: Vec<DomainCondition>,
    },
    #[error("no supported integration strategy: {0}")]
    Unsupported(RischUnsupported),
    #[error("cannot apply the requested integration step: {0}")]
    Guidance(&'static str),
    #[error("derivative identity could not be established")]
    UnverifiedDerivative,
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Field(#[from] BridgeError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Parameter(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Integration(#[from] IntegrationError),
    #[error(transparent)]
    Tower(#[from] RischError),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

/// An exact, replayable assertion `d(expression)/d(variable) = integrand`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiffCert {
    integrand: Expr,
    variable: Symbol,
    expression: Expr,
    proof: Proof,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Proof {
    ChainRule,
    Differentiated,
    Normalized,
    Rational(Box<RationalIntegral>),
}

/// A primitive on the common local domain of its certificate. No statement
/// about continuation across disconnected pieces of that domain is implied.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormalPrimitive(DiffCert);

impl FormalPrimitive {
    /// Differentiate an independently supplied candidate; numerical agreement
    /// alone can never construct a formal primitive.
    pub fn certify(
        integrand: &Expr,
        variable: &Symbol,
        expression: Expr,
    ) -> Result<Self, ObstructionWitness> {
        Self::checked(integrand, variable, expression, Proof::Differentiated)
    }

    pub(super) fn after_normalization(
        integrand: &Expr,
        variable: &Symbol,
        expression: Expr,
    ) -> Result<Self, ObstructionWitness> {
        Self::checked(integrand, variable, expression, Proof::Normalized)
    }

    fn checked(
        integrand: &Expr,
        variable: &Symbol,
        expression: Expr,
        proof: Proof,
    ) -> Result<Self, ObstructionWitness> {
        let mut result = Self::bind(integrand, variable, expression, proof);
        result.0.expression = result.0.checked_expression()?;
        Ok(result)
    }

    pub(super) fn from_fast_path(integrand: &Expr, variable: &Symbol, expression: Expr) -> Self {
        Self::bind(integrand, variable, expression, Proof::ChainRule)
    }

    pub(in crate::math::integration) fn from_rational(
        integrand: &Expr,
        variable: &Symbol,
        integral: RationalIntegral,
    ) -> Result<Self, ObstructionWitness> {
        let expression = integral.to_expr()?;
        let result = Self::bind(
            integrand,
            variable,
            expression,
            Proof::Rational(Box::new(integral)),
        );
        result.0.checked_expression()?;
        Ok(result)
    }

    // The rational backend pairs conjugate poles into affine atan terms
    // (or their exact real trace), continuous away from source poles.
    pub(super) fn is_real_rational_chart(&self) -> bool {
        matches!(self.0.proof, Proof::Rational(_))
    }

    fn bind(integrand: &Expr, variable: &Symbol, expression: Expr, proof: Proof) -> Self {
        Self(DiffCert {
            integrand: integrand.clone(),
            variable: variable.clone(),
            expression: with_source_guards(expression, integrand),
            proof,
        })
    }

    #[must_use]
    pub fn expression(&self) -> &Expr {
        &self.0.expression
    }
    #[must_use]
    pub fn into_expression(self) -> Expr {
        self.0.expression
    }
    #[must_use]
    pub fn integrand(&self) -> &Expr {
        &self.0.integrand
    }
    #[must_use]
    pub fn variable(&self) -> &Symbol {
        &self.0.variable
    }
    #[must_use]
    pub fn validity_conditions(&self) -> &[DomainCondition] {
        self.expression().domain_conditions()
    }
    #[must_use]
    pub fn certificate(&self) -> &DiffCert {
        &self.0
    }
    #[must_use]
    pub fn verify(&self) -> bool {
        self.0.verify()
    }
}

impl DiffCert {
    /// Replay the selected exact derivation, including its domain obligations.
    #[must_use]
    pub fn verify(&self) -> bool {
        self.checked_expression()
            .is_ok_and(|expression| expression == self.expression)
    }

    /// Also bind an external statement, preventing reuse for a different
    /// integrand, coordinate, displayed formula or domain.
    #[must_use]
    pub fn verify_for(&self, integrand: &Expr, variable: &Symbol, expression: &Expr) -> bool {
        self.integrand == *integrand
            && self.variable == *variable
            && self.expression == *expression
            && self.verify()
    }

    /// Enclose the residual at a real point or box, embedded in the complex
    /// plane. Failure to establish any guard is an error, not a passed sample.
    /// An enclosure containing zero is a consistency check, not a proof.
    pub fn spot_check(
        &self,
        bindings: &BTreeMap<Symbol, RealBall>,
        precision: BinaryPrecision,
    ) -> ball::Result<ComplexBall> {
        let derivative = differentiate(&self.expression, &self.variable)
            .map_err(|error| ball::Error::UnsupportedExpression(error.to_string()))?;
        let complex_bindings: BTreeMap<Symbol, ComplexBall> = bindings
            .iter()
            .map(|(symbol, value)| (symbol.clone(), ComplexBall::from_real(value.clone())))
            .collect();
        let enclose = |expr| {
            ball::evaluate_complex_expr_with_limits(
                expr,
                precision,
                &complex_bindings,
                BallEvalLimits::unbounded(),
            )
        };
        Ok(enclose(&derivative)?.sub(&enclose(&self.integrand)?))
    }

    fn checked_expression(&self) -> Result<Expr, ObstructionWitness> {
        symrs_core::check_cancelled()?;
        let source = match &self.proof {
            Proof::ChainRule => {
                let value = fast_path::derive(&self.integrand, &self.variable)
                    .ok_or(ObstructionWitness::UnverifiedDerivative)?;
                return Ok(with_source_guards(value, &self.integrand));
            }
            Proof::Rational(integral) => {
                if integral.variable() != &self.variable {
                    return Err(ObstructionWitness::UnverifiedDerivative);
                }
                integral
                    .verify_derivative(&RationalFunction::from_expr_algebraic(&self.integrand)?)?;
                return Ok(with_source_guards(integral.to_expr()?, &self.integrand));
            }
            Proof::Differentiated => self.integrand.clone(),
            Proof::Normalized => structure::normalize(&self.integrand, &self.variable)?,
        };
        let derivative = differentiate(&self.expression, &self.variable)?;
        let difference = derivative.without_conditions() - source.without_conditions();
        if !difference.is_zero() {
            let mut field = ExprFieldBridge::new(BridgeOptions {
                quadratic_radicals: true,
                gaussian_i: true,
                ..BridgeOptions::default()
            });
            if !field.intern_expr(&difference)?.is_zero()
                && !normalize_opaque(&difference, OpaquePolicy::SplitFractionalPowers, None)?
                    .is_zero()
            {
                return Err(ObstructionWitness::UnverifiedDerivative);
            }
        }
        // Source and inversion guards are part of the proof statement. Only
        // discharge *additional* derivative obligations (e.g. x > 0 proves x ≠ 0).
        let guarded = with_source_guards(self.expression.clone(), &source);
        let obligations = derivative.domain_conditions().iter().filter(|condition| {
            implies_condition(guarded.domain_conditions(), condition) != DomainImplication::Implied
        });
        Ok(guarded.with_conditions(obligations.cloned()))
    }
}

fn with_source_guards(expression: Expr, integrand: &Expr) -> Expr {
    let guards = integrand.domain_conditions();
    if guards.is_empty() || expression.domain_conditions() == guards {
        expression
    } else {
        expression.with_conditions(guards.iter().cloned())
    }
}
