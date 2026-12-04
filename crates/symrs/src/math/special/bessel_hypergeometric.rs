//! Bounded real Bessel and generalized hypergeometric function heads.
//!
//! The functions are exact opaque Expr applications. The formula helpers return
//! exact right-hand sides for the documented identities; they do not change the
//! crate-wide differentiation dispatcher or claim analytic continuation.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::expr::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprError};

/// Largest absolute integer order accepted by the real integer-order Bessel heads.
pub const MAX_BESSEL_ORDER: u32 = 1_024;

/// Largest upper or lower parameter list accepted by a pFq head.
pub const MAX_HYPERGEOMETRIC_PARAMETER_COUNT: usize = 16;

/// Maximum distinct Expr nodes in one input or generated special-function value.
pub const MAX_SPECIAL_FUNCTION_EXPRESSION_NODES: usize = 4_096;

pub use crate::math::domain_predicates::HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE;

/// A finite Bessel-constructor resource bound.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum BesselResource {
    /// The absolute fixed integer order exceeded its bound.
    #[error("absolute Bessel order")]
    OrderMagnitude,
    /// An input or generated expression exceeded its node-count bound.
    #[error("Bessel expression node count")]
    ExpressionNodes,
}

/// Errors from exact integer-order Bessel heads and formula helpers.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum BesselError {
    /// A configured finite Bessel resource bound was reached.
    #[error("Bessel computation exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Resource whose bound was reached.
        resource: BesselResource,
        /// Configured maximum.
        limit: usize,
    },
    /// Real Bessel Y and K have no value at a known non-positive real argument.
    #[error("real Bessel Y and K require a positive real argument, got {argument}")]
    ArgumentOutsideRealDomain {
        /// Exact argument known to be outside the real Y or K domain.
        argument: BigRational,
    },
    /// The three-term recurrence contains 1/x and is undefined at x=0.
    #[error("the Bessel three-term recurrence requires a nonzero argument, got {argument}")]
    ArgumentMustBeNonzero {
        /// Exact zero argument rejected by the recurrence helper.
        argument: BigRational,
    },
    /// An Expr constructor rejected a generated reciprocal.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// A finite pFq-constructor resource bound.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum HypergeometricResource {
    /// The upper parameter count exceeded its bound.
    #[error("upper parameter count")]
    UpperParameters,
    /// The lower parameter count exceeded its bound.
    #[error("lower parameter count")]
    LowerParameters,
    /// Inputs or a generated expression exceeded the node-count bound.
    #[error("hypergeometric expression node count")]
    ExpressionNodes,
}

/// Errors from the exact, power-series-defined pFq head and derivative helper.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum HypergeometricError {
    /// A configured finite pFq resource bound was reached.
    #[error("hypergeometric computation exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Resource whose bound was reached.
        resource: HypergeometricResource,
        /// Configured maximum.
        limit: usize,
    },
    /// The pFq series is outside the supported convergence classes.
    #[error(
        "pFq with p={upper_count}, q={lower_count} is outside the supported convergence classes"
    )]
    UnsupportedConvergenceClass {
        /// Number of upper parameters p.
        upper_count: usize,
        /// Number of lower parameters q.
        lower_count: usize,
    },
    /// A known lower parameter is a pole of the defining series.
    #[error("lower hypergeometric parameter {index} is the non-positive integer {value}")]
    LowerParameterPole {
        /// Zero-based lower-parameter index.
        index: usize,
        /// Exact offending parameter.
        value: BigRational,
    },
    /// A p=q+1 power series was requested at an exact point outside |x|<1.
    #[error("pFq with p=q+1 is restricted to |x|<1, got {argument}")]
    ArgumentOutsideUnitDisk {
        /// Exact argument outside the supported open disk.
        argument: BigRational,
    },
    /// An Expr constructor rejected a generated reciprocal.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the real integer-order Bessel J head.
///
/// J_n is entire for real x. Negative orders are normalized by
/// J_-n(x)=(-1)^n J_n(x). The absolute order and expression size are bounded.
pub fn bessel_j(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_value(BesselFamily::J, order, argument)
}

/// Constructs the real integer-order modified Bessel I head.
///
/// I_n is entire for real x. Negative orders are normalized by I_-n(x)=I_n(x).
pub fn bessel_i(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_value(BesselFamily::I, order, argument)
}

/// Constructs the real integer-order modified Bessel K head on x>0.
///
/// Negative orders are normalized by K_-n(x)=K_n(x).
pub fn bessel_k(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_value(BesselFamily::K, order, argument)
}

/// Constructs the real integer-order Bessel Y head on x>0.
///
/// A symbolic argument receives the package's real-positive domain predicate;
/// known non-positive rational arguments return ArgumentOutsideRealDomain.
/// Negative orders are normalized by Y_-n(x)=(-1)^n Y_n(x).
pub fn bessel_y(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_value(BesselFamily::Y, order, argument)
}

/// Returns the right-hand side of d/dx J_n(x)=(J_{n-1}(x)-J_{n+1}(x))/2.
///
/// This is a derivative-with-respect-to-the-argument formula helper, not a
/// chain-rule extension to the crate-wide differentiation dispatcher.
pub fn bessel_j_derivative(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_derivative(BesselFamily::J, order, argument)
}

/// Returns the right-hand side of d/dx I_n(x)=(I_{n-1}(x)+I_{n+1}(x))/2.
pub fn bessel_i_derivative(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_derivative(BesselFamily::I, order, argument)
}

/// Returns the right-hand side of d/dx K_n(x)=-(K_{n-1}(x)+K_{n+1}(x))/2
/// on x>0.
pub fn bessel_k_derivative(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_derivative(BesselFamily::K, order, argument)
}

/// Returns the right-hand side of d/dx Y_n(x)=(Y_{n-1}(x)-Y_{n+1}(x))/2
/// on x>0.
pub fn bessel_y_derivative(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_derivative(BesselFamily::Y, order, argument)
}

/// Returns the right-hand side of J_{n-1}(x)+J_{n+1}(x)=2n J_n(x)/x.
///
/// The recurrence is restricted to x!=0 and attaches Expr's nonzero guard.
pub fn bessel_j_recurrence_rhs(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_recurrence_rhs(BesselFamily::J, order, argument)
}

/// Returns the right-hand side of I_{n-1}(x)-I_{n+1}(x)=2n I_n(x)/x.
pub fn bessel_i_recurrence_rhs(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_recurrence_rhs(BesselFamily::I, order, argument)
}

/// Returns the right-hand side of K_{n-1}(x)-K_{n+1}(x)=-2n K_n(x)/x
/// on x>0.
pub fn bessel_k_recurrence_rhs(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_recurrence_rhs(BesselFamily::K, order, argument)
}

/// Returns the right-hand side of Y_{n-1}(x)+Y_{n+1}(x)=2n Y_n(x)/x on x>0.
pub fn bessel_y_recurrence_rhs(order: i32, argument: Expr) -> Result<Expr, BesselError> {
    bessel_recurrence_rhs(BesselFamily::Y, order, argument)
}

/// Constructs the generalized hypergeometric pFq power-series head.
///
/// The head arguments are encoded exactly as (p,q,a_1,...,a_p,b_1,...,b_q,x).
/// The supported convergence domain is p<=q for all real x, or p=q+1 for
/// |x|<1. Every lower parameter must avoid non-positive integers. Known poles
/// and known out-of-disk rational arguments are rejected; symbolic parameters
/// and arguments receive opaque package domain predicates. No analytic
/// continuation or boundary convergence is asserted.
pub fn hypergeometric_pfq(
    upper: &[Expr],
    lower: &[Expr],
    argument: Expr,
) -> Result<Expr, HypergeometricError> {
    validate_hypergeometric(upper, lower, &argument)?;
    let mut arguments = Vec::with_capacity(upper.len() + lower.len() + 3);
    arguments.push(Expr::integer(upper.len()));
    arguments.push(Expr::integer(lower.len()));
    arguments.extend(upper.iter().cloned());
    arguments.extend(lower.iter().cloned());
    arguments.push(argument.clone());

    let expression = Expr::apply("HypergeometricPFQ", arguments);
    let expression =
        attach_hypergeometric_domain(expression, lower, &argument, upper.len() == lower.len() + 1);
    check_hypergeometric_expression(&expression)?;
    Ok(expression)
}

/// Returns the exact right-hand side of the pFq derivative/shift identity.
///
/// For parameters in the same supported convergence domain as
/// hypergeometric_pfq, this constructs
/// prod(a_i)/prod(b_j) * pFq(a_i+1;b_j+1;x). This helper differentiates with
/// respect to the argument only; it does not install a global chain rule.
pub fn hypergeometric_pfq_derivative(
    upper: &[Expr],
    lower: &[Expr],
    argument: Expr,
) -> Result<Expr, HypergeometricError> {
    validate_hypergeometric(upper, lower, &argument)?;
    let shifted_upper = upper
        .iter()
        .map(|parameter| Expr::add([parameter.clone(), Expr::integer(1)]))
        .collect::<Vec<_>>();
    let shifted_lower = lower
        .iter()
        .map(|parameter| Expr::add([parameter.clone(), Expr::integer(1)]))
        .collect::<Vec<_>>();
    let shifted = hypergeometric_pfq(&shifted_upper, &shifted_lower, argument.clone())?;
    let upper_product = upper.iter().product::<Expr>();
    let lower_product = lower.iter().product::<Expr>();
    let lower_inverse = Expr::pow(lower_product, BigInt::from(-1))?;
    let derivative = Expr::mul([upper_product, lower_inverse, shifted]);
    let derivative =
        attach_hypergeometric_domain(derivative, lower, &argument, upper.len() == lower.len() + 1);
    check_hypergeometric_expression(&derivative)?;
    Ok(derivative)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BesselFamily {
    J,
    I,
    K,
    Y,
}

impl BesselFamily {
    fn head(self) -> &'static str {
        match self {
            Self::J => "BesselJ",
            Self::I => "BesselI",
            Self::K => "BesselK",
            Self::Y => "BesselY",
        }
    }

    fn changes_sign_at_negative_order(self) -> bool {
        matches!(self, Self::J | Self::Y)
    }

    fn derivative_adds_adjacent_orders(self) -> bool {
        matches!(self, Self::I | Self::K)
    }

    fn derivative_negates(self) -> bool {
        matches!(self, Self::K)
    }

    fn recurrence_rhs_negates(self) -> bool {
        matches!(self, Self::K)
    }
}

fn bessel_value(family: BesselFamily, order: i32, argument: Expr) -> Result<Expr, BesselError> {
    check_bessel_order(order)?;
    check_bessel_expression(&argument)?;
    if matches!(family, BesselFamily::Y | BesselFamily::K)
        && let Some(value) = argument.as_rational()
        && !value.is_positive()
    {
        return Err(BesselError::ArgumentOutsideRealDomain {
            argument: value.clone(),
        });
    }

    let magnitude = order.unsigned_abs();
    let mut value = Expr::apply(family.head(), [Expr::integer(magnitude), argument.clone()]);
    if matches!(family, BesselFamily::Y | BesselFamily::K) && argument.as_rational().is_none() {
        value = value.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [argument],
        ));
    }
    if order < 0 && family.changes_sign_at_negative_order() && magnitude % 2 == 1 {
        value = Expr::mul([Expr::integer(-1), value]);
    }
    check_bessel_expression(&value)?;
    Ok(value)
}

fn bessel_derivative(
    family: BesselFamily,
    order: i32,
    argument: Expr,
) -> Result<Expr, BesselError> {
    check_neighboring_orders(order)?;
    check_bessel_expression(&argument)?;
    let previous = bessel_value(family, order - 1, argument.clone())?;
    let next = bessel_value(family, order + 1, argument)?;
    let numerator = if family.derivative_adds_adjacent_orders() {
        Expr::add([previous, next])
    } else {
        Expr::add([previous, Expr::mul([Expr::integer(-1), next])])
    };
    let half = if family.derivative_negates() {
        Expr::rational(-1, 2)?
    } else {
        Expr::rational(1, 2)?
    };
    let derivative = Expr::mul([half, numerator]);
    check_bessel_expression(&derivative)?;
    Ok(derivative)
}

fn bessel_recurrence_rhs(
    family: BesselFamily,
    order: i32,
    argument: Expr,
) -> Result<Expr, BesselError> {
    check_neighboring_orders(order)?;
    check_bessel_expression(&argument)?;
    if let Some(value) = argument.as_rational()
        && value.is_zero()
    {
        return Err(BesselError::ArgumentMustBeNonzero {
            argument: value.clone(),
        });
    }
    let inverse = Expr::pow(argument.clone(), BigInt::from(-1))?;
    let center = bessel_value(family, order, argument)?;
    let mut twice_order = BigInt::from(order) * BigInt::from(2);
    if family.recurrence_rhs_negates() {
        twice_order = -twice_order;
    }
    let rhs = Expr::mul([Expr::integer(twice_order), inverse, center]);
    check_bessel_expression(&rhs)?;
    Ok(rhs)
}

fn check_bessel_order(order: i32) -> Result<(), BesselError> {
    if order.unsigned_abs() > MAX_BESSEL_ORDER {
        return Err(BesselError::ResourceLimit {
            resource: BesselResource::OrderMagnitude,
            limit: MAX_BESSEL_ORDER as usize,
        });
    }
    Ok(())
}

fn check_neighboring_orders(order: i32) -> Result<(), BesselError> {
    check_bessel_order(order)?;
    check_bessel_order(order - 1)?;
    check_bessel_order(order + 1)
}

fn check_bessel_expression(expression: &Expr) -> Result<(), BesselError> {
    if expression.node_count() > MAX_SPECIAL_FUNCTION_EXPRESSION_NODES {
        return Err(BesselError::ResourceLimit {
            resource: BesselResource::ExpressionNodes,
            limit: MAX_SPECIAL_FUNCTION_EXPRESSION_NODES,
        });
    }
    Ok(())
}

fn validate_hypergeometric(
    upper: &[Expr],
    lower: &[Expr],
    argument: &Expr,
) -> Result<(), HypergeometricError> {
    if upper.len() > MAX_HYPERGEOMETRIC_PARAMETER_COUNT {
        return Err(HypergeometricError::ResourceLimit {
            resource: HypergeometricResource::UpperParameters,
            limit: MAX_HYPERGEOMETRIC_PARAMETER_COUNT,
        });
    }
    if lower.len() > MAX_HYPERGEOMETRIC_PARAMETER_COUNT {
        return Err(HypergeometricError::ResourceLimit {
            resource: HypergeometricResource::LowerParameters,
            limit: MAX_HYPERGEOMETRIC_PARAMETER_COUNT,
        });
    }
    if upper.len() > lower.len() + 1 {
        return Err(HypergeometricError::UnsupportedConvergenceClass {
            upper_count: upper.len(),
            lower_count: lower.len(),
        });
    }
    for (index, parameter) in lower.iter().enumerate() {
        if let Some(value) = parameter.as_rational()
            && is_nonpositive_integer(value)
        {
            return Err(HypergeometricError::LowerParameterPole {
                index,
                value: value.clone(),
            });
        }
    }

    let mut input_nodes = 0usize;
    for expression in upper.iter().chain(lower).chain(std::iter::once(argument)) {
        input_nodes = input_nodes.saturating_add(expression.node_count());
        if input_nodes > MAX_SPECIAL_FUNCTION_EXPRESSION_NODES {
            return Err(HypergeometricError::ResourceLimit {
                resource: HypergeometricResource::ExpressionNodes,
                limit: MAX_SPECIAL_FUNCTION_EXPRESSION_NODES,
            });
        }
    }

    if upper.len() == lower.len() + 1
        && let Some(value) = argument.as_rational()
        && value.abs() >= BigRational::one()
    {
        return Err(HypergeometricError::ArgumentOutsideUnitDisk {
            argument: value.clone(),
        });
    }
    Ok(())
}

fn attach_hypergeometric_domain(
    mut expression: Expr,
    lower: &[Expr],
    argument: &Expr,
    requires_unit_disk: bool,
) -> Expr {
    if lower
        .iter()
        .any(|parameter| parameter.as_rational().is_none())
    {
        expression = expression.with_domain_condition(DomainCondition::predicate(
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            lower.iter().cloned(),
        ));
    }
    if requires_unit_disk && argument.as_rational().is_none() {
        expression = expression.with_domain_condition(DomainCondition::predicate(
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            [argument.clone()],
        ));
    }
    expression
}

fn check_hypergeometric_expression(expression: &Expr) -> Result<(), HypergeometricError> {
    if expression.node_count() > MAX_SPECIAL_FUNCTION_EXPRESSION_NODES {
        return Err(HypergeometricError::ResourceLimit {
            resource: HypergeometricResource::ExpressionNodes,
            limit: MAX_SPECIAL_FUNCTION_EXPRESSION_NODES,
        });
    }
    Ok(())
}

fn is_nonpositive_integer(value: &BigRational) -> bool {
    value.denom().is_one() && value.numer() <= &BigInt::zero()
}

#[cfg(test)]
#[path = "bessel_hypergeometric_tests.rs"]
mod tests;
