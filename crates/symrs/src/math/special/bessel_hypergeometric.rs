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
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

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
    /// The exact order is a non-integer outside the supported half-integer table.
    #[error("real Bessel J supports only the exact half-integer orders -1/2 and 1/2, got {order}")]
    UnsupportedHalfIntegerOrder { order: BigRational },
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

/// Constructs the real Bessel J value for the exact half-integer orders ±1/2.
///
/// On x > 0 these satisfy J_(1/2)(x) = sqrt(2/(Pi x)) sin(x) and
/// J_(-1/2)(x) = sqrt(2/(Pi x)) cos(x). Other half-integers are rejected
/// instead of silently widening the integer-order table. Negative exact
/// arguments have no real value in this convention and fail closed.
pub fn bessel_j_half_integer(order: &BigRational, argument: Expr) -> Result<Expr, BesselError> {
    let numerator = order.numer();
    if order.denom() != &BigInt::from(2)
        || (numerator != &BigInt::from(1) && numerator != &BigInt::from(-1))
    {
        return Err(BesselError::UnsupportedHalfIntegerOrder {
            order: order.clone(),
        });
    }
    check_bessel_expression(&argument)?;

    let is_lower = numerator.is_negative();
    if let Some(value) = argument.as_rational() {
        if value.is_negative() || (value.is_zero() && is_lower) {
            return Err(BesselError::ArgumentOutsideRealDomain {
                argument: value.clone(),
            });
        }
        if value.is_zero() {
            return Ok(
                Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned())
            );
        }
    }

    let ratio = Expr::mul([
        Expr::integer(2),
        Expr::pow(Expr::exact_constant(ExactConstant::Pi), -1)?,
        Expr::pow(argument.clone(), BigInt::from(-1))?,
    ]);
    let amplitude = Expr::pow_rational(ratio, BigRational::new(BigInt::from(1), BigInt::from(2)))?;
    let phase = if is_lower {
        Expr::apply("cos", [argument.clone()])
    } else {
        Expr::apply("sin", [argument.clone()])
    };
    let mut value = Expr::mul([amplitude, phase]);
    if argument.as_rational().is_none() {
        value = value.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [argument.clone()],
        ));
    }
    value = value.with_conditions(argument.domain_conditions().iter().cloned());
    check_bessel_expression(&value)?;
    Ok(value)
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
    if let Some(reduced) = elementary_hypergeometric_reduction(upper, lower, &argument)? {
        return Ok(reduced);
    }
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

/// Folds 2F1(1/2, 1; 2; x) to its elementary form 2/(1+sqrt(1-x)).
///
/// The identity holds on the whole open unit disk used by the p=q+1
/// constructor, including x = 0 by continuity. The caller has already
/// validated convergence and lower-parameter poles.
fn elementary_hypergeometric_reduction(
    upper: &[Expr],
    lower: &[Expr],
    argument: &Expr,
) -> Result<Option<Expr>, HypergeometricError> {
    let is_upper_half = upper.len() == 2
        && upper[0]
            .as_rational()
            .is_some_and(|value| value == &BigRational::new(BigInt::from(1), BigInt::from(2)))
        && upper[1]
            .as_rational()
            .is_some_and(|value| value == &BigRational::from_integer(BigInt::from(1)));
    let is_lower_two = lower.len() == 1
        && lower[0]
            .as_rational()
            .is_some_and(|value| value == &BigRational::from_integer(BigInt::from(2)));
    if !is_upper_half || !is_lower_two {
        return Ok(None);
    }

    let radicand = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), argument.clone()]),
    ]);
    let root = Expr::pow_rational(radicand, BigRational::new(BigInt::from(1), BigInt::from(2)))?;
    let denominator = Expr::add([Expr::integer(1), root]);
    let value = Expr::mul([Expr::integer(2), Expr::pow(denominator, -1)?])
        .with_conditions(argument.domain_conditions().iter().cloned());
    let value = attach_hypergeometric_domain(value, lower, argument, true);
    check_hypergeometric_expression(&value)?;
    Ok(Some(value))
}

fn is_nonpositive_integer(value: &BigRational) -> bool {
    value.denom().is_one() && value.numer() <= &BigInt::zero()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn negative(expression: Expr) -> Expr {
        Expr::mul([Expr::integer(-1), expression])
    }

    fn predicate_is_present(expression: &Expr, name: &str, arguments: &[Expr]) -> bool {
        expression
            .domain_conditions()
            .iter()
            .any(|condition| match condition {
                DomainCondition::Predicate {
                    name: actual_name,
                    args,
                } => actual_name.as_ref() == name && args.as_ref() == arguments,
                DomainCondition::NonZero(_) => false,
            })
    }

    fn function_args<'a>(expression: &'a Expr, expected_name: &str) -> &'a [Expr] {
        match expression.view() {
            crate::ExprView::Function { function, args } => {
                assert_eq!(function.name(), expected_name);
                args
            }
            _ => panic!("expected {expected_name} function head, got {expression}"),
        }
    }

    #[test]
    fn bessel_derivative_and_three_term_formula_helpers_are_exact_exprs() {
        let x = symbol("x");
        let j_previous = bessel_j(2, x.clone()).expect("J previous order");
        let j_next = bessel_j(4, x.clone()).expect("J next order");
        assert_eq!(
            bessel_j_derivative(3, x.clone()).expect("J derivative"),
            Expr::mul([
                Expr::rational(1, 2).expect("half"),
                Expr::add([j_previous, negative(j_next)]),
            ])
        );

        let i_previous = bessel_i(2, x.clone()).expect("I previous order");
        let i_next = bessel_i(4, x.clone()).expect("I next order");
        assert_eq!(
            bessel_i_derivative(3, x.clone()).expect("I derivative"),
            Expr::mul([
                Expr::rational(1, 2).expect("half"),
                Expr::add([i_previous, i_next]),
            ])
        );

        let y_previous = bessel_y(2, x.clone()).expect("Y previous order");
        let y_next = bessel_y(4, x.clone()).expect("Y next order");
        assert_eq!(
            bessel_y_derivative(3, x.clone()).expect("Y derivative"),
            Expr::mul([
                Expr::rational(1, 2).expect("half"),
                Expr::add([y_previous, negative(y_next)]),
            ])
        );

        let k_previous = bessel_k(2, x.clone()).expect("K previous order");
        let k_next = bessel_k(4, x.clone()).expect("K next order");
        assert_eq!(
            bessel_k_derivative(3, x.clone()).expect("K derivative"),
            Expr::mul([
                Expr::rational(-1, 2).expect("negative half"),
                Expr::add([k_previous, k_next]),
            ])
        );

        let inverse = Expr::pow(x.clone(), BigInt::from(-1)).expect("x inverse");
        assert_eq!(
            bessel_j_recurrence_rhs(3, x.clone()).expect("J recurrence"),
            Expr::mul([
                Expr::integer(6),
                inverse.clone(),
                bessel_j(3, x.clone()).unwrap()
            ])
        );
        assert_eq!(
            bessel_i_recurrence_rhs(3, x.clone()).expect("I recurrence"),
            Expr::mul([
                Expr::integer(6),
                inverse.clone(),
                bessel_i(3, x.clone()).unwrap()
            ])
        );
        assert_eq!(
            bessel_y_recurrence_rhs(3, x.clone()).expect("Y recurrence"),
            Expr::mul([Expr::integer(6), inverse, bessel_y(3, x).unwrap()])
        );

        let x = symbol("x");
        let inverse = Expr::pow(x.clone(), BigInt::from(-1)).expect("x inverse");
        assert_eq!(
            bessel_k_recurrence_rhs(3, x.clone()).expect("K recurrence"),
            Expr::mul([Expr::integer(-6), inverse, bessel_k(3, x).unwrap(),])
        );
    }

    #[test]
    fn bessel_negative_orders_normalize_with_exact_parity() {
        let x = symbol("x");
        assert_eq!(
            bessel_j(-3, x.clone()).expect("negative J order"),
            negative(bessel_j(3, x.clone()).expect("positive J order"))
        );
        assert_eq!(
            bessel_i(-3, x.clone()).expect("negative I order"),
            bessel_i(3, x.clone()).expect("positive I order")
        );
        assert_eq!(
            bessel_y(-3, x.clone()).expect("negative Y order"),
            negative(bessel_y(3, x).expect("positive Y order"))
        );
        assert_eq!(
            bessel_k(-3, symbol("x")).expect("negative K order"),
            bessel_k(3, symbol("x")).expect("positive K order")
        );
    }

    #[test]
    fn bessel_real_domains_and_resource_limits_are_typed() {
        let x = symbol("x");
        let y = bessel_y(0, x.clone()).expect("symbolic Y");
        assert!(predicate_is_present(
            &y,
            REAL_POSITIVE_DOMAIN_PREDICATE,
            std::slice::from_ref(&x)
        ));
        let k = bessel_k(0, x.clone()).expect("symbolic K");
        assert!(predicate_is_present(
            &k,
            REAL_POSITIVE_DOMAIN_PREDICATE,
            std::slice::from_ref(&x)
        ));
        assert!(matches!(
            bessel_y(0, Expr::integer(0)),
            Err(BesselError::ArgumentOutsideRealDomain { .. })
        ));
        assert!(matches!(
            bessel_y(1, Expr::integer(-1)),
            Err(BesselError::ArgumentOutsideRealDomain { .. })
        ));
        assert!(matches!(
            bessel_k(0, Expr::integer(0)),
            Err(BesselError::ArgumentOutsideRealDomain { .. })
        ));
        assert!(matches!(
            bessel_k(1, Expr::integer(-1)),
            Err(BesselError::ArgumentOutsideRealDomain { .. })
        ));
        assert!(matches!(
            bessel_j_recurrence_rhs(1, Expr::integer(0)),
            Err(BesselError::ArgumentMustBeNonzero { .. })
        ));
        assert!(matches!(
            bessel_j(MAX_BESSEL_ORDER as i32 + 1, symbol("x")),
            Err(BesselError::ResourceLimit {
                resource: BesselResource::OrderMagnitude,
                ..
            })
        ));
        assert!(matches!(
            bessel_j_derivative(MAX_BESSEL_ORDER as i32, symbol("x")),
            Err(BesselError::ResourceLimit {
                resource: BesselResource::OrderMagnitude,
                ..
            })
        ));

        let large = Expr::add(
            (0..=MAX_SPECIAL_FUNCTION_EXPRESSION_NODES)
                .map(|index| Expr::symbol(format!("node_{index}"))),
        );
        assert!(matches!(
            bessel_j(0, large),
            Err(BesselError::ResourceLimit {
                resource: BesselResource::ExpressionNodes,
                ..
            })
        ));
    }

    #[test]
    fn hypergeometric_head_preserves_exact_parameter_layout_and_domain() {
        let a = symbol("a");
        let b = symbol("b");
        let x = symbol("x");
        let value = hypergeometric_pfq(
            std::slice::from_ref(&a),
            std::slice::from_ref(&b),
            x.clone(),
        )
        .expect("1F1 head");
        let args = function_args(&value, "HypergeometricPFQ");
        assert_eq!(args.len(), 5);
        assert_eq!(args[0], Expr::integer(1));
        assert_eq!(args[1], Expr::integer(1));
        assert_eq!(args[2], a);
        assert_eq!(args[3], b);
        assert_eq!(args[4], x);
        assert!(predicate_is_present(
            &value,
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            &[symbol("b")]
        ));

        let c = symbol("c");
        let half = Expr::rational(1, 2).expect("half argument");
        let two_f_one = hypergeometric_pfq(&[symbol("a"), c], &[symbol("b")], half)
            .expect("2F1 inside unit disk");
        assert!(predicate_is_present(
            &two_f_one,
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            &[symbol("b")]
        ));

        let symbolic_argument = symbol("z");
        let two_f_one_symbolic = hypergeometric_pfq(
            &[symbol("a"), symbol("c")],
            &[symbol("b")],
            symbolic_argument.clone(),
        )
        .expect("symbolic 2F1");
        assert!(predicate_is_present(
            &two_f_one_symbolic,
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            std::slice::from_ref(&symbolic_argument)
        ));

        let two_f_one_derivative = hypergeometric_pfq_derivative(
            &[symbol("a"), symbol("c")],
            &[symbol("b")],
            symbolic_argument.clone(),
        )
        .expect("symbolic 2F1 derivative");
        assert!(predicate_is_present(
            &two_f_one_derivative,
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            &[symbol("b")]
        ));
        assert!(predicate_is_present(
            &two_f_one_derivative,
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            std::slice::from_ref(&symbolic_argument)
        ));
    }

    #[test]
    fn hypergeometric_derivative_is_exact_parameter_shift() {
        let a = symbol("a");
        let b = symbol("b");
        let x = symbol("x");
        let derivative = hypergeometric_pfq_derivative(
            std::slice::from_ref(&a),
            std::slice::from_ref(&b),
            x.clone(),
        )
        .expect("1F1 derivative");
        let shifted_upper = Expr::add([a.clone(), Expr::integer(1)]);
        let shifted_lower = Expr::add([b.clone(), Expr::integer(1)]);
        let shifted = hypergeometric_pfq(
            std::slice::from_ref(&shifted_upper),
            std::slice::from_ref(&shifted_lower),
            x.clone(),
        )
        .expect("shifted 1F1");
        let coefficient = Expr::mul([
            a,
            Expr::pow(b.clone(), BigInt::from(-1)).expect("lower reciprocal"),
        ]);
        let expected = Expr::mul([coefficient, shifted]).with_domain_condition(
            DomainCondition::predicate(HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, [b]),
        );
        assert_eq!(derivative, expected);
    }

    #[test]
    fn hypergeometric_unsupported_poles_and_resource_errors_are_explicit() {
        assert!(matches!(
            hypergeometric_pfq(&[symbol("a")], &[Expr::integer(0)], symbol("x")),
            Err(HypergeometricError::LowerParameterPole { index: 0, .. })
        ));
        assert!(matches!(
            hypergeometric_pfq(&[symbol("a")], &[Expr::integer(-2)], symbol("x")),
            Err(HypergeometricError::LowerParameterPole { index: 0, .. })
        ));
        assert!(matches!(
            hypergeometric_pfq(&[symbol("a"), symbol("c")], &[], symbol("x")),
            Err(HypergeometricError::UnsupportedConvergenceClass {
                upper_count: 2,
                lower_count: 0,
            })
        ));
        assert!(matches!(
            hypergeometric_pfq(
                &[symbol("a"), symbol("c")],
                &[symbol("b")],
                Expr::integer(1)
            ),
            Err(HypergeometricError::ArgumentOutsideUnitDisk { .. })
        ));

        let too_many = (0..=MAX_HYPERGEOMETRIC_PARAMETER_COUNT)
            .map(|index| symbol(&format!("a{index}")))
            .collect::<Vec<_>>();
        assert!(matches!(
            hypergeometric_pfq(&too_many, &[], symbol("x")),
            Err(HypergeometricError::ResourceLimit {
                resource: HypergeometricResource::UpperParameters,
                ..
            })
        ));

        let large = Expr::add(
            (0..=MAX_SPECIAL_FUNCTION_EXPRESSION_NODES)
                .map(|index| Expr::symbol(format!("parameter_{index}"))),
        );
        assert!(matches!(
            hypergeometric_pfq(&[large], &[], symbol("x")),
            Err(HypergeometricError::ResourceLimit {
                resource: HypergeometricResource::ExpressionNodes,
                ..
            })
        ));
    }

    #[test]
    fn sympy_probe_outputs_exact_formula_expressions() {
        let x = symbol("x");
        println!(
            "SYMPY_PROBE\tj_derivative\t{}",
            bessel_j_derivative(3, x.clone()).expect("J derivative probe")
        );
        println!(
            "SYMPY_PROBE\tj_recurrence_rhs\t{}",
            bessel_j_recurrence_rhs(3, x.clone()).expect("J recurrence probe")
        );
        println!(
            "SYMPY_PROBE\tj_negative\t{}",
            bessel_j(-3, x.clone()).expect("negative J probe")
        );
        println!(
            "SYMPY_PROBE\ti_derivative\t{}",
            bessel_i_derivative(3, x.clone()).expect("I derivative probe")
        );
        println!(
            "SYMPY_PROBE\ti_recurrence_rhs\t{}",
            bessel_i_recurrence_rhs(3, x.clone()).expect("I recurrence probe")
        );
        println!(
            "SYMPY_PROBE\ti_negative\t{}",
            bessel_i(-3, x.clone()).expect("negative I probe")
        );
        println!(
            "SYMPY_PROBE\ty_derivative\t{}",
            bessel_y_derivative(3, x.clone()).expect("Y derivative probe")
        );
        println!(
            "SYMPY_PROBE\ty_recurrence_rhs\t{}",
            bessel_y_recurrence_rhs(3, x.clone()).expect("Y recurrence probe")
        );
        println!(
            "SYMPY_PROBE\ty_negative\t{}",
            bessel_y(-3, x.clone()).expect("negative Y probe")
        );
        println!(
            "SYMPY_PROBE\tk_derivative\t{}",
            bessel_k_derivative(3, x.clone()).expect("K derivative probe")
        );
        println!(
            "SYMPY_PROBE\tk_recurrence_rhs\t{}",
            bessel_k_recurrence_rhs(3, x.clone()).expect("K recurrence probe")
        );
        println!(
            "SYMPY_PROBE\tk_negative\t{}",
            bessel_k(-3, x.clone()).expect("negative K probe")
        );

        let a = symbol("a");
        let b = symbol("b");
        let one_f_one = hypergeometric_pfq(
            std::slice::from_ref(&a),
            std::slice::from_ref(&b),
            x.clone(),
        )
        .expect("1F1 probe");
        let one_f_one_derivative = hypergeometric_pfq_derivative(
            std::slice::from_ref(&a),
            std::slice::from_ref(&b),
            x.clone(),
        )
        .expect("1F1 derivative probe");
        println!("SYMPY_PROBE\thyper_1f1_value\t{one_f_one}");
        println!("SYMPY_PROBE\thyper_1f1_derivative\t{one_f_one_derivative}");

        let c = symbol("c");
        let two_f_one = hypergeometric_pfq(&[a.clone(), c], std::slice::from_ref(&b), x.clone())
            .expect("2F1 probe");
        let two_f_one_derivative =
            hypergeometric_pfq_derivative(&[a, symbol("c")], std::slice::from_ref(&b), x)
                .expect("2F1 derivative probe");
        println!("SYMPY_PROBE\thyper_2f1_value\t{two_f_one}");
        println!("SYMPY_PROBE\thyper_2f1_derivative\t{two_f_one_derivative}");
    }
    #[test]
    fn bessel_half_integer_orders_use_the_spherical_normalization() {
        let x = symbol("x");
        let half = num_rational::BigRational::new(
            num_bigint::BigInt::from(1),
            num_bigint::BigInt::from(2),
        );
        let value = bessel_j_half_integer(&half, x.clone()).expect("J_1/2");
        let rendered = value.to_string();
        assert!(rendered.contains("sin(x)"), "{rendered}");
        assert!(rendered.contains("Pi"), "{rendered}");
        assert!(predicate_is_present(
            &value,
            REAL_POSITIVE_DOMAIN_PREDICATE,
            std::slice::from_ref(&x)
        ));

        let lower = num_rational::BigRational::new(
            num_bigint::BigInt::from(-1),
            num_bigint::BigInt::from(2),
        );
        let lower_value = bessel_j_half_integer(&lower, symbol("x")).expect("J_-1/2");
        assert!(lower_value.to_string().contains("cos(x)"));
        assert!(matches!(
            bessel_j_half_integer(
                &num_rational::BigRational::new(
                    num_bigint::BigInt::from(3),
                    num_bigint::BigInt::from(2),
                ),
                symbol("x")
            ),
            Err(BesselError::UnsupportedHalfIntegerOrder { .. })
        ));
    }

    #[test]
    fn half_one_one_hypergeometric_reduces_to_the_elementary_root_form() {
        let x = symbol("x");
        let half = Expr::rational(1, 2).expect("half");
        let value = hypergeometric_pfq(
            &[half.clone(), Expr::integer(1)],
            &[Expr::integer(2)],
            x.clone(),
        )
        .expect("elementary 2F1");
        let rendered = value.to_string();
        assert!(!rendered.contains("HypergeometricPFQ"), "{rendered}");
        assert!(predicate_is_present(
            &value,
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            std::slice::from_ref(&x)
        ));

        let at_zero = hypergeometric_pfq(
            &[half.clone(), Expr::integer(1)],
            &[Expr::integer(2)],
            Expr::integer(0),
        )
        .expect("elementary 2F1 at zero");
        assert_eq!(at_zero, Expr::integer(1));

        let untouched = hypergeometric_pfq(&[half, Expr::integer(1)], &[Expr::integer(3)], x)
            .expect("non-matching 2F1");
        assert!(untouched.to_string().contains("HypergeometricPFQ"));
    }
}
