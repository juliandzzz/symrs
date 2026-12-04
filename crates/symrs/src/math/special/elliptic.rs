//! Exact elliptic and generalized-hypergeometric function heads and derivatives.
//!
//! Exact constructors and derivative rules are shared by calculus and the Rubi DSL.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::expr::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::math::domain_predicates::{
    HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprError};

/// Real domain predicate for EllipticF and EllipticE, with arguments (phi, k).
/// It asserts real arguments and |k| < 1, a sufficient nonsingular domain for
/// every real amplitude.
pub const ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE: &str =
    "symrs::math::elliptic_integral_real_domain";

/// Conservative real domain predicate for EllipticPi, with arguments (n, phi,
/// k). It asserts real arguments, n < 1, and |k| < 1.
pub const ELLIPTIC_PI_REAL_DOMAIN_PREDICATE: &str = "symrs::math::elliptic_pi_real_domain";

/// Errors from exact special-function constructors and derivative helpers.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SpecialEllipticError {
    /// A fixed-arity function received a malformed argument list.
    #[error("{function} expects {expected} arguments, received {actual}")]
    InvalidArity {
        /// Function whose arguments were checked.
        function: &'static str,
        /// Required argument count.
        expected: usize,
        /// Supplied argument count.
        actual: usize,
    },
    /// An exact rational input is known to be outside the supported real domain.
    #[error("{function} argument {argument}={value} is outside the supported real domain")]
    ArgumentOutsideRealDomain {
        /// Function whose domain was checked.
        function: &'static str,
        /// Argument name.
        argument: &'static str,
        /// Exact offending value.
        value: Expr,
    },
    /// The requested derivative or argument shape is intentionally unsupported.
    #[error("{function} does not support {feature}")]
    Unsupported {
        /// Function involved in the unsupported operation.
        function: &'static str,
        /// Unsupported operation or argument shape.
        feature: &'static str,
    },
    /// A derivative argument index is outside the function's arity.
    #[error("{function} has no argument at index {index} (arity {arity})")]
    InvalidDerivativeArgument {
        /// Function being differentiated.
        function: &'static str,
        /// Requested zero-based argument index.
        index: usize,
        /// Number of function arguments.
        arity: usize,
    },
    /// An Expr constructor rejected a generated exact expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

pub(crate) use crate::io::EllipticParameterHead;

impl EllipticParameterHead {
    pub(crate) fn amplitude_derivative(
        self,
        args: &[Expr],
    ) -> Result<(usize, Expr), SpecialEllipticError> {
        let name = self.surface_name();
        require_arity(name, args, self.arity())?;
        let (index, phi, parameter, characteristic) = match args {
            [phi, parameter] => (0, phi, parameter, None),
            [characteristic, phi, parameter] => (1, phi, parameter, Some(characteristic)),
            _ => unreachable!("parameter-form elliptic arity was validated"),
        };

        let mut conditions = Vec::new();
        // m < 1 (and n < 1 for Pi) suffices for every real amplitude.
        for (label, value) in [("m", Some(parameter)), ("n", characteristic)] {
            let Some(value) = value else { continue };
            if let Some(rational) = value.as_rational() {
                if rational >= &BigRational::one() {
                    return Err(outside_domain(name, label, value));
                }
            } else {
                conditions.push(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [elliptic_factor(value.clone(), Expr::integer(1))],
                ));
            }
        }

        let sine_squared = sine_squared(phi)?;
        let radicand = elliptic_factor(parameter.clone(), sine_squared.clone());
        let power = if matches!(self, Self::E) { 1 } else { -1 };
        let amplitude = Expr::pow_rational(radicand, rational_power(power, 2))?;
        let partial = if let Some(characteristic) = characteristic {
            Expr::mul([
                amplitude,
                Expr::pow(elliptic_factor(characteristic.clone(), sine_squared), -1)?,
            ])
        } else {
            amplitude
        };
        Ok((index, partial.with_conditions(conditions)))
    }
}

/// Constructs the exact EllipticF(phi, k) representation.
pub fn elliptic_f(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    require_arity("EllipticF", arguments, 2)?;
    let [phi, modulus] = arguments else {
        unreachable!("EllipticF arity was validated")
    };
    validate_modulus("EllipticF", modulus)?;
    let value = Expr::apply("EllipticF", arguments.iter().cloned());
    Ok(attach_elliptic_integral_domain(value, phi, modulus))
}

/// Constructs the exact EllipticE(phi, k) representation.
pub fn elliptic_e(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    require_arity("EllipticE", arguments, 2)?;
    let [phi, modulus] = arguments else {
        unreachable!("EllipticE arity was validated")
    };
    validate_modulus("EllipticE", modulus)?;
    let value = Expr::apply("EllipticE", arguments.iter().cloned());
    Ok(attach_elliptic_integral_domain(value, phi, modulus))
}

/// Constructs the exact EllipticPi(n, phi, k) representation.
///
/// The conservative real domain n < 1 and |k| < 1 avoids singularities in the
/// defining integral for all real amplitudes.
pub fn elliptic_pi(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    require_arity("EllipticPi", arguments, 3)?;
    let [characteristic, phi, modulus] = arguments else {
        unreachable!("EllipticPi arity was validated")
    };
    validate_modulus("EllipticPi", modulus)?;
    validate_characteristic(characteristic)?;
    let value = Expr::apply("EllipticPi", arguments.iter().cloned());
    Ok(attach_elliptic_pi_domain(
        value,
        characteristic,
        phi,
        modulus,
    ))
}

/// Returns the derivative with respect to EllipticF argument 0 (phi).
/// Derivatives with respect to argument 1 (k) are typed Unsupported.
pub fn elliptic_f_derivative(
    arguments: &[Expr],
    argument_index: usize,
) -> Result<Expr, SpecialEllipticError> {
    let _ = elliptic_f(arguments)?;
    let [phi, modulus] = arguments else {
        unreachable!("EllipticF arity was validated")
    };
    match argument_index {
        0 => {
            let derivative =
                Expr::pow_rational(elliptic_radicand(phi, modulus)?, rational_power(-1, 2))?;
            Ok(attach_elliptic_integral_domain(derivative, phi, modulus))
        }
        1 => Err(unsupported(
            "EllipticF",
            "the parameter derivative with respect to k",
        )),
        _ => Err(invalid_derivative_argument("EllipticF", argument_index, 2)),
    }
}

/// Returns the derivative with respect to EllipticE argument 0 (phi).
/// Derivatives with respect to argument 1 (k) are typed Unsupported.
pub fn elliptic_e_derivative(
    arguments: &[Expr],
    argument_index: usize,
) -> Result<Expr, SpecialEllipticError> {
    let _ = elliptic_e(arguments)?;
    let [phi, modulus] = arguments else {
        unreachable!("EllipticE arity was validated")
    };
    match argument_index {
        0 => {
            let derivative =
                Expr::pow_rational(elliptic_radicand(phi, modulus)?, rational_power(1, 2))?;
            Ok(attach_elliptic_integral_domain(derivative, phi, modulus))
        }
        1 => Err(unsupported(
            "EllipticE",
            "the parameter derivative with respect to k",
        )),
        _ => Err(invalid_derivative_argument("EllipticE", argument_index, 2)),
    }
}

/// Returns the derivative with respect to EllipticPi argument 1 (phi).
/// Derivatives with respect to arguments 0 (n) and 2 (k) are typed Unsupported.
pub fn elliptic_pi_derivative(
    arguments: &[Expr],
    argument_index: usize,
) -> Result<Expr, SpecialEllipticError> {
    let _ = elliptic_pi(arguments)?;
    let [characteristic, phi, modulus] = arguments else {
        unreachable!("EllipticPi arity was validated")
    };
    match argument_index {
        1 => {
            let characteristic_factor = elliptic_factor(characteristic.clone(), sine_squared(phi)?);
            let reciprocal_characteristic = Expr::pow(characteristic_factor, -1)?;
            let reciprocal_sqrt =
                Expr::pow_rational(elliptic_radicand(phi, modulus)?, rational_power(-1, 2))?;
            let derivative = Expr::mul([reciprocal_characteristic, reciprocal_sqrt]);
            Ok(attach_elliptic_pi_domain(
                derivative,
                characteristic,
                phi,
                modulus,
            ))
        }
        0 => Err(unsupported(
            "EllipticPi",
            "the parameter derivative with respect to n",
        )),
        2 => Err(unsupported(
            "EllipticPi",
            "the parameter derivative with respect to k",
        )),
        _ => Err(invalid_derivative_argument("EllipticPi", argument_index, 3)),
    }
}

/// Constructs exact Hypergeometric2F1(a, b; c; x) on its power-series domain.
pub fn hypergeometric_2f1(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    validate_hypergeometric_2f1(arguments)?;
    let value = Expr::apply("Hypergeometric2F1", arguments.iter().cloned());
    Ok(attach_hypergeometric_2f1_domain(value, arguments))
}

/// Returns (a*b/c) * Hypergeometric2F1(a+1, b+1; c+1; x).
/// The c != 0 condition is represented by Expr's exact reciprocal constructor.
pub fn hypergeometric_2f1_x_derivative(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    validate_hypergeometric_2f1(arguments)?;
    let [a, b, c, x] = arguments else {
        unreachable!("2F1 arity was validated")
    };
    let shifted = [
        Expr::add([a.clone(), Expr::integer(1)]),
        Expr::add([b.clone(), Expr::integer(1)]),
        Expr::add([c.clone(), Expr::integer(1)]),
        x.clone(),
    ];
    let shifted_value = hypergeometric_2f1(&shifted)?;
    let derivative = Expr::mul([
        a.clone(),
        b.clone(),
        Expr::pow(c.clone(), BigInt::from(-1))?,
        shifted_value,
    ]);
    Ok(attach_hypergeometric_2f1_domain(derivative, arguments))
}

/// Applies the chain rule to the 2F1 argument derivative using the supplied dx.
pub fn hypergeometric_2f1_chain_derivative(
    arguments: &[Expr],
    dx: Expr,
) -> Result<Expr, SpecialEllipticError> {
    Ok(Expr::mul([hypergeometric_2f1_x_derivative(arguments)?, dx]))
}

/// Constructs exact AppellF1(a; b1, b2; c; x, y) on its double-series domain.
/// Argument lists of any length other than six are typed Unsupported.
pub fn appell_f1(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    validate_appell_f1(arguments)?;
    let value = Expr::apply("AppellF1", arguments.iter().cloned());
    Ok(attach_appell_f1_domain(value, arguments))
}

/// Returns the AppellF1 partial derivative with respect to x (argument 4).
pub fn appell_f1_x_derivative(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    validate_appell_f1(arguments)?;
    let [a, b1, b2, c, x, y] = arguments else {
        unreachable!("AppellF1 arity was validated")
    };
    let shifted = [
        Expr::add([a.clone(), Expr::integer(1)]),
        Expr::add([b1.clone(), Expr::integer(1)]),
        b2.clone(),
        Expr::add([c.clone(), Expr::integer(1)]),
        x.clone(),
        y.clone(),
    ];
    let shifted_value = appell_f1(&shifted)?;
    let derivative = Expr::mul([
        a.clone(),
        b1.clone(),
        Expr::pow(c.clone(), BigInt::from(-1))?,
        shifted_value,
    ]);
    Ok(attach_appell_f1_domain(derivative, arguments))
}

/// Returns the AppellF1 partial derivative with respect to y (argument 5).
pub fn appell_f1_y_derivative(arguments: &[Expr]) -> Result<Expr, SpecialEllipticError> {
    validate_appell_f1(arguments)?;
    let [a, b1, b2, c, x, y] = arguments else {
        unreachable!("AppellF1 arity was validated")
    };
    let shifted = [
        Expr::add([a.clone(), Expr::integer(1)]),
        b1.clone(),
        Expr::add([b2.clone(), Expr::integer(1)]),
        Expr::add([c.clone(), Expr::integer(1)]),
        x.clone(),
        y.clone(),
    ];
    let shifted_value = appell_f1(&shifted)?;
    let derivative = Expr::mul([
        a.clone(),
        b2.clone(),
        Expr::pow(c.clone(), BigInt::from(-1))?,
        shifted_value,
    ]);
    Ok(attach_appell_f1_domain(derivative, arguments))
}

fn validate_hypergeometric_2f1(arguments: &[Expr]) -> Result<(), SpecialEllipticError> {
    require_arity("Hypergeometric2F1", arguments, 4)?;
    if is_nonpositive_integer(&arguments[2]) {
        return Err(outside_domain("Hypergeometric2F1", "c", &arguments[2]));
    }
    validate_open_unit_argument("Hypergeometric2F1", "x", &arguments[3])
}

fn validate_appell_f1(arguments: &[Expr]) -> Result<(), SpecialEllipticError> {
    if arguments.len() != 6 {
        return Err(unsupported(
            "AppellF1",
            "an argument list with ambiguous arity",
        ));
    }
    if is_nonpositive_integer(&arguments[3]) {
        return Err(outside_domain("AppellF1", "c", &arguments[3]));
    }
    validate_open_unit_argument("AppellF1", "x", &arguments[4])?;
    validate_open_unit_argument("AppellF1", "y", &arguments[5])
}

fn require_arity(
    function: &'static str,
    arguments: &[Expr],
    expected: usize,
) -> Result<(), SpecialEllipticError> {
    if arguments.len() == expected {
        Ok(())
    } else {
        Err(SpecialEllipticError::InvalidArity {
            function,
            expected,
            actual: arguments.len(),
        })
    }
}

fn validate_modulus(function: &'static str, modulus: &Expr) -> Result<(), SpecialEllipticError> {
    if modulus
        .as_rational()
        .is_some_and(|value| value.abs() >= BigRational::one())
    {
        Err(outside_domain(function, "k", modulus))
    } else {
        Ok(())
    }
}

fn validate_characteristic(characteristic: &Expr) -> Result<(), SpecialEllipticError> {
    if characteristic
        .as_rational()
        .is_some_and(|value| value >= &BigRational::one())
    {
        Err(outside_domain("EllipticPi", "n", characteristic))
    } else {
        Ok(())
    }
}

fn validate_open_unit_argument(
    function: &'static str,
    argument: &'static str,
    value: &Expr,
) -> Result<(), SpecialEllipticError> {
    if value
        .as_rational()
        .is_some_and(|value| value.abs() >= BigRational::one())
    {
        Err(outside_domain(function, argument, value))
    } else {
        Ok(())
    }
}

fn is_nonpositive_integer(value: &Expr) -> bool {
    value.as_rational().is_some_and(|value| {
        value.denom().is_one() && (value.numer().is_zero() || value.numer().is_negative())
    })
}

fn attach_elliptic_integral_domain(value: Expr, phi: &Expr, modulus: &Expr) -> Expr {
    let value = value
        .with_conditions(phi.domain_conditions().iter().cloned())
        .with_conditions(modulus.domain_conditions().iter().cloned());
    if phi.as_rational().is_none() || modulus.as_rational().is_none() {
        value.with_domain_condition(DomainCondition::predicate(
            ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
            [phi.clone(), modulus.clone()],
        ))
    } else {
        value
    }
}

fn attach_elliptic_pi_domain(
    value: Expr,
    characteristic: &Expr,
    phi: &Expr,
    modulus: &Expr,
) -> Expr {
    let value = value
        .with_conditions(characteristic.domain_conditions().iter().cloned())
        .with_conditions(phi.domain_conditions().iter().cloned())
        .with_conditions(modulus.domain_conditions().iter().cloned());
    if characteristic.as_rational().is_none()
        || phi.as_rational().is_none()
        || modulus.as_rational().is_none()
    {
        value.with_domain_condition(DomainCondition::predicate(
            ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
            [characteristic.clone(), phi.clone(), modulus.clone()],
        ))
    } else {
        value
    }
}

fn attach_hypergeometric_2f1_domain(value: Expr, arguments: &[Expr]) -> Expr {
    let mut value = with_argument_conditions(value, arguments);
    let c = &arguments[2];
    let x = &arguments[3];
    if c.as_rational().is_none() {
        value = value.with_domain_condition(DomainCondition::predicate(
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            [c.clone()],
        ));
    }
    if x.as_rational().is_none() {
        value = value.with_domain_condition(DomainCondition::predicate(
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            [x.clone()],
        ));
    }
    value
}

fn attach_appell_f1_domain(value: Expr, arguments: &[Expr]) -> Expr {
    let mut value = with_argument_conditions(value, arguments);
    let c = &arguments[3];
    if c.as_rational().is_none() {
        value = value.with_domain_condition(DomainCondition::predicate(
            HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
            [c.clone()],
        ));
    }
    for argument in &arguments[4..6] {
        if argument.as_rational().is_none() {
            value = value.with_domain_condition(DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            ));
        }
    }
    value
}

fn with_argument_conditions(value: Expr, arguments: &[Expr]) -> Expr {
    value.with_conditions(
        arguments
            .iter()
            .flat_map(|argument| argument.domain_conditions().iter().cloned()),
    )
}

fn elliptic_radicand(phi: &Expr, modulus: &Expr) -> Result<Expr, SpecialEllipticError> {
    Ok(elliptic_factor(
        Expr::pow(modulus.clone(), 2)?,
        sine_squared(phi)?,
    ))
}

fn elliptic_factor(coefficient: Expr, factor: Expr) -> Expr {
    Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), coefficient, factor]),
    ])
}

fn sine_squared(phi: &Expr) -> Result<Expr, SpecialEllipticError> {
    Ok(Expr::pow(Expr::apply("sin", [phi.clone()]), 2)?)
}

fn rational_power(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn outside_domain(
    function: &'static str,
    argument: &'static str,
    value: &Expr,
) -> SpecialEllipticError {
    SpecialEllipticError::ArgumentOutsideRealDomain {
        function,
        argument,
        value: value.clone(),
    }
}

fn unsupported(function: &'static str, feature: &'static str) -> SpecialEllipticError {
    SpecialEllipticError::Unsupported { function, feature }
}

fn invalid_derivative_argument(
    function: &'static str,
    index: usize,
    arity: usize,
) -> SpecialEllipticError {
    SpecialEllipticError::InvalidDerivativeArgument {
        function,
        index,
        arity,
    }
}

#[cfg(test)]
#[path = "elliptic_tests.rs"]
mod tests;
