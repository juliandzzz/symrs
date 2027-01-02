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
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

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

/// Constructs the complete elliptic integral K in the parameter convention.
///
/// For 0 <= m < 1 this is EllipticF(Pi/2, sqrt(m)). For negative rational m
/// the real identity K(m) = K(m/(m-1))/sqrt(1-m) maps the parameter into
/// (0, 1), so the value stays real and exactly evaluable. Parameters at or
/// above one are outside the supported real domain.
pub fn complete_elliptic_k(parameter: Expr) -> Result<Expr, SpecialEllipticError> {
    let Some(value) = parameter.as_rational() else {
        return elliptic_f(&[
            half_pi(),
            Expr::pow_rational(parameter, rational_power(1, 2))?,
        ]);
    };
    if value >= &BigRational::one() {
        return Err(outside_domain("EllipticK", "m", &parameter));
    }
    if value < &BigRational::zero() {
        let shifted = value.clone() / (value.clone() - BigRational::one());
        let shifted_parameter = Expr::from_rational(shifted)?;
        let inner = elliptic_f(&[
            half_pi(),
            Expr::pow_rational(shifted_parameter, rational_power(1, 2))?,
        ])?;
        let scale = Expr::pow_rational(
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), parameter.clone()]),
            ]),
            BigRational::new(BigInt::from(-1), BigInt::from(2)),
        )?;
        return Ok(Expr::mul([scale, inner])
            .with_conditions(parameter.domain_conditions().iter().cloned()));
    }
    elliptic_f(&[
        half_pi(),
        Expr::pow_rational(parameter, rational_power(1, 2))?,
    ])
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

/// Returns the derivative with respect to EllipticF argument 0 (phi) or,
/// for argument 1 (k), the exact parameter derivative
/// (E(phi,k) - (1-k^2)F(phi,k))/(k(1-k^2)) minus the amplitude-boundary term.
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
        1 => {
            if modulus.as_rational().is_some_and(Zero::is_zero) {
                // The amplitude integrand is even in k, so dF/dk vanishes at k=0.
                return Ok(attach_elliptic_integral_domain(
                    Expr::integer(0),
                    phi,
                    modulus,
                ));
            }
            let elliptic_e_value = elliptic_e(arguments)?;
            let elliptic_f_value = elliptic_f(arguments)?;
            let modulus_squared = Expr::pow(modulus.clone(), 2)?;
            let one_minus_squared = Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), modulus_squared]),
            ]);
            let numerator = Expr::add([
                elliptic_e_value,
                Expr::mul([
                    Expr::integer(-1),
                    one_minus_squared.clone(),
                    elliptic_f_value,
                ]),
            ]);
            let first = Expr::mul([
                numerator,
                Expr::pow(modulus.clone(), -1)?,
                Expr::pow(one_minus_squared.clone(), -1)?,
            ]);
            let derivative = if phi == &half_pi() {
                // cos(pi/2) = 0 removes the amplitude-boundary term exactly.
                first
            } else {
                let boundary = Expr::mul([
                    modulus.clone(),
                    Expr::apply("sin", [phi.clone()]),
                    Expr::apply("cos", [phi.clone()]),
                    Expr::pow(one_minus_squared, -1)?,
                    Expr::pow_rational(elliptic_radicand(phi, modulus)?, rational_power(-1, 2))?,
                ]);
                Expr::add([first, Expr::mul([Expr::integer(-1), boundary])])
            };
            Ok(attach_elliptic_integral_domain(derivative, phi, modulus))
        }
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

pub(in crate::math) fn half_pi() -> Expr {
    Expr::mul([
        Expr::rational(1, 2).expect("nonzero denominator"),
        Expr::exact_constant(ExactConstant::Pi),
    ])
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
mod tests {
    use super::{
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        SpecialEllipticError, appell_f1, appell_f1_x_derivative, appell_f1_y_derivative,
        complete_elliptic_k, elliptic_e, elliptic_e_derivative, elliptic_f, elliptic_f_derivative,
        elliptic_pi, elliptic_pi_derivative, hypergeometric_2f1,
        hypergeometric_2f1_chain_derivative, hypergeometric_2f1_x_derivative,
    };
    use crate::{DomainCondition, ExactConstant, Expr, ExprView, Symbol, differentiate};

    fn symbol(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn rational_power(base: Expr, numerator: i64, denominator: i64) -> Expr {
        Expr::pow_rational(
            base,
            num_rational::BigRational::new(
                num_bigint::BigInt::from(numerator),
                num_bigint::BigInt::from(denominator),
            ),
        )
        .expect("valid exact rational power")
    }

    fn function_factor_arguments<'a>(expression: &'a Expr, name: &str) -> &'a [Expr] {
        let factors = match expression.view() {
            ExprView::Mul(factors) => factors,
            _ => panic!("expected a product containing {name}"),
        };
        factors
            .iter()
            .find_map(|factor| match factor.view() {
                ExprView::Function { function, args } if function.name() == name => Some(args),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected {name} factor in {expression}"))
    }

    fn assert_function_application(expression: &Expr, name: &str, expected: &[Expr]) {
        match expression.view() {
            ExprView::Function { function, args } => {
                assert_eq!(function.name(), name);
                assert_eq!(args, expected);
            }
            _ => panic!("expected {name} application, got {expression}"),
        }
    }

    #[test]
    fn hypergeometric_2f1_derivative_is_exact_parameter_shift() {
        let a = symbol("a");
        let b = symbol("b");
        let c = symbol("c");
        let x = symbol("x");
        let arguments = [a.clone(), b.clone(), c.clone(), x.clone()];
        let derivative = hypergeometric_2f1_x_derivative(&arguments).expect("2F1 derivative");
        let shifted_arguments = [
            Expr::add([a.clone(), Expr::integer(1)]),
            Expr::add([b.clone(), Expr::integer(1)]),
            Expr::add([c.clone(), Expr::integer(1)]),
            x.clone(),
        ];
        let shifted = hypergeometric_2f1(&shifted_arguments).expect("shifted 2F1");
        let expected = Expr::mul([
            a,
            b,
            Expr::pow(c.clone(), -1).expect("symbolic c reciprocal"),
            shifted,
        ])
        .with_domain_condition(DomainCondition::NonZero(c.clone()))
        .with_domain_condition(DomainCondition::predicate(
            "symrs::math::hypergeometric_lower_parameters_regular",
            [c.clone()],
        ));

        assert_eq!(derivative, expected);
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(c))
        );
        let chain = hypergeometric_2f1_chain_derivative(&arguments, symbol("dx"))
            .expect("chain derivative");
        assert_eq!(chain, derivative * symbol("dx"));
    }

    #[test]
    fn elliptic_amplitude_derivatives_have_exact_sqrt_factors() {
        let phi = symbol("phi");
        let modulus = symbol("k");
        let sine_squared = Expr::pow(Expr::apply("sin", [phi.clone()]), 2).expect("sin squared");
        let modulus_squared = Expr::pow(modulus.clone(), 2).expect("k squared");
        let radicand = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), modulus_squared, sine_squared.clone()]),
        ]);
        let elliptic_args = [phi.clone(), modulus.clone()];

        let f_derivative = elliptic_f_derivative(&elliptic_args, 0).expect("EllipticF amplitude");
        assert_eq!(
            f_derivative,
            rational_power(radicand.clone(), -1, 2).with_domain_condition(
                DomainCondition::predicate(
                    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
                    [phi.clone(), modulus.clone()],
                ),
            )
        );
        let e_derivative = elliptic_e_derivative(&elliptic_args, 0).expect("EllipticE amplitude");
        assert_eq!(
            e_derivative,
            rational_power(radicand.clone(), 1, 2).with_domain_condition(
                DomainCondition::predicate(
                    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
                    [phi.clone(), modulus.clone()],
                ),
            )
        );

        let characteristic = symbol("n");
        let pi_args = [characteristic.clone(), phi.clone(), modulus.clone()];
        let pi_derivative = elliptic_pi_derivative(&pi_args, 1).expect("EllipticPi amplitude");
        let characteristic_factor = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), characteristic.clone(), sine_squared]),
        ]);
        let expected_pi = Expr::mul([
            Expr::pow(characteristic_factor, -1).expect("Pi denominator reciprocal"),
            rational_power(radicand, -1, 2),
        ])
        .with_domain_condition(DomainCondition::predicate(
            ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
            [characteristic, phi, modulus],
        ));
        assert_eq!(pi_derivative, expected_pi);
    }

    #[test]
    fn real_domain_conditions_are_attached_and_input_conditions_preserved() {
        let source_condition = DomainCondition::predicate("test::source", [symbol("u")]);
        let phi = symbol("phi").with_domain_condition(source_condition.clone());
        let modulus = symbol("k");
        let args = [phi.clone(), modulus.clone()];
        let f = elliptic_f(&args).expect("symbolic EllipticF");
        let e = elliptic_e(&args).expect("symbolic EllipticE");
        for value in [&f, &e] {
            assert!(value.domain_conditions().contains(&source_condition));
            assert!(
                value
                    .domain_conditions()
                    .contains(&DomainCondition::predicate(
                        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
                        [phi.clone(), modulus.clone()],
                    ))
            );
        }
        let characteristic = symbol("n");
        let pi = elliptic_pi(&[characteristic.clone(), phi.clone(), modulus.clone()])
            .expect("symbolic EllipticPi");
        assert!(pi.domain_conditions().contains(&source_condition));
        assert!(pi.domain_conditions().contains(&DomainCondition::predicate(
            ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
            [characteristic, phi, modulus],
        )));

        let hyper = hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), symbol("x")])
            .expect("symbolic 2F1");
        assert!(hyper.domain_conditions().iter().any(|condition| matches!(
            condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == "symrs::math::hypergeometric_lower_parameters_regular"
                    && args.as_ref() == [symbol("c")]
        )));
        assert!(hyper.domain_conditions().iter().any(|condition| matches!(
            condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == "symrs::math::real_open_unit_interval"
                    && args.as_ref() == [symbol("x")]
        )));
        let appell = appell_f1(&[
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x"),
            symbol("y"),
        ])
        .expect("symbolic AppellF1");
        assert!(appell.domain_conditions().iter().any(|condition| matches!(
            condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == "symrs::math::real_open_unit_interval"
                    && args.as_ref() == [symbol("y")]
        )));
    }

    #[test]
    fn constructors_preserve_function_names_and_argument_order() {
        let elliptic_args = [symbol("phi"), symbol("k")];
        let elliptic_f_value = elliptic_f(&elliptic_args).expect("EllipticF constructor");
        let elliptic_e_value = elliptic_e(&elliptic_args).expect("EllipticE constructor");
        assert_function_application(&elliptic_f_value, "EllipticF", &elliptic_args);
        assert_function_application(&elliptic_e_value, "EllipticE", &elliptic_args);

        let pi_args = [symbol("n"), symbol("phi"), symbol("k")];
        let pi_value = elliptic_pi(&pi_args).expect("EllipticPi constructor");
        assert_function_application(&pi_value, "EllipticPi", &pi_args);

        let hypergeometric_args = [symbol("a"), symbol("b"), symbol("c"), symbol("x")];
        let hypergeometric_value =
            hypergeometric_2f1(&hypergeometric_args).expect("2F1 constructor");
        assert_function_application(
            &hypergeometric_value,
            "Hypergeometric2F1",
            &hypergeometric_args,
        );

        let appell_args = [
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x"),
            symbol("y"),
        ];
        let appell_value = appell_f1(&appell_args).expect("AppellF1 constructor");
        assert_function_application(&appell_value, "AppellF1", &appell_args);
    }

    #[test]
    fn constructors_preserve_domain_conditions_from_arguments() {
        let phi = symbol("phi").with_domain_condition(DomainCondition::NonZero(symbol("phi")));
        let elliptic =
            elliptic_f(&[phi, symbol("k")]).expect("EllipticF with a constrained argument");
        assert!(
            elliptic
                .domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("phi")))
        );

        let x = symbol("x").with_domain_condition(DomainCondition::NonZero(symbol("x")));
        let hypergeometric =
            hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), x.clone()])
                .expect("2F1 with a constrained argument");
        assert!(
            hypergeometric
                .domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("x")))
        );
        let derivative =
            hypergeometric_2f1_x_derivative(&[symbol("a"), symbol("b"), symbol("c"), x])
                .expect("2F1 derivative retains argument conditions");
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("x")))
        );

        let y = symbol("y").with_domain_condition(DomainCondition::NonZero(symbol("y")));
        let appell = appell_f1(&[
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x"),
            y,
        ])
        .expect("AppellF1 with a constrained argument");
        assert!(
            appell
                .domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("y")))
        );
    }

    #[test]
    fn appell_f1_partials_use_standard_parameter_shifts() {
        let args = [
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x"),
            symbol("y"),
        ];
        let dx = appell_f1_x_derivative(&args).expect("AppellF1 x partial");
        let dy = appell_f1_y_derivative(&args).expect("AppellF1 y partial");
        let source = appell_f1(&args).expect("AppellF1 source");
        let shifted_x_value = appell_f1(&[
            Expr::add([symbol("a"), Expr::integer(1)]),
            Expr::add([symbol("b1"), Expr::integer(1)]),
            symbol("b2"),
            Expr::add([symbol("c"), Expr::integer(1)]),
            symbol("x"),
            symbol("y"),
        ])
        .expect("shifted x AppellF1");
        let expected_dx = Expr::mul([
            symbol("a"),
            symbol("b1"),
            Expr::pow(symbol("c"), -1).expect("c reciprocal"),
            shifted_x_value,
        ])
        .with_conditions(source.domain_conditions().iter().cloned());
        let shifted_y_value = appell_f1(&[
            Expr::add([symbol("a"), Expr::integer(1)]),
            symbol("b1"),
            Expr::add([symbol("b2"), Expr::integer(1)]),
            Expr::add([symbol("c"), Expr::integer(1)]),
            symbol("x"),
            symbol("y"),
        ])
        .expect("shifted y AppellF1");
        let expected_dy = Expr::mul([
            symbol("a"),
            symbol("b2"),
            Expr::pow(symbol("c"), -1).expect("c reciprocal"),
            shifted_y_value,
        ])
        .with_conditions(source.domain_conditions().iter().cloned());
        assert_eq!(dx, expected_dx);
        assert_eq!(dy, expected_dy);

        let shifted_x = function_factor_arguments(&dx, "AppellF1");
        assert_eq!(shifted_x[0], Expr::add([symbol("a"), Expr::integer(1)]));
        assert_eq!(shifted_x[1], Expr::add([symbol("b1"), Expr::integer(1)]));
        assert_eq!(shifted_x[2], symbol("b2"));
        assert_eq!(shifted_x[3], Expr::add([symbol("c"), Expr::integer(1)]));
        let shifted_y = function_factor_arguments(&dy, "AppellF1");
        assert_eq!(shifted_y[0], Expr::add([symbol("a"), Expr::integer(1)]));
        assert_eq!(shifted_y[1], symbol("b1"));
        assert_eq!(shifted_y[2], Expr::add([symbol("b2"), Expr::integer(1)]));
        assert_eq!(shifted_y[3], Expr::add([symbol("c"), Expr::integer(1)]));
        assert!(
            dx.domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("c")))
        );
        assert!(
            dy.domain_conditions()
                .contains(&DomainCondition::NonZero(symbol("c")))
        );
    }

    #[test]
    fn invalid_inputs_and_unsupported_operations_are_typed() {
        assert!(matches!(
            elliptic_f(&[symbol("phi"), Expr::integer(1)]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "EllipticF",
                argument: "k",
                ..
            })
        ));
        assert!(matches!(
            elliptic_pi(&[Expr::integer(1), symbol("phi"), symbol("k")]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "EllipticPi",
                argument: "n",
                ..
            })
        ));
        assert!(matches!(
            elliptic_f(&[symbol("phi")]),
            Err(SpecialEllipticError::InvalidArity {
                function: "EllipticF",
                expected: 2,
                actual: 1,
            })
        ));
        assert!(matches!(
            appell_f1(&[
                symbol("a"),
                symbol("b1"),
                symbol("b2"),
                symbol("c"),
                symbol("x")
            ]),
            Err(SpecialEllipticError::Unsupported {
                function: "AppellF1",
                feature: "an argument list with ambiguous arity",
            })
        ));
        let parameter_derivative =
            elliptic_f_derivative(&[symbol("phi"), symbol("k")], 1).expect("dF/dk");
        assert!(parameter_derivative.to_string().contains("EllipticE"));
        assert!(matches!(
            elliptic_pi_derivative(&[symbol("n"), symbol("phi"), symbol("k")], 0),
            Err(SpecialEllipticError::Unsupported {
                function: "EllipticPi",
                feature: "the parameter derivative with respect to n",
            })
        ));
        assert!(matches!(
            hypergeometric_2f1(&[symbol("a"), symbol("b"), Expr::integer(0), symbol("x")]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "Hypergeometric2F1",
                argument: "c",
                ..
            })
        ));
        assert!(matches!(
            hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), Expr::integer(1)]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "Hypergeometric2F1",
                argument: "x",
                ..
            })
        ));
        assert!(matches!(
            appell_f1(&[
                symbol("a"),
                symbol("b1"),
                symbol("b2"),
                symbol("c"),
                symbol("x"),
                Expr::integer(-1),
            ]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "AppellF1",
                argument: "y",
                ..
            })
        ));
        assert!(matches!(
            appell_f1(&[
                symbol("a"),
                symbol("b1"),
                symbol("b2"),
                Expr::integer(-1),
                symbol("x"),
                symbol("y"),
            ]),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "AppellF1",
                argument: "c",
                ..
            })
        ));
    }
    #[test]
    fn complete_elliptic_k_maps_negative_parameters_to_the_real_branch() {
        let pi_half = Expr::mul([
            Expr::rational(1, 2).expect("half"),
            Expr::exact_constant(ExactConstant::Pi),
        ]);
        let inner = elliptic_f(&[
            pi_half,
            Expr::pow_rational(
                Expr::rational(1, 2).expect("half"),
                super::rational_power(1, 2),
            )
            .expect("sqrt(1/2)"),
        ])
        .expect("K(1/2)");
        let expected = Expr::mul([
            Expr::pow_rational(Expr::integer(2), super::rational_power(-1, 2)).expect("1/sqrt(2)"),
            inner,
        ]);
        assert_eq!(complete_elliptic_k(Expr::integer(-1)).unwrap(), expected);
        assert_eq!(
            complete_elliptic_k(Expr::rational(1, 4).unwrap()).unwrap(),
            elliptic_f(&[
                Expr::mul([
                    Expr::rational(1, 2).expect("half"),
                    Expr::exact_constant(ExactConstant::Pi),
                ]),
                Expr::rational(1, 2).expect("sqrt(1/4)"),
            ])
            .unwrap()
        );
        assert!(matches!(
            complete_elliptic_k(Expr::integer(1)),
            Err(SpecialEllipticError::ArgumentOutsideRealDomain {
                function: "EllipticK",
                ..
            })
        ));
    }

    #[test]
    fn elliptic_f_parameter_derivative_is_exact_for_complete_k() {
        let m = symbol("m");
        let modulus = Expr::pow_rational(m.clone(), super::rational_power(1, 2)).expect("sqrt(m)");
        let arguments = [
            Expr::mul([
                Expr::rational(1, 2).expect("half"),
                Expr::exact_constant(ExactConstant::Pi),
            ]),
            modulus,
        ];
        let partial = elliptic_f_derivative(&arguments, 1).expect("dF/dk");
        let rendered = partial.to_string();
        assert!(rendered.contains("EllipticE"), "{rendered}");
        assert!(rendered.contains("EllipticF"), "{rendered}");

        let source = elliptic_f(&arguments).expect("F(pi/2, sqrt(m))");
        let derivative = differentiate(&source, &Symbol::new("m")).expect("dK/dm");
        let rendered = derivative.to_string();
        assert!(!rendered.contains("FormalDerivative"), "{rendered}");
        assert!(rendered.contains("EllipticE"), "{rendered}");
        assert!(rendered.contains("EllipticF"), "{rendered}");
        assert!(!rendered.contains("cos"), "{rendered}");
        let zero_modulus =
            elliptic_f_derivative(&[symbol("phi"), Expr::integer(0)], 1).expect("dF/dk at k=0");
        assert_eq!(
            zero_modulus,
            Expr::integer(0).with_domain_condition(DomainCondition::predicate(
                ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
                [symbol("phi"), Expr::integer(0)],
            ))
        );
    }
}
