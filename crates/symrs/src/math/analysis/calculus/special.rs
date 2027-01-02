//! Derivative rules for supported special functions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use crate::math::bessel_hypergeometric::{
    HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, bessel_i_derivative, bessel_j_derivative,
    bessel_k_derivative, bessel_y_derivative, hypergeometric_pfq_derivative,
};
use crate::math::special::elliptic::{
    EllipticParameterHead, SpecialEllipticError, appell_f1, appell_f1_x_derivative,
    appell_f1_y_derivative, elliptic_e_derivative, elliptic_f_derivative, elliptic_pi_derivative,
};
use crate::math::special::erf::REAL_ERF_DOMAIN_PREDICATE;
use crate::math::special::gamma::{
    REAL_GAMMA_DOMAIN_PREDICATE, gamma_derivative, log_gamma, upper_incomplete_gamma,
};
use crate::math::special::integrals::{
    REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
    exp_integral_e, product_log,
};
use crate::math::special::log_integral::REAL_LOG_INTEGRAL_DOMAIN_PREDICATE;
use crate::math::special::polygamma::{polygamma, polygamma_derivative};
use crate::math::special::polylog::polylog_with_order;
use crate::math::special::zeta::hurwitz_zeta;
use crate::{DomainCondition, ExactConstant, Expr, Symbol};

use super::{DifferentiationError, REAL_POSITIVE_DOMAIN_PREDICATE, real_power};

pub(super) fn differentiate_parameter_elliptic(
    head: EllipticParameterHead,
    arguments: &[Expr],
    variable: &Symbol,
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let name = head.surface_name();
    let (active, partial) = head
        .amplitude_derivative(arguments)
        .map_err(|error| map_special_elliptic_error(name, error))?;
    if arguments
        .iter()
        .enumerate()
        .any(|(index, argument)| index != active && argument.contains_symbol(variable))
    {
        return unsupported(name);
    }
    Ok(Expr::mul([partial, differentiate(&arguments[active])?]))
}

// Common translation moves the lower endpoint. For a common dilation
// about one, combine this translation rule with Euler homogeneity.
fn differentiate_carlson(
    name: &str,
    arguments: &[Expr],
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let expected = match name {
        "CarlsonRC" => 2,
        "CarlsonRJ" => 4,
        _ => 3,
    };
    if arguments.len() != expected {
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: name.to_owned(),
            expected,
            actual: arguments.len(),
        });
    }
    let velocities = arguments
        .iter()
        .map(differentiate)
        .collect::<Result<Vec<_>, _>>()?;
    let Some(active) = velocities.iter().position(|v| !v.is_zero()) else {
        return Ok(Expr::add(velocities));
    };
    let velocity = &velocities[active];
    let translation = velocities
        .iter()
        .all(|v| v.without_conditions() == velocity.without_conditions());
    let (radicals, weight, pole) = match name {
        "CarlsonRC" => (1, -1, Some(&arguments[1])),
        "CarlsonRD" => (3, -3, Some(&arguments[2])),
        "CarlsonRJ" => (3, -3, Some(&arguments[3])),
        _ => (3, -1, None),
    };
    let weight = Expr::from(BigRational::new(weight.into(), 2.into()));
    let mut factors = Vec::new();
    for argument in &arguments[..radicals] {
        factors.push(Expr::pow_rational(
            argument.clone(),
            BigRational::new((-1).into(), 2.into()),
        )?);
    }
    if let Some(pole) = pole {
        factors.push(Expr::pow(pole.clone(), -1)?);
    }
    let endpoint = Expr::mul(factors);
    let value = if translation {
        weight * velocity * endpoint
    } else {
        let delta = &arguments[active] - Expr::integer(1);
        for (argument, derivative) in arguments.iter().zip(&velocities) {
            let left = derivative * &delta;
            let right = velocity * (argument - Expr::integer(1));
            if left.without_conditions() != right.without_conditions() {
                return unsupported(name);
            }
        }
        let source = Expr::apply(name, arguments.iter().cloned());
        weight * velocity * Expr::pow(delta, -1)? * (source - endpoint)
    };
    Ok(value.with_conditions(
        velocities
            .iter()
            .flat_map(|v| v.domain_conditions().iter().cloned()),
    ))
}

pub(super) fn differentiate_special_function(
    name: &str,
    arguments: &[Expr],
    variable: &Symbol,
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    if matches!(name, "CarlsonRF" | "CarlsonRD" | "CarlsonRJ" | "CarlsonRC") {
        return differentiate_carlson(name, arguments, differentiate);
    }
    if matches!(
        name,
        "EllipticF" | "EllipticE" | "EllipticPi" | "Hypergeometric2F1" | "AppellF1"
    ) {
        return differentiate_elliptic_family(name, arguments, variable, differentiate);
    }
    if name == "ProductLog" {
        return differentiate_product_log(arguments, differentiate);
    }
    let binary = matches!(
        name,
        "PolyLog"
            | "PolyGamma"
            | "BesselJ"
            | "BesselI"
            | "BesselK"
            | "BesselY"
            | "ExpIntegralE"
            | "Zeta"
    ) || (name == "gamma" && arguments.len() == 2);
    if name != "HypergeometricPFQ" && arguments.len() != if binary { 2 } else { 1 } {
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: name.to_owned(),
            expected: if binary { 2 } else { 1 },
            actual: arguments.len(),
        });
    }
    if name == "HypergeometricPFQ" {
        if arguments.len() < 3 {
            return Err(DifferentiationError::UnsupportedFunctionArity {
                function: name.to_owned(),
                expected: 3,
                actual: arguments.len(),
            });
        }
        let (Some(p), Some(q)) = (
            exact_nonnegative_usize(&arguments[0]),
            exact_nonnegative_usize(&arguments[1]),
        ) else {
            return unsupported(name);
        };
        if arguments.len() != p.saturating_add(q).saturating_add(3) {
            return Err(DifferentiationError::UnsupportedFunctionArity {
                function: name.to_owned(),
                expected: p + q + 3,
                actual: arguments.len(),
            });
        }
        let upper = &arguments[2..2 + p];
        let lower = &arguments[2 + p..2 + p + q];
        let arg = arguments.last().expect("validated pFq length").clone();
        let du = differentiate(&arg)?;
        let derivative = hypergeometric_pfq_derivative(upper, lower, arg)
            .map_err(|_| unsupported_value(name))?;
        return Ok(
            Expr::mul([derivative, du]).with_domain_condition(DomainCondition::predicate(
                HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
                lower.iter().cloned(),
            )),
        );
    }
    if let ("ExpIntegralE" | "gamma" | "Zeta", [parameter, argument]) = (name, arguments) {
        if parameter.contains_symbol(variable) {
            return unsupported(name);
        }
        let du = differentiate(argument)?;
        return differentiate_fixed_parameter(name, parameter, argument, du);
    }
    let arg = if binary { &arguments[1] } else { &arguments[0] };
    let du = differentiate(arg)?;
    let derivative = match name {
        "erf" => {
            let minus_square = Expr::mul([Expr::integer(-1), Expr::pow(arg.clone(), 2)?]);
            let root_pi = Expr::pow_rational(
                Expr::exact_constant(ExactConstant::Pi),
                BigRational::new(BigInt::one(), BigInt::from(2)),
            )?;
            Expr::mul([
                Expr::integer(2),
                Expr::apply("exp", [minus_square]),
                Expr::pow(root_pi, BigInt::from(-1))?,
            ])
            .with_domain_condition(DomainCondition::predicate(
                REAL_ERF_DOMAIN_PREDICATE,
                [arg.clone()],
            ))
        }
        "gamma" => gamma_derivative(arg).map_err(|_| unsupported_value(name))?,
        "LogGamma" => {
            let source = log_gamma(arg.clone());
            polygamma(0, arg.clone())
                .map_err(|_| unsupported_value(name))?
                .with_conditions(source.domain_conditions().iter().cloned())
        }
        "digamma" => Expr::apply("trigamma", [arg.clone()]).with_domain_condition(
            DomainCondition::predicate(REAL_GAMMA_DOMAIN_PREDICATE, [arg.clone()]),
        ),
        "trigamma" => polygamma_derivative(1, arg.clone()).map_err(|_| unsupported_value(name))?,
        "PolyGamma" => {
            let order_derivative = differentiate(&arguments[0])?;
            if !order_derivative.as_rational().is_some_and(Zero::is_zero) {
                return unsupported(name);
            }
            let Some(order) = exact_nonnegative_usize(&arguments[0]) else {
                return unsupported(name);
            };
            let Ok(order) = i32::try_from(order) else {
                return unsupported(name);
            };
            polygamma_derivative(order, arg.clone()).map_err(|_| unsupported_value(name))?
        }
        "LogIntegral" => Expr::pow(Expr::apply("log", [arg.clone()]), -1)?.with_domain_condition(
            DomainCondition::predicate(REAL_LOG_INTEGRAL_DOMAIN_PREDICATE, [arg.clone()]),
        ),
        "PolyLog" => {
            if arguments[0].contains_symbol(variable) {
                return unsupported(name);
            }
            let value = polylog_with_order(arguments[0].clone(), arg.clone())
                .map_err(|_| unsupported_value(name))?;
            let value_conditions = value.domain_conditions().to_vec();
            if du.as_rational().is_some_and(Zero::is_zero) {
                return Ok(Expr::integer(0).with_conditions(value_conditions));
            }
            let derivative = match exact_integer_i32(&arguments[0]) {
                Some(0) => Expr::pow(
                    Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(-1), arg.clone()]),
                    ]),
                    -2,
                )?,
                Some(1) => Expr::pow(
                    Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(-1), arg.clone()]),
                    ]),
                    -1,
                )?,
                _ => {
                    let lower_order = Expr::add([arguments[0].clone(), Expr::integer(-1)]);
                    let lower = polylog_with_order(lower_order, arg.clone())
                        .map_err(|_| unsupported_value(name))?;
                    Expr::mul([lower, Expr::pow(arg.clone(), -1)?])
                }
            };
            derivative.with_conditions(value_conditions)
        }
        "Erfi" | "Erfc" => {
            let square = Expr::pow(arg.clone(), 2)?;
            let exponent = if name == "Erfi" {
                square
            } else {
                Expr::mul([Expr::integer(-1), square])
            };
            let root_pi = Expr::pow_rational(
                Expr::exact_constant(ExactConstant::Pi),
                BigRational::new(BigInt::one(), BigInt::from(2)),
            )?;
            Expr::mul([
                Expr::integer(if name == "Erfi" { 2 } else { -2 }),
                Expr::apply("exp", [exponent]),
                Expr::pow(root_pi, BigInt::from(-1))?,
            ])
        }
        "FresnelS" | "FresnelC" => {
            let phase = Expr::mul([
                Expr::exact_constant(ExactConstant::Pi),
                Expr::pow(arg.clone(), 2)?,
                Expr::rational(1, 2).expect("nonzero denominator"),
            ]);
            Expr::apply(if name == "FresnelS" { "sin" } else { "cos" }, [phase])
        }
        "ExpIntegralEi" | "SinIntegral" | "CosIntegral" | "SinhIntegral" | "CoshIntegral" => {
            let numerator = match name {
                "ExpIntegralEi" => Expr::apply("exp", [arg.clone()]),
                "SinIntegral" => Expr::apply("sin", [arg.clone()]),
                "CosIntegral" => Expr::apply("cos", [arg.clone()]),
                "SinhIntegral" => Expr::apply("sinh", [arg.clone()]),
                _ => Expr::apply("cosh", [arg.clone()]),
            };
            let quotient = Expr::mul([numerator, Expr::pow(arg.clone(), -1)?]);
            if matches!(name, "CosIntegral" | "CoshIntegral") {
                quotient.with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [arg.clone()],
                ))
            } else {
                quotient
            }
        }
        "BesselJ" | "BesselI" | "BesselK" | "BesselY" => {
            let order = exact_integer_i32(&arguments[0]).ok_or_else(|| unsupported_value(name))?;
            let d = match name {
                "BesselJ" => bessel_j_derivative(order, arg.clone()),
                "BesselI" => bessel_i_derivative(order, arg.clone()),
                "BesselK" => bessel_k_derivative(order, arg.clone()),
                _ => bessel_y_derivative(order, arg.clone()),
            }
            .map_err(|_| unsupported_value(name))?;
            if matches!(name, "BesselK" | "BesselY") {
                d.with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [arg.clone()],
                ))
            } else {
                d
            }
        }
        _ => return unsupported(name),
    };
    Ok(Expr::mul([derivative, du]))
}

fn differentiate_elliptic_family(
    name: &str,
    arguments: &[Expr],
    variable: &Symbol,
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let source = match name {
        "EllipticF" => crate::math::special::elliptic::elliptic_f(arguments),
        "EllipticE" => crate::math::special::elliptic::elliptic_e(arguments),
        "EllipticPi" => crate::math::special::elliptic::elliptic_pi(arguments),
        "Hypergeometric2F1" => crate::math::special::elliptic::hypergeometric_2f1(arguments),
        _ => appell_f1(arguments),
    };
    let source = source.map_err(|error| map_special_elliptic_error(name, error))?;

    let mut terms = Vec::new();
    for (index, argument) in arguments.iter().enumerate() {
        if !argument.contains_symbol(variable) {
            continue;
        }
        let derivative = differentiate(argument)?;
        if derivative.as_rational().is_some_and(Zero::is_zero) {
            continue;
        }
        let partial = match name {
            "EllipticF" => elliptic_f_derivative(arguments, index),
            "EllipticE" => elliptic_e_derivative(arguments, index),
            "EllipticPi" => elliptic_pi_derivative(arguments, index),
            "Hypergeometric2F1" if index == 3 => {
                crate::math::special::elliptic::hypergeometric_2f1_x_derivative(arguments)
            }
            "AppellF1" if index == 4 => appell_f1_x_derivative(arguments),
            "AppellF1" if index == 5 => appell_f1_y_derivative(arguments),
            _ => return unsupported(name),
        }
        .map_err(|error| map_special_elliptic_error(name, error))?;
        terms.push(Expr::mul([partial, derivative]));
    }
    Ok(Expr::add(terms).with_conditions(source.domain_conditions().iter().cloned()))
}

fn differentiate_product_log(
    arguments: &[Expr],
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let (branch, argument) = match arguments {
        [argument] => (0, argument),
        [branch, argument] => match exact_integer_i32(branch) {
            Some(branch @ (0 | -1)) => (branch, argument),
            _ => return unsupported("ProductLog"),
        },
        _ => {
            return Err(DifferentiationError::UnsupportedFunctionArity {
                function: "ProductLog".to_owned(),
                expected: 1,
                actual: arguments.len(),
            });
        }
    };
    let w = if branch == 0 {
        product_log(argument.clone()).map_err(|_| unsupported_value("ProductLog"))?
    } else {
        Expr::apply("ProductLog", [Expr::integer(branch), argument.clone()]).with_conditions([
            DomainCondition::predicate(REAL_PRODUCT_LOG_DOMAIN_PREDICATE, [argument.clone()]),
            DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [Expr::mul([Expr::integer(-1), argument.clone()])],
            ),
        ])
    };
    let du = differentiate(argument)?;
    if du.as_rational().is_some_and(Zero::is_zero) {
        return Ok(du.with_conditions(w.domain_conditions().iter().cloned()));
    }
    let ratio = if branch == 0 {
        // W(z)/z has a removable singularity at zero on the principal branch.
        Expr::apply("exp", [Expr::mul([Expr::integer(-1), w.clone()])])
    } else {
        Expr::mul([w.clone(), Expr::pow(argument.clone(), -1)?])
    };
    Ok(
        Expr::mul([du, ratio, Expr::pow(Expr::add([Expr::integer(1), w]), -1)?])
            .with_domain_condition(DomainCondition::predicate(
                REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
                [argument.clone()],
            )),
    )
}

fn differentiate_fixed_parameter(
    name: &str,
    parameter: &Expr,
    argument: &Expr,
    du: Expr,
) -> Result<Expr, DifferentiationError> {
    let (source, partial) = match name {
        "ExpIntegralE" => (
            exp_integral_e(parameter.clone(), argument.clone()),
            Expr::mul([
                Expr::integer(-1),
                exp_integral_e(
                    Expr::add([parameter.clone(), Expr::integer(-1)]),
                    argument.clone(),
                ),
            ]),
        ),
        "gamma" => {
            let exponent = Expr::add([parameter.clone(), Expr::integer(-1)]);
            let power = match exponent.as_rational() {
                Some(value) if value.is_zero() => Expr::integer(1),
                Some(value) => Expr::pow_rational(argument.clone(), value.clone())?,
                None => real_power(argument.clone(), exponent),
            };
            (
                upper_incomplete_gamma(parameter.clone(), argument.clone()),
                Expr::mul([
                    Expr::integer(-1),
                    power,
                    Expr::apply("exp", [Expr::mul([Expr::integer(-1), argument.clone()])]),
                ]),
            )
        }
        "Zeta" => {
            let partial = if parameter.as_rational().is_some_and(Zero::is_zero) {
                // ζ(0, a) = 1/2 - a; the shifted formula would multiply by a pole.
                Expr::integer(-1)
            } else {
                Expr::mul([
                    Expr::integer(-1),
                    parameter.clone(),
                    hurwitz_zeta(
                        Expr::add([parameter.clone(), Expr::integer(1)]),
                        argument.clone(),
                    ),
                ])
            };
            (hurwitz_zeta(parameter.clone(), argument.clone()), partial)
        }
        _ => unreachable!("fixed-parameter derivative head was checked above"),
    };
    Ok(Expr::mul([du, partial]).with_conditions(source.domain_conditions().iter().cloned()))
}

fn map_special_elliptic_error(name: &str, error: SpecialEllipticError) -> DifferentiationError {
    match error {
        SpecialEllipticError::InvalidArity {
            expected, actual, ..
        } => DifferentiationError::UnsupportedFunctionArity {
            function: name.to_owned(),
            expected,
            actual,
        },
        SpecialEllipticError::Expression(error) => DifferentiationError::Expression(error),
        _ => unsupported_value(name),
    }
}

fn exact_integer_i32(expression: &Expr) -> Option<i32> {
    let value = expression.as_rational()?;
    value
        .denom()
        .is_one()
        .then(|| value.numer().to_i32())
        .flatten()
}

fn exact_nonnegative_usize(expression: &Expr) -> Option<usize> {
    usize::try_from(exact_integer_i32(expression)?).ok()
}

fn unsupported(name: &str) -> Result<Expr, DifferentiationError> {
    Err(unsupported_value(name))
}

fn unsupported_value(name: &str) -> DifferentiationError {
    DifferentiationError::UnsupportedFunction {
        function: name.to_owned(),
    }
}
