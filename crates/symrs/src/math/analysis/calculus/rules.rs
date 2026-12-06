//! Structural recursion and elementary derivative rules.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::expr::{
    ARCCOT_FUNCTION_NAME, ARCCOTH_FUNCTION_NAME, ARCTAN_FUNCTION_NAME, ARCTANH_FUNCTION_NAME,
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
};
use crate::math::rational_power::real_rational_power;
use crate::math::special::elliptic::EllipticParameterHead;
use crate::{DomainCondition, ExactConstant, Expr, ExprView, FunctionSymbol, Symbol};

use super::construction::{inverse_positive_sqrt, real_quotient};
use super::heads::{
    differentiate_arctan_two_arguments, differentiate_derivative_family, differentiate_real_power,
    reciprocal_inverse_alias,
};
use super::special::{differentiate_parameter_elliptic, differentiate_special_function};
use super::{
    ARCCOS_FUNCTION_NAME, ARCCOSH_FUNCTION_NAME, ARCSIN_FUNCTION_NAME, ARCSINH_FUNCTION_NAME,
    DERIVATIVE_FUNCTION_NAME, DifferentiationError, REAL_ARCSINH_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_FUNCTION_NAME, real_unary_function,
};

pub(super) fn differentiate_inner(
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    allow_symbolic_unary: bool,
) -> Result<Expr, DifferentiationError> {
    if let Some(derivative) = memo.get(expression) {
        return Ok(derivative.clone());
    }

    let derivative = match expression.view() {
        ExprView::Rational(_) => Expr::integer(0),
        ExprView::Symbol(symbol) => {
            if symbol == variable {
                Expr::integer(1)
            } else {
                Expr::integer(0)
            }
        }
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| differentiate_inner(term, variable, memo, allow_symbolic_unary))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Mul(factors) => {
            let mut terms = Vec::with_capacity(factors.len());
            for (differentiated_index, factor) in factors.iter().enumerate() {
                let differentiated_factor =
                    differentiate_inner(factor, variable, memo, allow_symbolic_unary)?;
                let other_factors = factors
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != differentiated_index)
                    .map(|(_, factor)| factor.clone());
                terms.push(Expr::mul(
                    std::iter::once(differentiated_factor).chain(other_factors),
                ));
            }
            Expr::add(terms)
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_zero() {
                // The source may represent a guarded identity. Do not form
                // u^(-1) or discard the source's nonzero restriction.
                Expr::integer(0)
            } else if exponent.is_one() {
                // Forming u^0 through Expr::pow would add NonZero(u), even
                // though the derivative of u^1 is simply D(u).
                differentiate_inner(base, variable, memo, allow_symbolic_unary)?
            } else {
                let base_derivative =
                    differentiate_inner(base, variable, memo, allow_symbolic_unary)?;
                let reduced_exponent = exponent.clone() - BigInt::one();
                let reduced_power = Expr::pow(base.clone(), reduced_exponent)?;
                Expr::mul([
                    Expr::integer(exponent.clone()),
                    reduced_power,
                    base_derivative,
                ])
            }
        }
        ExprView::RationalPow { base, exponent } => {
            let base_derivative = differentiate_inner(base, variable, memo, allow_symbolic_unary)?;
            if base_derivative.as_rational().is_some_and(Zero::is_zero) {
                Expr::integer(0)
            } else {
                let reduced_exponent = exponent.clone() - BigRational::one();
                let reduced_power = real_rational_power(base.clone(), reduced_exponent)
                    .map_err(|error| match error {
                        crate::math::rational_power::RationalPowerError::Expression(error) => {
                            DifferentiationError::Expression(error)
                        }
                        crate::math::rational_power::RationalPowerError::UndefinedZeroPower
                        | crate::math::rational_power::RationalPowerError::NegativeBaseEvenDenominator => {
                            unreachable!("symbolic reduced rational power is constructible")
                        }
                    })?;
                let derivative = Expr::mul([
                    Expr::from_rational(exponent.clone())?,
                    reduced_power,
                    base_derivative,
                ]);
                // Even-denominator powers are defined on a half-line whose zero
                // boundary is not interior to the real domain. Restrict the
                // derivative to that domain's open interior. Odd-denominator
                // powers with exponent greater than one can be differentiable at
                // zero; negative reduced powers already add their own NonZero guard.
                if (exponent.denom() % BigInt::from(2u8)).is_zero() {
                    derivative.with_domain_condition(DomainCondition::NonZero(base.clone()))
                } else {
                    derivative
                }
            }
        }
        ExprView::Function { function, args } => {
            differentiate_function(function, args, variable, memo, allow_symbolic_unary)?
        }
    };

    let derivative = derivative.with_conditions(expression.domain_conditions().iter().cloned());
    memo.insert(expression.clone(), derivative.clone());
    Ok(derivative)
}

pub(super) fn differentiate_function(
    function: &FunctionSymbol,
    arguments: &[Expr],
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    allow_symbolic_unary: bool,
) -> Result<Expr, DifferentiationError> {
    let name = canonicalize_active_function_name(function.name());
    if let Some(constant) = ExactConstant::from_name(name) {
        if arguments.is_empty() {
            return Ok(Expr::integer(0));
        }
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: constant.name().to_owned(),
            expected: 0,
            actual: arguments.len(),
        });
    }
    if name == DERIVATIVE_FUNCTION_NAME {
        return differentiate_derivative_family(arguments, variable, &mut |argument| {
            differentiate_inner(argument, variable, memo, allow_symbolic_unary)
        });
    }
    if name == REAL_POWER_FUNCTION_NAME {
        return differentiate_real_power(arguments, &mut |argument: &Expr| {
            differentiate_inner(argument, variable, memo, allow_symbolic_unary)
        });
    }
    if name == ARCTAN_FUNCTION_NAME && arguments.len() >= 2 {
        if arguments.len() != 2 {
            return Err(DifferentiationError::UnsupportedFunctionArity {
                function: name.to_owned(),
                expected: 2,
                actual: arguments.len(),
            });
        }
        return differentiate_arctan_two_arguments(arguments, &mut |argument: &Expr| {
            differentiate_inner(argument, variable, memo, allow_symbolic_unary)
        });
    }
    if let Some(head) = EllipticParameterHead::from_internal(name) {
        return differentiate_parameter_elliptic(head, arguments, variable, &mut |argument| {
            differentiate_inner(argument, variable, memo, allow_symbolic_unary)
        });
    }
    if matches!(
        name,
        "erf"
            | "gamma"
            | "LogGamma"
            | "Zeta"
            | "digamma"
            | "trigamma"
            | "PolyGamma"
            | "LogIntegral"
            | "PolyLog"
            | "BesselJ"
            | "BesselI"
            | "BesselK"
            | "BesselY"
            | "HypergeometricPFQ"
            | "Erfi"
            | "Erfc"
            | "FresnelS"
            | "FresnelC"
            | "ExpIntegralEi"
            | "ExpIntegralE"
            | "SinIntegral"
            | "CosIntegral"
            | "SinhIntegral"
            | "CoshIntegral"
            | "ProductLog"
            | "EllipticF"
            | "EllipticE"
            | "EllipticPi"
            | "Hypergeometric2F1"
            | "AppellF1"
    ) {
        return differentiate_special_function(
            name,
            arguments,
            variable,
            &mut |argument: &Expr| {
                differentiate_inner(argument, variable, memo, allow_symbolic_unary)
            },
        );
    }
    if !matches!(
        name,
        "exp"
            | "log"
            | "log_abs"
            | "sqrt"
            | "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "sinh"
            | "cosh"
            | "tanh"
            | "coth"
            | "sech"
            | "csch"
            | ARCSIN_FUNCTION_NAME
            | ARCCOS_FUNCTION_NAME
            | ARCTAN_FUNCTION_NAME
            | ARCCOT_FUNCTION_NAME
            | "ArcSec"
            | "ArcCsc"
            | ARCSINH_FUNCTION_NAME
            | ARCCOSH_FUNCTION_NAME
            | ARCTANH_FUNCTION_NAME
            | ARCCOTH_FUNCTION_NAME
            | "ArcSech"
            | "ArcCsch"
    ) {
        if allow_symbolic_unary && arguments.len() == 1 {
            let argument = &arguments[0];
            let argument_derivative =
                differentiate_inner(argument, variable, memo, allow_symbolic_unary)?;
            if argument_derivative.as_rational().is_some_and(Zero::is_zero) {
                return Ok(Expr::integer(0));
            }
            let first = Expr::apply(
                DERIVATIVE_FUNCTION_NAME,
                [
                    Expr::integer(1),
                    Expr::symbol(function.name()),
                    argument.clone(),
                ],
            );
            return Ok(Expr::mul([first, argument_derivative]));
        }
        return Err(DifferentiationError::UnsupportedFunction {
            function: name.to_owned(),
        });
    }
    if arguments.len() != 1 {
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: name.to_owned(),
            expected: 1,
            actual: arguments.len(),
        });
    }

    let argument = &arguments[0];
    let argument_derivative = differentiate_inner(argument, variable, memo, allow_symbolic_unary)?;
    let result = match name {
        "exp" => Expr::mul([
            real_unary_function("exp", argument.clone()),
            argument_derivative,
        ]),
        "sqrt" => {
            // This internal head uses the same exact real branch and derivative guards as RationalPow.
            let square_root = Expr::pow_rational(
                argument.clone(),
                BigRational::new(BigInt::one(), BigInt::from(2)),
            )?;
            differentiate_inner(&square_root, variable, memo, allow_symbolic_unary)?
        }
        "log" | "log_abs" => {
            let quotient = if argument_derivative
                .as_rational()
                .is_some_and(|value| value.is_zero())
            {
                argument_derivative
            } else {
                Expr::mul([
                    argument_derivative,
                    Expr::pow(argument.clone(), BigInt::from(-1))?,
                ])
            };
            let condition = if name == "log" {
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument.clone()])
            } else {
                DomainCondition::NonZero(argument.clone())
            };
            quotient.with_domain_condition(condition)
        }
        "sin" => Expr::mul([
            real_unary_function("cos", argument.clone()),
            argument_derivative,
        ]),
        "cos" => Expr::mul([
            Expr::integer(-1),
            real_unary_function("sin", argument.clone()),
            argument_derivative,
        ]),
        "tan" => Expr::mul([
            Expr::pow(
                real_unary_function("sec", argument.clone()),
                BigInt::from(2),
            )?,
            argument_derivative,
        ]),
        "cot" => Expr::mul([
            Expr::integer(-1),
            Expr::pow(
                real_unary_function("csc", argument.clone()),
                BigInt::from(2),
            )?,
            argument_derivative,
        ]),
        "sec" => Expr::mul([
            real_unary_function("sec", argument.clone()),
            real_unary_function("tan", argument.clone()),
            argument_derivative,
        ]),
        "csc" => Expr::mul([
            Expr::integer(-1),
            real_unary_function("csc", argument.clone()),
            real_unary_function("cot", argument.clone()),
            argument_derivative,
        ]),
        "sinh" => Expr::mul([
            real_unary_function("cosh", argument.clone()),
            argument_derivative,
        ]),
        "cosh" => Expr::mul([
            real_unary_function("sinh", argument.clone()),
            argument_derivative,
        ]),
        "tanh" => Expr::mul([
            Expr::pow(
                real_unary_function("sech", argument.clone()),
                BigInt::from(2),
            )?,
            argument_derivative,
        ]),
        "coth" => Expr::mul([
            Expr::integer(-1),
            Expr::pow(
                real_unary_function("csch", argument.clone()),
                BigInt::from(2),
            )?,
            argument_derivative,
        ]),
        "sech" => Expr::mul([
            Expr::integer(-1),
            real_unary_function("sech", argument.clone()),
            real_unary_function("tanh", argument.clone()),
            argument_derivative,
        ]),
        "csch" => Expr::mul([
            Expr::integer(-1),
            real_unary_function("csch", argument.clone()),
            real_unary_function("coth", argument.clone()),
            argument_derivative,
        ]),
        ARCSIN_FUNCTION_NAME | ARCCOS_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), square])]);
            let denominator = inverse_positive_sqrt(radicand.clone())?;
            let quotient = Expr::mul([argument_derivative, denominator]);
            let result = if name == ARCCOS_FUNCTION_NAME {
                Expr::mul([Expr::integer(-1), quotient])
            } else {
                quotient
            };
            result.with_domain_condition(DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            ))
        }
        ARCSINH_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([Expr::integer(1), square]);
            Expr::mul([argument_derivative, inverse_positive_sqrt(radicand)?])
                .with_domain_condition(DomainCondition::predicate(
                    REAL_ARCSINH_DOMAIN_PREDICATE,
                    [argument.clone()],
                ))
        }
        ARCCOSH_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([square, Expr::integer(-1)]);
            let derivative_domain = Expr::add([argument.clone(), Expr::integer(-1)]);
            Expr::mul([argument_derivative, inverse_positive_sqrt(radicand)?])
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [derivative_domain],
                ))
        }
        ARCTAN_FUNCTION_NAME | ARCCOT_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let denominator = Expr::add([Expr::integer(1), square]);
            let numerator = if name == ARCCOT_FUNCTION_NAME {
                Expr::mul([Expr::integer(-1), argument_derivative])
            } else {
                argument_derivative
            };
            real_quotient(numerator, denominator)?
        }
        ARCTANH_FUNCTION_NAME | ARCCOTH_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let denominator = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), square])]);
            let quotient = real_quotient(argument_derivative, denominator)?;
            let domain = if name == ARCCOTH_FUNCTION_NAME {
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
            } else {
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
            };
            quotient.with_domain_condition(DomainCondition::predicate(domain, [argument.clone()]))
        }
        "ArcSec" | "ArcCsc" => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let absolute = real_rational_power(
                square.clone(),
                BigRational::new(BigInt::one(), BigInt::from(2)),
            )?;
            let radicand = Expr::add([square, Expr::integer(-1)]);
            let numerator = if name == "ArcCsc" {
                Expr::mul([Expr::integer(-1), argument_derivative])
            } else {
                argument_derivative
            };
            Expr::mul([
                numerator,
                Expr::pow(absolute, BigInt::from(-1))?,
                inverse_positive_sqrt(radicand)?,
            ])
            .with_domain_condition(DomainCondition::predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            ))
        }
        "ArcSech" => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), square])]);
            Expr::mul([
                Expr::integer(-1),
                argument_derivative,
                Expr::pow(argument.clone(), BigInt::from(-1))?,
                inverse_positive_sqrt(radicand)?,
            ])
            .with_domain_condition(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [argument.clone()],
            ))
        }
        "ArcCsch" => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let absolute = real_rational_power(
                square.clone(),
                BigRational::new(BigInt::one(), BigInt::from(2)),
            )?;
            let radicand = Expr::add([Expr::integer(1), square]);
            Expr::mul([
                Expr::integer(-1),
                argument_derivative,
                Expr::pow(absolute, BigInt::from(-1))?,
                inverse_positive_sqrt(radicand)?,
            ])
            .with_domain_condition(DomainCondition::NonZero(argument.clone()))
        }
        _ => unreachable!("function name was checked above"),
    };
    Ok(result)
}

fn canonicalize_active_function_name(name: &str) -> &str {
    match name {
        "Erf" => "erf",
        "Gamma" => "gamma",
        "zeta" => "Zeta",
        "loggamma" | "log_gamma" => "LogGamma",
        "log_integral" => "LogIntegral",
        "polygamma" => "PolyGamma",
        "Digamma" => "digamma",
        "erfi" => "Erfi",
        "erfc" => "Erfc",
        "fresnels" => "FresnelS",
        "fresnelc" => "FresnelC",
        "expintegralei" | "Ei" => "ExpIntegralEi",
        "expintegrale" | "exp_integral_e" => "ExpIntegralE",
        "sinintegral" | "Si" => "SinIntegral",
        "cosintegral" | "Ci" => "CosIntegral",
        "sinhintegral" | "Shi" => "SinhIntegral",
        "coshintegral" | "Chi" => "CoshIntegral",
        "productlog" | "product_log" => "ProductLog",
        "polylog" | "poly_log" => "PolyLog",
        "besselj" => "BesselJ",
        "besseli" => "BesselI",
        "besselk" => "BesselK",
        "bessely" => "BesselY",
        "Exp" => "exp",
        "Log" => "log",
        "Sin" => "sin",
        "Cos" => "cos",
        "Tan" => "tan",
        "Cot" => "cot",
        "Sec" => "sec",
        "Csc" => "csc",
        "Sinh" => "sinh",
        "Cosh" => "cosh",
        "Tanh" => "tanh",
        "Coth" => "coth",
        "Sech" => "sech",
        "Csch" => "csch",
        other => reciprocal_inverse_alias(other, 1).unwrap_or(other),
    }
}
