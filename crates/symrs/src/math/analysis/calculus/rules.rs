//! Structural recursion and elementary derivative rules.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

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
    memo: &mut HashMap<usize, Expr>,
    allow_symbolic_unary: bool,
) -> Result<Expr, DifferentiationError> {
    // Functions can still reject their arguments or add guards (e.g. log(y)),
    // even inside a constant sum. A Bloom hit is not proof of dependence.
    if expression.is_unguarded_polynomial() && !expression.may_contain_symbol(variable) {
        return Ok(Expr::from_i64(0));
    }

    // Only source nodes enter this table. The borrowed root keeps their addresses live.
    let id = expression.value_node_id();
    if let Some(derivative) = memo.get(&id) {
        return Ok(derivative.clone());
    }

    let derivative = match expression.view() {
        ExprView::Rational(_) => Expr::from_i64(0),
        ExprView::Symbol(symbol) => Expr::from_i64(i64::from(symbol == variable)),
        ExprView::Add(terms) => {
            let mut derivatives = Vec::with_capacity(terms.len());
            for term in terms {
                let derivative = differentiate_inner(term, variable, memo, allow_symbolic_unary)?;
                if !derivative.is_zero() || !derivative.domain_conditions().is_empty() {
                    derivatives.push(derivative);
                }
            }
            sum_terms(derivatives)
        }
        ExprView::Mul(factors) => {
            let mut terms = Vec::new();
            for (index, factor) in factors.iter().enumerate() {
                let derivative = differentiate_inner(factor, variable, memo, allow_symbolic_unary)?;
                if derivative.is_zero() {
                    // A zero from e.g. log(y) can carry a new domain restriction.
                    if !derivative.domain_conditions().is_empty() {
                        terms.push(derivative);
                    }
                    continue;
                }
                let others = factors[..index]
                    .iter()
                    .chain(&factors[index + 1..])
                    .cloned();
                let term = if plain_one(&derivative) {
                    Expr::mul(others)
                } else {
                    Expr::mul(std::iter::once(derivative).chain(others))
                };
                terms.push(term);
            }
            sum_terms(terms)
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_zero() {
                // The source may represent a guarded identity. Do not form
                // u^(-1) or discard the source's nonzero restriction.
                Expr::from_i64(0)
            } else if exponent.is_one() {
                // Forming u^0 through Expr::pow would add NonZero(u), even
                // though the derivative of u^1 is simply D(u).
                differentiate_inner(base, variable, memo, allow_symbolic_unary)?
            } else {
                let base_derivative =
                    differentiate_inner(base, variable, memo, allow_symbolic_unary)?;
                if base_derivative.is_zero() && exponent.sign() == num_bigint::Sign::Plus {
                    base_derivative
                } else if exponent.to_i64() == Some(2) {
                    chain_rule(base_derivative, [Expr::from_i64(2), base.clone()])
                } else {
                    let reduced_power = Expr::pow(base.clone(), exponent - BigInt::one())?;
                    let coefficient = exponent
                        .to_i64()
                        .map_or_else(|| Expr::integer(exponent.clone()), Expr::from_i64);
                    chain_rule(base_derivative, [coefficient, reduced_power])
                }
            }
        }
        ExprView::RationalPow { base, exponent } => {
            let base_derivative = differentiate_inner(base, variable, memo, allow_symbolic_unary)?;
            rational_power_derivative(base, exponent, base_derivative)?
        }
        ExprView::Function { function, args } => {
            differentiate_function(function, args, variable, memo, allow_symbolic_unary)?
        }
    };

    let derivative = if expression.domain_conditions().is_empty() {
        derivative
    } else {
        derivative.with_conditions(expression.domain_conditions().iter().cloned())
    };
    memo.insert(id, derivative.clone());
    Ok(derivative)
}

fn sum_terms(mut terms: Vec<Expr>) -> Expr {
    match terms.len() {
        0 => Expr::from_i64(0),
        1 if terms[0].domain_conditions().is_empty() => terms.pop().unwrap(),
        _ => Expr::add(terms),
    }
}

fn plain_one(expression: &Expr) -> bool {
    expression.domain_conditions().is_empty() && expression.as_rational().is_some_and(One::is_one)
}

fn chain_rule<const N: usize>(inner: Expr, outer: [Expr; N]) -> Expr {
    if inner.is_zero() {
        return inner.with_conditions(outer.iter().flat_map(Expr::domain_conditions).cloned());
    }
    if plain_one(&inner) {
        if let [factor] = outer.as_slice()
            && factor.domain_conditions().is_empty()
        {
            return factor.clone();
        }
        return Expr::mul(outer);
    }
    Expr::mul(outer.into_iter().chain([inner]))
}

fn rational_power_derivative(
    base: &Expr,
    exponent: &BigRational,
    base_derivative: Expr,
) -> Result<Expr, DifferentiationError> {
    if base_derivative.is_zero() {
        return Ok(Expr::from_i64(0));
    }
    let reduced_exponent = exponent.clone() - BigRational::one();
    let reduced_power =
        real_rational_power(base.clone(), reduced_exponent).map_err(|error| match error {
            crate::math::rational_power::RationalPowerError::Expression(error) => {
                DifferentiationError::Expression(error)
            }
            crate::math::rational_power::RationalPowerError::UndefinedZeroPower
            | crate::math::rational_power::RationalPowerError::NegativeBaseEvenDenominator => {
                unreachable!("symbolic reduced rational power is constructible")
            }
        })?;
    let derivative = chain_rule(
        base_derivative,
        [Expr::from_rational(exponent.clone())?, reduced_power],
    );
    // Even-denominator powers are defined on a half-line whose zero
    // boundary is not interior to the real domain. Restrict the
    // derivative to that domain's open interior. Odd-denominator
    // powers with exponent greater than one can be differentiable at
    // zero; negative reduced powers already add their own NonZero guard.
    Ok(if (exponent.denom() % BigInt::from(2u8)).is_zero() {
        derivative.with_domain_condition(DomainCondition::NonZero(base.clone()))
    } else {
        derivative
    })
}

fn differentiate_function(
    function: &FunctionSymbol,
    arguments: &[Expr],
    variable: &Symbol,
    memo: &mut HashMap<usize, Expr>,
    allow_symbolic_unary: bool,
) -> Result<Expr, DifferentiationError> {
    let name = canonicalize_active_function_name(function.name());
    if let Some(constant) = ExactConstant::from_name(name) {
        if arguments.is_empty() {
            return Ok(Expr::from_i64(0));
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
                | "CarlsonRF"
                | "CarlsonRD"
                | "CarlsonRJ"
                | "CarlsonRC"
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
        if matches!(
            name,
            "AiryAi"
                | "AiryBi"
                | "AiryAiPrime"
                | "AiryBiPrime"
                | "EllipticK"
                | "Hypergeometric0F1"
                | "Hypergeometric1F1"
                | "LegendreP"
                | "ChebyshevT"
                | "ChebyshevU"
                | "HermiteH"
                | "HermiteHe"
                | "LaguerreL"
                | "JacobiP"
                | "GegenbauerC"
        ) {
            let mut terms = Vec::new();
            for (index, argument) in arguments.iter().enumerate() {
                let arg_deriv =
                    differentiate_inner(argument, variable, memo, allow_symbolic_unary)?;
                if arg_deriv.is_zero() {
                    continue;
                }
                let partial = crate::math::special::derivatives::direct_partial_derivative(
                    name, arguments, index,
                )
                .map_err(|_| DifferentiationError::UnsupportedFunction {
                    function: name.to_owned(),
                })?
                .ok_or_else(|| DifferentiationError::UnsupportedFunction {
                    function: name.to_owned(),
                })?;
                terms.push(chain_rule(arg_deriv, [partial]));
            }
            let sum = if terms.is_empty() {
                Expr::from_i64(0)
            } else {
                Expr::add(terms)
            };
            return Ok(sum);
        }
        if allow_symbolic_unary && arguments.len() == 1 {
            let argument = &arguments[0];
            let argument_derivative =
                differentiate_inner(argument, variable, memo, allow_symbolic_unary)?;
            if argument_derivative.is_zero() {
                return Ok(Expr::from_i64(0));
            }
            let first = Expr::apply(
                DERIVATIVE_FUNCTION_NAME,
                [
                    Expr::from_i64(1),
                    Expr::symbol(function.name()),
                    argument.clone(),
                ],
            );
            return Ok(chain_rule(argument_derivative, [first]));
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
    if argument_derivative.is_zero()
        && matches!(
            name,
            "exp" | "sin" | "cos" | "sinh" | "cosh" | "tanh" | "sech"
        )
    {
        return Ok(argument_derivative);
    }
    let result = match name {
        "exp" => chain_rule(
            argument_derivative,
            [real_unary_function("exp", argument.clone())],
        ),
        "sqrt" => {
            // Reuse the branch checks, but never memoize this temporary by address.
            let half = BigRational::new(BigInt::one(), BigInt::from(2));
            let square_root = Expr::pow_rational(argument.clone(), half.clone())?;
            rational_power_derivative(argument, &half, argument_derivative)?
                .with_conditions(square_root.domain_conditions().iter().cloned())
        }
        "log" | "log_abs" => {
            let quotient = if argument_derivative.is_zero() {
                argument_derivative
            } else {
                chain_rule(argument_derivative, [Expr::pow(argument.clone(), -1)?])
            };
            let condition = if name == "log" {
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument.clone()])
            } else {
                DomainCondition::NonZero(argument.clone())
            };
            quotient.with_domain_condition(condition)
        }
        "sin" => chain_rule(
            argument_derivative,
            [real_unary_function("cos", argument.clone())],
        ),
        "cos" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                real_unary_function("sin", argument.clone()),
            ],
        ),
        "tan" => chain_rule(
            argument_derivative,
            [Expr::pow(
                real_unary_function("sec", argument.clone()),
                BigInt::from(2),
            )?],
        ),
        "cot" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                Expr::pow(
                    real_unary_function("csc", argument.clone()),
                    BigInt::from(2),
                )?,
            ],
        ),
        "sec" => chain_rule(
            argument_derivative,
            [
                real_unary_function("sec", argument.clone()),
                real_unary_function("tan", argument.clone()),
            ],
        ),
        "csc" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                real_unary_function("csc", argument.clone()),
                real_unary_function("cot", argument.clone()),
            ],
        ),
        "sinh" => chain_rule(
            argument_derivative,
            [real_unary_function("cosh", argument.clone())],
        ),
        "cosh" => chain_rule(
            argument_derivative,
            [real_unary_function("sinh", argument.clone())],
        ),
        "tanh" => chain_rule(
            argument_derivative,
            [Expr::pow(
                real_unary_function("sech", argument.clone()),
                BigInt::from(2),
            )?],
        ),
        "coth" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                Expr::pow(
                    real_unary_function("csch", argument.clone()),
                    BigInt::from(2),
                )?,
            ],
        ),
        "sech" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                real_unary_function("sech", argument.clone()),
                real_unary_function("tanh", argument.clone()),
            ],
        ),
        "csch" => chain_rule(
            argument_derivative,
            [
                Expr::from_i64(-1),
                real_unary_function("csch", argument.clone()),
                real_unary_function("coth", argument.clone()),
            ],
        ),
        ARCSIN_FUNCTION_NAME | ARCCOS_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([Expr::from_i64(1), Expr::mul([Expr::from_i64(-1), square])]);
            let denominator = inverse_positive_sqrt(radicand.clone())?;
            let quotient = chain_rule(argument_derivative, [denominator]);
            let result = if name == ARCCOS_FUNCTION_NAME {
                Expr::mul([Expr::from_i64(-1), quotient])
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
            let radicand = Expr::add([Expr::from_i64(1), square]);
            chain_rule(argument_derivative, [inverse_positive_sqrt(radicand)?])
                .with_domain_condition(DomainCondition::predicate(
                    REAL_ARCSINH_DOMAIN_PREDICATE,
                    [argument.clone()],
                ))
        }
        ARCCOSH_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let radicand = Expr::add([square, Expr::from_i64(-1)]);
            let derivative_domain = Expr::add([argument.clone(), Expr::from_i64(-1)]);
            chain_rule(argument_derivative, [inverse_positive_sqrt(radicand)?])
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [derivative_domain],
                ))
        }
        ARCTAN_FUNCTION_NAME | ARCCOT_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let denominator = Expr::add([Expr::from_i64(1), square]);
            let numerator = if name == ARCCOT_FUNCTION_NAME {
                Expr::mul([Expr::from_i64(-1), argument_derivative])
            } else {
                argument_derivative
            };
            real_quotient(numerator, denominator)?
        }
        ARCTANH_FUNCTION_NAME | ARCCOTH_FUNCTION_NAME => {
            let square = Expr::pow(argument.clone(), BigInt::from(2))?;
            let denominator =
                Expr::add([Expr::from_i64(1), Expr::mul([Expr::from_i64(-1), square])]);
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
            let radicand = Expr::add([square, Expr::from_i64(-1)]);
            let numerator = if name == "ArcCsc" {
                Expr::mul([Expr::from_i64(-1), argument_derivative])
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
            let radicand = Expr::add([Expr::from_i64(1), Expr::mul([Expr::from_i64(-1), square])]);
            chain_rule(
                argument_derivative,
                [
                    Expr::from_i64(-1),
                    Expr::pow(argument.clone(), BigInt::from(-1))?,
                    inverse_positive_sqrt(radicand)?,
                ],
            )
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
            let radicand = Expr::add([Expr::from_i64(1), square]);
            chain_rule(
                argument_derivative,
                [
                    Expr::from_i64(-1),
                    Expr::pow(absolute, BigInt::from(-1))?,
                    inverse_positive_sqrt(radicand)?,
                ],
            )
            .with_domain_condition(DomainCondition::NonZero(argument.clone()))
        }
        _ => unreachable!("function name was checked above"),
    };
    Ok(result)
}

pub(crate) fn canonicalize_active_function_name(name: &str) -> &str {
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
