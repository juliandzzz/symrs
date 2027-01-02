use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, ExactConstant, Expr, ExprView, Polynomial, RationalFunction, Symbol};

use crate::math::special::log_integral::REAL_LOG_INTEGRAL_DOMAIN_PREDICATE;
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ERF_DOMAIN_PREDICATE,
    REAL_GAMMA_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, real_rational_power,
};

use super::{
    DifferentiationError, REAL_ARCCOSH_DOMAIN_PREDICATE, REAL_ARCSEC_DOMAIN_PREDICATE,
    REAL_ARCSECH_DOMAIN_PREDICATE, REAL_ARCSINH_DOMAIN_PREDICATE,
    REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE, REAL_POWER_FUNCTION_NAME,
    differentiate, real_arccos, real_arccosh, real_arcsin, real_arcsinh, real_power, rubi_function,
};

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, BigInt::from(exponent)).expect("test power is defined")
}

fn positive(argument: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument])
}

fn open_unit_interval(argument: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument])
}

fn outside_closed_unit_interval(argument: Expr) -> DomainCondition {
    DomainCondition::predicate(
        REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        [argument],
    )
}

fn algebraic_value_at(expression: &Expr, variable: &Symbol, value: i64) -> BigRational {
    let rational =
        RationalFunction::from_expr_algebraic(expression).expect("test expression is rational");
    rational
        .evaluate(&HashMap::from([(
            variable.clone(),
            BigRational::from_integer(BigInt::from(value)),
        )]))
        .expect("test expression has a finite value")
}

fn coefficientwise_polynomial_derivative(polynomial: &Polynomial, variable: &Symbol) -> Polynomial {
    let Some(variable_index) = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable)
    else {
        return Polynomial::zero();
    };

    let terms = polynomial.terms().filter_map(|(exponents, coefficient)| {
        let degree = exponents[variable_index];
        if degree == 0 {
            return None;
        }

        let derivative_coefficient =
            coefficient.clone() * BigRational::from_integer(BigInt::from(degree));
        let mut factors = vec![Expr::from_normalized_rational(derivative_coefficient)];
        for (index, (symbol, exponent)) in polynomial
            .variables()
            .iter()
            .zip(exponents.iter())
            .enumerate()
        {
            let exponent = if index == variable_index {
                *exponent - 1
            } else {
                *exponent
            };
            if exponent > 0 {
                factors.push(power(Expr::symbol(symbol.name()), i64::from(exponent)));
            }
        }
        Some(Expr::mul(factors))
    });
    let expression = Expr::add(terms);
    Polynomial::from_expr(&expression).expect("coefficientwise result is polynomial")
}

fn quotient_rule_oracle(expression: &Expr, variable: &Symbol) -> RationalFunction {
    let source =
        RationalFunction::from_expr_algebraic(expression).expect("oracle input is rational");
    let numerator = RationalFunction::from_polynomial(source.numerator().clone());
    let denominator = RationalFunction::from_polynomial(source.denominator().clone());
    let numerator_derivative = RationalFunction::from_polynomial(
        coefficientwise_polynomial_derivative(source.numerator(), variable),
    );
    let denominator_derivative = RationalFunction::from_polynomial(
        coefficientwise_polynomial_derivative(source.denominator(), variable),
    );

    numerator_derivative
        .mul(&denominator)
        .expect("oracle numerator product")
        .sub(
            &numerator
                .mul(&denominator_derivative)
                .expect("oracle denominator product"),
        )
        .expect("oracle numerator difference")
        .div(
            &denominator
                .mul(&denominator)
                .expect("oracle squared denominator"),
        )
        .expect("oracle denominator is nonzero")
}

mod domain_conditions;
mod elementary_rules;
mod errors;
mod power_rules;
mod rational_oracle;
mod rubi_construction;
mod special_functions;
