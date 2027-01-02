use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::rational_power::RationalPowerError;
use crate::math::special::elliptic::EllipticParameterHead;
use crate::{DomainCondition, ExactConstant, Expr, ExprError, Symbol};

mod construction;
mod heads;
mod rules;
mod special;

pub(crate) use rules::canonicalize_active_function_name;
use rules::differentiate_inner;

pub(crate) use construction::{DERIVATIVE_FUNCTION_NAME, derivative_application};
pub(crate) use heads::reciprocal_inverse_alias;

pub use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;

/// Domain predicate for the real inverse-sine and inverse-cosine constructors.
pub const REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE: &str =
    "symrs::math::real_closed_unit_interval";

/// Domain predicate for the real inverse-hyperbolic-sine constructor.
pub const REAL_ARCSINH_DOMAIN_PREDICATE: &str = "symrs::math::real_arcsinh_domain";

/// Domain predicate for the real inverse-hyperbolic-cosine constructor.
pub const REAL_ARCCOSH_DOMAIN_PREDICATE: &str = "symrs::math::real_arccosh_domain";
/// Domain predicate for differentiability of the principal quadrant-aware ArcTan.
/// For arguments that vary, this requires a nonzero radius and excludes the
/// principal-argument branch cut (negative real axis, including its origin).
/// It is deliberately conservative at points where a particular composition
/// might remain differentiable along that cut.
pub const REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE: &str =
    "symrs::math::real_arctan2_derivative_domain";

/// Domain predicate for the principal real inverse hyperbolic secant.
/// Its source domain is (0, 1], while its derivative exists only on (0, 1).
pub const REAL_ARCSECH_DOMAIN_PREDICATE: &str = "symrs::math::real_arcsech_domain";

/// Domain predicate for the principal real inverse secant and cosecant.
/// Both source domains are |u| >= 1.
pub const REAL_ARCSEC_DOMAIN_PREDICATE: &str = "symrs::math::real_arcsec_domain";

/// Domain predicate for the real general-power constructor.
///
/// Its two arguments must be real, and the base must be strictly positive.
pub const REAL_POWER_DOMAIN_PREDICATE: &str = "symrs::math::real_power_domain";

const ARCSIN_FUNCTION_NAME: &str = "ArcSin";
const ARCCOS_FUNCTION_NAME: &str = "ArcCos";
const ARCSINH_FUNCTION_NAME: &str = "ArcSinh";
const ARCCOSH_FUNCTION_NAME: &str = "ArcCosh";
const REAL_POWER_FUNCTION_NAME: &str = "real_power";

/// Errors returned by formal symbolic differentiation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum DifferentiationError {
    /// A function application has no derivative rule in the supported grammar.
    #[error("no formal derivative rule is defined for function {function}")]
    UnsupportedFunction {
        /// Name of the unsupported function.
        function: String,
    },
    /// A supported unary function was called with the wrong number of arguments.
    #[error("function {function} expects {expected} argument, received {actual}")]
    UnsupportedFunctionArity {
        /// Name of the malformed function application.
        function: String,
        /// Required argument count.
        expected: usize,
        /// Supplied argument count.
        actual: usize,
    },
    /// An expression constructor rejected a generated power.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The exact real rational-power constructor rejected a generated value.
    #[error(transparent)]
    RationalPower(#[from] RationalPowerError),
}

/// Formally differentiates an expression with respect to one real symbol.
///
/// Supports arithmetic, exact powers, elementary functions (including real
/// principal inverses), and special functions used by Rubi antiderivatives.
/// ArcTan and ArcCot are total on real arguments; ArcSin and ArcCos have
/// source domain [-1, 1] and are differentiable only in (-1, 1). ArcSinh is
/// real on all real inputs; ArcCosh has source domain [1, infinity) and is
/// differentiable only above 1. ArcTanh requires its argument in (-1, 1), and
/// ArcCoth requires its argument below -1 or above 1.
/// ArcSec and ArcCsc are differentiable for |u| > 1, ArcSech for 0 < u < 1,
/// and ArcCsch for u ≠ 0.
///
/// A unary derivative family is represented as `Derivative(n, f, u)`, where
/// `f` is a symbol naming the function and both `n` and `f` are independent of
/// the differentiation variable. Its formal derivative is `u' * Derivative(n + 1, f, u)`.
///
/// The differentiator recognizes supported function heads by exact name and
/// arity, not by construction provenance. Thus any binary head named
/// `real_power`, including a generic, uninterpreted head made by raw
/// `Expr::apply("real_power", ...)`, is differentiated with the real-power
/// rule; that spelling is the caller's assertion that the head has real-power
/// semantics. `Expr::apply` records no real-power domain, so use [real_power]
/// for a guarded source expression. Real powers require a strictly positive real base and real
/// exponent; symbolic exponents are not inferred from integer-power nodes. The
/// generated derivative carries [REAL_POWER_DOMAIN_PREDICATE], but this routine
/// neither proves the requirement nor adds a missing guard to the source.
/// Ordinary logarithm domains are represented with
/// [REAL_POSITIVE_DOMAIN_PREDICATE], log_abs domains with
/// [DomainCondition::NonZero], and inverse-function domains with their exported
/// predicates. This routine emits these requirements but does not prove them
/// for general expressions. Negative powers retain their nonzero-base
/// conditions.
///
/// Every source domain condition is preserved, including opaque predicates.
/// The result is a formal derivative in the supported real-function grammar;
/// arbitrary opaque source predicates do not establish analytic
/// differentiability. The result is built without expansion, and shared source
/// subexpressions are differentiated once per call.
///
/// # Errors
/// Returns [DifferentiationError::UnsupportedFunction] for an unknown function
/// name or a unary derivative family with invalid parameters,
/// [DifferentiationError::UnsupportedFunctionArity] if a supported function
/// has the wrong arity, or [DifferentiationError::Expression] if constructing
/// a generated power fails.
pub fn differentiate(expression: &Expr, variable: &Symbol) -> Result<Expr, DifferentiationError> {
    differentiate_inner(expression, variable, &mut HashMap::new(), false)
}

/// Differentiates `expression` like [`differentiate`], additionally treating unknown unary
/// function applications `f(u)` as smooth symbolic functions with chain-rule derivative
/// `Derivative(1, f, u) * du/dx`.
pub fn differentiate_with_symbolic_functions(
    expression: &Expr,
    variable: &Symbol,
) -> Result<Expr, DifferentiationError> {
    differentiate_inner(expression, variable, &mut HashMap::new(), true)
}

/// Constructs a real general power with a strictly positive real base.
///
/// The named real_power head is distinct from Expr::pow, whose exponent is an
/// integer. Both base and exponent are retained exactly and the domain
/// requirement is attached as REAL_POWER_DOMAIN_PREDICATE. Differentiation
/// applies the logarithmic derivative only to this explicit head.
pub fn real_power(base: Expr, exponent: Expr) -> Expr {
    Expr::apply(REAL_POWER_FUNCTION_NAME, [base.clone(), exponent.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_POWER_DOMAIN_PREDICATE, [base, exponent]),
    )
}

/// Constructs the real principal inverse sine on [-1, 1].
pub fn real_arcsin(argument: Expr) -> Expr {
    Expr::apply(ARCSIN_FUNCTION_NAME, [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the real principal inverse cosine on [-1, 1].
pub fn real_arccos(argument: Expr) -> Expr {
    Expr::apply(ARCCOS_FUNCTION_NAME, [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the real inverse hyperbolic sine on the real line.
pub fn real_arcsinh(argument: Expr) -> Expr {
    Expr::apply(ARCSINH_FUNCTION_NAME, [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_ARCSINH_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the real inverse hyperbolic cosine on [1, infinity).
pub fn real_arccosh(argument: Expr) -> Expr {
    Expr::apply(ARCCOSH_FUNCTION_NAME, [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_ARCCOSH_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs an active Rubi function head from its source DSL name.
///
/// Trigonometric and hyperbolic heads use the active lowercase names already
/// recognized by calculus. Rubi's one-argument Log retains principal-log
/// semantics in general DSL values. The real ArcCoth primitive path handles its
/// `1 - u^2` logarithm with log_abs using the source's strict real branch.
/// Inverse heads retain their principal-real names and attach source-domain
/// requirements. No inert Rubi pattern head is accepted here, so an inert trig
/// marker cannot escape as an antiderivative value.
/// Incomplete elliptic integrals take the Mathematica parameter m, not the
/// modulus k used by the legacy CAS constructors.
/// `Derivative(n, f, u)` retains the unary family; exact zero order applies
/// the named function `f` to `u`.
pub fn rubi_function(name: &str, arguments: Vec<Expr>) -> Result<Expr, String> {
    if name == DERIVATIVE_FUNCTION_NAME {
        let [order, function, argument]: [Expr; 3] =
            arguments.try_into().map_err(|args: Vec<_>| {
                format!(
                    "function {name} expects three arguments, received {}",
                    args.len()
                )
            })?;
        return derivative_application(order, function, argument)
            .ok_or_else(|| format!("function {name} expects a symbol as its second argument"));
    }
    if matches!(name, "Pi" | "I" | "E") {
        if arguments.is_empty() {
            let constant = ExactConstant::from_name(name).expect("matched exact constant name");
            return Ok(Expr::exact_constant(constant));
        }
        return Err(format!("constant {name} takes no arguments"));
    }
    if name == "ArcTan" && arguments.len() == 2 {
        let [x, y] = arguments.as_slice() else {
            unreachable!()
        };
        return Ok(real_arctan_two_arguments(x.clone(), y.clone()));
    }
    if let Some(head) = EllipticParameterHead::from_surface(name, arguments.len()) {
        return Ok(Expr::apply(head.internal_name(), arguments));
    }

    if arguments.len() != 1 {
        return Err(format!(
            "function {name} expects one argument, received {}",
            arguments.len()
        ));
    }
    let argument = arguments
        .into_iter()
        .next()
        .expect("one argument was checked");
    let active_name = match reciprocal_inverse_alias(name, 1).unwrap_or(name) {
        "Exp" | "exp" => "exp",
        "Log" => "log",
        "log" => "log",
        "Sin" | "sin" => "sin",
        "Cos" | "cos" => "cos",
        "Tan" | "tan" => "tan",
        "Cot" | "cot" => "cot",
        "Sec" | "sec" => "sec",
        "Csc" | "csc" => "csc",
        "Sinh" | "sinh" => "sinh",
        "Cosh" | "cosh" => "cosh",
        "Tanh" | "tanh" => "tanh",
        "Coth" | "coth" => "coth",
        "Sech" | "sech" => "sech",
        "Csch" | "csch" => "csch",
        "ArcSin" => "ArcSin",
        "ArcCos" => "ArcCos",
        "ArcTan" => "ArcTan",
        "ArcCot" => "ArcCot",
        "ArcSec" => "ArcSec",
        "ArcCsc" => "ArcCsc",
        "ArcSinh" => "ArcSinh",
        "ArcCosh" => "ArcCosh",
        "ArcTanh" => "ArcTanh",
        "ArcCoth" => "ArcCoth",
        "ArcSech" => "ArcSech",
        "ArcCsch" => "ArcCsch",
        other => return Err(format!("unsupported RHS function {other}")),
    };
    Ok(real_unary_function(active_name, argument))
}

fn real_unary_function(name: &str, argument: Expr) -> Expr {
    match name {
        "log" => Expr::apply("log", [argument]),
        "tan" | "sec" => Expr::apply(name, [argument.clone()])
            .with_domain_condition(DomainCondition::NonZero(Expr::apply("cos", [argument]))),
        "cot" | "csc" => Expr::apply(name, [argument.clone()])
            .with_domain_condition(DomainCondition::NonZero(Expr::apply("sin", [argument]))),
        "coth" | "csch" => Expr::apply(name, [argument.clone()])
            .with_domain_condition(DomainCondition::NonZero(Expr::apply("sinh", [argument]))),
        "ArcSin" => real_arcsin(argument),
        "ArcCos" => real_arccos(argument),
        "ArcTan" => Expr::arctan(argument),
        "ArcCot" => Expr::arccot(argument),
        "ArcSec" | "ArcCsc" => Expr::apply(name, [argument.clone()]).with_domain_condition(
            DomainCondition::predicate(REAL_ARCSEC_DOMAIN_PREDICATE, [argument]),
        ),
        "ArcSinh" => real_arcsinh(argument),
        "ArcCosh" => real_arccosh(argument),
        "ArcTanh" => Expr::arctanh(argument),
        "ArcCoth" => Expr::arccoth(argument),
        "ArcSech" => Expr::apply(name, [argument.clone()]).with_domain_condition(
            DomainCondition::predicate(REAL_ARCSECH_DOMAIN_PREDICATE, [argument]),
        ),
        "ArcCsch" => Expr::apply(name, [argument.clone()])
            .with_domain_condition(DomainCondition::NonZero(argument)),
        _ => Expr::apply(name, [argument]),
    }
}

fn real_arctan_two_arguments(x: Expr, y: Expr) -> Expr {
    let input_conditions = x
        .domain_conditions()
        .iter()
        .chain(y.domain_conditions().iter())
        .cloned()
        .collect::<Vec<_>>();
    let x_value = x.as_rational();
    let y_value = y.as_rational();
    if y_value.is_some_and(Zero::is_zero)
        && let Some(x_value) = x_value
    {
        if x_value.is_positive() {
            return Expr::integer(0).with_conditions(input_conditions.iter().cloned());
        }
        if x_value.is_negative() {
            return Expr::exact_constant(ExactConstant::Pi)
                .with_conditions(input_conditions.iter().cloned());
        }
    }
    if x_value.is_some_and(Zero::is_zero)
        && let Some(y_value) = y_value
    {
        if y_value.is_positive() {
            return Expr::mul([
                Expr::exact_constant(ExactConstant::Pi),
                Expr::from_rational(BigRational::new(BigInt::one(), BigInt::from(2)))
                    .expect("one-half angle multiplier is exact"),
            ])
            .with_conditions(input_conditions.iter().cloned());
        }
        if y_value.is_negative() {
            return Expr::mul([
                Expr::integer(-1),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::from_rational(BigRational::new(BigInt::one(), BigInt::from(2)))
                    .expect("one-half angle multiplier is exact"),
            ])
            .with_conditions(input_conditions.iter().cloned());
        }
    }
    let radius_squared = Expr::add([
        Expr::pow(x.clone(), BigInt::from(2)).expect("squaring an argument is defined"),
        Expr::pow(y.clone(), BigInt::from(2)).expect("squaring an argument is defined"),
    ]);
    Expr::apply("ArcTan", [x, y])
        .with_domain_condition(DomainCondition::NonZero(radius_squared))
        .with_conditions(input_conditions)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod dag_tests {
    use super::*;

    #[test]
    fn differentiates_shared_sine_chains_exactly_with_source_guards() {
        let x = Symbol::new("x");
        let guard = DomainCondition::predicate("test::opaque", [Expr::symbol("x")]);
        for square in [false, true] {
            let mut value = Expr::symbol("x");
            let mut expected = Expr::from_i64(1);
            for _ in 0..32 {
                let slope = Expr::mul([Expr::apply("cos", [value.clone()]), expected.clone()]);
                let (other, derivative) = if square {
                    (
                        Expr::pow(value.clone(), 2).unwrap(),
                        Expr::mul([Expr::from_i64(2), value.clone(), expected]),
                    )
                } else {
                    (value.clone(), expected)
                };
                value = Expr::add([Expr::apply("sin", [value]), other]);
                expected = Expr::add([slope, derivative]);
            }
            let guarded = value.with_domain_condition(guard.clone());
            let actual = differentiate(&guarded, &x).unwrap();
            assert_eq!(actual.domain_conditions(), guarded.domain_conditions());
            assert!(actual == expected.with_domain_condition(guard.clone()));
            let cosines = actual.subexprs().filter(|e| {
                matches!(e.view(),
                    crate::ExprView::Function { function, .. } if function.name() == "cos"
                )
            });
            assert_eq!(cosines.count(), 32);
        }
    }

    #[test]
    fn constant_subtrees_still_validate_functions_and_generate_guards() {
        let x = Symbol::new("x");
        let y = Expr::symbol("y");
        for bad in [
            Expr::apply("unknown", [y.clone()]),
            Expr::apply("sin", [y.clone(), y.clone()]),
        ] {
            let nested = Expr::pow(Expr::apply("cos", [bad.clone()]), 2).unwrap();
            let error = differentiate(&bad, &x).unwrap_err();
            assert_eq!(differentiate(&nested, &x), Err(error));
        }
        let log = Expr::apply("log", [y.clone()]);
        let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [y.clone()]);
        let product = Expr::mul([y, Expr::apply("sin", [log])]);
        let source = Expr::add([Expr::symbol("x"), product]);
        assert_eq!(
            differentiate(&source, &x),
            Ok(Expr::from_i64(1).with_domain_condition(guard))
        );
    }

    #[test]
    fn unrelated_polynomials_keep_source_and_generated_conditions() {
        let x = Symbol::new("x");
        let y = Expr::symbol("y");
        let unrelated = Expr::pow(Expr::add([y.clone(), Expr::from_i64(3)]), 9).unwrap();
        assert_eq!(differentiate(&unrelated, &x), Ok(Expr::from_i64(0)));
        let guarded = unrelated.with_domain_condition(DomainCondition::predicate(
            "test::source",
            [Expr::symbol("x")],
        ));
        let derivative = differentiate(&guarded, &x).unwrap();
        assert!(derivative.is_zero());
        assert_eq!(derivative.domain_conditions(), guarded.domain_conditions());

        // A raw negative power can acquire a guard from the reduced power.
        let reciprocal = Expr::pow(y.clone(), -1).unwrap().without_conditions();
        assert_eq!(
            differentiate(&reciprocal, &x),
            Ok(Expr::from_i64(0).with_domain_condition(DomainCondition::NonZero(y)))
        );
    }

    #[test]
    fn distinct_square_roots_use_their_own_branch_and_derivative() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let radicands = [
            x.clone(),
            Expr::symbol("y"),
            Expr::add([x, Expr::from_i64(2)]),
        ];
        let exact = Expr::add(radicands.iter().map(|value| {
            Expr::pow_rational(value.clone(), BigRational::new(1.into(), 2.into())).unwrap()
        }));
        let calls = Expr::add(radicands.map(|value| Expr::apply("sqrt", [value])));
        assert_eq!(
            differentiate(&calls, &variable).unwrap(),
            differentiate(&exact, &variable).unwrap()
        );
    }
}
