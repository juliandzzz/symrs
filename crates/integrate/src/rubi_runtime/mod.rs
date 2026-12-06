//! Statically dispatched algebraic utilities for compiled RUBI rules.
//!
//! These utilities operate in the integrator’s unchecked algebraic mode. An
//! expression produced by a rule is valid locally on intervals where the
//! inputs and result are defined; these operations do not certify a domain.
//!
//! Active trigonometric heads use the CAS spelling (`sin`, `cos`, and so
//! on); inert circular heads have the `rubi::` prefix.

pub mod algebra;
pub mod polynomial;
pub mod predicates;
pub mod transform;

mod host;

pub(crate) use host::{RuntimeHost, int_sum};

use num_traits::ToPrimitive;
use symrs_core::{Expr, ExprView, Symbol};

use crate::rule::algebraic;

/// Expression-valued operations in the compiled rule language.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RubiBuiltin {
    IntPart,
    FracPart,
    BinomialDegree,
    Expon,
    ExponMin,
    ExponList,
    Coeff,
    PolynomialQuotient,
    PolynomialRemainder,
    Numerator,
    Denominator,
    SmartNumerator,
    SmartDenominator,
    FreeFactors,
    NonfreeFactors,
    RemoveContent,
    FactorNumericGcd,
    Rt,
    ExpandToSum,
    ExpandIntegrand,
    SimplifyIntegrand,
    Simp,
    SimplifyAntiderivative,
    Subst,
    SubstFor,
    DerivativeDivides,
    DiffExpr,
    FunctionOfTrig,
    ActivateTrig,
    DeactivateTrig,
    ExpandTrig,
    ExpandTrigReduce,
}

/// Boolean guards in the compiled rule language.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RubiPred {
    FreeQ,
    EqQ,
    NeQ,
    IntegerQ,
    IntegersQ,
    RationalQ,
    FractionQ,
    IGtQ,
    ILtQ,
    IGeQ,
    ILeQ,
    GtQ,
    LtQ,
    GeQ,
    LeQ,
    PosQ,
    NegQ,
    NonPosQ,
    NonNegQ,
    FalseQ,
    NotQ,
    SumQ,
    NonsumQ,
    ProductQ,
    PowerQ,
    SumSimplerQ,
    SimplerQ,
    SimplerSqrtQ,
    InverseFunctionFreeQ,
    NiceSqrtQ,
    PerfectSquareQ,
    HalfIntegerQ,
    PolyQ,
    PolynomialQ,
    LinearQ,
    LinearMatchQ,
    QuadraticQ,
    QuadraticMatchQ,
    BinomialQ,
    BinomialMatchQ,
    TrinomialQ,
    TrinomialMatchQ,
    RationalFunctionQ,
    PiecewiseLinearQ,
    FunctionOfQ,
    KnownSineIntegrandQ,
    KnownSecantIntegrandQ,
    KnownTrigIntegrandQ,
}

#[derive(Clone, Copy)]
enum Exponents {
    Highest,
    Lowest,
    List,
}

/// Evaluates a builtin with RUBI argument order, using `var` when the
/// integration variable is omitted. `SubstFor` takes the old subexpression
/// before the expression to rewrite. `Coeff` defaults to degree one.
///
/// Returns a value-only expression, or `None` for malformed operands and
/// inapplicable partial operations such as division by a zero derivative.
pub fn eval_builtin(builtin: RubiBuiltin, args: &[Expr], var: &Symbol) -> Option<Expr> {
    algebraic(&eval_builtin_guarded(builtin, args, var)?).ok()
}

fn eval_builtin_guarded(builtin: RubiBuiltin, args: &[Expr], var: &Symbol) -> Option<Expr> {
    use RubiBuiltin::*;

    match builtin {
        IntPart => with_scale(args, predicates::int_part),
        FracPart => with_scale(args, predicates::frac_part),
        BinomialDegree => with_variable(args, var, polynomial::binomial_degree)?,
        Expon => eval_expon(args, var, Exponents::Highest),
        ExponMin => eval_expon(args, var, Exponents::Lowest),
        ExponList => eval_expon(args, var, Exponents::List),
        Coeff => match args {
            [u] => Some(polynomial::coeff(u, var, 1)),
            [u, k] if k.as_rational().is_some() => Some(polynomial::coeff(u, var, degree(k)?)),
            [u, form] => Some(polynomial::coeff_in_form(u, form, var, 1)),
            [u, form, k] => Some(polynomial::coeff_in_form(u, form, var, degree(k)?)),
            _ => None,
        },
        PolynomialQuotient => with_two_and_variable(args, var, polynomial::polynomial_quotient)?,
        PolynomialRemainder => with_two_and_variable(args, var, polynomial::polynomial_remainder)?,
        Numerator => unary(args, polynomial::numerator),
        Denominator => unary(args, polynomial::denominator),
        SmartNumerator => unary(args, polynomial::smart_numerator),
        SmartDenominator => unary(args, polynomial::smart_denominator),
        FreeFactors => with_variable(args, var, algebra::free_factors),
        NonfreeFactors => with_variable(args, var, algebra::nonfree_factors),
        RemoveContent => with_variable(args, var, algebra::remove_content),
        FactorNumericGcd => unary(args, algebra::factor_numeric_gcd),
        Rt => binary(args, |u, n| algebra::rt(u, exact_i64(n)?))?,
        ExpandToSum => expand(args, var, algebra::expand_to_sum, false),
        ExpandIntegrand => expand(args, var, algebra::expand_integrand, false),
        SimplifyIntegrand => with_variable(args, var, algebra::simplify_integrand),
        Simp => with_variable(args, var, algebra::simp),
        SimplifyAntiderivative => with_variable(args, var, algebra::simplify_antiderivative),
        Subst => match args {
            [u, old, new] => Some(transform::subst(u, old, new)),
            [u, rule] => {
                let [old, new] = call_args(rule, "Rule")? else {
                    return None;
                };
                Some(transform::subst(u, old, new))
            }
            _ => None,
        },
        SubstFor => match args {
            [old, u] => Some(transform::subst_for(u, old, &Expr::symbol(var.name()))),
            [old, u, new] => Some(transform::subst_for(u, old, new)),
            [factor, old, u, new] => Some(algebra::simplify_integrand(
                &Expr::mul([factor.clone(), transform::subst_for(u, old, new)]),
                new.as_symbol().unwrap_or(var),
            )),
            _ => None,
        },
        DerivativeDivides => with_two_and_variable(args, var, transform::derivative_divides)?,
        DiffExpr => with_variable(args, var, transform::diff_expr)?,
        FunctionOfTrig => with_variable(args, var, transform::function_of_trig)?,
        ActivateTrig => unary(args, transform::activate_trig),
        DeactivateTrig => with_variable(args, var, transform::deactivate_trig),
        ExpandTrig => expand(args, var, transform::expand_trig, true),
        ExpandTrigReduce => expand(args, var, transform::expand_trig_reduce, false),
    }
}

/// Evaluates a guard with RUBI argument order, using `var` when the
/// integration variable is omitted. `KnownTrigIntegrandQ` takes a list of
/// allowed heads followed by the expression.
///
/// Invalid operands and undecidable comparisons return false, except that
/// `NeQ` on two operands is the complement of `EqQ`.
pub fn eval_predicate(pred: RubiPred, args: &[Expr], var: &Symbol) -> bool {
    use RubiPred::*;
    use predicates::*;

    match pred {
        FreeQ => match args {
            [u] => free_of_symbol(u, var),
            [u, vars] => free_q(u, vars),
            _ => false,
        },
        EqQ => binary(args, eq_q).unwrap_or(false),
        NeQ => binary(args, ne_q).unwrap_or(false),
        IntegerQ => unary(args, integer_q).unwrap_or(false),
        IntegersQ => integers_q(args),
        RationalQ => nonempty_all(args, rational_q),
        FractionQ => nonempty_all(args, fraction_q),
        IGtQ => binary(args, igt_q).unwrap_or(false),
        ILtQ => binary(args, ilt_q).unwrap_or(false),
        IGeQ => binary(args, ige_q).unwrap_or(false),
        ILeQ => binary(args, ile_q).unwrap_or(false),
        GtQ => ordered(args, gt_q),
        LtQ => ordered(args, lt_q),
        GeQ => ordered(args, ge_q),
        LeQ => ordered(args, le_q),
        PosQ => unary(args, pos_q).unwrap_or(false),
        NegQ => unary(args, neg_q).unwrap_or(false),
        NonPosQ => unary(args, non_pos_q).unwrap_or(false),
        NonNegQ => unary(args, non_neg_q).unwrap_or(false),
        FalseQ => unary(args, false_q).unwrap_or(false),
        NotQ => unary(args, not_q).unwrap_or(false),
        SumQ => unary(args, sum_q).unwrap_or(false),
        NonsumQ => unary(args, nonsum_q).unwrap_or(false),
        ProductQ => unary(args, product_q).unwrap_or(false),
        PowerQ => unary(args, power_q).unwrap_or(false),
        SumSimplerQ => binary(args, sum_simpler_q).unwrap_or(false),
        SimplerQ => binary(args, simpler_q).unwrap_or(false),
        SimplerSqrtQ => binary(args, simpler_sqrt_q).unwrap_or(false),
        InverseFunctionFreeQ => with_variable(args, var, inverse_function_free_q).unwrap_or(false),
        NiceSqrtQ => unary(args, nice_sqrt_q).unwrap_or(false),
        PerfectSquareQ => unary(args, perfect_square_q).unwrap_or(false),
        HalfIntegerQ => nonempty_all(args, half_integer_q),
        PolyQ => match args {
            [u] => polynomial::poly_q(u, var, None),
            [u, d] if d.as_rational().is_some() => {
                degree(d).is_some_and(|d| polynomial::poly_q(u, var, Some(d)))
            }
            [u, form] => polynomial::poly_in_form_q(u, form, var, None),
            [u, form, d] => {
                degree(d).is_some_and(|d| polynomial::poly_in_form_q(u, form, var, Some(d)))
            }
            _ => false,
        },
        PolynomialQ => with_variable(args, var, polynomial::polynomial_q).unwrap_or(false),
        LinearQ => with_variable(args, var, polynomial::linear_q).unwrap_or(false),
        LinearMatchQ => with_variable(args, var, polynomial::linear_match_q).unwrap_or(false),
        QuadraticQ => with_variable(args, var, polynomial::quadratic_q).unwrap_or(false),
        QuadraticMatchQ => with_variable(args, var, polynomial::quadratic_match_q).unwrap_or(false),
        BinomialQ => with_variable(args, var, polynomial::binomial_q).unwrap_or(false),
        BinomialMatchQ => with_variable(args, var, polynomial::binomial_match_q).unwrap_or(false),
        TrinomialQ => with_variable(args, var, polynomial::trinomial_q).unwrap_or(false),
        TrinomialMatchQ => with_variable(args, var, polynomial::trinomial_match_q).unwrap_or(false),
        RationalFunctionQ => {
            with_variable(args, var, polynomial::rational_function_q).unwrap_or(false)
        }
        PiecewiseLinearQ => match args {
            [u, v, x] => x.as_symbol().is_some_and(|x| {
                polynomial::piecewise_linear_q(u, x) && polynomial::piecewise_linear_q(v, x)
            }),
            _ => with_variable(args, var, polynomial::piecewise_linear_q).unwrap_or(false),
        },
        FunctionOfQ => match args {
            [f, u, x, flag] => match (x.as_symbol(), flag.as_symbol().map(Symbol::name)) {
                (Some(x), Some("True")) => transform::function_of_q_with_purity(f, u, x, true),
                (Some(x), Some("False")) => transform::function_of_q(f, u, x),
                _ => false,
            },
            _ => with_two_and_variable(args, var, transform::function_of_q).unwrap_or(false),
        },
        KnownSineIntegrandQ => {
            with_variable(args, var, transform::known_sine_integrand_q).unwrap_or(false)
        }
        KnownSecantIntegrandQ => {
            with_variable(args, var, transform::known_secant_integrand_q).unwrap_or(false)
        }
        KnownTrigIntegrandQ => with_two_and_variable(args, var, |heads, u, x| {
            call_args(heads, "List")
                .is_some_and(|heads| transform::known_trig_integrand_q(heads, u, x))
        })
        .unwrap_or(false),
    }
}

fn eval_expon(args: &[Expr], var: &Symbol, mode: Exponents) -> Option<Expr> {
    let (u, form, mode) = match args {
        [u] => (u, None, mode),
        [u, form] => (u, Some(form), mode),
        [u, form, selector] if matches!(mode, Exponents::Highest) => {
            let mode = match selector.as_symbol()?.name() {
                "Min" => Exponents::Lowest,
                "Max" => Exponents::Highest,
                "List" => Exponents::List,
                _ => return None,
            };
            (u, Some(form), mode)
        }
        _ => return None,
    };
    match mode {
        Exponents::Highest | Exponents::Lowest => {
            let lowest = matches!(mode, Exponents::Lowest);
            let exponent = match form {
                Some(form) => polynomial::expon_in_form(u, form, var, lowest),
                None if lowest => polynomial::expon_min(u, var),
                None => polynomial::expon(u, var),
            };
            exponent.map(Expr::integer)
        }
        Exponents::List => {
            let implicit = Expr::symbol(var.name());
            let exponents = polynomial::exponents_in_form(u, form.unwrap_or(&implicit), var)?;
            Some(Expr::apply(
                "List",
                exponents.into_iter().map(Expr::integer),
            ))
        }
    }
}

fn expand(
    args: &[Expr],
    var: &Symbol,
    expansion: fn(&Expr, &Symbol) -> Expr,
    activate_prefactor: bool,
) -> Option<Expr> {
    if let [factor, u, x] = args {
        let value = expansion(u, x.as_symbol()?);
        let factor = if activate_prefactor {
            transform::activate_trig(factor)
        } else {
            factor.clone()
        };
        Some(match value.view() {
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| Expr::mul([factor.clone(), term.clone()])),
            ),
            _ => Expr::mul([factor, value]),
        })
    } else {
        with_variable(args, var, expansion)
    }
}

fn unary<T>(args: &[Expr], f: impl FnOnce(&Expr) -> T) -> Option<T> {
    let [u] = args else { return None };
    Some(f(u))
}

fn binary<T>(args: &[Expr], f: impl FnOnce(&Expr, &Expr) -> T) -> Option<T> {
    let [u, v] = args else { return None };
    Some(f(u, v))
}

fn with_scale(args: &[Expr], part: impl FnOnce(&Expr, Option<&Expr>) -> Expr) -> Option<Expr> {
    match args {
        [u] => Some(part(u, None)),
        [u, n] => Some(part(u, Some(n))),
        _ => None,
    }
}

fn ordered(args: &[Expr], compare: impl Fn(&Expr, &Expr) -> bool) -> bool {
    match args {
        [u, v] => compare(u, v),
        [u, v, w] => compare(u, v) && compare(v, w),
        _ => false,
    }
}

fn nonempty_all(args: &[Expr], test: impl FnMut(&Expr) -> bool) -> bool {
    !args.is_empty() && args.iter().all(test)
}

fn with_variable<T>(args: &[Expr], var: &Symbol, f: impl FnOnce(&Expr, &Symbol) -> T) -> Option<T> {
    match args {
        [u] => Some(f(u, var)),
        [u, x] => Some(f(u, x.as_symbol()?)),
        _ => None,
    }
}

fn with_two_and_variable<T>(
    args: &[Expr],
    var: &Symbol,
    f: impl FnOnce(&Expr, &Expr, &Symbol) -> T,
) -> Option<T> {
    match args {
        [u, v] => Some(f(u, v, var)),
        [u, v, x] => Some(f(u, v, x.as_symbol()?)),
        _ => None,
    }
}

fn degree(expr: &Expr) -> Option<usize> {
    let q = expr.as_rational()?;
    if q.is_integer() {
        q.numer().to_usize()
    } else {
        None
    }
}

fn exact_i64(expr: &Expr) -> Option<i64> {
    let q = expr.as_rational()?;
    if q.is_integer() {
        q.numer().to_i64()
    } else {
        None
    }
}

fn call_args<'a>(expr: &'a Expr, name: &str) -> Option<&'a [Expr]> {
    match expr.view() {
        ExprView::Function { function, args } if function.name() == name => Some(args),
        _ => None,
    }
}
