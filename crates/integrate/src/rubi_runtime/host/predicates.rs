use num_traits::Zero;
use symrs::math::{
    PredicateDecision, exact_equal, exact_greater_or_equal, exact_greater_than,
    exact_less_or_equal, exact_less_than, rubi_function,
};
use symrs_core::{Expr, ExprView, Symbol};

use crate::rubi_runtime::{
    RubiPred, algebra, binary, call_args, polynomial, predicates as existing, transform, unary,
    with_two_and_variable, with_variable,
};
use crate::rule::algebraic;

use super::super::transform::atom;
use super::classification::{
    generalized_degree, monomial_power, polynomial_in, polynomial_inner, quotient_of_linears,
    rational_degrees,
};

pub(super) fn ordered(id: RubiPred, args: &[Expr]) -> Option<bool> {
    use RubiPred::*;
    let zero = Expr::integer(0);
    let strict = matches!(id, GtQ | LtQ | IGtQ | ILtQ | PosQ | NegQ);
    let reverse = matches!(id, LtQ | LeQ | ILtQ | ILeQ | NegQ | NonPosQ);
    let relation = |a: &Expr, b: &Expr| {
        let (a, b) = if reverse { (b, a) } else { (a, b) };
        existing::try_ordered(a, b, strict)
            .or_else(|| existing::try_ordered(b, a, !strict).map(|comparison| !comparison))
    };
    match id {
        PosQ | NegQ | NonPosQ | NonNegQ => unary(args, |u| relation(u, &zero))?,
        IGtQ | ILtQ | IGeQ | ILeQ => binary(args, |u, v| {
            if existing::integer_q(u) {
                relation(u, v)
            } else {
                Some(false)
            }
        })?,
        GtQ | LtQ | GeQ | LeQ if matches!(args.len(), 2 | 3) => chained(args, relation),
        _ => None,
    }
}

pub(super) fn eval(name: &str, args: &[Expr], var: &Symbol) -> Option<bool> {
    match name {
        "OddQ" | "EvenQ" => unary(args, |u| {
            u.as_rational().is_some_and(|r| {
                r.is_integer() && (r.numer() % 2_i64).is_zero() == (name == "EvenQ")
            })
        }),
        "TrueQ" => unary(args, |u| u.as_symbol().is_some_and(|s| s.name() == "True")),
        "AtomQ" => unary(args, atom),
        "TrigQ" => unary(args, |u| transform::active_trig_q(u, false)),
        "HyperbolicQ" => unary(args, |u| transform::active_trig_q(u, true)),
        "InertTrigQ" => transform::inert_trig_q(args),
        "FunctionOfTrigOfLinearQ" => match args {
            [u, x] => Some(transform::function_of_trig_of_linear_q(u, x.as_symbol()?)),
            _ => None,
        },
        "CalculusFreeQ" => match args {
            [u, x] => Some(transform::calculus_free_q(u, x)),
            _ => None,
        },
        "MemberQ" => match args {
            [items, value] => Some(call_args(items, "List")?.contains(value)),
            _ => None,
        },
        "Equal" => chained(args, equal),
        "Unequal" => all_pairs(args, |a, b| equal(a, b).map(|result| !result)),
        "SameQ" => chained(args, same),
        "UnsameQ" => all_pairs(args, |a, b| same(a, b).map(|result| !result)),
        "Greater" => chained(args, |a, b| decide(exact_greater_than(a, b))),
        "GreaterEqual" => chained(args, |a, b| decide(exact_greater_or_equal(a, b))),
        "Less" => chained(args, |a, b| decide(exact_less_than(a, b))),
        "LessEqual" => chained(args, |a, b| decide(exact_less_or_equal(a, b))),
        "IndependentQ" => binary(args, existing::free_q),
        "IntegralFreeQ" => unary(args, |u| {
            !contains_name(
                u,
                &[
                    "Int",
                    "Integrate",
                    "Integral",
                    "Unintegrable",
                    "CannotIntegrate",
                ],
            )
        }),
        "InertTrigFreeQ" => unary(args, |u| {
            !contains_name(
                u,
                &[
                    "rubi::sin",
                    "rubi::cos",
                    "rubi::tan",
                    "rubi::cot",
                    "rubi::sec",
                    "rubi::csc",
                ],
            )
        }),
        "ComplexFreeQ" => unary(args, |u| !contains_name(u, &["I", "Complex", "complex"])),
        "InverseFunctionQ" => unary(args, inverse),
        "FractionalPowerFactorQ" => unary(args, fractional_power_factor),
        "MonomialQ" => with_variable(args, var, |u, x| {
            all_values(u, &|item| monomial_power(item, x).is_some())
        }),
        "GeneralizedBinomialQ"
        | "GeneralizedBinomialMatchQ"
        | "GeneralizedTrinomialQ"
        | "GeneralizedTrinomialMatchQ" => {
            let count = if name.contains("Binomial") { 2 } else { 3 };
            let match_only = name.ends_with("MatchQ");
            with_variable(args, var, |u, x| {
                known_all_values(u, &|item| {
                    generalized_degree(item, x, count, match_only).map(|_| true)
                })
            })?
        }
        "AlgebraicFunctionQ" => match args {
            [u, x, flag] => {
                let enabled = match flag.as_symbol()?.name() {
                    "False" => false,
                    "True" => true,
                    _ => return None,
                };
                Some(algebraic_function(u, x.as_symbol()?, enabled))
            }
            _ => with_variable(args, var, |u, x| algebraic_function(u, x, false)),
        },
        "LinearPairQ" => with_two_and_variable(args, var, linear_pair),
        "QuotientOfLinearsQ" => with_variable(args, var, |u, x| {
            known_all_values(u, &|item| {
                let [_, b, _, d] = quotient_of_linears(item, x)?;
                Some(existing::ne_q(&b, &Expr::integer(0)) && existing::ne_q(&d, &Expr::integer(0)))
            })
        })?,
        "SimplerIntegrandQ" => with_two_and_variable(args, var, simpler_integrand)?,
        "KnownTangentIntegrandQ" | "KnownCotangentIntegrandQ" => {
            with_variable(args, var, |u, x| {
                let head = if name == "KnownTangentIntegrandQ" {
                    "rubi::tan"
                } else {
                    "rubi::cot"
                };
                transform::known_trig_integrand_q(&[Expr::symbol(head)], u, x)
            })
        }
        "TrigSimplifyQ" => unary(args, |u| {
            let active = transform::activate_trig(u);
            (symrs::math::trigsimp(&active) != active).then_some(true)
        })?,
        "PolynomialInQ" => with_two_and_variable(args, var, |u, v, x| {
            polynomial_in(u, &polynomial_inner(v, x), x)
        }),
        "FunctionOfExponentialQ" => with_variable(args, var, function_of_exponential)?,
        _ => integrability::eval(name, args),
    }
}

fn decide(decision: PredicateDecision) -> Option<bool> {
    match decision {
        PredicateDecision::True => Some(true),
        PredicateDecision::False => Some(false),
        PredicateDecision::Unknown => None,
    }
}

fn equal(a: &Expr, b: &Expr) -> Option<bool> {
    decide(exact_equal(a, b)).or_else(|| existing::eq_q(a, b).then_some(true))
}

fn same(a: &Expr, b: &Expr) -> Option<bool> {
    Some(algebraic(a).ok()? == algebraic(b).ok()?)
}

fn chained(args: &[Expr], relation: impl Fn(&Expr, &Expr) -> Option<bool>) -> Option<bool> {
    conjunction(args.windows(2).map(|pair| relation(&pair[0], &pair[1])))
}

fn all_pairs(args: &[Expr], relation: impl Fn(&Expr, &Expr) -> Option<bool>) -> Option<bool> {
    conjunction(args.iter().enumerate().flat_map(|(i, a)| {
        let relation = &relation;
        args[i + 1..].iter().map(move |b| relation(a, b))
    }))
}

fn conjunction(relations: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut result = Some(true);
    for relation in relations {
        match relation {
            Some(false) => return Some(false),
            None => result = None,
            Some(true) => {}
        }
    }
    result
}

fn contains_name(u: &Expr, names: &[&str]) -> bool {
    let name = match u.view() {
        ExprView::Function { function, .. } => Some(function.name()),
        ExprView::Symbol(symbol) => Some(symbol.name()),
        _ => None,
    };
    name.is_some_and(|name| names.contains(&name))
        || u.children().iter().any(|child| contains_name(child, names))
}

fn inverse(u: &Expr) -> bool {
    let ExprView::Function { function, args } = u.view() else {
        return false;
    };
    match function.name() {
        "ArcSin" | "arcsin" | "ArcCos" | "arccos" | "ArcTan" | "arctan" | "ArcCot" | "arccot"
        | "ArcSec" | "arcsec" | "ArcCsc" | "arccsc" => args.len() <= 1,
        "Log" | "log" | "ArcSinh" | "arcsinh" | "ArcCosh" | "arccosh" | "ArcTanh" | "arctanh"
        | "ArcCoth" | "arccoth" | "ArcSech" | "arcsech" | "ArcCsch" | "arccsch" | "Mods"
        | "PolyLog" => true,
        _ => false,
    }
}

fn fractional_power_factor(u: &Expr) -> bool {
    match u.view() {
        ExprView::Mul(factors) => factors.iter().any(fractional_power_factor),
        ExprView::RationalPow { .. } => true,
        ExprView::Function { function, .. }
            if matches!(function.name(), "I" | "Complex" | "complex") =>
        {
            atom(u)
        }
        _ => false,
    }
}

fn known_all_values(u: &Expr, test: &impl Fn(&Expr) -> Option<bool>) -> Option<bool> {
    if let Some(items) = call_args(u, "List") {
        conjunction(items.iter().map(|item| known_all_values(item, test)))
    } else {
        test(u)
    }
}

fn all_values(u: &Expr, test: &impl Fn(&Expr) -> bool) -> bool {
    call_args(u, "List").map_or_else(
        || test(u),
        |items| items.iter().all(|v| all_values(v, test)),
    )
}

fn algebraic_function(u: &Expr, x: &Symbol, permissive: bool) -> bool {
    if atom(u) || existing::free_of_symbol(u, x) {
        return true;
    }
    if let Some((base, exponent)) = polynomial::power_parts(u) {
        return (existing::rational_q(&exponent)
            || permissive && existing::free_of_symbol(&exponent, x))
            && algebraic_function(base, x, permissive);
    }
    match u.view() {
        ExprView::Add(items) | ExprView::Mul(items) => items
            .iter()
            .all(|item| algebraic_function(item, x, permissive)),
        ExprView::Function { function, args } if function.name() == "List" => args
            .iter()
            .all(|item| algebraic_function(item, x, permissive)),
        _ => false,
    }
}

fn linear_pair(u: &Expr, v: &Expr, x: &Symbol) -> bool {
    polynomial::linear_q(u, x)
        && polynomial::linear_q(v, x)
        && existing::ne_q(u, &Expr::symbol(x.name()))
        && existing::eq_q(
            &Expr::mul([polynomial::coeff(u, x, 0), polynomial::coeff(v, x, 1)]),
            &Expr::mul([polynomial::coeff(u, x, 1), polynomial::coeff(v, x, 0)]),
        )
}

fn simpler_integrand(u: &Expr, v: &Expr, x: &Symbol) -> Option<bool> {
    let factors = |u: &Expr| match u.view() {
        ExprView::Mul(items) => items.to_vec(),
        _ => vec![u.clone()],
    };
    let mut rhs = factors(v);
    let lhs = Expr::mul(factors(u).into_iter().filter(|factor| {
        if let Some(index) = rhs
            .iter()
            .position(|other| same(factor, other) == Some(true))
        {
            rhs.swap_remove(index);
            false
        } else {
            true
        }
    }));
    let rhs = Expr::mul(rhs);
    if existing::leaf_count(&lhs).saturating_mul(5) < existing::leaf_count(&rhs).saturating_mul(3) {
        return Some(true);
    }
    if !polynomial::rational_function_q(&lhs, x) {
        return Some(false);
    }
    if !polynomial::rational_function_q(&rhs, x) {
        return Some(true);
    }
    let [a, b] = rational_degrees(&lhs, x)?;
    let [c, d] = rational_degrees(&rhs, x)?;
    Some(a.checked_add(b)? < c.checked_add(d)?)
}

fn function_of_exponential(u: &Expr, x: &Symbol) -> Option<bool> {
    let mut slope = None;
    let mut explicit = false;
    Some(exponential_test(u, x, &mut slope, &mut explicit)? && explicit)
}

fn exponential_test(
    u: &Expr,
    x: &Symbol,
    slope: &mut Option<Expr>,
    explicit: &mut bool,
) -> Option<bool> {
    if existing::free_of_symbol(u, x) {
        return Some(true);
    }
    if u.as_symbol() == Some(x) {
        return Some(false);
    }
    let ordinary_slope =
        |arg: &Expr| polynomial::linear_q(arg, x).then(|| polynomial::coeff(arg, x, 1));
    let effective_slope = match u.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if matches!(function.name(), "exp" | "Exp") => {
            let value = ordinary_slope(arg);
            *explicit |= value.is_some();
            value
        }
        ExprView::Function {
            function,
            args: [arg],
        } if matches!(
            function.name(),
            "sinh" | "cosh" | "tanh" | "coth" | "sech" | "csch"
        ) =>
        {
            ordinary_slope(arg)
        }
        ExprView::Function { function, .. }
            if matches!(
                function.name(),
                "D" | "Integrate"
                    | "Sum"
                    | "Product"
                    | "Int"
                    | "Unintegrable"
                    | "CannotIntegrate"
                    | "Dif"
                    | "Subst"
            ) =>
        {
            return Some(false);
        }
        _ => {
            if let Some((base, exponent)) = polynomial::power_parts(u)
                && existing::free_of_symbol(base, x)
                && let Some(coefficient) = ordinary_slope(&exponent)
            {
                *explicit = true;
                Some(Expr::mul([
                    coefficient,
                    rubi_function("Log", vec![base.clone()]).ok()?,
                ]))
            } else {
                None
            }
        }
    };
    if let Some(value) = effective_slope {
        if let Some(first) = slope {
            let quotient =
                algebra::together(&Expr::mul([value, Expr::pow(first.clone(), -1).ok()?]));
            let reduced = symrs::math::simplify_full(&quotient, None);
            return reduced.as_rational().map(|_| true);
        }
        *slope = Some(value);
        return Some(true);
    }
    conjunction(
        u.children()
            .iter()
            .map(|child| exponential_test(child, x, slope, explicit)),
    )
}

mod integrability {
    use symrs_core::Expr;

    use crate::rubi_runtime::predicates::{eq_q, integer_q, rational_q};

    pub(super) fn eval(name: &str, args: &[Expr]) -> Option<bool> {
        Some(match (name, args) {
            ("IntLinearQ", [_, _, _, _, m, n, _]) => {
                positive_integer(m)
                    || positive_integer(n)
                    || both_integer(&scale(3, m), &scale(3, n))
                    || both_integer(&scale(4, m), &scale(4, n))
                    || both_integer(&scale(2, m), &scale(6, n))
                    || both_integer(&scale(6, m), &scale(2, n))
                    || {
                        let sum = Expr::add([m.clone(), n.clone()]);
                        super::super::super::predicates::ilt_q(&sum, &Expr::integer(-1))
                            || (integer_q(&sum) && rational_q(m))
                    }
            }
            ("IntBinomialQ", [_, _, _, n, m, p, _]) => monomial_binomial(n, m, p),
            ("IntBinomialQ", [a, b, c, d, n, p, q, x]) if x.as_symbol().is_some() => {
                binomial_pair([a, b, c, d], n, p, q)
            }
            ("IntBinomialQ", [a, b, c, d, _, m, n, p, q, x]) if x.as_symbol().is_some() => {
                monomial_binomial_pair([a, b, c, d], m, n, p, q)
            }
            ("IntQuadraticQ", [a, b, c, d, e, m, p, _]) => quadratic([a, b, c, d, e], m, p),
            _ => return None,
        })
    }

    // Source: Integrability guards declared alongside the corresponding Rubi rule families.
    fn monomial_binomial(n: &Expr, m: &Expr, p: &Expr) -> bool {
        positive_integer(p)
            || rational_q(m) && both_integer(n, &scale(2, p))
            || Expr::pow(n.clone(), -1).is_ok_and(|inverse| {
                integer_q(&Expr::add([
                    Expr::mul([add_fraction(m, 1, 1), inverse]),
                    p.clone(),
                ]))
            })
            || (eq_q(n, &Expr::integer(2)) || eq_q(n, &Expr::integer(4)))
                && both_integer(&scale(2, m), &scale(4, p))
            || eq_q(n, &Expr::integer(2))
                && integer_q(&scale(6, p))
                && (integer_q(m) || integer_q(&Expr::add([m.clone(), scale(-1, p)])))
    }

    fn binomial_pair([a, b, c, d]: [&Expr; 4], n: &Expr, p: &Expr, q: &Expr) -> bool {
        let n2 = eq_q(n, &Expr::integer(2));
        let n3 = eq_q(n, &Expr::integer(3));
        let n4 = eq_q(n, &Expr::integer(4));
        let bc = Expr::mul([b.clone(), c.clone()]);
        let ad = Expr::mul([a.clone(), d.clone()]);
        both_integer(p, q)
            || positive_integer(p)
            || positive_integer(q)
            || (n2 || n4) && (both_integer(p, &scale(4, q)) || both_integer(&scale(4, p), q))
            || n2
                && (both_integer(&scale(2, p), &scale(2, q))
                    || both_integer(&scale(3, p), q) && zero_sum(&bc, 1, &ad, 3)
                    || both_integer(p, &scale(3, q)) && zero_sum(&bc, 3, &ad, 1))
            || n3
                && (both_integer(&add_fraction(p, 1, 3), q)
                    || both_integer(&add_fraction(q, 1, 3), p))
            || n3
                && (both_integer(&add_fraction(p, 2, 3), q)
                    || both_integer(&add_fraction(q, 2, 3), p))
                && zero_sum(&bc, 1, &ad, 1)
    }

    fn monomial_binomial_pair(
        [a, b, c, d]: [&Expr; 4],
        m: &Expr,
        n: &Expr,
        p: &Expr,
        q: &Expr,
    ) -> bool {
        let n2 = eq_q(n, &Expr::integer(2));
        let n3 = eq_q(n, &Expr::integer(3));
        let n4 = eq_q(n, &Expr::integer(4));
        let bc = Expr::mul([b.clone(), c.clone()]);
        let ad = Expr::mul([a.clone(), d.clone()]);
        let triple = |a: &Expr, b: &Expr, c: &Expr| integer_q(a) && both_integer(b, c);
        let half_m = mul_fraction(m, 1, 2);
        let third_shift_m = |offset| mul_fraction(&add_fraction(m, offset, 1), 1, 3);
        both_integer(p, q)
            || positive_integer(p)
            || positive_integer(q)
            || n2
                && (triple(m, &scale(2, p), &scale(2, q))
                    || triple(&scale(2, m), p, &scale(2, q))
                    || triple(&scale(2, m), &scale(2, p), q))
            || n4 && (triple(m, p, &scale(2, q)) || triple(m, &scale(2, p), q))
            || n2
                && triple(&half_m, &add_fraction(p, 1, 3), q)
                && (zero_sum(&bc, 1, &ad, 3) || zero_sum(&bc, 1, &ad, -9))
            || n2
                && triple(&half_m, &add_fraction(q, 1, 3), p)
                && (zero_sum(&ad, 1, &bc, 3) || zero_sum(&ad, 1, &bc, -9))
            || n3
                && triple(&third_shift_m(-1), q, &add_fraction(p, -1, 2))
                && (zero_sum(&bc, 1, &ad, -4)
                    || zero_sum(&bc, 1, &ad, 8)
                    || zero_quadratic(&bc, &ad, [1, -20, -8]))
            || n3
                && triple(&third_shift_m(-1), p, &add_fraction(q, -1, 2))
                && (zero_sum(&bc, 4, &ad, -1)
                    || zero_sum(&bc, 8, &ad, 1)
                    || zero_quadratic(&bc, &ad, [8, 20, -1]))
            || n3
                && (triple(m, q, &scale(3, p)) || triple(m, p, &scale(3, q)))
                && zero_sum(&bc, 1, &ad, 1)
            || n3
                && (triple(&third_shift_m(2), &add_fraction(p, 2, 3), q)
                    || triple(&third_shift_m(2), &add_fraction(q, 2, 3), p))
            || n3
                && (triple(&third_shift_m(0), &add_fraction(p, 1, 3), q)
                    || triple(&third_shift_m(0), &add_fraction(q, 1, 3), p))
    }

    fn quadratic([a, b, c, d, e]: [&Expr; 5], m: &Expr, p: &Expr) -> bool {
        integer_q(p)
            || positive_integer(m)
            || both_integer(&scale(2, m), &scale(2, p))
            || both_integer(m, &scale(4, p))
            || both_integer(m, &add_fraction(p, 1, 3)) && {
                let cd = Expr::mul([c.clone(), d.clone()]);
                let be = Expr::mul([b.clone(), e.clone()]);
                let left = Expr::add([square(&cd), Expr::mul([Expr::integer(-1), cd, be.clone()])]);
                let ac_ee = Expr::mul([a.clone(), c.clone(), square(e)]);
                let be_be = square(&be);
                eq_q(
                    &Expr::add([left.clone(), be_be.clone(), scale(-3, &ac_ee)]),
                    &Expr::integer(0),
                ) || eq_q(
                    &Expr::add([left, scale(-2, &be_be), scale(9, &ac_ee)]),
                    &Expr::integer(0),
                )
            }
    }

    fn positive_integer(expr: &Expr) -> bool {
        crate::rubi_runtime::predicates::igt_q(expr, &Expr::integer(0))
    }

    fn both_integer(a: &Expr, b: &Expr) -> bool {
        integer_q(a) && integer_q(b)
    }

    fn scale(k: i64, u: &Expr) -> Expr {
        Expr::mul([Expr::integer(k), u.clone()])
    }

    fn add_fraction(u: &Expr, numerator: i64, denominator: i64) -> Expr {
        Expr::add([
            u.clone(),
            Expr::rational(numerator, denominator).expect("fixed nonzero denominator"),
        ])
    }

    fn mul_fraction(u: &Expr, numerator: i64, denominator: i64) -> Expr {
        Expr::mul([
            u.clone(),
            Expr::rational(numerator, denominator).expect("fixed nonzero denominator"),
        ])
    }

    fn zero_sum(a: &Expr, k_a: i64, b: &Expr, k_b: i64) -> bool {
        eq_q(
            &Expr::add([scale(k_a, a), scale(k_b, b)]),
            &Expr::integer(0),
        )
    }

    fn zero_quadratic(a: &Expr, b: &Expr, [aa, ab, bb]: [i64; 3]) -> bool {
        eq_q(
            &Expr::add([
                scale(aa, &square(a)),
                scale(ab, &Expr::mul([a.clone(), b.clone()])),
                scale(bb, &square(b)),
            ]),
            &Expr::integer(0),
        )
    }

    fn square(u: &Expr) -> Expr {
        Expr::pow(u.clone(), 2).expect("positive integer power")
    }
}
