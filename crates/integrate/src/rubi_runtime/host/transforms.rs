use num_traits::Zero;
use symrs::math::{differentiate, rubi_function};
use symrs::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs::{ParametricPolynomial, Polynomial, RationalFunction};
use symrs_core::{Expr, ExprView, Symbol};

use crate::rubi_runtime::{
    algebra, call_args, degree, exact_i64, polynomial, predicates as existing, transform, unary,
    with_two_and_variable, with_variable,
};

use super::super::transform::atom;
use super::classification::{
    additive_part, generalized_degree, quotient_of_linears, rational_degrees,
};
use super::{bool_expr, list, operands_bounded};

pub(super) fn eval(name: &str, args: &[Expr], var: &Symbol) -> Option<Expr> {
    use crate::rubi_runtime::{RubiBuiltin, eval_builtin_guarded};
    match name {
        "Numer" => eval_builtin_guarded(RubiBuiltin::SmartNumerator, args, var),
        "Denom" => eval_builtin_guarded(RubiBuiltin::SmartDenominator, args, var),
        "Coefficient" => eval_builtin_guarded(RubiBuiltin::Coeff, args, var),
        "Exponent" => eval_builtin_guarded(RubiBuiltin::Expon, args, var),
        "Star" => match args {
            [u, v] => star(u, v),
            _ => None,
        },
        "SplitProduct" => split_product(args),
        "Simplify" => unary(args, |u| algebra::simp(u, var)),
        "FullSimplify" => unary(args, |u| symrs::math::simplify_full(u, None)),
        "D" => differentiate_all(args),
        "ReplaceAll" => substitution::replace_all(args),
        "SubstPower" => substitution::subst_power(args),
        "PolynomialInSubst" => with_two_and_variable(args, var, substitution::polynomial_in_subst)?,
        "Cancel" => unary(args, cancel)?,
        "Together" => unary(args, algebra::try_together)?,
        "Divides" => with_two_and_variable(args, var, divides)?,
        "Factor" => unary(args, factor)?,
        "PolyGCD" => with_two_and_variable(args, var, poly_gcd)?,
        "Discriminant" => match args {
            [u, x] => algebra::discriminant(u, x.as_symbol()?),
            _ => None,
        },
        "FunctionOfLinear" => match args {
            [u, x] => Some(list(transform::function_of_linear_derivative(
                u,
                x.as_symbol()?,
            )?)),
            _ => None,
        },
        "FunctionOfLog" => match args {
            [u, x] => Some(
                transform::function_of_log(u, x.as_symbol()?)
                    .map_or_else(|| bool_expr(false), list),
            ),
            _ => None,
        },
        "PolynomialDivide" => match args {
            [u, v, w, x] => {
                let x = x.as_symbol()?;
                let u_poly = substitution::polynomial_in_subst(u, w, x)?;
                let v_poly = substitution::polynomial_in_subst(v, w, x)?;
                substitution::replace_symbol(&polynomial_divide(&u_poly, &v_poly, x)?, x, w)
            }
            _ => with_two_and_variable(args, var, polynomial_divide)?,
        },
        "RationalFunctionExponents" => {
            let [num, den] = with_variable(args, var, rational_degrees)??;
            Some(list([Expr::integer(num), Expr::integer(den)]))
        }
        "QuotientOfLinearsParts" => Some(list(with_variable(args, var, quotient_of_linears)??)),
        "GeneralizedBinomialDegree" | "GeneralizedTrinomialDegree" => {
            let count = if name.contains("Binomial") { 2 } else { 3 };
            with_variable(args, var, |u, x| generalized_degree(u, x, count, false))?
        }
        "Expand" => match args {
            [u] => transform::try_expand_bounded(u),
            [u, x] => Some(algebra::expand_to_sum(u, x.as_symbol()?)),
            _ => None,
        },
        "Apart" | "RationalFunctionExpand" => with_variable(args, var, |u, x| {
            polynomial::rational_function_q(u, x).then(|| algebra::expand_integrand(u, x))
        })?,
        "ExpandExpression" => with_variable(args, var, |u, x| {
            if polynomial::rational_function_q(u, x) {
                Some(algebra::expand_integrand(u, x))
            } else {
                transform::try_expand_bounded(u)
            }
        })?,
        "NormalizeIntegrand" => with_variable(args, var, normalize_integrand)?,
        "ExpandLinearProduct" => match args {
            [v, u, a, b, x] => expand_linear_product(v, u, a, b, x.as_symbol()?),
            _ => None,
        },
        "ExpandTrigToExp" => match args {
            [v, x] => transform::expand_trig_to_exp(&Expr::integer(1), v, x.as_symbol()?),
            [u, v, x] => transform::expand_trig_to_exp(u, v, x.as_symbol()?),
            _ => None,
        },
        "ExpandTrigExpand" => match args {
            [u, f, angle, power, multiple, x] if x.as_symbol().is_some() => {
                transform::expand_trig_expand(u, f, angle, exact_i64(power)?, exact_i64(multiple)?)
            }
            _ => None,
        },
        "TrigSimplify" => unary(args, |u| {
            symrs::math::trigsimp(&transform::activate_trig(u))
        }),
        _ => None,
    }
}

fn split_product(args: &[Expr]) -> Option<Expr> {
    let [predicate, value] = args else {
        return None;
    };
    if predicate.as_symbol()?.name() != "SumBaseQ" {
        return None;
    }
    let factors = match value.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(value),
    };
    let Some((index, factor)) = factors.iter().enumerate().find(|(_, u)| sum_base(u)) else {
        return Some(bool_expr(false));
    };
    let rest = Expr::mul(
        factors[..index]
            .iter()
            .chain(&factors[index + 1..])
            .cloned(),
    );
    Some(list([factor.clone(), rest]).with_conditions(value.domain_conditions().iter().cloned()))
}

fn sum_base(value: &Expr) -> bool {
    if existing::sum_q(value) {
        return true;
    }
    polynomial::power_parts(value).is_some_and(|(base, exponent)| {
        exponent
            .as_rational()
            .is_some_and(|r| r.is_integer() && !(r.numer() % 2_i64).is_zero())
            && sum_base(base)
    })
}

pub(crate) fn int_sum(
    args: &[Expr],
    mut recurse: impl FnMut(&Expr, &Symbol) -> Option<Expr>,
) -> Option<Expr> {
    if !operands_bounded(args) {
        return None;
    }
    let [u, x] = args else { return None };
    let var = x.as_symbol()?;
    let terms = match u.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(u),
    };
    let constants = algebra::simp(&Expr::mul([additive_part(u, var, true), x.clone()]), var);
    let mut integrated = vec![constants];
    for term in terms
        .iter()
        .filter(|term| !existing::free_of_symbol(term, var))
    {
        let coefficient = algebra::free_factors(term, var);
        let kernel = algebra::nonfree_factors(term, var);
        let primitive = if let Some(value) = integrate_linear_power(&kernel, var) {
            value
        } else {
            recurse(&kernel, var)?
        };
        if !operands_bounded(&[coefficient.clone(), primitive.clone()]) {
            return None;
        }
        integrated.push(star(&coefficient, &primitive)?);
    }
    Some(Expr::add(integrated).with_conditions(u.domain_conditions().iter().cloned()))
}

pub(super) fn derivative_divides(args: &[Expr], var: &Symbol) -> Option<Expr> {
    with_two_and_variable(args, var, |y, u, x| {
        if algebra::nonfree_factors(y, x).as_symbol() == Some(x) {
            return Some(bool_expr(false));
        }
        if polynomial::polynomial_q(y, x) {
            let y_degree = polynomial::expon(y, x)?;
            let u_degree = polynomial::polynomial_q(u, x)
                .then(|| polynomial::expon(u, x))
                .flatten();
            if y_degree.checked_sub(1).is_none_or(|d| Some(d) != u_degree) {
                return Some(bool_expr(false));
            }
        } else if !easy_derivative(y, x)? {
            return Some(bool_expr(false));
        }
        let derivative = transform::diff_expr(y, x)?;
        divides(&derivative, u, x)
    })?
}

fn easy_derivative(u: &Expr, x: &Symbol) -> Option<bool> {
    if existing::free_of_symbol(u, x) || atom(u) || polynomial::direct_power(u, x).is_some() {
        return Some(true);
    }
    if let ExprView::Function { function, .. } = u.view()
        && matches!(
            function.name(),
            "D" | "Integrate"
                | "Sum"
                | "Product"
                | "Int"
                | "Unintegrable"
                | "CannotIntegrate"
                | "Dif"
                | "Subst"
        )
    {
        return Some(false);
    }
    let linear_power = |v: &Expr| {
        let (base, exponent) = polynomial::power_parts(v).unwrap_or_else(|| (v, Expr::integer(1)));
        existing::free_of_symbol(v, x)
            || existing::free_of_symbol(&exponent, x) && polynomial::linear_q(base, x)
    };
    if polynomial::binomial_q(u, x)
        || linear_power(u)
        || matches!(u.view(), ExprView::Mul(factors) if factors.iter().all(linear_power))
        || polynomial::rational_function_q(u, x) && rational_degrees(u, x)? == [1, 1]
    {
        return Some(true);
    }
    match u.view() {
        ExprView::Add(terms) => {
            for term in terms {
                if !easy_derivative(term, x)? {
                    return Some(false);
                }
            }
            Some(true)
        }
        ExprView::Mul(factors) => {
            let dependent = factors
                .iter()
                .filter(|v| {
                    !existing::free_of_symbol(v, x) && polynomial::direct_power(v, x).is_none()
                })
                .collect::<Vec<_>>();
            match dependent.as_slice() {
                [] => Some(true),
                [factor] => easy_derivative(factor, x),
                _ => Some(false),
            }
        }
        _ => {
            if let Some((base, exponent)) = polynomial::power_parts(u) {
                return if existing::free_of_symbol(&exponent, x) {
                    easy_derivative(base, x)
                } else if existing::free_of_symbol(base, x) {
                    easy_derivative(&exponent, x)
                } else {
                    Some(false)
                };
            }
            match u.children() {
                [] => Some(true),
                [v] => easy_derivative(v, x),
                [a, b] if existing::free_of_symbol(a, x) => easy_derivative(b, x),
                [a, b] if existing::free_of_symbol(b, x) => easy_derivative(a, x),
                _ => Some(false),
            }
        }
    }
}

fn star(u: &Expr, v: &Expr) -> Option<Expr> {
    let value = if existing::eq_q(u, &Expr::integer(0)) {
        Expr::integer(0)
    } else {
        distribute(u, v, &mut 16_384)?
    };
    Some(
        value.with_conditions(
            u.domain_conditions()
                .iter()
                .chain(v.domain_conditions())
                .cloned(),
        ),
    )
}

fn distribute(u: &Expr, v: &Expr, remaining: &mut usize) -> Option<Expr> {
    let width = |u: &Expr| match u.view() {
        ExprView::Mul(factors) => factors.len(),
        _ => 1,
    };
    let value = match v.view() {
        ExprView::Add(terms) => terms
            .iter()
            .map(|term| distribute(u, term, remaining))
            .sum::<Option<Expr>>()?,
        ExprView::Function {
            function,
            args: [factor, primitive],
        } if function.name() == "Star" => {
            *remaining = remaining.checked_sub(width(u) + width(factor))?;
            distribute(
                &Expr::mul([u.clone(), factor.clone()]),
                primitive,
                remaining,
            )?
        }
        _ => {
            *remaining = remaining.checked_sub(width(u) + width(v))?;
            Expr::mul([u.clone(), v.clone()])
        }
    };
    Some(value.with_conditions(v.domain_conditions().iter().cloned()))
}

fn integrate_linear_power(u: &Expr, x: &Symbol) -> Option<Expr> {
    let (base, exponent) = polynomial::power_parts(u).unwrap_or_else(|| (u, Expr::integer(1)));
    if !polynomial::linear_q(base, x) || !existing::free_of_symbol(&exponent, x) {
        return None;
    }
    let base = cancel(base)?;
    let slope = polynomial::coeff(&base, x, 1);
    let power = Expr::add([exponent, Expr::integer(1)]);
    let value = if existing::eq_q(&power, &Expr::integer(0)) {
        let argument = algebra::remove_content(&base, x);
        Expr::mul([
            rubi_function("Log", vec![argument]).ok()?,
            Expr::pow(slope, -1).ok()?,
        ])
    } else {
        let power_expr = if let Some(exponent) = power.as_rational() {
            Expr::pow_rational(base, exponent.clone()).ok()?
        } else {
            symrs::math::real_power(base, power.clone())
        };
        Expr::mul([power_expr, Expr::pow(Expr::mul([slope, power]), -1).ok()?])
    };
    Some(algebra::simp(&value, x))
}

fn differentiate_all(args: &[Expr]) -> Option<Expr> {
    let [u, first, rest @ ..] = args else {
        return None;
    };
    let mut value = transform::activate_trig(u);
    let mut remaining = 8;
    for spec in std::iter::once(first).chain(rest) {
        let (x, count) = if let Some(x) = spec.as_symbol() {
            (x, 1)
        } else {
            let [x, n] = call_args(spec, "List")? else {
                return None;
            };
            (x.as_symbol()?, degree(n)?)
        };
        remaining = usize::checked_sub(remaining, count)?;
        for _ in 0..count {
            value = if existing::free_of_symbol(&value, x) {
                Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned())
            } else {
                differentiate(&value, x).ok()?
            };
        }
    }
    Some(value)
}

fn divides(y: &Expr, u: &Expr, x: &Symbol) -> Option<Expr> {
    if existing::eq_q(y, &Expr::integer(0)) {
        return Some(bool_expr(false));
    }
    let quotient = Expr::mul([u.clone(), Expr::pow(y.clone(), -1).ok()?]);
    let reduced = algebra::try_together(&quotient)?;
    Some(if existing::free_of_symbol(&reduced, x) {
        reduced
    } else {
        bool_expr(false)
    })
}

fn cancel(u: &Expr) -> Option<Expr> {
    if let ExprView::Add(terms) = u.view() {
        let reduced = terms
            .iter()
            .map(algebra::try_together)
            .sum::<Option<Expr>>()?;
        Some(reduced.with_conditions(u.domain_conditions().iter().cloned()))
    } else {
        algebra::try_together(u)
    }
}

fn factor(u: &Expr) -> Option<Expr> {
    let source = algebra::try_together(u)?;
    let rational = RationalFunction::from_expr_algebraic(&source).ok()?;
    let num = factor_polynomial(rational.numerator())?;
    let den = factor_polynomial(rational.denominator())?;
    Some(
        Expr::mul([num, Expr::pow(den, -1).ok()?])
            .with_conditions(u.domain_conditions().iter().cloned()),
    )
}

fn factor_polynomial(u: &Polynomial) -> Option<Expr> {
    match factor_multivariate_polynomial(u).ok()? {
        MultivariateFactorizationOutcome::Complete(result) => {
            let mut factors = vec![Expr::from_normalized_rational(result.unit().clone())];
            for factor in result.factors() {
                factors.push(Expr::pow(factor.polynomial().to_expr(), factor.multiplicity()).ok()?);
            }
            Some(Expr::mul(factors))
        }
        MultivariateFactorizationOutcome::Zero => Some(Expr::integer(0)),
        MultivariateFactorizationOutcome::ResourceExhausted(_) => None,
    }
}

fn poly_gcd(u: &Expr, v: &Expr, x: &Symbol) -> Option<Expr> {
    let a = ParametricPolynomial::from_expr(&algebra::try_together(u)?, x).ok()?;
    let b = ParametricPolynomial::from_expr(&algebra::try_together(v)?, x).ok()?;
    let gcd = a.gcd(&b).ok()?.to_expr().ok()?;
    Some(
        algebra::nonfree_factors(&gcd, x).with_conditions(
            u.domain_conditions()
                .iter()
                .chain(v.domain_conditions())
                .cloned(),
        ),
    )
}

fn polynomial_divide(u: &Expr, v: &Expr, x: &Symbol) -> Option<Expr> {
    let (quotient, remainder) = polynomial::polynomial_division(u, v, x)?;
    let v = if polynomial::binomial_q(v, x) {
        algebra::expand_to_sum(v, x)
    } else {
        v.clone()
    };
    Some(Expr::add([
        quotient,
        Expr::mul([remainder, Expr::pow(v, -1).ok()?]),
    ]))
}

fn normalize_integrand(u: &Expr, x: &Symbol) -> Option<Expr> {
    if existing::free_of_symbol(u, x) {
        return Some(u.clone());
    }
    if let Some(poly) = polynomial::expanded_polynomial(u, x) {
        return Some(poly);
    }
    let result = match u.view() {
        ExprView::Add(terms) => terms
            .iter()
            .map(|v| normalize_integrand(v, x))
            .sum::<Option<Expr>>()?,
        ExprView::Mul(factors) => factors
            .iter()
            .map(|v| normalize_integrand(v, x))
            .product::<Option<Expr>>()?,
        ExprView::Pow { base, exponent } => {
            Expr::pow(normalize_integrand(base, x)?, exponent.clone()).ok()?
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(normalize_integrand(base, x)?, exponent.clone()).ok()?
        }
        _ => return None,
    };
    Some(result.with_conditions(u.domain_conditions().iter().cloned()))
}

fn expand_linear_product(v: &Expr, u: &Expr, a: &Expr, b: &Expr, x: &Symbol) -> Option<Expr> {
    if !existing::free_of_symbol(a, x)
        || !existing::free_of_symbol(b, x)
        || !polynomial::polynomial_q(u, x)
    {
        return None;
    }
    let variable = Expr::symbol(x.name());
    let backward = Expr::mul([
        Expr::add([variable.clone(), Expr::mul([Expr::integer(-1), a.clone()])]),
        Expr::pow(b.clone(), -1).ok()?,
    ]);
    let forward = Expr::add([a.clone(), Expr::mul([b.clone(), variable])]);
    let transformed = substitution::replace_symbol(u, x, &backward)?;
    let max = polynomial::expon(&transformed, x)?;
    if max > 256 {
        return None;
    }
    let terms = (0..=max)
        .map(|degree| {
            let coefficient = algebra::simp(&polynomial::coeff(&transformed, x, degree), x);
            let power = if degree == 0 {
                Expr::integer(1)
            } else {
                Expr::pow(forward.clone(), degree).ok()?
            };
            Some(Expr::mul([v.clone(), coefficient, power]))
        })
        .sum::<Option<Expr>>()?;
    Some(terms.with_conditions(u.domain_conditions().iter().cloned()))
}

mod substitution {
    use std::collections::HashMap;

    use num_traits::ToPrimitive;
    use symrs_core::{DomainCondition, Expr, ExprView, Symbol, substitute};

    use crate::rubi_runtime::{algebra, call_args, polynomial};
    use crate::rule::algebraic;

    use super::super::classification::{additive_part, polynomial_in, polynomial_inner};

    const MAX_BITS: u64 = 65_536;
    const MAX_VISITS: usize = 16_384;
    const MAX_DEPTH: u16 = 128;

    #[allow(clippy::mutable_key_type)] // Expr caches a hash without mutating its identity.
    pub(super) fn replace_all(args: &[Expr]) -> Option<Expr> {
        let [u, rules] = args else { return None };
        let rules = call_args(rules, "List").unwrap_or_else(|| std::slice::from_ref(rules));
        let mut replacements = HashMap::new();
        for rule in rules {
            let [old, new] = call_args(rule, "Rule")? else {
                return None;
            };
            replacements
                .entry(algebraic(old).ok()?)
                .or_insert_with(|| new.clone());
        }
        replace(u, &replacements)
    }

    pub(super) fn replace_symbol(u: &Expr, x: &Symbol, value: &Expr) -> Option<Expr> {
        replace(u, &HashMap::from([(Expr::symbol(x.name()), value.clone())]))
    }

    #[allow(clippy::mutable_key_type)] // Expr caches a hash without mutating its identity.
    fn replace(u: &Expr, replacements: &HashMap<Expr, Expr>) -> Option<Expr> {
        substitution_cost(u, replacements, 0, &mut { MAX_VISITS })?;
        substitute(u, replacements).ok()
    }

    pub(super) fn polynomial_in_subst(u: &Expr, v: &Expr, x: &Symbol) -> Option<Expr> {
        let inner = polynomial_inner(v, x);
        if !polynomial_in(u, &inner, x) {
            return None;
        }
        let scale = algebra::free_factors(&additive_part(v, x, false), x);
        let offset = additive_part(v, x, true);
        let x_expr = Expr::symbol(x.name());
        let reparametrized = Expr::mul([
            Expr::add([x_expr.clone(), Expr::mul([Expr::integer(-1), offset])]),
            Expr::pow(scale, -1).ok()?,
        ]);
        let in_x = map_tree(
            u,
            &|u| {
                if algebraic(u).ok()? == algebraic(&inner).ok()? {
                    return Some(Some(x_expr.clone()));
                }
                if let Some((base, power)) = polynomial::power_parts(u)
                    && let Some((inner_base, inner_power)) = polynomial::power_parts(&inner)
                    && algebraic(base).ok()? == algebraic(inner_base).ok()?
                {
                    let ratio = algebra::try_together(&Expr::mul([
                        power,
                        Expr::pow(inner_power, -1).ok()?,
                    ]))?;
                    let ratio = ratio.as_rational()?.to_integer();
                    return Some(Some(Expr::pow(x_expr.clone(), ratio).ok()?));
                }
                Some(None)
            },
            0,
            &mut { MAX_VISITS },
        )?;
        replace_symbol(&in_x, x, &reparametrized)
    }

    pub(super) fn subst_power(args: &[Expr]) -> Option<Expr> {
        let [u, x, n] = args else { return None };
        let (x, exponent) = (x.as_symbol()?, n.as_rational()?);
        if !exponent.is_integer() {
            return None;
        }
        let variable = Expr::symbol(x.name());
        map_tree(
            u,
            &|u| {
                let Some(power) = polynomial::direct_power(u, x) else {
                    return Some(None);
                };
                let product = Expr::mul([power, n.clone()]);
                let power = if let Some(value) = product.as_rational() {
                    Expr::pow_rational(variable.clone(), value.clone()).ok()?
                } else {
                    symrs::math::real_power(variable.clone(), product)
                };
                Some(Some(power))
            },
            0,
            &mut { MAX_VISITS },
        )
    }

    #[allow(clippy::mutable_key_type)] // Expr caches a hash without mutating its identity.
    fn substitution_cost(
        u: &Expr,
        replacements: &HashMap<Expr, Expr>,
        depth: u16,
        remaining: &mut usize,
    ) -> Option<u64> {
        step(depth, remaining)?;
        for condition in u.domain_conditions() {
            match condition {
                DomainCondition::NonZero(v) => {
                    substitution_cost(v, replacements, depth + 1, remaining)?;
                }
                DomainCondition::Predicate { args, .. } => {
                    for v in args {
                        substitution_cost(v, replacements, depth + 1, remaining)?;
                    }
                }
            }
        }
        if !replacements.is_empty()
            && let Some(v) = replacements.get(&algebraic(u).ok()?)
        {
            return substitution_cost(v, &HashMap::new(), depth + 1, remaining);
        }
        let mut child = |u| substitution_cost(u, replacements, depth + 1, remaining);
        let bound = match u.view() {
            ExprView::Rational(r) => r.numer().bits().max(r.denom().bits()).max(1),
            ExprView::Symbol(_) => 1,
            ExprView::Pow { base, exponent } => {
                child(base)?.checked_mul(exponent.magnitude().to_u64()?.max(1))?
            }
            ExprView::RationalPow { base, exponent } => {
                child(base)?.checked_mul(exponent.numer().magnitude().to_u64()?.max(1))?
            }
            ExprView::Add(terms) | ExprView::Mul(terms) => terms
                .iter()
                .try_fold(1_u64, |sum, term| sum.checked_add(child(term)?))?,
            ExprView::Function { function, args } => {
                // Structural rules on heads need Wolfram head replacement, not value substitution.
                if replacements.contains_key(&Expr::symbol(function.name())) {
                    return None;
                }
                for arg in args {
                    child(arg)?;
                }
                1
            }
        };
        (bound <= MAX_BITS).then_some(bound)
    }

    fn map_tree(
        u: &Expr,
        rewrite: &impl Fn(&Expr) -> Option<Option<Expr>>,
        depth: u16,
        remaining: &mut usize,
    ) -> Option<Expr> {
        step(depth, remaining)?;
        let mut next = |node| map_tree(node, rewrite, depth + 1, remaining);
        let result = if let Some(value) = rewrite(u)? {
            value
        } else {
            match u.view() {
                ExprView::Add(terms) => terms.iter().map(&mut next).sum::<Option<Expr>>()?,
                ExprView::Mul(factors) => {
                    factors.iter().map(&mut next).product::<Option<Expr>>()?
                }
                ExprView::Pow { base, exponent } => {
                    Expr::pow(next(base)?, exponent.clone()).ok()?
                }
                ExprView::RationalPow { base, exponent } => {
                    Expr::pow_rational(next(base)?, exponent.clone()).ok()?
                }
                ExprView::Function { function, args } => Expr::apply(
                    function.name(),
                    args.iter().map(&mut next).collect::<Option<Vec<_>>>()?,
                ),
                _ => algebraic(u).ok()?,
            }
        };
        let mut conditions = Vec::new();
        for condition in u.domain_conditions() {
            conditions.push(match condition {
                DomainCondition::NonZero(v) => DomainCondition::NonZero(next(v)?),
                DomainCondition::Predicate { name, args } => DomainCondition::predicate(
                    name,
                    args.iter().map(&mut next).collect::<Option<Vec<_>>>()?,
                ),
            });
        }
        Some(result.with_conditions(conditions))
    }

    fn step(depth: u16, remaining: &mut usize) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        };
        *remaining = remaining.checked_sub(1)?;
        Some(())
    }
}
