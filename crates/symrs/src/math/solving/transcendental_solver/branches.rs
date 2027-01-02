//! Successive preimages through unary compositions and polynomial substitutions.

use std::collections::BTreeSet;

use symrs_core::{
    DomainCondition, ExactConstant, Expr, ExprView, Symbol, check_cancelled, free_symbols,
};

use crate::math::primitives::domain_predicates::{LOG_RANGE, SQRT_RANGE, ZERO_VALUE};
use crate::math::{ComplexBranchError, principal_log, principal_sqrt, radical_roots};

use super::exact::{divide, exp, is_zero, negate, product_power, subtract, zero_test};
use super::{
    Affine, Head, Polynomial, SetDomain, SolveResult, SymbolicSet, Terms,
    TranscendentalSolveError as Error, depends_on, inverses, lambert, real_radicals, restrict,
    with_guards,
};

pub(super) fn solve(
    residual: &Expr,
    var: &Symbol,
    domain: SetDomain,
    source: &Expr,
) -> SolveResult {
    let mut used = free_symbols(source);
    used.insert(var.clone());
    let mut indices = (0_usize..)
        .map(|i| Symbol::new(format!("_n{i}")))
        .filter(|s| !used.contains(s));
    let mut pending = vec![(residual.clone(), Vec::<Symbol>::new())];
    let mut solution = SymbolicSet::Empty;
    while let Some((equation, params)) = pending.pop() {
        check_cancelled()?;
        let value = equation.without_conditions();
        let guards = equation
            .domain_conditions()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        if let Some(poly) = Polynomial::in_variable(&value, var) {
            let set = match poly.coefficients() {
                [] => SymbolicSet::Domain(domain),
                [c] => constant(c, var, domain)?,
                _ => SymbolicSet::finite(roots(&poly, domain)?),
            };
            let set = restrict(set, var, &guards)?;
            solution = solution.union(bind(set, &params)?);
            continue;
        }
        let param = indices.next().expect("finite input");
        if domain == SetDomain::Complex {
            let terms = Terms::split(&value, var)?;
            if let Some(result) = lambert::complex_product(&terms, var, &param) {
                solution = solution.union(bind(restrict(result?, var, &guards)?, &params)?);
                continue;
            }
            if let Some(reduced) = reduce_log_sum(&terms)? {
                pending.push((reduced.with_conditions(guards), params));
                continue;
            }
        }
        let atom = value
            .subexprs()
            .find(|node| depends_on(node, var) && operand(node).is_some())
            .ok_or(Error::UnsupportedEquation)?;
        let argument = operand(atom).expect("selected inverse");
        let poly = Polynomial::parse(&value, var, &|node| {
            (node == atom).then(|| Polynomial::monomial(1, Expr::integer(1)))
        });
        let Some(poly) = poly else {
            if square_root(atom).is_some() {
                let reduced = square_equation(&value, atom, argument, var, domain)?;
                pending.push((reduced.with_conditions(guards), params));
                continue;
            }
            return Err(Error::UnsupportedEquation);
        };
        for target in roots(&poly, domain)? {
            if domain == SetDomain::Complex
                && matches!(Head::application(atom), Some((Head::Exp, _)))
                && let Some((Head::Log, inner)) = Head::application(argument)
            {
                let nonzero = DomainCondition::NonZero(target.clone());
                if let Some(point) = with_guards(target, [nonzero]) {
                    pending.push((
                        subtract(inner.clone(), point).with_conditions(guards.iter().cloned()),
                        params.clone(),
                    ));
                }
                continue;
            }
            let preimages = if let Some((head, _)) = Head::application(atom) {
                if domain == SetDomain::Complex {
                    complex_inverse(head, target, &param)?
                } else {
                    let identity = Affine {
                        slope: Expr::integer(1),
                        offset: Expr::integer(0),
                    };
                    inverses::invert(head, target, &identity, &param)
                }
            } else if square_root(atom).is_some() {
                let range = if domain == SetDomain::Complex {
                    SQRT_RANGE
                } else {
                    "real.nonnegative"
                };
                let guard = DomainCondition::predicate(range, [target.clone()]);
                SymbolicSet::finite(with_guards(product_power(target, 2), [guard]))
            } else {
                let (base, _) = super::general_power(atom).ok_or(Error::UnsupportedEquation)?;
                if depends_on(base, var) || domain != SetDomain::Complex {
                    return Err(Error::UnsupportedEquation);
                }
                let unit = subtract(base.clone(), Expr::integer(1));
                if zero_test(&unit) != Some(false) {
                    let mut cases = guards.clone();
                    cases.insert(DomainCondition::predicate(ZERO_VALUE, [unit.clone()]));
                    let special =
                        constant(&subtract(target.clone(), Expr::integer(1)), var, domain)?;
                    solution = solution.union(bind(restrict(special, var, &cases)?, &params)?);
                    if is_zero(&unit) {
                        continue;
                    }
                }
                if zero_test(&target) == Some(true) {
                    continue;
                }
                let logarithm = log(base)?;
                let numerator = lifted_log(&target, &param)?;
                let expr = divide(numerator, &logarithm);
                SymbolicSet::integer_image(vec![param.clone()], expr)
            };
            for (bound, point) in preimages.into_families()? {
                let mut next = params.clone();
                next.extend(bound);
                pending.push((
                    subtract(argument.clone(), point).with_conditions(guards.iter().cloned()),
                    next,
                ));
            }
        }
    }
    Ok(solution)
}

fn constant(value: &Expr, var: &Symbol, domain: SetDomain) -> SolveResult {
    match zero_test(value) {
        Some(true) => Ok(SymbolicSet::Domain(domain)),
        Some(false) => Ok(SymbolicSet::Empty),
        None => restrict(
            SymbolicSet::Domain(domain),
            var,
            &BTreeSet::from([DomainCondition::predicate(ZERO_VALUE, [value.clone()])]),
        ),
    }
}

fn bind(set: SymbolicSet, params: &[Symbol]) -> SolveResult {
    if params.is_empty() {
        return Ok(set);
    }
    let mut result = SymbolicSet::Empty;
    for (more, expr) in set.into_families()? {
        let mut bound = params.to_vec();
        bound.extend(more);
        result = result.union(SymbolicSet::integer_image(bound, expr));
    }
    Ok(result)
}

fn roots(poly: &Polynomial, domain: SetDomain) -> Result<Vec<Expr>, Error> {
    let coefficients = poly.coefficients();
    let [_, _, ..] = coefficients else {
        return Err(Error::UndeterminedDomain);
    };
    if domain == SetDomain::Reals {
        return real_radicals(poly);
    }
    if zero_test(coefficients.last().expect("nonconstant polynomial")) != Some(false) {
        return Err(Error::UndeterminedDomain);
    }
    if let [constant, slope] = coefficients {
        return Ok(vec![divide(negate(constant.clone()), slope)]);
    }
    Ok(radical_roots(coefficients)
        .ok_or(Error::UnsupportedPolynomial)?
        .into_iter()
        .map(|(root, _)| root)
        .collect())
}

fn operand(atom: &Expr) -> Option<&Expr> {
    Head::application(atom)
        .map(|(_, arg)| arg)
        .or_else(|| square_root(atom))
        .or_else(|| super::general_power(atom).map(|(_, power)| power))
}

fn square_root(atom: &Expr) -> Option<&Expr> {
    match atom.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if function.name() == "sqrt" => Some(arg),
        ExprView::RationalPow { base, exponent }
            if *exponent.numer() == 1.into() && *exponent.denom() == 2.into() =>
        {
            Some(base)
        }
        _ => None,
    }
}

// A sqrt(u) + B = 0 implies A²u = B². The principal-range test on -B conj(A)
// is invariant under the positive scale |A|² and also handles A = B = 0.
fn square_equation(
    value: &Expr,
    atom: &Expr,
    argument: &Expr,
    var: &Symbol,
    domain: SetDomain,
) -> Result<Expr, Error> {
    let terms = Terms::split(value, var)?;
    let mut other = vec![terms.constant];
    let mut factor = Vec::new();
    for term in terms.dependent {
        let mut factors = term.factors;
        let found = factors.iter().position(|f| *f == atom);
        if let Some(i) = found {
            factors.remove(i);
        }
        if factors
            .iter()
            .any(|f| f.subexprs().any(|node| node == atom))
        {
            return Err(Error::UnsupportedEquation);
        }
        let coefficient = Expr::mul(factors.into_iter().cloned().chain([term.coefficient]));
        if found.is_some() {
            factor.push(coefficient);
        } else {
            other.push(coefficient);
        }
    }
    let a = Expr::add(factor);
    let b = Expr::add(other);
    let mut squared = subtract(
        Expr::mul([product_power(a.clone(), 2), argument.clone()]),
        product_power(b.clone(), 2),
    );
    if domain == SetDomain::Reals {
        squared = squared.with_conditions([
            DomainCondition::predicate("real.nonnegative", [argument.clone()]),
            DomainCondition::predicate("real.nonnegative", [Expr::mul([negate(b), a])]),
        ]);
    } else {
        let witness = Expr::mul([negate(b), crate::math::complex_conjugate(&a, None)]);
        squared = squared.with_domain_condition(DomainCondition::predicate(SQRT_RANGE, [witness]));
    }
    Ok(squared)
}

fn reduce_log_sum(terms: &Terms<'_>) -> Result<Option<Expr>, Error> {
    let [a, b] = terms.dependent.as_slice() else {
        return Ok(None);
    };
    let (Some(left), Some(right)) = (a.unary(Head::Log), b.unary(Head::Log)) else {
        return Ok(None);
    };
    if a.coefficient != b.coefficient || zero_test(&a.coefficient) != Some(false) {
        return Err(Error::UndeterminedDomain);
    }
    let target = divide(negate(terms.constant.clone()), &a.coefficient);
    // The product identity alone loses a multiple of 2πi. Recover the first
    // logarithm by requiring the difference to lie in its principal strip.
    let difference = subtract(target.clone(), Expr::apply("log", [right.clone()]));
    Ok(Some(
        subtract(Expr::mul([left.clone(), right.clone()]), exp(target)).with_conditions([
            DomainCondition::NonZero(left.clone()),
            DomainCondition::NonZero(right.clone()),
            DomainCondition::predicate(LOG_RANGE, [difference]),
        ]),
    ))
}

fn complex_inverse(head: Head, target: Expr, index: &Symbol) -> SolveResult {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let k = Expr::symbol(index.name());
    let image = |expr| SymbolicSet::integer_image(vec![index.clone()], expr);
    if head == Head::Log {
        let guard = DomainCondition::predicate(LOG_RANGE, [target.clone()]);
        return Ok(SymbolicSet::finite(with_guards(exp(target), [guard])));
    }
    if head == Head::Exp {
        return if zero_test(&target) == Some(true) {
            Ok(SymbolicSet::Empty)
        } else {
            Ok(image(lifted_log(&target, index)?))
        };
    }

    // Rotate circular arguments to u = i z. In w = exp(u), sinh/cosh
    // give reciprocal quadratics; tanh gives a Möbius map of w².
    let circular = matches!(head, Head::Sin | Head::Cos | Head::Tan);
    let odd = !matches!(head, Head::Cos | Head::Cosh);
    let t = if circular && odd {
        Expr::mul([i.clone(), target])
    } else {
        target
    };
    let rotate = |u| {
        if circular {
            Expr::mul([negate(i.clone()), u])
        } else {
            u
        }
    };
    let half_turn = if circular {
        pi
    } else {
        Expr::mul([i.clone(), pi])
    };
    let step = Expr::mul([half_turn.clone(), k]);
    if matches!(head, Head::Tan | Head::Tanh) {
        let plus = Expr::add([Expr::integer(1), t.clone()]);
        let minus = subtract(Expr::integer(1), t);
        if zero_test(&plus) == Some(true) || zero_test(&minus) == Some(true) {
            return Ok(SymbolicSet::Empty);
        }
        let u = Expr::mul([
            Expr::rational(1, 2).expect("fixed denominator"),
            subtract(log(&plus)?, log(&minus)?),
        ]);
        return Ok(image(Expr::add([rotate(u), step])));
    }
    let discriminant = Expr::add([
        product_power(t.clone(), 2),
        Expr::integer(if odd { 1 } else { -1 }),
    ]);
    let root = boundary_value(&discriminant, principal_sqrt)?;
    let w = Expr::add([t, root]);
    let phase = rotate(boundary_value(&w, principal_log)?);
    let period = Expr::mul([Expr::integer(2), step]);
    let first = image(Expr::add([phase.clone(), period.clone()]));
    if zero_test(&discriminant) == Some(true) {
        return Ok(first);
    }
    let reflected = if odd {
        subtract(half_turn, phase)
    } else {
        negate(phase)
    };
    Ok(first.union(image(Expr::add([reflected, period]))))
}

fn lifted_log(value: &Expr, param: &Symbol) -> Result<Expr, Error> {
    let period = Expr::mul([
        Expr::integer(2),
        Expr::exact_constant(ExactConstant::Pi),
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
        Expr::symbol(param.name()),
    ]);
    Ok(Expr::add([log(value)?, period]))
}

fn log(value: &Expr) -> Result<Expr, Error> {
    let logarithm = boundary_value(value, principal_log)?;
    if zero_test(value).is_none() {
        Ok(logarithm.with_domain_condition(DomainCondition::NonZero(value.clone())))
    } else {
        Ok(logarithm)
    }
}

// The calculus constructors require an analytic neighbourhood. Pointwise
// inversion also includes the upper lip of the cut; keep all source guards.
fn boundary_value(
    input: &Expr,
    function: fn(Expr) -> Result<Expr, ComplexBranchError>,
) -> Result<Expr, Error> {
    let value = function(input.clone()).map_err(|error| match error {
        ComplexBranchError::Cancelled(e) => Error::Cancelled(e),
        _ => Error::UndeterminedDomain,
    })?;
    Ok(value
        .without_conditions()
        .with_conditions(input.domain_conditions().iter().cloned()))
}
