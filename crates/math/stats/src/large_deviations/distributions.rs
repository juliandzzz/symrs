use std::collections::HashMap;

use symrs::math::{
    Equation, ParametricBranchResult, PredicateDecision, SolveSet, solve_equation_set,
};
use symrs::{Assumptions, Piecewise, Predicate, RationalFunction, differentiate};
use symrs_core::{DomainCondition, Expr, Symbol, substitute};

use super::super::expressions::{
    add, complement, div, exp, int, log, mul, neg, one, pow, rat, real, sub, zero,
};
use super::super::info::relative_entropy;
use super::super::{Distribution, Law, piecewise};
use super::{LargeDeviationError, check_tilt_domain, infinity, reject_tilt};

pub(super) fn cgf(distribution: &Distribution, tilt: &Symbol) -> Result<Expr, LargeDeviationError> {
    let law = &distribution.0;
    let (family, parameters) = distribution.family_and_parameters();
    for (_, parameter) in parameters {
        reject_tilt(&parameter, tilt)?;
    }
    let t = real(Expr::symbol(tilt.name()))?;
    if let Some(point) = law.point_mass() {
        return Ok(law.guard(mul([int(point), t])));
    }
    let value = match law {
        Law::Normal(mean, variance) => add([
            mul([mean.clone(), t.clone()]),
            mul([rat(1, 2), variance.clone(), pow(t, 2)]),
        ]),
        Law::Bernoulli(p) => binomial_cgf(1, p, t),
        Law::Binomial(n, p) => binomial_cgf(*n, p, t),
        Law::Poisson(rate) => mul([rate.clone(), sub(exp(t), one())]),
        Law::Exponential(rate) => gamma_cgf(one(), rate, t),
        Law::Gamma(shape, rate) => gamma_cgf(shape.clone(), rate, t),
        Law::ChiSquared(df) => gamma_cgf(mul([rat(1, 2), df.clone()]), &rat(1, 2), t),
        Law::Geometric(p) => add([
            t.clone(),
            log(p.clone()),
            neg(log(complement(mul([complement(p.clone()), exp(t)])))),
        ]),
        _ => return Err(LargeDeviationError::UnsupportedDistribution(family)),
    };
    Ok(law.guard(value))
}

pub(super) fn rate(
    expression: &Expr,
    tilt: &Symbol,
    distribution: &Distribution,
    x: &Expr,
) -> Result<Piecewise, LargeDeviationError> {
    let law = &distribution.0;
    let guard =
        |value: Expr| law.guard(value.with_conditions(x.domain_conditions().iter().cloned()));
    let plain_x = x.without_conditions();
    if let Some(point) = law.point_mass() {
        let branches = [(zero(), Predicate::equal(plain_x, int(point)))];
        return assemble(branches, guard, || Ok(infinity()));
    }
    let lower = |bound: Expr| Predicate::negative(sub(plain_x.clone(), bound));
    let equal = |bound: Expr| Predicate::equal(plain_x.clone(), bound);
    let parameters_equal = |p: &Expr, bound: Expr| Predicate::equal(p.without_conditions(), bound);
    let cases = match law {
        Law::Normal(..) => vec![],
        Law::Bernoulli(p) => binomial_cases(1, p, &plain_x),
        Law::Binomial(n, p) => binomial_cases(*n, p, &plain_x),
        Law::Poisson(r) => vec![
            (infinity(), lower(zero())),
            (r.clone(), equal(zero())),
            (infinity(), parameters_equal(r, zero())),
        ],
        Law::Exponential(_) | Law::Gamma(..) | Law::ChiSquared(_) => {
            vec![(infinity(), Predicate::nonpositive(plain_x))]
        }
        Law::Geometric(p) => vec![
            (infinity(), lower(one())),
            (neg(log(p.clone())), equal(one())),
            (infinity(), parameters_equal(p, one())),
        ],
        _ => unreachable!("distribution source was validated at construction"),
    };
    let exponential = matches!(
        law,
        Law::Bernoulli(_) | Law::Binomial(..) | Law::Poisson(_) | Law::Geometric(_)
    );
    assemble(cases, guard, || {
        saddle_rate(expression, tilt, x, exponential)
    })
}

fn binomial_cgf(n: u64, p: &Expr, t: Expr) -> Expr {
    mul([
        int(n),
        log(add([complement(p.clone()), mul([p.clone(), exp(t)])])),
    ])
}

fn gamma_cgf(shape: Expr, rate: &Expr, t: Expr) -> Expr {
    neg(mul([shape, log(complement(div(t, rate.clone())))]))
}

fn binomial_cases(n: u64, p: &Expr, x: &Expr) -> Vec<(Expr, Predicate)> {
    let scaled = |q| mul([int(n), relative_entropy(one(), q)]);
    let p_plain = p.without_conditions();
    vec![
        (infinity(), Predicate::negative(x.clone())),
        (infinity(), Predicate::positive(sub(x.clone(), int(n)))),
        (
            scaled(complement(p.clone())),
            Predicate::equal(x.clone(), zero()),
        ),
        (scaled(p.clone()), Predicate::equal(x.clone(), int(n))),
        (infinity(), Predicate::equal(p_plain.clone(), zero())),
        (infinity(), Predicate::equal(p_plain, one())),
    ]
}

fn assemble(
    cases: impl IntoIterator<Item = (Expr, Predicate)>,
    guard: impl Fn(Expr) -> Expr,
    interior: impl FnOnce() -> Result<Expr, LargeDeviationError>,
) -> Result<Piecewise, LargeDeviationError> {
    let assumptions = Assumptions::new();
    let mut branches = Vec::new();
    for (value, predicate) in cases {
        match assumptions.decide(&predicate) {
            PredicateDecision::True => return Ok(piecewise(branches, guard(value))),
            PredicateDecision::False => {}
            PredicateDecision::Unknown => branches.push((guard(value), predicate)),
        }
    }
    Ok(piecewise(branches, guard(interior()?)))
}

fn saddle_rate(
    expression: &Expr,
    tilt: &Symbol,
    x: &Expr,
    exponential: bool,
) -> Result<Expr, LargeDeviationError> {
    let derivative = differentiate(expression, tilt)?;
    let t = Expr::symbol(tilt.name());
    let target = fresh_symbol(&derivative, x, tilt, "__rate_target");
    let coordinate = if exponential {
        fresh_symbol(&derivative, x, tilt, "__rate_exp_tilt")
    } else {
        tilt.clone()
    };
    let exp_t = exp(t.clone());
    let derivative = if exponential {
        substitute(
            &derivative,
            &HashMap::from([(exp_t.clone(), Expr::symbol(coordinate.name()))]),
        )?
    } else {
        derivative
    };
    // The supported families give a linear equation in t or u = exp(t) after
    // clearing denominators. Their original positive CGF log arguments are
    // retained when evaluating the conjugate, so poles cannot become saddles.
    let target_expr = Expr::symbol(target.name());
    let residual = sub(derivative, target_expr.clone());
    let rational = RationalFunction::from_expr_algebraic(&residual)?;
    let solution = solve_equation_set(
        &[Equation::equal(rational.numerator().to_expr(), zero())],
        std::slice::from_ref(&coordinate),
    )?;
    let solved = match solution {
        SolveSet::Parametric(solution) => solution,
        SolveSet::Empty => return Err(LargeDeviationError::NoInteriorSaddle),
        SolveSet::Unsupported(reason) => return Err(reason.into()),
        SolveSet::ResourceLimit(resource) => return Err(resource.into()),
        _ => return Err(LargeDeviationError::UnresolvedSaddle),
    };
    let roots: Vec<_> = solved
        .branches()
        .iter()
        .filter_map(|branch| match branch.result() {
            ParametricBranchResult::Root(root) => Some((root, branch)),
            _ => None,
        })
        .collect();
    let [(root, branch)] = roots.as_slice() else {
        return Err(LargeDeviationError::UnresolvedSaddle);
    };
    let mut root = root.with_conditions(branch.domain_conditions().iter().cloned());
    for condition in branch.conditions() {
        match condition {
            Predicate::NotEqual { left, right } => {
                root = root.with_domain_condition(DomainCondition::NonZero(sub(
                    left.clone(),
                    right.clone(),
                )));
            }
            _ => return Err(LargeDeviationError::UnresolvedSaddle),
        }
    }
    let root = substitute(&root, &HashMap::from([(target_expr, x.clone())]))?;
    let saddle = if exponential {
        log(root.clone())
    } else {
        root.clone()
    };
    let value = if exponential {
        substitute(
            expression,
            &HashMap::from([(t, saddle.clone()), (exp_t, root)]),
        )?
    } else {
        substitute(expression, &HashMap::from([(t, saddle.clone())]))?
    };
    let value = symrs_core::rewrite_bottom_up(&value, &super::TiltIdentities)?;
    check_tilt_domain(sub(mul([x.clone(), saddle]), value))
}

fn fresh_symbol(derivative: &Expr, x: &Expr, tilt: &Symbol, prefix: &str) -> Symbol {
    (0usize..)
        .map(|index| Symbol::new(format!("{prefix}{index}")))
        .find(|candidate| {
            candidate != tilt
                && !derivative.contains_symbol(candidate)
                && !x.contains_symbol(candidate)
        })
        .expect("finite expressions use finitely many symbols")
}
