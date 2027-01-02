//! Render regular systems without dividing on a closed exceptional locus.

use std::collections::BTreeSet;

use num_traits::Signed;
use symrs_algebra::parametric::{
    cgs::comprehensive_groebner_system,
    regular_chains::{RegularChain, triangularize_with_inequations},
    sparse::split_variable,
};
use symrs_core::check_cancelled;

use super::{Problem, SolutionBranch, SolutionValue, SolveDomain, SolveResult, failure};
use crate::math::REAL_NONNEGATIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

pub(super) fn parametric(
    problem: &Problem,
    domain: &SolveDomain,
) -> SolveResult<Vec<SolutionBranch>> {
    let cells =
        comprehensive_groebner_system(&problem.equations, &problem.variables, &problem.parameters)
            .map_err(failure)?;
    let mut branches = Vec::new();
    for cell in cells {
        check_cancelled()?;
        if cell.basis.iter().any(RationalFunction::is_one) {
            continue;
        }
        let mut equations = cell.null_ideal.generators();
        equations.extend(cell.basis.iter().map(|row| row.numerator().clone()));
        let mut guards = cell.non_null_polys;
        guards.extend_from_slice(&problem.inequations);
        branches.extend(triangular(problem, domain, &equations, &guards)?);
    }
    Ok(branches)
}

pub(super) fn triangular(
    problem: &Problem,
    domain: &SolveDomain,
    equations: &[Polynomial],
    guards: &[Polynomial],
) -> SolveResult<Vec<SolutionBranch>> {
    let mut coordinates = problem.variables.clone();
    coordinates.extend_from_slice(&problem.parameters);
    let chains =
        triangularize_with_inequations(equations, guards, &coordinates).map_err(failure)?;
    let mut branches = Vec::new();
    for chain in chains {
        check_cancelled()?;
        let mut branch = SolutionBranch::point(Vec::new());
        let pivots = chain
            .equations()
            .iter()
            .filter_map(|p| chain.main_variable(p))
            .collect::<BTreeSet<_>>();
        branch.free_parameters = coordinates
            .iter()
            .filter(|v| !pivots.contains(*v))
            .cloned()
            .collect();
        branch.dimension = branch.free_parameters.len();
        branch.conditions = chain
            .inequations()
            .iter()
            .map(|f| DomainCondition::NonZero(f.to_expr()))
            .collect();
        if let (Some(alpha), SolveDomain::AlgebraicExtension(field)) = (&problem.generator, domain)
            && field.generator_expr().as_symbol() != Some(alpha)
        {
            branch
                .assignments
                .push((alpha.clone(), SolutionValue::Algebraic(field.generator())));
        }
        branches.extend(render(problem, domain, &chain, branch)?);
    }
    Ok(branches)
}

// Assignments follow triangular dependency order. A remaining equation is a
// constraint, not a free coordinate: in particular over Q or Z a radical
// need not belong to the requested domain.
fn render(
    problem: &Problem,
    domain: &SolveDomain,
    chain: &RegularChain,
    branch: SolutionBranch,
) -> SolveResult<Vec<SolutionBranch>> {
    let mut branches = vec![branch];
    for equation in chain.equations() {
        check_cancelled()?;
        let variable = chain
            .main_variable(equation)
            .expect("nonconstant chain equation");
        if problem.parameters.contains(variable) || problem.generator.as_ref() == Some(variable) {
            for branch in &mut branches {
                branch.equations.push(equation.clone());
            }
            continue;
        }
        let mut coefficients = split_variable::<u32>(equation, variable)?;
        let (degree, leading) = coefficients.pop_last().expect("positive degree");
        let constant = coefficients.remove(&0).unwrap_or_else(Polynomial::zero);
        match degree {
            1 if !matches!(domain, SolveDomain::Integers) => {
                let value = RationalFunction::new(constant, leading)
                    .map_err(failure)?
                    .neg()
                    .to_expr()
                    .map_err(failure)?;
                for branch in &mut branches {
                    assign(branch, variable, value.clone());
                }
            }
            2 if matches!(domain, SolveDomain::Reals | SolveDomain::Complexes) => {
                let linear = coefficients.remove(&1).unwrap_or_else(Polynomial::zero);
                let roots = quadratic(leading, linear, constant, domain)?;
                let mut split = Vec::new();
                for branch in branches {
                    check_cancelled()?;
                    for root in &roots {
                        let mut child = branch.clone();
                        assign(&mut child, variable, root.clone());
                        split.push(child);
                    }
                }
                branches = split;
            }
            _ => {
                for branch in &mut branches {
                    branch.equations.push(equation.clone());
                }
            }
        }
    }
    Ok(branches)
}

fn assign(branch: &mut SolutionBranch, variable: &Symbol, value: Expr) {
    branch
        .conditions
        .extend_from_slice(value.domain_conditions());
    branch
        .assignments
        .push((variable.clone(), SolutionValue::Expression(value)));
}

fn quadratic(
    a: Polynomial,
    b: Polynomial,
    c: Polynomial,
    domain: &SolveDomain,
) -> SolveResult<Vec<Expr>> {
    let coefficients = [c.to_expr(), b.to_expr(), a.to_expr()];
    let roots = crate::math::radical_roots(&coefficients)
        .ok_or_else(|| failure("invalid regular quadratic"))?;
    let mut values: Vec<_> = roots.into_iter().map(|(root, _)| root).collect();
    if matches!(domain, SolveDomain::Reals) {
        let discriminant = Expr::add([
            Expr::pow(b.to_expr(), 2).map_err(failure)?,
            Expr::mul([Expr::integer(-4), a.to_expr(), c.to_expr()]),
        ]);
        if let Some(value) = discriminant.as_rational() {
            if value.is_negative() {
                return Ok(Vec::new());
            }
        } else {
            let guard =
                DomainCondition::predicate(REAL_NONNEGATIVE_DOMAIN_PREDICATE, [discriminant]);
            for value in &mut values {
                *value = value.with_domain_condition(guard.clone());
            }
        }
    }
    Ok(values)
}
