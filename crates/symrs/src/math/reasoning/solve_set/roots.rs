use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::{
    AssumptionError, Assumptions, Predicate, PredicateDecision, RealAlgebraic,
    VerifiedRealSolution, ZeroDimensionalSolveOutcome,
    solve_zero_dimensional_real_system_with_limits,
};
use crate::{DomainCondition, Expr, Polynomial, Symbol};

use super::validation::{insert_unique, push_unique};
use super::{
    FiniteRoot, RootMultiplicity, SolveSet, SolveSetError, SolveSetLimits, SolveSetResource,
    SolveSetUnsupported,
};

pub(super) type RefinedRootConditions = (Vec<Predicate>, Vec<DomainCondition>);

pub(super) fn root_conditions(
    assumptions: &Assumptions,
    variables: &[Symbol],
    solution: &VerifiedRealSolution,
    source_conditions: &[DomainCondition],
) -> Result<Option<RefinedRootConditions>, SolveSetError> {
    if variables.len() != solution.coordinates().len() {
        return Err(SolveSetError::Invariant(
            "root condition check received a different coordinate count",
        ));
    }
    let mut root_assumptions = assumptions.clone();
    let mut assigned_variables = HashSet::with_capacity(variables.len());
    for (variable, coordinate) in variables.iter().zip(solution.coordinates()) {
        let Some(value) = rational_root_value(coordinate) else {
            continue;
        };
        let value = Expr::from_rational(value)?;
        match root_assumptions.assume(Predicate::equal(Expr::symbol(variable.name()), value), true)
        {
            Ok(()) => {
                assigned_variables.insert(variable.clone());
            }
            Err(AssumptionError::Contradiction { .. }) => return Ok(None),
            Err(AssumptionError::ResourceLimit { .. }) => {}
        }
    }

    let mut conditions = Vec::new();
    for (predicate, holds) in assumptions.facts() {
        let condition = if holds {
            predicate.clone()
        } else {
            predicate.complement()
        };
        if !predicate_references_variable(&condition, variables) {
            continue;
        }
        let unassigned = unassigned_predicate_variables(&condition, variables, &assigned_variables);
        let decision = match unassigned.as_slice() {
            [] => root_assumptions.decide(&condition),
            [index] => assumptions.decide_at_real_algebraic_root(
                &condition,
                &variables[*index],
                &solution.coordinates()[*index],
            )?,
            _ => PredicateDecision::Unknown,
        };
        match decision {
            PredicateDecision::True => {}
            PredicateDecision::False => return Ok(None),
            PredicateDecision::Unknown => push_unique(&mut conditions, condition),
        }
    }

    let mut domain_conditions = Vec::new();
    for condition in source_conditions {
        let unassigned = unassigned_domain_variables(condition, variables, &assigned_variables);
        let decision = match unassigned.as_slice() {
            [] => root_assumptions.decide_domain_condition(condition),
            [index] => assumptions.decide_domain_condition_at_real_algebraic_root(
                condition,
                &variables[*index],
                &solution.coordinates()[*index],
            )?,
            _ => PredicateDecision::Unknown,
        };
        match decision {
            PredicateDecision::True => {}
            PredicateDecision::False => return Ok(None),
            PredicateDecision::Unknown => insert_unique(&mut domain_conditions, condition.clone()),
        }
    }
    Ok(Some((conditions, domain_conditions)))
}

fn rational_root_value(root: &RealAlgebraic) -> Option<BigRational> {
    let mut constant = BigRational::zero();
    let mut linear = BigRational::zero();
    for (powers, coefficient) in root.defining_polynomial().terms() {
        match powers.first().copied().unwrap_or(0) {
            0 => constant += coefficient.clone(),
            1 => linear += coefficient.clone(),
            _ => return None,
        }
    }
    if linear.is_zero() {
        None
    } else {
        Some(-constant / linear)
    }
}

pub(super) fn predicate_references_variable(predicate: &Predicate, variables: &[Symbol]) -> bool {
    predicate.operands().iter().any(|operand| {
        operand
            .free_symbols_iter()
            .any(|symbol| variables.contains(symbol))
    })
}

fn unassigned_predicate_variables(
    predicate: &Predicate,
    variables: &[Symbol],
    assigned_variables: &HashSet<Symbol>,
) -> Vec<usize> {
    variables
        .iter()
        .enumerate()
        .filter(|(_, variable)| !assigned_variables.contains(*variable))
        .filter(|(_, variable)| {
            predicate
                .operands()
                .iter()
                .any(|operand| operand.contains_symbol(variable))
        })
        .map(|(index, _)| index)
        .collect()
}

fn unassigned_domain_variables(
    condition: &DomainCondition,
    variables: &[Symbol],
    assigned_variables: &HashSet<Symbol>,
) -> Vec<usize> {
    variables
        .iter()
        .enumerate()
        .filter(|(_, variable)| !assigned_variables.contains(*variable))
        .filter(|(_, variable)| {
            domain_condition_expressions(condition)
                .iter()
                .any(|expression| expression.contains_symbol(variable))
        })
        .map(|(index, _)| index)
        .collect()
}

fn domain_condition_expressions(condition: &DomainCondition) -> Vec<&Expr> {
    match condition {
        DomainCondition::NonZero(expression) => vec![expression],
        DomainCondition::Predicate { args, .. } => args.iter().collect(),
    }
}

pub(super) fn filter_domain_conditions(
    conditions: &[DomainCondition],
    assumptions: &Assumptions,
) -> Option<Vec<DomainCondition>> {
    let mut remaining = Vec::new();
    for condition in conditions {
        match assumptions.decide_domain_condition(condition) {
            PredicateDecision::True => {}
            PredicateDecision::False => return None,
            PredicateDecision::Unknown => insert_unique(&mut remaining, condition.clone()),
        }
    }
    Some(remaining)
}

pub(super) fn filter_defined_when(
    guards: &[Polynomial],
    assumptions: &Assumptions,
) -> Option<Vec<Predicate>> {
    let mut remaining = Vec::new();
    for guard in guards {
        let condition = Predicate::not_equal(guard.to_expr(), Expr::integer(0));
        match assumptions.decide(&condition) {
            PredicateDecision::True => {}
            PredicateDecision::False => return None,
            PredicateDecision::Unknown => push_unique(&mut remaining, condition),
        }
    }
    Some(remaining)
}

pub(super) fn classify_zero_variable(
    generators: &[Polynomial],
    guards: &[Polynomial],
    source_conditions: &[DomainCondition],
    assumptions: &Assumptions,
    limits: SolveSetLimits,
) -> Result<SolveSet, SolveSetError> {
    if guards.iter().any(Polynomial::is_zero)
        || generators.iter().any(|polynomial| !polynomial.is_zero())
    {
        return Ok(SolveSet::Empty);
    }
    match solve_zero_dimensional_real_system_with_limits(generators, &[], limits.zero_dimensional)?
    {
        ZeroDimensionalSolveOutcome::Complete(solution)
            if !solution.is_unit_ideal() && !solution.solutions().is_empty() =>
        {
            let Some(domain_conditions) = filter_domain_conditions(source_conditions, assumptions)
            else {
                return Ok(SolveSet::Empty);
            };
            Ok(SolveSet::Finite {
                variables: Vec::new(),
                roots: vec![FiniteRoot {
                    coordinates: Vec::new(),
                    multiplicity: RootMultiplicity::DistinctPoint,
                    residual_certificates: solution.solutions()[0].residual_certificates().to_vec(),
                    conditions: Vec::new(),
                    domain_conditions,
                }],
            })
        }
        ZeroDimensionalSolveOutcome::Complete(_) => Ok(SolveSet::Empty),
        ZeroDimensionalSolveOutcome::PositiveDimensional => Ok(SolveSet::Unsupported(
            SolveSetUnsupported::RealLocusUndetermined,
        )),
        ZeroDimensionalSolveOutcome::Unsupported(reason) => Ok(SolveSet::Unsupported(
            SolveSetUnsupported::ZeroDimensionalSolver(reason),
        )),
        ZeroDimensionalSolveOutcome::ResourceError(error) => Ok(SolveSet::ResourceLimit(
            SolveSetResource::ZeroDimensional(error),
        )),
    }
}
