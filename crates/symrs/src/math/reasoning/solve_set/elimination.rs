use crate::math::solving::zero_dimensional_solver::matches_embedding;
use crate::math::solving::zero_dimensional_solver::{
    evaluate_at, solve_zero_dimensional_real_system_with_limits,
};
use crate::math::{
    EliminationError, RealAlgebraic, VerifiedRealSolution, ZeroDimensionalSolveOutcome,
    ZeroDimensionalSolverError, resultant_with_limits,
};
use crate::{Polynomial, Symbol};

use super::validation::{is_nonzero_constant, variable_degree};
use super::{SolveSetError, SolveSetLimits, SolveSetResource};

pub(super) enum EliminationPreflight {
    Continue,
    NoCommonZero,
    Resource(SolveSetResource),
}

pub(super) fn elimination_preflight(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SolveSetLimits,
) -> Result<EliminationPreflight, SolveSetError> {
    let mut checks = 0usize;
    for left in 0..generators.len() {
        for right in left + 1..generators.len() {
            for variable in variables {
                if variable_degree(&generators[left], variable) == 0
                    || variable_degree(&generators[right], variable) == 0
                {
                    continue;
                }
                if checks == limits.max_elimination_checks {
                    return Ok(EliminationPreflight::Continue);
                }
                checks += 1;
                match resultant_with_limits(
                    &generators[left],
                    &generators[right],
                    variable,
                    &limits.elimination,
                ) {
                    Ok(resultant) if is_nonzero_constant(&resultant) => {
                        return Ok(EliminationPreflight::NoCommonZero);
                    }
                    Ok(_) => {}
                    Err(EliminationError::ResourceLimit { resource, limit }) => {
                        return Ok(EliminationPreflight::Resource(
                            SolveSetResource::Elimination { resource, limit },
                        ));
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
    Ok(EliminationPreflight::Continue)
}

pub(super) fn filter_domain_exclusions(
    candidates: &[VerifiedRealSolution],
    generators: &[Polynomial],
    guards: &[Polynomial],
    variables: &[Symbol],
    embedding: Option<&RealAlgebraic>,
    limits: SolveSetLimits,
) -> Result<Result<Vec<VerifiedRealSolution>, SolveSetResource>, SolveSetError> {
    let guards = guards
        .iter()
        .filter(|guard| !is_nonzero_constant(guard))
        .collect::<Vec<_>>();
    if guards.is_empty() && embedding.is_none() {
        return Ok(Ok(candidates.to_vec()));
    }
    let mut checks = 0usize;
    let mut accepted = Vec::with_capacity(candidates.len());
    'candidate: for candidate in candidates {
        match matches_embedding(candidate.coordinates(), embedding, limits.algebraic) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(error) => return Ok(Err(SolveSetResource::Algebraic(error))),
        }
        for guard in &guards {
            if checks == limits.max_domain_checks {
                return Ok(Err(SolveSetResource::DomainChecks {
                    limit: limits.max_domain_checks,
                }));
            }
            checks += 1;
            let mut equations = generators.to_vec();
            equations.push((**guard).clone());
            let excluded = match solve_zero_dimensional_real_system_with_limits(
                &equations,
                variables,
                limits.zero_dimensional,
            )? {
                ZeroDimensionalSolveOutcome::Complete(result) => result,
                ZeroDimensionalSolveOutcome::PositiveDimensional => {
                    return Err(SolveSetError::Invariant(
                        "adding a guard to a finite ideal became positive-dimensional",
                    ));
                }
                ZeroDimensionalSolveOutcome::Unsupported(_) => {
                    return Err(SolveSetError::Invariant(
                        "guard filtering refused an existing finite ideal",
                    ));
                }
                ZeroDimensionalSolveOutcome::ResourceError(error) => {
                    return Ok(Err(SolveSetResource::ZeroDimensional(error)));
                }
            };
            for excluded_point in excluded.solutions() {
                if candidate.coordinates().len() != excluded_point.coordinates().len() {
                    return Err(SolveSetError::Invariant(
                        "guard solver returned a different coordinate count",
                    ));
                }
                let mut same = true;
                for (left, right) in candidate
                    .coordinates()
                    .iter()
                    .zip(excluded_point.coordinates())
                {
                    match left.equals_with_limits(right, limits.algebraic) {
                        Ok(equal) => same &= equal,
                        Err(error) => {
                            return Ok(Err(SolveSetResource::Algebraic(error)));
                        }
                    }
                    if !same {
                        break;
                    }
                }
                if same {
                    continue 'candidate;
                }
            }
        }
        accepted.push(candidate.clone());
    }
    Ok(Ok(accepted))
}

pub(super) fn univariate_multiplicity(
    polynomials: &[Polynomial],
    variables: &[Symbol],
    point: &[RealAlgebraic],
    limits: SolveSetLimits,
    repeated_roots: bool,
) -> Result<Result<usize, SolveSetResource>, SolveSetError> {
    if !repeated_roots {
        return Ok(Ok(1));
    }
    // A complex polynomial vanishes to the minimum order of its nonzero
    // Cartesian components. Differentiate only the problem variable.
    let mut order = usize::MAX;
    for p in polynomials.iter().filter(|p| !p.is_zero()) {
        let mut current = p.clone();
        for k in 1..=variable_degree(p, &variables[0]) {
            current = current.partial_derivative(&variables[0]);
            match evaluate_at(&current, variables, point, limits.algebraic) {
                Ok(value) if value.is_zero() => continue,
                Ok(_) => {
                    order = order.min(k);
                    break;
                }
                Err(ZeroDimensionalSolverError::RealAlgebraic(e)) => {
                    return Ok(Err(SolveSetResource::Algebraic(e)));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
    if order == usize::MAX {
        return Err(SolveSetError::Invariant(
            "all derivatives vanished at a finite root",
        ));
    }
    Ok(Ok(order))
}
