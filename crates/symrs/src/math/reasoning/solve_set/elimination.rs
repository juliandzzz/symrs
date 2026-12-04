use crate::math::{
    EliminationError, RealAlgebraic, VerifiedRealSolution, ZeroDimensionalSolveOutcome,
    differentiate, real_roots_with_limits, resultant_with_limits,
    solve_zero_dimensional_real_system_with_limits,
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
    limits: SolveSetLimits,
) -> Result<Result<Vec<VerifiedRealSolution>, SolveSetResource>, SolveSetError> {
    let guards = guards
        .iter()
        .filter(|guard| !is_nonzero_constant(guard))
        .collect::<Vec<_>>();
    if guards.is_empty() {
        return Ok(Ok(candidates.to_vec()));
    }
    let mut checks = 0usize;
    let mut accepted = Vec::with_capacity(candidates.len());
    'candidate: for candidate in candidates {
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
    polynomial: &Polynomial,
    variable: &Symbol,
    root: &RealAlgebraic,
    limits: SolveSetLimits,
    repeated_roots: bool,
) -> Result<Result<usize, SolveSetResource>, SolveSetError> {
    if variable_degree(polynomial, variable) <= 1 || !repeated_roots {
        return Ok(Ok(1));
    }
    let mut current = polynomial.clone();
    let mut multiplicity = 0usize;
    loop {
        current = Polynomial::from_expr(&differentiate(&current.to_expr(), variable)?)?;
        if current.is_zero() {
            return Err(SolveSetError::Invariant(
                "nonconstant polynomial derivative vanished",
            ));
        }
        multiplicity += 1;
        if variable_degree(&current, variable) == 0 {
            return Ok(Ok(multiplicity));
        }
        let roots = match real_roots_with_limits(&current, limits.algebraic) {
            Ok(roots) => roots,
            Err(error) => return Ok(Err(SolveSetResource::Algebraic(error))),
        };
        let mut vanishes = false;
        for derivative_root in roots {
            match root.equals_with_limits(&derivative_root, limits.algebraic) {
                Ok(true) => {
                    vanishes = true;
                    break;
                }
                Ok(false) => {}
                Err(error) => return Ok(Err(SolveSetResource::Algebraic(error))),
            }
        }
        if !vanishes {
            return Ok(Ok(multiplicity));
        }
    }
}
