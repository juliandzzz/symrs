use std::collections::HashMap;

use num_bigint::BigInt;

use crate::math::polynomial_utilities::PolynomialUtilityOutcome;
use crate::math::{
    Assumptions, Predicate, PredicateDecision, coefficient_in_variable, polynomial_in_variable,
};
use crate::{DomainCondition, Expr, RationalFunction, RationalFunctionError, Symbol, substitute};

use super::roots::predicate_references_variable;
use super::validation::{check_polynomial_bounds, insert_unique, push_unique};
use super::{
    ParametricBranch, ParametricBranchResult, ParametricSolutionSet, SolveSet, SolveSetError,
    SolveSetLimits, SolveSetUnsupported,
};

pub(super) fn classify_parametric_linear(
    residuals: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
    domain: &[Expr],
    source_conditions: &[DomainCondition],
    assumptions: &Assumptions,
    limits: SolveSetLimits,
) -> Result<SolveSet, SolveSetError> {
    if residuals.len() != 1 || variables.len() != 1 {
        return Ok(SolveSet::Unsupported(
            SolveSetUnsupported::ParameterizedSystem,
        ));
    }
    let variable = &variables[0];
    let residual = &residuals[0];
    let degree = match polynomial_in_variable(residual, variable) {
        PolynomialUtilityOutcome::Value(degree) => degree.unwrap_or(0) as usize,
        _ => {
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::ParameterizedSystem,
            ));
        }
    };
    if degree > 1 {
        return Ok(SolveSet::Unsupported(
            SolveSetUnsupported::ParameterizedSystem,
        ));
    }
    let coefficient = match coefficient_in_variable(residual, variable, 1) {
        PolynomialUtilityOutcome::Value(value) => value,
        _ => {
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::ParameterizedSystem,
            ));
        }
    };
    let constant = match coefficient_in_variable(residual, variable, 0) {
        PolynomialUtilityOutcome::Value(value) => value,
        _ => {
            return Ok(SolveSet::Unsupported(
                SolveSetUnsupported::ParameterizedSystem,
            ));
        }
    };
    for value in [&coefficient, &constant] {
        let rational = match RationalFunction::from_expr_algebraic(value) {
            Ok(rational) => rational,
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(SolveSet::Unsupported(
                    SolveSetUnsupported::ParameterizedSystem,
                ));
            }
            Err(error) => return Err(error.into()),
        };
        for polynomial in [rational.numerator(), rational.denominator()] {
            if let Some(resource) = check_polynomial_bounds(polynomial, limits) {
                return Ok(SolveSet::ResourceLimit(resource));
            }
        }
    }
    let mut base = Vec::new();
    let mut residual_domain_conditions = Vec::new();
    for guard in domain {
        if guard.contains_symbol(variable) {
            let condition = DomainCondition::NonZero(guard.clone());
            match assumptions.decide_domain_condition(&condition) {
                PredicateDecision::True => {}
                PredicateDecision::False => return Ok(SolveSet::Empty),
                PredicateDecision::Unknown => {
                    insert_unique(&mut residual_domain_conditions, condition);
                }
            }
            continue;
        }
        let rational = match RationalFunction::from_expr_algebraic(guard) {
            Ok(value) => value,
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(SolveSet::Unsupported(
                    SolveSetUnsupported::UnsupportedExpression,
                ));
            }
            Err(error) => return Err(error.into()),
        };
        if rational.numerator().is_zero() {
            return Ok(SolveSet::Empty);
        }
        match assumptions.decide(&Predicate::not_equal(guard.clone(), Expr::integer(0))) {
            PredicateDecision::True => {}
            PredicateDecision::False => return Ok(SolveSet::Empty),
            PredicateDecision::Unknown => push_unique(
                &mut base,
                Predicate::not_equal(guard.clone(), Expr::integer(0)),
            ),
        }
    }
    for condition in source_conditions {
        match assumptions.decide_domain_condition(condition) {
            PredicateDecision::True => {}
            PredicateDecision::False => return Ok(SolveSet::Empty),
            PredicateDecision::Unknown => {
                insert_unique(&mut residual_domain_conditions, condition.clone());
            }
        }
    }
    let zero = Expr::integer(0);
    let a_zero = assumptions.decide(&Predicate::equal(coefficient.clone(), zero.clone()));
    let b = Expr::mul([Expr::integer(-1), constant]);
    let b_zero = assumptions.decide(&Predicate::equal(b.clone(), zero.clone()));
    let root = Expr::mul([b.clone(), Expr::pow(coefficient.clone(), BigInt::from(-1))?]);
    let mut branches = Vec::with_capacity(3);
    if a_zero != PredicateDecision::True {
        let mut conditions = base.clone();
        if a_zero == PredicateDecision::Unknown {
            push_unique(
                &mut conditions,
                Predicate::not_equal(coefficient.clone(), zero.clone()),
            );
        }
        branches.push(ParametricBranch {
            conditions,
            domain_conditions: residual_domain_conditions.clone(),
            result: ParametricBranchResult::Root(root),
        });
    }
    if a_zero != PredicateDecision::False {
        let mut degenerate = base;
        if a_zero == PredicateDecision::Unknown {
            push_unique(&mut degenerate, Predicate::equal(coefficient, zero.clone()));
        }
        match b_zero {
            PredicateDecision::True => branches.push(ParametricBranch {
                conditions: degenerate,
                domain_conditions: residual_domain_conditions.clone(),
                result: ParametricBranchResult::AllReals,
            }),
            PredicateDecision::False => branches.push(ParametricBranch {
                conditions: degenerate,
                domain_conditions: residual_domain_conditions.clone(),
                result: ParametricBranchResult::Empty,
            }),
            PredicateDecision::Unknown => {
                let mut nonzero = degenerate.clone();
                push_unique(&mut nonzero, Predicate::not_equal(b.clone(), zero.clone()));
                branches.push(ParametricBranch {
                    conditions: nonzero,
                    domain_conditions: residual_domain_conditions.clone(),
                    result: ParametricBranchResult::Empty,
                });
                push_unique(&mut degenerate, Predicate::equal(b, zero));
                branches.push(ParametricBranch {
                    conditions: degenerate,
                    domain_conditions: residual_domain_conditions.clone(),
                    result: ParametricBranchResult::AllReals,
                });
            }
        }
    }
    let mut refined = Vec::with_capacity(branches.len());
    for mut branch in branches {
        let mut conditions = Vec::with_capacity(branch.conditions.len());
        let mut excluded = false;
        for condition in branch.conditions {
            match assumptions.decide(&condition) {
                PredicateDecision::True => {}
                PredicateDecision::False => {
                    excluded = true;
                    break;
                }
                PredicateDecision::Unknown => conditions.push(condition),
            }
        }
        if !excluded {
            branch.conditions = conditions;
            refined.push(branch);
        }
    }
    let mut constrained = Vec::with_capacity(refined.len());
    for mut branch in refined {
        let mut excluded = false;
        match &branch.result {
            ParametricBranchResult::Root(root) => {
                for (predicate, holds) in assumptions.facts() {
                    let condition = if holds {
                        predicate.clone()
                    } else {
                        predicate.complement()
                    };
                    if !predicate_references_variable(&condition, std::slice::from_ref(variable)) {
                        continue;
                    }
                    let condition = substitute_predicate(&condition, variable, root)?;
                    match assumptions.decide(&condition) {
                        PredicateDecision::True => {}
                        PredicateDecision::False => {
                            excluded = true;
                            break;
                        }
                        PredicateDecision::Unknown => {
                            push_unique(&mut branch.conditions, condition);
                        }
                    }
                }
                if !excluded {
                    let mut domain_conditions = Vec::new();
                    for condition in &branch.domain_conditions {
                        let condition = substitute_domain_condition(condition, variable, root)?;
                        match assumptions.decide_domain_condition(&condition) {
                            PredicateDecision::True => {}
                            PredicateDecision::False => {
                                excluded = true;
                                break;
                            }
                            PredicateDecision::Unknown => {
                                insert_unique(&mut domain_conditions, condition);
                            }
                        }
                    }
                    branch.domain_conditions = domain_conditions;
                }
            }
            ParametricBranchResult::AllReals => {
                for (predicate, holds) in assumptions.facts() {
                    let condition = if holds {
                        predicate.clone()
                    } else {
                        predicate.complement()
                    };
                    if predicate_references_variable(&condition, std::slice::from_ref(variable)) {
                        push_unique(&mut branch.conditions, condition);
                    }
                }
                let mut domain_conditions = Vec::new();
                for condition in &branch.domain_conditions {
                    match assumptions.decide_domain_condition(condition) {
                        PredicateDecision::True => {}
                        PredicateDecision::False => {
                            excluded = true;
                            break;
                        }
                        PredicateDecision::Unknown => {
                            insert_unique(&mut domain_conditions, condition.clone());
                        }
                    }
                }
                branch.domain_conditions = domain_conditions;
            }
            ParametricBranchResult::Empty => {}
        }
        if !excluded {
            constrained.push(branch);
        }
    }
    if constrained.is_empty() {
        return Ok(SolveSet::Empty);
    }
    Ok(SolveSet::Parametric(ParametricSolutionSet {
        variable: variable.clone(),
        parameters: parameters.to_vec(),
        branches: constrained,
    }))
}

fn substitute_predicate(
    predicate: &Predicate,
    variable: &Symbol,
    replacement: &Expr,
) -> Result<Predicate, SolveSetError> {
    let substitute_expression = |expression: &Expr| {
        substitute(
            expression,
            &HashMap::from([(Expr::symbol(variable.name()), replacement.clone())]),
        )
    };
    Ok(match predicate {
        Predicate::Equal { left, right } => {
            Predicate::equal(substitute_expression(left)?, substitute_expression(right)?)
        }
        Predicate::NotEqual { left, right } => {
            Predicate::not_equal(substitute_expression(left)?, substitute_expression(right)?)
        }
        Predicate::Positive(expression) => Predicate::positive(substitute_expression(expression)?),
        Predicate::NonNegative(expression) => {
            Predicate::nonnegative(substitute_expression(expression)?)
        }
        Predicate::Negative(expression) => Predicate::negative(substitute_expression(expression)?),
        Predicate::NonPositive(expression) => {
            Predicate::nonpositive(substitute_expression(expression)?)
        }
    })
}

fn substitute_domain_condition(
    condition: &DomainCondition,
    variable: &Symbol,
    replacement: &Expr,
) -> Result<DomainCondition, SolveSetError> {
    let substitute_expression = |expression: &Expr| {
        substitute(
            expression,
            &HashMap::from([(Expr::symbol(variable.name()), replacement.clone())]),
        )
    };
    Ok(match condition {
        DomainCondition::NonZero(expression) => {
            DomainCondition::NonZero(substitute_expression(expression)?)
        }
        DomainCondition::Predicate { name, args } => DomainCondition::predicate(
            name.as_ref(),
            args.iter()
                .map(substitute_expression)
                .collect::<Result<Vec<_>, _>>()?,
        ),
    })
}
