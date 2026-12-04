use std::collections::HashSet;

use num_traits::Zero;

use crate::math::{IntegrationError, integrate_rational_with_limits};
use crate::{Expr, Symbol};

use super::conditions::condition_arguments;
use super::strategy::{
    bounded_rational_function, candidate_with_inferred_conditions, select_strategy,
};
use super::validation::{backend_error_is_resource, validate_expression_size};
use super::{
    CertifiedAntiderivative, CheckedReduction, IntegrationReductionLimits,
    IntegrationReductionResource, NativeIntegrationExecution, NativeIntegrationFailure,
    NativeIntegrationTrace, ReductionCandidate, ReductionCheckError, ResidualResolutionMethod,
    check_reduction_with_limits, replace_residual_with_reduction,
};

pub(super) fn execute_checked(
    source: &Expr,
    checked: CheckedReduction,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
    mut trace: Vec<NativeIntegrationTrace>,
) -> NativeIntegrationExecution {
    let mut preflight = vec![source, &checked.explicit_contribution];
    preflight.extend(checked.residuals.iter().map(|residual| &residual.integrand));
    let condition_expressions = condition_arguments(&checked.validity_conditions);
    preflight.extend(condition_expressions.iter());
    if let Some(error) = preflight
        .into_iter()
        .find_map(|expression| validate_expression_size(expression, limits).err())
    {
        let failure = NativeIntegrationFailure::ReductionCheck(error);
        trace.push(NativeIntegrationTrace::FinalDerivativeVerified {
            accepted: false,
            failure: Some(failure.clone()),
        });
        return NativeIntegrationExecution {
            outcome: Err(failure),
            trace,
        };
    }
    let initial_check_work = checked.evidence.work_used;
    let mut context = ResolverContext {
        variable,
        limits,
        remaining_work: limits.max_work.saturating_sub(initial_check_work),
        active_integrands: HashSet::new(),
        trace: &mut trace,
    };
    context.active_integrands.insert(source.clone());
    let resolved = resolve_inner(checked, 0, &mut context);
    context.active_integrands.remove(source);
    let outcome = match resolved {
        Ok(checked) => {
            let remaining_limits = context.check_limits();
            match certify_completed(source, checked, variable, remaining_limits) {
                Ok(certificate) => match context.consume_check_work(certificate.evidence.work_used)
                {
                    Ok(()) => {
                        context
                            .trace
                            .push(NativeIntegrationTrace::FinalDerivativeVerified {
                                accepted: true,
                                failure: None,
                            });
                        Ok(certificate)
                    }
                    Err(failure) => {
                        context
                            .trace
                            .push(NativeIntegrationTrace::FinalDerivativeVerified {
                                accepted: false,
                                failure: Some(failure.clone()),
                            });
                        Err(failure)
                    }
                },
                Err(failure) => {
                    context
                        .trace
                        .push(NativeIntegrationTrace::FinalDerivativeVerified {
                            accepted: false,
                            failure: Some(failure.clone()),
                        });
                    Err(failure)
                }
            }
        }
        Err(error) => {
            context
                .trace
                .push(NativeIntegrationTrace::FinalDerivativeVerified {
                    accepted: false,
                    failure: Some(error.clone()),
                });
            Err(error)
        }
    };
    NativeIntegrationExecution { outcome, trace }
}

pub(super) struct ResolverContext<'a> {
    pub(super) variable: &'a Symbol,
    pub(super) limits: IntegrationReductionLimits,
    pub(super) remaining_work: usize,
    pub(super) active_integrands: HashSet<Expr>,
    pub(super) trace: &'a mut Vec<NativeIntegrationTrace>,
}

impl ResolverContext<'_> {
    fn check_limits(&self) -> IntegrationReductionLimits {
        let mut limits = self.limits;
        limits.max_work = self.remaining_work;
        limits
    }

    fn consume_check_work(&mut self, work: usize) -> Result<(), NativeIntegrationFailure> {
        if work > self.remaining_work {
            return Err(NativeIntegrationFailure::ReductionCheck(
                ReductionCheckError::ResourceExhausted(IntegrationReductionResource::Work),
            ));
        }
        self.remaining_work -= work;
        Ok(())
    }

    fn consume_work(&mut self) -> Result<(), NativeIntegrationFailure> {
        if self.remaining_work == 0 {
            return Err(NativeIntegrationFailure::ReductionCheck(
                ReductionCheckError::ResourceExhausted(IntegrationReductionResource::Work),
            ));
        }
        self.remaining_work -= 1;
        Ok(())
    }
}

pub(super) fn resolve_inner(
    mut checked: CheckedReduction,
    depth: usize,
    context: &mut ResolverContext<'_>,
) -> Result<CheckedReduction, NativeIntegrationFailure> {
    if depth > context.limits.max_recursion_depth {
        return Err(NativeIntegrationFailure::RecursionDepthExceeded);
    }
    context.consume_work()?;
    let residual_index = 0;
    while residual_index < checked.residuals.len() {
        context.consume_work()?;
        let residual = checked.residuals[residual_index].clone();
        if residual.coefficient.is_zero() {
            let mut residuals = checked.residuals.clone();
            residuals.remove(residual_index);
            let remaining_limits = context.check_limits();
            checked = check_reduction_with_limits(
                &checked.source,
                ReductionCandidate::new(
                    checked.explicit_contribution.clone(),
                    residuals,
                    checked.validity_conditions.clone(),
                ),
                context.variable,
                remaining_limits,
            )?;
            context.consume_check_work(checked.evidence.work_used)?;
            continue;
        }
        let remaining_limits = context.check_limits();
        let rational_function = bounded_rational_function(&residual.integrand, remaining_limits)?;
        let rational_child = rational_function.as_ref().map(|function| {
            integrate_rational_with_limits(
                function,
                context.variable,
                context.limits.rational_integration,
            )
        });
        let (child, method) = match rational_child {
            Some(Ok(integral)) => {
                let function =
                    rational_function.expect("the bounded rational conversion succeeded");
                integral.verify_derivative(&function)?;
                let explicit = integral.to_expr().map_err(IntegrationError::from)?;
                let remaining_limits = context.check_limits();
                let candidate = candidate_with_inferred_conditions(
                    &residual.integrand,
                    explicit,
                    Vec::new(),
                    context.variable,
                    remaining_limits,
                )?;
                let child = check_reduction_with_limits(
                    &residual.integrand,
                    candidate,
                    context.variable,
                    remaining_limits,
                )?;
                context.consume_check_work(child.evidence.work_used)?;
                (child, ResidualResolutionMethod::RationalBackend)
            }
            Some(Err(error)) if backend_error_is_resource(&error) => {
                return Err(NativeIntegrationFailure::RationalIntegration(error));
            }
            Some(Err(_)) | None => {
                let already_active = context.active_integrands.contains(&residual.integrand);
                let remaining_limits = context.check_limits();
                // RationalBackendResidual is a deferral candidate: it leaves the
                // entire integrand as its residual. If that residual is already
                // on the active path, do not select the same no-op candidate
                // again; give later strategies a chance to make progress.
                let selection = select_strategy(
                    &residual.integrand,
                    context.variable,
                    remaining_limits,
                    !already_active,
                )?;
                let Some((strategy, candidate)) = selection else {
                    return Err(if already_active && depth > 0 {
                        NativeIntegrationFailure::CycleDetected
                    } else {
                        NativeIntegrationFailure::UnresolvedResidual
                    });
                };
                context
                    .trace
                    .push(NativeIntegrationTrace::StrategySelected {
                        strategy,
                        integrand: residual.integrand.clone(),
                    });
                context
                    .trace
                    .push(NativeIntegrationTrace::CandidateGenerated {
                        integrand: residual.integrand.clone(),
                        candidate: candidate.clone(),
                    });
                let child = match check_reduction_with_limits(
                    &residual.integrand,
                    candidate,
                    context.variable,
                    remaining_limits,
                ) {
                    Ok(child) => {
                        context.consume_check_work(child.evidence.work_used)?;
                        context
                            .trace
                            .push(NativeIntegrationTrace::ReductionChecked {
                                accepted: true,
                                failure: None,
                            });
                        child
                    }
                    Err(error) => {
                        context
                            .trace
                            .push(NativeIntegrationTrace::ReductionChecked {
                                accepted: false,
                                failure: Some(error.clone()),
                            });
                        return Err(NativeIntegrationFailure::ReductionCheck(error));
                    }
                };
                if already_active
                    && child
                        .residuals
                        .iter()
                        .any(|child_residual| child_residual.integrand == residual.integrand)
                {
                    return Err(NativeIntegrationFailure::UnresolvedResidual);
                }
                let inserted = context.active_integrands.insert(residual.integrand.clone());
                let result = resolve_inner(child, depth + 1, context);
                if inserted {
                    context.active_integrands.remove(&residual.integrand);
                }
                let _ = strategy;
                (result?, ResidualResolutionMethod::RecursiveNativeReduction)
            }
        };
        context
            .trace
            .push(NativeIntegrationTrace::ResidualResolved {
                integrand: residual.integrand.clone(),
                method,
            });
        let remaining_limits = context.check_limits();
        checked = replace_residual_with_reduction(
            &checked,
            residual_index,
            &child,
            context.variable,
            remaining_limits,
        )?;
        context.consume_check_work(checked.evidence.work_used)?;
        context
            .trace
            .push(NativeIntegrationTrace::ReductionsComposed {
                explicit_contribution: checked.explicit_contribution.clone(),
                remaining_residuals: checked.residuals.len(),
            });
    }
    Ok(checked)
}

fn certify_completed(
    source: &Expr,
    checked: CheckedReduction,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<CertifiedAntiderivative, NativeIntegrationFailure> {
    if !checked.residuals.is_empty() {
        return Err(NativeIntegrationFailure::IncompleteReduction);
    }
    let final_checked = check_reduction_with_limits(
        source,
        ReductionCandidate::new(
            checked.explicit_contribution,
            Vec::new(),
            checked.validity_conditions,
        ),
        variable,
        limits,
    )
    .map_err(NativeIntegrationFailure::ReductionCheck)?;
    let expression = final_checked
        .explicit_contribution
        .with_conditions(final_checked.validity_conditions.iter().cloned());
    Ok(CertifiedAntiderivative {
        expression,
        validity_conditions: final_checked.validity_conditions,
        evidence: final_checked.evidence,
    })
}
