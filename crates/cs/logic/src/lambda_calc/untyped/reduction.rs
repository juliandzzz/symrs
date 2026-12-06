//! Contextual beta and eta contraction and deterministic reduction strategies.

use std::ops::ControlFlow;

use crate::{Budget, LogicError, LogicLimits};

use super::binding::{occurs_free, substitute_with};
use super::syntax::{LambdaNode, LambdaTerm};

/// Which contextual rules are available.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LambdaRules {
    Beta,
    BetaEta,
}

/// Which redex to contract when more than one is present.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LambdaStrategy {
    /// Leftmost-outermost reduction, including within abstractions.
    NormalOrder,
    /// Weak, left-to-right evaluation with variables and abstractions as values.
    /// Eta only contracts a selected value `λx. V x` to a value `V`.
    CallByValue,
}

/// The contracted rule of a reduction step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LambdaRule {
    Beta,
    Eta,
}

/// One edge in a path to a redex, read from the root of the source term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LambdaBranch {
    Body,
    Function,
    Argument,
}

/// The result and location of one exact contraction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LambdaStep {
    pub rule: LambdaRule,
    pub position: Vec<LambdaBranch>,
    pub result: LambdaTerm,
}

/// Contracts one redex, or returns `None` when the selected strategy is stuck
/// or has finished.
///
/// # Errors
/// Returns a limit error if the term or contraction exceeds the supplied limits.
pub fn reduce_once(
    term: &LambdaTerm,
    strategy: LambdaStrategy,
    rules: LambdaRules,
    limits: &LogicLimits,
) -> Result<Option<LambdaStep>, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    step(term, strategy, rules, budget)
}

/// Reduces until the strategy stops. A weak call-by-value result need not be
/// a full normal form, and on an open term it may not be a value.
///
/// # Errors
/// Returns a limit error if evaluation exceeds the supplied limits, including on divergence.
pub fn normalize(
    term: &LambdaTerm,
    strategy: LambdaStrategy,
    rules: LambdaRules,
    limits: &LogicLimits,
) -> Result<LambdaTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    let mut current = term.clone();
    while let Some(next) = step(&current, strategy, rules, budget)? {
        current = next.result;
    }
    Ok(current)
}

/// Returns every contraction up to a strategy terminal term. The supplied
/// term is the source of the first step, not a trace entry.
///
/// # Errors
/// Returns a limit error if evaluation or the trace exceeds the supplied limits.
pub fn reduce_trace(
    term: &LambdaTerm,
    strategy: LambdaStrategy,
    rules: LambdaRules,
    limits: &LogicLimits,
) -> Result<Vec<LambdaStep>, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    let mut trace: Vec<LambdaStep> = Vec::new();
    while let Some(next) = step(
        trace.last().map_or(term, |previous| &previous.result),
        strategy,
        rules,
        budget,
    )? {
        budget.nodes(trace.len().saturating_add(1))?;
        trace.push(next);
    }
    Ok(trace)
}

pub(super) fn visit_redexes<T>(
    term: &LambdaTerm,
    rules: LambdaRules,
    path: &mut Vec<LambdaBranch>,
    budget: &mut Budget,
    visit: &mut impl FnMut(
        LambdaRule,
        &[LambdaBranch],
        &mut Budget,
    ) -> Result<ControlFlow<T>, LogicError>,
) -> Result<ControlFlow<T>, LogicError> {
    budget.tick()?;
    let root = match term.node() {
        LambdaNode::App(function, _) if matches!(function.node(), LambdaNode::Abs(..)) => {
            Some(LambdaRule::Beta)
        }
        _ if eta_redex(term, rules, LambdaStrategy::NormalOrder, budget)? => Some(LambdaRule::Eta),
        _ => None,
    };
    if let Some(rule) = root
        && let ControlFlow::Break(value) = visit(rule, path, budget)?
    {
        return Ok(ControlFlow::Break(value));
    }
    let mut descend = |branch, child| {
        path.push(branch);
        let result = visit_redexes(child, rules, path, budget, visit);
        path.pop();
        result
    };
    match term.node() {
        LambdaNode::Var(_) => Ok(ControlFlow::Continue(())),
        LambdaNode::Abs(_, body) => descend(LambdaBranch::Body, body),
        LambdaNode::App(function, argument) => match descend(LambdaBranch::Function, function)? {
            ControlFlow::Continue(()) => descend(LambdaBranch::Argument, argument),
            stop => Ok(stop),
        },
    }
}

pub(super) fn contraction(
    term: &LambdaTerm,
    rule: LambdaRule,
    position: &[LambdaBranch],
    budget: &mut Budget,
) -> Result<LambdaStep, LogicError> {
    budget.charge(position.len())?;
    let result = contract_at(term, rule, position, budget)?;
    Ok(LambdaStep {
        rule,
        position: position.to_vec(),
        result,
    })
}

fn step(
    term: &LambdaTerm,
    strategy: LambdaStrategy,
    rules: LambdaRules,
    budget: &mut Budget,
) -> Result<Option<LambdaStep>, LogicError> {
    let mut path = Vec::new();
    match strategy {
        LambdaStrategy::NormalOrder => {
            let result = visit_redexes(
                term,
                rules,
                &mut path,
                budget,
                &mut |rule, position, budget| {
                    Ok(ControlFlow::Break(contraction(
                        term, rule, position, budget,
                    )?))
                },
            )?;
            Ok(result.break_value())
        }
        LambdaStrategy::CallByValue => match cbv_redex(term, rules, &mut path, budget)? {
            Some(rule) => Ok(Some(contraction(term, rule, &path, budget)?)),
            None => Ok(None),
        },
    }
}

fn cbv_redex(
    term: &LambdaTerm,
    rules: LambdaRules,
    path: &mut Vec<LambdaBranch>,
    budget: &mut Budget,
) -> Result<Option<LambdaRule>, LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::App(function, argument) => {
            if !is_value(function) {
                path.push(LambdaBranch::Function);
                cbv_redex(function, rules, path, budget)
            } else if !is_value(argument) {
                path.push(LambdaBranch::Argument);
                cbv_redex(argument, rules, path, budget)
            } else {
                Ok(matches!(function.node(), LambdaNode::Abs(..)).then_some(LambdaRule::Beta))
            }
        }
        _ => {
            Ok(eta_redex(term, rules, LambdaStrategy::CallByValue, budget)?
                .then_some(LambdaRule::Eta))
        }
    }
}

fn eta_redex(
    term: &LambdaTerm,
    rules: LambdaRules,
    strategy: LambdaStrategy,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    if rules == LambdaRules::BetaEta
        && let LambdaNode::Abs(parameter, body) = term.node()
        && let LambdaNode::App(function, argument) = body.node()
        && matches!(argument.node(), LambdaNode::Var(name) if name == parameter)
        && (strategy == LambdaStrategy::NormalOrder || is_value(function))
    {
        return Ok(!occurs_free(function, parameter, budget)?);
    }
    Ok(false)
}

fn is_value(term: &LambdaTerm) -> bool {
    matches!(term.node(), LambdaNode::Var(_) | LambdaNode::Abs(..))
}

fn contract_at(
    term: &LambdaTerm,
    rule: LambdaRule,
    position: &[LambdaBranch],
    budget: &mut Budget,
) -> Result<LambdaTerm, LogicError> {
    budget.tick()?;
    match (position.split_first(), term.node()) {
        (Some((LambdaBranch::Body, rest)), LambdaNode::Abs(parameter, body)) => {
            let next_body = contract_at(body, rule, rest, budget)?;
            LambdaTerm::abstract_with(parameter.clone(), next_body, budget)
        }
        (Some((LambdaBranch::Function, rest)), LambdaNode::App(function, argument)) => {
            let next_function = contract_at(function, rule, rest, budget)?;
            LambdaTerm::apply_with(next_function, argument.clone(), budget)
        }
        (Some((LambdaBranch::Argument, rest)), LambdaNode::App(function, argument)) => {
            let next_argument = contract_at(argument, rule, rest, budget)?;
            LambdaTerm::apply_with(function.clone(), next_argument, budget)
        }
        (None, node) => match (rule, node) {
            (LambdaRule::Beta, LambdaNode::App(function, argument))
                if let LambdaNode::Abs(parameter, body) = function.node() =>
            {
                substitute_with(body, parameter, argument, budget)
            }
            (LambdaRule::Eta, LambdaNode::Abs(_, body))
                if let LambdaNode::App(function, _) = body.node() =>
            {
                Ok(function.clone())
            }
            _ => unreachable!("selected rule requires a matching redex"),
        },
        _ => unreachable!("selected redex path must exist in the source term"),
    }
}
