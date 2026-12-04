//! Bracket abstraction, interpretation, and reduction of open SKI expressions.

use crate::{Budget, LogicError, LogicLimits};

use super::syntax::{LambdaNode, LambdaTerm, SkiNode, SkiTerm};

/// Eliminates an abstraction of `variable` over any open SKI expression.
/// Application of the result to `X` has the effect of replacing `variable`
/// by `X` in the input expression.
///
/// # Errors
/// Returns a limit error if the input, computation, or result exceeds the supplied limits.
pub fn bracket_abstract(
    variable: &str,
    term: &SkiTerm,
    limits: &LogicLimits,
) -> Result<SkiTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    abstract_variable(variable, term, budget)
}

/// Translates an arbitrary lambda term by eliminating its abstractions from
/// the innermost binder outward. Free variables retain their names.
///
/// # Errors
/// Returns a limit error if an intermediate expression or the computation exceeds the supplied limits.
pub fn to_ski(term: &LambdaTerm, limits: &LogicLimits) -> Result<SkiTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    to_ski_with(term, budget)
}

/// Interprets an SKI expression in the lambda calculus, expanding combinators
/// to their standard closed lambda definitions.
///
/// # Errors
/// Returns a limit error if an intermediate expression or the computation exceeds the supplied limits.
pub fn from_ski(term: &SkiTerm, limits: &LogicLimits) -> Result<LambdaTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    from_ski_with(term, budget)
}

/// Contracts the leftmost-outermost SKI redex, or returns `None` when none exists.
///
/// # Errors
/// Returns a limit error if the term or contraction exceeds the supplied limits.
pub fn reduce_ski_once(
    term: &SkiTerm,
    limits: &LogicLimits,
) -> Result<Option<SkiTerm>, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    step(term, budget)
}

/// Performs leftmost-outermost SKI contraction until no redex remains.
///
/// # Errors
/// Returns a limit error if evaluation exceeds the supplied limits, including on divergence.
pub fn normalize_ski(term: &SkiTerm, limits: &LogicLimits) -> Result<SkiTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    let mut current = term.clone();
    while let Some(next) = step(&current, budget)? {
        current = next;
    }
    Ok(current)
}

fn abstract_variable(
    variable: &str,
    term: &SkiTerm,
    budget: &mut Budget,
) -> Result<SkiTerm, LogicError> {
    budget.tick()?;
    if matches!(term.node(), SkiNode::Var(name) if name.as_ref() == variable) {
        return Ok(SkiTerm::i());
    }
    if !occurs(variable, term, budget)? {
        return SkiTerm::apply_with(SkiTerm::k(), term.clone(), budget);
    }
    let SkiNode::App(function, argument) = term.node() else {
        unreachable!("only applications may contain a variable without being that variable");
    };
    let left = abstract_variable(variable, function, budget)?;
    let right = abstract_variable(variable, argument, budget)?;
    let head = SkiTerm::apply_with(SkiTerm::s(), left, budget)?;
    SkiTerm::apply_with(head, right, budget)
}

fn occurs(variable: &str, term: &SkiTerm, budget: &mut Budget) -> Result<bool, LogicError> {
    budget.tick()?;
    match term.node() {
        SkiNode::Var(name) => Ok(name.as_ref() == variable),
        SkiNode::App(function, argument) => {
            Ok(occurs(variable, function, budget)? || occurs(variable, argument, budget)?)
        }
        SkiNode::S | SkiNode::K | SkiNode::I => Ok(false),
    }
}

fn to_ski_with(term: &LambdaTerm, budget: &mut Budget) -> Result<SkiTerm, LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::Var(name) => Ok(SkiTerm::var(name.clone())),
        LambdaNode::Abs(parameter, body) => {
            let body = to_ski_with(body, budget)?;
            abstract_variable(parameter, &body, budget)
        }
        LambdaNode::App(function, argument) => {
            let function = to_ski_with(function, budget)?;
            let argument = to_ski_with(argument, budget)?;
            SkiTerm::apply_with(function, argument, budget)
        }
    }
}

fn from_ski_with(term: &SkiTerm, budget: &mut Budget) -> Result<LambdaTerm, LogicError> {
    budget.tick()?;
    match term.node() {
        SkiNode::Var(name) => Ok(LambdaTerm::var(name.clone())),
        SkiNode::I => LambdaTerm::abstract_with("x", LambdaTerm::var("x"), budget),
        SkiNode::K => {
            let body = LambdaTerm::abstract_with("y", LambdaTerm::var("x"), budget)?;
            LambdaTerm::abstract_with("x", body, budget)
        }
        SkiNode::S => {
            let z = LambdaTerm::var("z");
            let left = LambdaTerm::apply_with(LambdaTerm::var("x"), z.clone(), budget)?;
            let right = LambdaTerm::apply_with(LambdaTerm::var("y"), z, budget)?;
            let body = LambdaTerm::apply_with(left, right, budget)?;
            let body = LambdaTerm::abstract_with("z", body, budget)?;
            let body = LambdaTerm::abstract_with("y", body, budget)?;
            LambdaTerm::abstract_with("x", body, budget)
        }
        SkiNode::App(function, argument) => {
            let function = from_ski_with(function, budget)?;
            let argument = from_ski_with(argument, budget)?;
            LambdaTerm::apply_with(function, argument, budget)
        }
    }
}

fn step(term: &SkiTerm, budget: &mut Budget) -> Result<Option<SkiTerm>, LogicError> {
    budget.tick()?;
    let SkiNode::App(function, argument) = term.node() else {
        return Ok(None);
    };
    match function.node() {
        SkiNode::I => return Ok(Some(argument.clone())),
        SkiNode::App(head, second) => match head.node() {
            SkiNode::K => return Ok(Some(second.clone())),
            SkiNode::App(s, first) if matches!(s.node(), SkiNode::S) => {
                let left = SkiTerm::apply_with(first.clone(), argument.clone(), budget)?;
                let right = SkiTerm::apply_with(second.clone(), argument.clone(), budget)?;
                return Ok(Some(SkiTerm::apply_with(left, right, budget)?));
            }
            _ => {}
        },
        _ => {}
    }
    if let Some(function) = step(function, budget)? {
        return Ok(Some(SkiTerm::apply_with(
            function,
            argument.clone(),
            budget,
        )?));
    }
    if let Some(argument) = step(argument, budget)? {
        return Ok(Some(SkiTerm::apply_with(
            function.clone(),
            argument,
            budget,
        )?));
    }
    Ok(None)
}
