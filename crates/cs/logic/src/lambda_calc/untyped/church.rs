//! Church encodings and recognition up to alpha equivalence.

use crate::{Budget, LogicError, LogicLimits};

use super::syntax::{LambdaNode, LambdaTerm};

/// Encodes a boolean as a function selecting one of two arguments.
///
/// # Errors
/// Returns a limit error if the encoding exceeds the supplied limits.
pub fn church_bool(value: bool, limits: &LogicLimits) -> Result<LambdaTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    let body = LambdaTerm::var(if value { "t" } else { "f" });
    let inner = LambdaTerm::abstract_with("f", body, budget)?;
    LambdaTerm::abstract_with("t", inner, budget)
}

/// Encodes `n` as `λf. λx. fⁿ x`.
///
/// # Errors
/// Returns a limit error if the encoding exceeds the supplied limits.
pub fn church_numeral(n: usize, limits: &LogicLimits) -> Result<LambdaTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    let nodes = n
        .checked_mul(2)
        .and_then(|nodes| nodes.checked_add(3))
        .ok_or(LogicError::LimitExceeded("structure size"))?;
    budget.nodes(nodes)?;
    budget.depth(n + 3)?;
    let f = LambdaTerm::var("f");
    let mut body = LambdaTerm::var("x");
    for _ in 0..n {
        body = LambdaTerm::apply_with(f.clone(), body, budget)?;
    }
    let inner = LambdaTerm::abstract_with("x", body, budget)?;
    LambdaTerm::abstract_with("f", inner, budget)
}

/// Recognizes the Church true or false term modulo binder renaming. Does not
/// attempt reduction; pass a beta-normal form to recognize a computed result.
///
/// # Errors
/// Returns a limit error if the term exceeds the supplied limits.
pub fn as_church_bool(term: &LambdaTerm, limits: &LogicLimits) -> Result<Option<bool>, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    budget.tick()?;
    if let Some((outer, inner, body)) = two_binders(term)
        && let LambdaNode::Var(name) = body.node()
    {
        if name.as_ref() == inner {
            return Ok(Some(false));
        }
        if name.as_ref() == outer {
            return Ok(Some(true));
        }
    }
    Ok(None)
}

/// Recognizes `λf. λx. fⁿ x` modulo binder renaming, without reduction.
/// Use beta-only normalization before decoding a computed numeral: eta
/// contracts the usual Church encoding of one.
///
/// # Errors
/// Returns a limit error if the term or traversal exceeds the supplied limits.
pub fn as_church_numeral(
    term: &LambdaTerm,
    limits: &LogicLimits,
) -> Result<Option<usize>, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    budget.tick()?;
    let Some((f, x, mut body)) = two_binders(term) else {
        return Ok(None);
    };
    let mut n = 0;
    loop {
        budget.tick()?;
        match body.node() {
            LambdaNode::Var(name) if name.as_ref() == x => return Ok(Some(n)),
            LambdaNode::App(function, argument)
                if f != x
                    && matches!(function.node(), LambdaNode::Var(name) if name.as_ref() == f) =>
            {
                n += 1;
                body = argument;
            }
            _ => return Ok(None),
        }
    }
}

fn two_binders(term: &LambdaTerm) -> Option<(&str, &str, &LambdaTerm)> {
    if let LambdaNode::Abs(outer, body) = term.node()
        && let LambdaNode::Abs(inner, body) = body.node()
    {
        Some((outer, inner, body))
    } else {
        None
    }
}
