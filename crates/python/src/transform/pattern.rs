//! Kernel-facing matching, replacement, and repetition helpers.

use std::collections::BTreeSet;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs::pattern::{LocatedMatch, MatchOptions, PatternCondition, find_all_matches};
use symrs::replacement::{
    RewriteRuleSpec, replace_iter as kernel_replace_iter,
    replace_multiple as kernel_replace_multiple,
};
use symrs::{Expr, SymbolRegistry};

use crate::support::symrs_error;

use super::replace::{contains_sequence_wildcard, lower_pattern};

/// Upper bound for a `repeat=True` rewrite to reach a fixed point.
const MAX_REPEAT_PASSES: usize = 1024;

/// Builds traversal options shared by matching and replacement.
pub(crate) fn options(
    min_level: usize,
    max_level: Option<usize>,
    non_greedy: BTreeSet<String>,
) -> PyResult<MatchOptions> {
    if max_level.is_some_and(|max| max < min_level) {
        return Err(PyValueError::new_err(
            "max_level must be greater than or equal to min_level",
        ));
    }
    Ok(MatchOptions {
        min_level,
        max_level,
        non_greedy,
        ..MatchOptions::default()
    })
}

/// Collects every distinct match in root-first occurrence order.
pub(crate) fn matches(
    expression: &Expr,
    pattern: &Expr,
    options: &MatchOptions,
    condition: Option<&PatternCondition>,
) -> PyResult<Vec<LocatedMatch>> {
    find_all_matches(
        &lower_pattern(pattern),
        expression,
        &SymbolRegistry::default(),
        options,
        condition,
    )
    .map_err(symrs_error)
}

/// Lowers a pattern/replacement pair into one rewrite rule.
pub(crate) fn replacement_rule(
    pattern: &Expr,
    replacement: &Expr,
    condition: Option<&PatternCondition>,
) -> RewriteRuleSpec {
    let rule = RewriteRuleSpec::new(lower_pattern(pattern), lower_pattern(replacement));
    match condition {
        Some(condition) => rule.with_condition(condition.clone()),
        None => rule,
    }
}

/// Replaces all accepted occurrences, optionally repeating to a fixed point.
pub(crate) fn replace_all(
    expression: &Expr,
    pattern: &Expr,
    replacement: &Expr,
    condition: Option<&PatternCondition>,
    options: &MatchOptions,
    repeat: bool,
) -> PyResult<Expr> {
    if condition.is_none()
        && *options == MatchOptions::default()
        && !contains_sequence_wildcard(pattern)
    {
        return repeated(expression, repeat, |current| {
            super::replace::replace(current, pattern, replacement)
        });
    }
    let rule = replacement_rule(pattern, replacement, condition);
    repeated(expression, repeat, |current| {
        symrs::replacement::replace_all(current, &rule, &SymbolRegistry::default(), options)
            .map_err(symrs_error)
    })
}

/// Yields one expression per distinct single-site replacement.
pub(crate) fn replace_iter(
    expression: &Expr,
    pattern: &Expr,
    replacement: &Expr,
    condition: Option<&PatternCondition>,
    options: &MatchOptions,
) -> PyResult<Vec<Expr>> {
    let rule = replacement_rule(pattern, replacement, condition);
    kernel_replace_iter(expression, &rule, &SymbolRegistry::default(), options)
        .map(|result| result.map_err(symrs_error))
        .collect()
}

/// Applies simultaneous multi-rule replacement, optionally to a fixed point.
pub(crate) fn replace_multiple(
    expression: &Expr,
    pairs: &[(Expr, Expr)],
    options: &MatchOptions,
    repeat: bool,
) -> PyResult<Expr> {
    let rules = pairs
        .iter()
        .map(|(pattern, replacement)| replacement_rule(pattern, replacement, None))
        .collect::<Vec<_>>();
    repeated(expression, repeat, |current| {
        kernel_replace_multiple(current, &rules, &SymbolRegistry::default(), options)
            .map_err(symrs_error)
    })
}

fn repeated(
    expression: &Expr,
    repeat: bool,
    mut step: impl FnMut(&Expr) -> PyResult<Expr>,
) -> PyResult<Expr> {
    let mut current = expression.clone();
    let mut passes = 0;
    loop {
        let next = step(&current)?;
        if !repeat || next == current {
            return Ok(next);
        }
        current = next;
        passes += 1;
        if passes > MAX_REPEAT_PASSES {
            return Err(PyRuntimeError::new_err(
                "replacement did not converge within 1024 passes",
            ));
        }
    }
}
