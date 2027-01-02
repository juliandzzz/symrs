//! Substitution and wildcard pattern replacement.

use std::collections::HashMap;

use pyo3::prelude::*;
use symrs::pattern::{AttributeMap, ExprHead, HeadAttributes, MatchLimits, match_pattern};
use symrs::replacement::RewriteRuleSpec;
use symrs::rewrite::rewrite_bottom_up;
use symrs::{AlgebraicRewrite, Bindings, Expr, ExprView, Pattern, RewriteRule, substitute};

use crate::support::symrs_error;

/// A symbol whose name ends with `_` is a capture wildcard.
pub(crate) fn is_wildcard(name: &str) -> bool {
    name.len() > 1 && name.ends_with('_')
}

fn trailing_underscores(name: &str) -> usize {
    name.chars()
        .rev()
        .take_while(|character| *character == '_')
        .count()
}

pub(crate) fn contains_wildcard(expression: &Expr) -> bool {
    expression
        .free_symbols_iter()
        .any(|symbol| is_wildcard(symbol.name()))
}

/// Returns true when the expression contains a `x__` or `x___` sequence wildcard.
pub(crate) fn contains_sequence_wildcard(expression: &Expr) -> bool {
    expression
        .free_symbols_iter()
        .any(|symbol| is_wildcard(symbol.name()) && trailing_underscores(symbol.name()) > 1)
}

/// Lowers a concrete expression with trailing-underscore wildcards to a pattern.
pub(crate) fn lower_pattern(expression: &Expr) -> Pattern {
    lower_in(expression, OptContext::Top)
}

#[derive(Clone, Copy)]
enum OptContext {
    Top,
    Additive,
    Multiplicative,
    Power,
    FunctionArgument,
}

fn opt_payload(expression: &Expr) -> Option<&Expr> {
    match expression.view() {
        ExprView::Function { function, args } if function.name() == "opt" && args.len() == 1 => {
            args.first()
        }
        _ => None,
    }
}

fn optional(pattern: Pattern, default: i64) -> Pattern {
    Pattern::Optional {
        pattern: Box::new(pattern),
        default: Expr::integer(default),
    }
}

fn lower_in(expression: &Expr, context: OptContext) -> Pattern {
    if let Some(payload) = opt_payload(expression) {
        let inner = lower_in(payload, OptContext::Top);
        return match context {
            OptContext::Additive => optional(inner, 0),
            OptContext::Multiplicative
            | OptContext::Power
            | OptContext::Top
            | OptContext::FunctionArgument => optional(inner, 1),
        };
    }
    match expression.view() {
        ExprView::Symbol(symbol) if is_wildcard(symbol.name()) => {
            let name = symbol.name();
            match trailing_underscores(name) {
                0 | 1 => Pattern::Capture {
                    name: name.to_owned(),
                    pattern: Box::new(Pattern::Blank { head: None }),
                },
                2 => Pattern::SeqOne(name.to_owned()),
                _ => Pattern::SeqZero(name.to_owned()),
            }
        }
        ExprView::Add(terms) => Pattern::Node {
            head: ExprHead::Add,
            args: terms
                .iter()
                .map(|term| lower_in(term, OptContext::Additive))
                .collect(),
        },
        ExprView::Mul(factors) => Pattern::Node {
            head: ExprHead::Mul,
            args: factors
                .iter()
                .map(|factor| lower_in(factor, OptContext::Multiplicative))
                .collect(),
        },
        ExprView::Pow { base, exponent } => Pattern::Node {
            head: ExprHead::Power,
            args: vec![
                lower_in(base, OptContext::Top),
                Pattern::Literal(Expr::integer(exponent.clone())),
            ],
        },
        ExprView::RationalPow { base, exponent } => Pattern::Node {
            head: ExprHead::Power,
            args: vec![
                lower_in(base, OptContext::Top),
                Pattern::Literal(Expr::from_normalized_rational(exponent.clone())),
            ],
        },
        ExprView::Function { function, args } => Pattern::Node {
            head: ExprHead::Function(function.name().to_owned()),
            args: if function.name() == "real_power" && args.len() == 2 {
                vec![
                    lower_in(&args[0], OptContext::Top),
                    lower_in(&args[1], OptContext::Power),
                ]
            } else {
                args.iter()
                    .map(|argument| lower_in(argument, OptContext::FunctionArgument))
                    .collect()
            },
        },
        _ => Pattern::Literal(expression.clone()),
    }
}

fn attributes() -> AttributeMap {
    let mut attributes = AttributeMap::new();
    for head in [ExprHead::Add, ExprHead::Mul] {
        attributes.insert(
            head,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        );
    }
    attributes.insert(
        ExprHead::Power,
        HeadAttributes {
            associative: false,
            commutative: false,
            implicit_suffix: vec![Expr::integer(1)],
        },
    );
    attributes
}

struct ReplaceRule {
    pattern: Pattern,
    replacement: Expr,
    attributes: AttributeMap,
}

impl RewriteRule for ReplaceRule {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let outcome = match_pattern(
            &self.pattern,
            expression,
            &self.attributes,
            MatchLimits::default(),
        )
        .ok()?;
        if !outcome.matched {
            return None;
        }
        substitute(&self.replacement, &binding_map(&outcome.bindings)).ok()
    }
}

fn binding_map(bindings: &Bindings) -> HashMap<Expr, Expr> {
    bindings
        .iter()
        .map(|(name, value)| (Expr::symbol(name), value.clone()))
        .collect()
}

/// Replaces every match of `pattern`, using wildcard captures when present.
pub(crate) fn replace(expression: &Expr, pattern: &Expr, replacement: &Expr) -> PyResult<Expr> {
    if !contains_wildcard(pattern) {
        return substitute(
            expression,
            &HashMap::from([(pattern.clone(), replacement.clone())]),
        )
        .map_err(symrs_error);
    }
    let rule = ReplaceRule {
        pattern: lower_pattern(pattern),
        replacement: replacement.clone(),
        attributes: attributes(),
    };
    if expression.domain_conditions().is_empty() {
        AlgebraicRewrite
            .rewrite(expression, &rule)
            .map_err(symrs_error)
    } else {
        rewrite_bottom_up(expression, &rule).map_err(symrs_error)
    }
}

/// Lowers raw `(pattern, replacement)` pairs into rewrite rules.
pub(crate) fn replacement_rules(pairs: &[(Expr, Expr)]) -> Vec<RewriteRuleSpec> {
    pairs
        .iter()
        .map(|(pattern, replacement)| {
            RewriteRuleSpec::new(lower_pattern(pattern), lower_pattern(replacement))
        })
        .collect()
}
