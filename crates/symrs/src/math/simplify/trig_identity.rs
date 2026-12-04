//! Goal-directed exact identities for real trigonometric and hyperbolic expressions.
//!
//! This is a finite rewrite table, not a general trigonometric simplifier. The
//! selected goal determines one deterministic normal-form direction. Tangent
//! and cotangent nodes are annotated with their real pole exclusions.
#![allow(clippy::mutable_key_type)] // Expr hashing ignores its derived OnceLock cache.

use std::collections::{BTreeSet, HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use thiserror::Error;

use super::rewrite_bottom_up;
use crate::math::elementary_simplification::{exact_trig_value, trig_product_to_sum};
use crate::{DomainCondition, Expr, ExprError, ExprView};

/// Default maximum number of distinct expression and guard nodes per endpoint.
pub const DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT: usize = 4_096;
/// Default maximum number of local identity applications per call.
pub const DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT: usize = 256;

/// Selects the deterministic normal form used by a trigonometric identity pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TrigIdentityGoal {
    /// Reduce sin(x)^2 + cos(x)^2 and the listed real Pythagorean variants.
    PythagoreanReduction,
    /// Expand functions of sums using angle-addition formulas.
    AdditionExpansion,
    /// Expand functions of arguments with exact leading coefficient 2.
    DoubleAngleExpansion,
    /// Replace supported squares with half-angle/double-angle forms.
    PowerReduction,
}

/// Resource limits for a goal-directed trigonometric identity pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrigIdentityLimits {
    /// Maximum distinct expression and guard-value nodes in the input and output.
    pub max_expression_nodes: usize,
    /// Maximum local identities applied across the whole expression DAG.
    pub max_rewrites: usize,
}

impl Default for TrigIdentityLimits {
    fn default() -> Self {
        Self {
            max_expression_nodes: DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT,
            max_rewrites: DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT,
        }
    }
}

/// Resource whose configured limit prevented a complete identity pass.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum TrigIdentityResource {
    /// The input or an intermediate/final expression exceeded the node bound.
    #[error("expression-node")]
    ExpressionNodes,
    /// The next applicable identity would exceed the rewrite bound.
    #[error("rewrite")]
    Rewrites,
}

/// Failure to complete a trigonometric identity pass.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum TrigIdentityError {
    /// A configured resource bound was exceeded; no partial result is returned.
    #[error("trigonometric identity pass exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Resource whose bound was exceeded.
        resource: TrigIdentityResource,
        /// Configured maximum.
        limit: usize,
    },
    /// Rebuilding a valid source power failed unexpectedly at the Expr boundary.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// An internal bottom-up traversal invariant was violated.
    #[error("trigonometric identity traversal lost a child expression")]
    InternalTraversalInvariant,
}

/// Exact result of one goal-directed identity pass.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct TrigIdentityResult {
    /// Rewritten expression with source restrictions and pole guards retained.
    pub expression: Expr,
    /// Number of local identity applications.
    pub rewrites: usize,
    /// Number of distinct domain conditions added beyond the source root.
    pub added_domain_conditions: usize,
}

/// Selects a compact, exact form using trigonometric identities.
///
/// A fixed set of alternative forms competes against the input. The cost
/// favors fewer value nodes and fewer trigonometric evaluations; it does not
/// expand a product or angle unless the result is cheaper. Larger expressions
/// outside the identity engine’s node budget are left unchanged.
#[must_use]
pub fn trigsimp(expr: &Expr) -> Expr {
    if expr.node_count() > DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT {
        return expr.clone();
    }
    let (mut best_cost, has_trig) = trig_cost(expr);
    if !has_trig {
        return expr.clone();
    }
    let mut best = expr.clone();
    let mut consider = |candidate: Expr| {
        let value = compact_trig_form(&candidate);
        let (cost, _) = trig_cost(&value);
        if cost < best_cost {
            best_cost = cost;
            best = value;
        }
    };
    let normalized = rewrite_bottom_up(expr, |node| {
        let (head, arg) = unary_function(node)?;
        let canonical = canonical_trig_head(head)?;
        (canonical != head).then(|| function(canonical, arg.clone()))
    });
    consider(normalized.clone());
    for goal in [
        TrigIdentityGoal::DoubleAngleExpansion,
        TrigIdentityGoal::PowerReduction,
        TrigIdentityGoal::AdditionExpansion,
    ] {
        match trig_identity(&normalized, goal) {
            Ok(result) if result.rewrites != 0 => consider(result.expression),
            Ok(_)
            | Err(TrigIdentityError::ResourceLimit { .. } | TrigIdentityError::Expression(_)) => {}
            Err(TrigIdentityError::InternalTraversalInvariant) => {
                unreachable!("trigonometric traversal must visit every value child");
            }
        }
    }
    let product_form = rewrite_bottom_up(&normalized, |node| {
        if let ExprView::Mul(factors) = node.view() {
            trig_product_to_sum(factors)
        } else {
            None
        }
    });
    if product_form != normalized {
        consider(product_form);
    }
    if best != *expr {
        best.with_conditions(
            real_pole_guards(expr)
                .into_iter()
                .chain(real_pole_guards(&best)),
        )
    } else {
        best
    }
}

fn trig_cost(expression: &Expr) -> (usize, bool) {
    let mut nodes = HashSet::new();
    let mut trigonometric_nodes = 0usize;
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if nodes.insert(node) {
            trigonometric_nodes += usize::from(is_trig_atom(node));
            pending.extend(node.children());
        }
    }
    (
        nodes
            .len()
            .saturating_add(4usize.saturating_mul(trigonometric_nodes)),
        trigonometric_nodes != 0,
    )
}

fn is_trig_atom(expression: &Expr) -> bool {
    unary_function(expression).is_some_and(|(head, _)| canonical_trig_head(head).is_some())
}

fn canonical_trig_head(head: &str) -> Option<&'static str> {
    match head {
        "sin" | "Sin" => Some("sin"),
        "cos" | "Cos" => Some("cos"),
        "tan" | "Tan" => Some("tan"),
        "cot" | "Cot" => Some("cot"),
        "sinh" | "Sinh" => Some("sinh"),
        "cosh" | "Cosh" => Some("cosh"),
        "tanh" | "Tanh" => Some("tanh"),
        _ => None,
    }
}

fn compact_trig_form(expression: &Expr) -> Expr {
    rewrite_bottom_up(expression, |node| match node.view() {
        ExprView::Function {
            function,
            args: [argument],
        } => exact_trig_value(function.name(), argument).or_else(|| {
            if argument.is_zero() {
                match function.name() {
                    "sinh" | "tanh" => Some(Expr::integer(0)),
                    "cosh" => Some(Expr::integer(1)),
                    _ => None,
                }
            } else {
                None
            }
        }),
        ExprView::Mul([coefficient, sum]) if coefficient.as_rational().is_some() => {
            let ExprView::Add([first, second]) = sum.view() else {
                return None;
            };
            // Unpack a two-term harmonic identity so the surrounding sum can cancel.
            let harmonic = |term: &Expr| {
                term.as_rational().is_some() || is_trig_atom(&coefficient_and_base(term).1)
            };
            (harmonic(first) && harmonic(second)).then(|| {
                Expr::add(
                    [first, second].map(|term| Expr::mul([coefficient.clone(), term.clone()])),
                )
            })
        }
        ExprView::Add(_) => reduce_pythagorean_sum(node)
            .expect("Pythagorean identities construct only symbolic reciprocals")
            .map(|(value, _)| value),
        _ => None,
    })
}

/// Applies one deterministic trigonometric identity goal with default limits.
///
/// Value nodes are traversed bottom-up. Unknown functions, malformed function
/// arities, and unmatched forms are preserved unchanged. Real tan/cot atoms
/// receive explicit nonzero-cosine/nonzero-sine guards, respectively. The API
/// does not prove assumptions, discharge guards, or infer that symbols are real;
/// callers must supply expressions interpreted over the reals.
pub fn trig_identity(
    expression: &Expr,
    goal: TrigIdentityGoal,
) -> Result<TrigIdentityResult, TrigIdentityError> {
    trig_identity_with_limits(expression, goal, TrigIdentityLimits::default())
}

/// Applies one deterministic trigonometric identity goal with explicit limits.
///
/// The pass is transactional: a resource-limit error returns no partially
/// transformed expression. Domain-condition expressions are preserved as
/// requirements and are not themselves rewritten.
pub fn trig_identity_with_limits(
    expression: &Expr,
    goal: TrigIdentityGoal,
    limits: TrigIdentityLimits,
) -> Result<TrigIdentityResult, TrigIdentityError> {
    check_expression_nodes(expression, limits.max_expression_nodes)?;

    let mut memo = HashMap::<Expr, Expr>::new();
    let mut pending = vec![(expression.clone(), false)];
    let mut rewrites = 0usize;

    while let Some((node, expanded)) = pending.pop() {
        if memo.contains_key(&node) {
            continue;
        }
        if !expanded {
            pending.push((node.clone(), true));
            for child in node.children().iter().rev() {
                if !memo.contains_key(child) {
                    pending.push((child.clone(), false));
                }
            }
            continue;
        }

        let rebuilt = rebuild_node(&node, &memo)?;
        let rewritten = if let Some((candidate, count)) = rewrite_goal(&rebuilt, goal)? {
            let total = rewrites.saturating_add(count);
            if total > limits.max_rewrites {
                return Err(TrigIdentityError::ResourceLimit {
                    resource: TrigIdentityResource::Rewrites,
                    limit: limits.max_rewrites,
                });
            }
            check_expression_nodes(&candidate, limits.max_expression_nodes)?;
            rewrites = total;
            candidate
        } else {
            rebuilt
        };
        check_expression_nodes(&rewritten, limits.max_expression_nodes)?;
        memo.insert(node, rewritten);
    }

    let mut result = memo
        .get(expression)
        .cloned()
        .ok_or(TrigIdentityError::InternalTraversalInvariant)?;
    for condition in expression.domain_conditions() {
        result = result.with_domain_condition(condition.clone());
    }

    // Expr currently treats named functions as uninterpreted atoms. This Math
    // layer therefore makes real tan/cot pole exclusions explicit at its API.
    for condition in real_pole_guards(expression)
        .into_iter()
        .chain(real_pole_guards(&result))
    {
        result = result.with_domain_condition(condition);
    }
    check_expression_nodes(&result, limits.max_expression_nodes)?;

    let original_conditions = expression
        .domain_conditions()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    let added_domain_conditions = result
        .domain_conditions()
        .iter()
        .filter(|condition| !original_conditions.contains(*condition))
        .count();

    Ok(TrigIdentityResult {
        expression: result,
        rewrites,
        added_domain_conditions,
    })
}

fn check_expression_nodes(expression: &Expr, limit: usize) -> Result<(), TrigIdentityError> {
    if expression.node_count() > limit {
        return Err(TrigIdentityError::ResourceLimit {
            resource: TrigIdentityResource::ExpressionNodes,
            limit,
        });
    }
    Ok(())
}

fn rebuild_node(expression: &Expr, memo: &HashMap<Expr, Expr>) -> Result<Expr, TrigIdentityError> {
    let rebuilt = match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => expression.clone(),
        ExprView::Add(children) => Expr::add(
            children
                .iter()
                .map(|child| memo.get(child).cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or(TrigIdentityError::InternalTraversalInvariant)?,
        ),
        ExprView::Mul(children) => Expr::mul(
            children
                .iter()
                .map(|child| memo.get(child).cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or(TrigIdentityError::InternalTraversalInvariant)?,
        ),
        ExprView::Pow { base, exponent } => Expr::pow(
            memo.get(base)
                .cloned()
                .ok_or(TrigIdentityError::InternalTraversalInvariant)?,
            exponent.clone(),
        )?,
        ExprView::RationalPow { base, exponent } => Expr::pow_rational(
            memo.get(base)
                .cloned()
                .ok_or(TrigIdentityError::InternalTraversalInvariant)?,
            exponent.clone(),
        )?,
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter()
                .map(|child| memo.get(child).cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or(TrigIdentityError::InternalTraversalInvariant)?,
        ),
    };
    let mut rebuilt = rebuilt;
    for condition in expression.domain_conditions() {
        rebuilt = rebuilt.with_domain_condition(condition.clone());
    }
    Ok(rebuilt)
}

fn rewrite_goal(
    expression: &Expr,
    goal: TrigIdentityGoal,
) -> Result<Option<(Expr, usize)>, TrigIdentityError> {
    match goal {
        TrigIdentityGoal::PythagoreanReduction => reduce_pythagorean_sum(expression),
        TrigIdentityGoal::AdditionExpansion => {
            Ok(expand_addition(expression)?.map(|value| (value, 1)))
        }
        TrigIdentityGoal::DoubleAngleExpansion => {
            Ok(expand_double_angle(expression)?.map(|value| (value, 1)))
        }
        TrigIdentityGoal::PowerReduction => Ok(reduce_power(expression)?.map(|value| (value, 1))),
    }
}

fn unary_function(expression: &Expr) -> Option<(&str, &Expr)> {
    match expression.view() {
        ExprView::Function { function, args } if args.len() == 1 => {
            Some((function.name(), &args[0]))
        }
        _ => None,
    }
}

fn function(name: &str, argument: Expr) -> Expr {
    Expr::apply(name, [argument])
}

fn square(expression: Expr) -> Result<Expr, TrigIdentityError> {
    Ok(Expr::pow(expression, BigInt::from(2))?)
}

fn reciprocal(expression: Expr) -> Result<Expr, TrigIdentityError> {
    Ok(Expr::pow(expression, BigInt::from(-1))?)
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, TrigIdentityError> {
    Ok(Expr::mul([numerator, reciprocal(denominator)?]))
}

fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn expand_addition(expression: &Expr) -> Result<Option<Expr>, TrigIdentityError> {
    let Some((name, argument)) = unary_function(expression) else {
        return Ok(None);
    };
    let ExprView::Add(terms) = argument.view() else {
        return Ok(None);
    };
    if terms.len() < 2 {
        return Ok(None);
    }

    let (sine_name, cosine_name, hyperbolic) = match name {
        "sin" | "cos" | "tan" | "cot" => ("sin", "cos", false),
        "sinh" | "cosh" | "tanh" => ("sinh", "cosh", true),
        _ => return Ok(None),
    };
    let mut sine = function(sine_name, terms[0].clone());
    let mut cosine = function(cosine_name, terms[0].clone());
    for term in &terms[1..] {
        let term_sine = function(sine_name, term.clone());
        let term_cosine = function(cosine_name, term.clone());
        let next_sine = Expr::add([
            Expr::mul([sine.clone(), term_cosine.clone()]),
            Expr::mul([cosine.clone(), term_sine.clone()]),
        ]);
        let next_cosine = if hyperbolic {
            Expr::add([
                Expr::mul([cosine.clone(), term_cosine]),
                Expr::mul([sine.clone(), term_sine]),
            ])
        } else {
            Expr::add([
                Expr::mul([cosine.clone(), term_cosine]),
                Expr::mul([Expr::integer(-1), sine.clone(), term_sine]),
            ])
        };
        sine = next_sine;
        cosine = next_cosine;
    }

    let result = match name {
        "sin" | "sinh" => sine,
        "cos" | "cosh" => cosine,
        "tan" | "tanh" => quotient(sine, cosine)?,
        "cot" => quotient(cosine, sine)?,
        _ => return Ok(None),
    };
    Ok(Some(result))
}

fn half_angle(argument: &Expr) -> Option<Expr> {
    match argument.view() {
        ExprView::Rational(value) if value == &BigRational::from_integer(BigInt::from(2)) => {
            Some(Expr::integer(1))
        }
        ExprView::Mul(factors)
            if factors
                .first()
                .and_then(Expr::as_rational)
                .is_some_and(|coefficient| {
                    coefficient == &BigRational::from_integer(BigInt::from(2))
                }) =>
        {
            Some(Expr::mul(factors[1..].iter().cloned()))
        }
        _ => None,
    }
}

fn expand_double_angle(expression: &Expr) -> Result<Option<Expr>, TrigIdentityError> {
    let Some((name, argument)) = unary_function(expression) else {
        return Ok(None);
    };
    let Some(half) = half_angle(argument) else {
        return Ok(None);
    };

    let two = Expr::integer(2);
    let (sine_name, cosine_name) = match name {
        "sin" | "cos" | "tan" | "cot" => ("sin", "cos"),
        "sinh" | "cosh" | "tanh" => ("sinh", "cosh"),
        _ => return Ok(None),
    };
    let sine = function(sine_name, half.clone());
    let cosine = function(cosine_name, half);
    let sine_square = square(sine.clone())?;
    let cosine_square = square(cosine.clone())?;
    let sine_double = Expr::mul([two.clone(), sine, cosine]);
    let cosine_double = if sine_name == "sinh" {
        Expr::add([cosine_square, sine_square])
    } else {
        subtract(cosine_square, sine_square)
    };

    let result = match name {
        "sin" | "sinh" => sine_double,
        "cos" | "cosh" => cosine_double,
        "tan" => quotient(sine_double, cosine_double)?,
        "cot" => quotient(cosine_double, sine_double)?,
        "tanh" => quotient(sine_double, cosine_double)?,
        _ => return Ok(None),
    };
    Ok(Some(result))
}

fn reduce_power(expression: &Expr) -> Result<Option<Expr>, TrigIdentityError> {
    let ExprView::Pow { base, exponent } = expression.view() else {
        return Ok(None);
    };
    if exponent != &BigInt::from(2) {
        return Ok(None);
    }
    let Some((name, argument)) = unary_function(base) else {
        return Ok(None);
    };
    let doubled = Expr::mul([Expr::integer(2), argument.clone()]);
    let one = Expr::integer(1);
    let half = Expr::rational(1, 2)?;

    let result = match name {
        "sin" => Expr::mul([half, subtract(one, function("cos", doubled))]),
        "cos" => Expr::mul([half, Expr::add([one, function("cos", doubled)])]),
        "sinh" => Expr::mul([half, subtract(function("cosh", doubled), one)]),
        "cosh" => Expr::mul([half, Expr::add([function("cosh", doubled), one])]),
        "tan" => quotient(
            subtract(one.clone(), function("cos", doubled.clone())),
            Expr::add([one, function("cos", doubled)]),
        )?,
        "cot" => quotient(
            Expr::add([one.clone(), function("cos", doubled.clone())]),
            subtract(one, function("cos", doubled)),
        )?,
        "tanh" => quotient(
            subtract(function("cosh", doubled.clone()), one.clone()),
            Expr::add([function("cosh", doubled), one]),
        )?,
        _ => return Ok(None),
    };
    Ok(Some(result))
}

fn coefficient_and_base(term: &Expr) -> (BigRational, Expr) {
    match term.view() {
        ExprView::Rational(value) => (value.clone(), Expr::integer(1)),
        ExprView::Mul(factors) => {
            if let Some(coefficient) = factors.first().and_then(Expr::as_rational) {
                (coefficient.clone(), Expr::mul(factors[1..].iter().cloned()))
            } else {
                (BigRational::one(), term.clone())
            }
        }
        _ => (BigRational::one(), term.clone()),
    }
}

fn square_function(expression: &Expr) -> Option<(&str, &Expr)> {
    let ExprView::Pow { base, exponent } = expression.view() else {
        return None;
    };
    if exponent != &BigInt::from(2) {
        return None;
    }
    unary_function(base)
}

fn pythagorean_pair(left: &Expr, right: &Expr) -> Result<Option<Expr>, TrigIdentityError> {
    let (left_coefficient, left_base) = coefficient_and_base(left);
    let (right_coefficient, right_base) = coefficient_and_base(right);
    let one = BigRational::one();
    let minus_one = -one.clone();

    if let (Some((left_name, left_arg)), Some((right_name, right_arg))) =
        (square_function(&left_base), square_function(&right_base))
        && left_arg == right_arg
    {
        if left_coefficient == one
            && right_coefficient == one
            && ((left_name == "sin" && right_name == "cos")
                || (left_name == "cos" && right_name == "sin"))
        {
            return Ok(Some(Expr::integer(1)));
        }
        if ((left_name == "cosh" && right_name == "sinh")
            && left_coefficient == one
            && right_coefficient == minus_one)
            || ((left_name == "sinh" && right_name == "cosh")
                && left_coefficient == minus_one
                && right_coefficient == one)
        {
            return Ok(Some(Expr::integer(1)));
        }
    }

    let left_is_one = left_base.as_rational().is_some_and(|value| value == &one);
    let right_is_one = right_base.as_rational().is_some_and(|value| value == &one);
    let (square_base, square_coefficient) = if left_is_one && left_coefficient == one {
        (&right_base, &right_coefficient)
    } else if right_is_one && right_coefficient == one {
        (&left_base, &left_coefficient)
    } else {
        return Ok(None);
    };
    let Some((name, argument)) = square_function(square_base) else {
        return Ok(None);
    };

    let reciprocal_name = match (name, square_coefficient) {
        ("tan", coefficient) if coefficient == &one => "cos",
        ("cot", coefficient) if coefficient == &one => "sin",
        ("tanh", coefficient) if coefficient == &minus_one => "cosh",
        _ => return Ok(None),
    };
    let reciprocal_square = Expr::pow(
        function(reciprocal_name, argument.clone()),
        BigInt::from(-2),
    )?;
    Ok(Some(reciprocal_square))
}

fn reduce_pythagorean_sum(expression: &Expr) -> Result<Option<(Expr, usize)>, TrigIdentityError> {
    let ExprView::Add(terms) = expression.view() else {
        return Ok(None);
    };
    let mut consumed = vec![false; terms.len()];
    let mut output = Vec::with_capacity(terms.len());
    let mut rewrites = 0usize;

    for left_index in 0..terms.len() {
        if consumed[left_index] {
            continue;
        }
        let mut replacement = None;
        for right_index in left_index + 1..terms.len() {
            if consumed[right_index] {
                continue;
            }
            if let Some(value) = pythagorean_pair(&terms[left_index], &terms[right_index])? {
                replacement = Some((right_index, value));
                break;
            }
        }
        if let Some((right_index, value)) = replacement {
            consumed[left_index] = true;
            consumed[right_index] = true;
            output.push(value);
            rewrites += 1;
        } else {
            consumed[left_index] = true;
            output.push(terms[left_index].clone());
        }
    }
    if rewrites == 0 {
        Ok(None)
    } else {
        Ok(Some((Expr::add(output), rewrites)))
    }
}

fn real_pole_guards(expression: &Expr) -> BTreeSet<DomainCondition> {
    let mut guards = BTreeSet::new();
    expression.visit_unique(|node| {
        if let ExprView::Function {
            function: head,
            args,
        } = node.view()
            && args.len() == 1
        {
            let denominator_name = match head.name() {
                "tan" | "Tan" => Some("cos"),
                "cot" | "Cot" => Some("sin"),
                _ => None,
            };
            if let Some(name) = denominator_name
                && !exact_trig_value(name, &args[0]).is_some_and(|value| !value.is_zero())
            {
                let denominator = function(name, args[0].clone());
                guards.insert(DomainCondition::NonZero(denominator));
            }
        }
    });
    guards
}

#[cfg(test)]
#[path = "trig_identity_tests.rs"]
mod tests;
