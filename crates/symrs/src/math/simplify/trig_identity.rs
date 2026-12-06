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
    let triple_form = rewrite_bottom_up(&normalized, expand_triple_angle);
    if triple_form != normalized {
        consider(triple_form);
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

fn angle_multiple(argument: &Expr, multiple: u32) -> Option<Expr> {
    let coefficient = BigRational::from_integer(BigInt::from(multiple));
    match argument.view() {
        ExprView::Rational(value) if value == &coefficient => Some(Expr::integer(1)),
        ExprView::Mul([first, rest @ ..]) if first.as_rational() == Some(&coefficient) => {
            Some(Expr::mul(rest.iter().cloned()))
        }
        _ => None,
    }
}

fn expand_double_angle(expression: &Expr) -> Result<Option<Expr>, TrigIdentityError> {
    let Some((name, argument)) = unary_function(expression) else {
        return Ok(None);
    };
    let Some(half) = angle_multiple(argument, 2) else {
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

fn expand_triple_angle(expression: &Expr) -> Option<Expr> {
    let (head, argument) = unary_function(expression)?;
    let (linear, cubic) = match head {
        "sin" => (3, -4),
        "cos" => (-3, 4),
        _ => return None,
    };
    let wave = function(head, angle_multiple(argument, 3)?);
    Some(Expr::add([
        Expr::mul([Expr::integer(linear), wave.clone()]),
        Expr::mul([Expr::integer(cubic), Expr::pow(wave, 3).ok()?]),
    ]))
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
mod tests {
    #[test]
    fn triple_angle_residuals_reduce_without_expanding_standalone_waves() {
        let x = Expr::symbol("x");
        let angle = Expr::mul([Expr::integer(3), x.clone()]);
        let guard = DomainCondition::predicate("test::condition", [x.clone()]);
        for (head, linear, cubic) in [("sin", -3, 4), ("cos", 3, -4)] {
            let wave = function(head, x.clone());
            let triple = function(head, angle.clone());
            assert_eq!(trigsimp(&triple), triple);
            let residual = Expr::add([
                triple,
                Expr::mul([Expr::integer(linear), wave.clone()]),
                Expr::mul([Expr::integer(cubic), Expr::pow(wave, 3).unwrap()]),
            ])
            .with_domain_condition(guard.clone());
            assert_eq!(
                trigsimp(&residual),
                Expr::integer(0).with_domain_condition(guard.clone())
            );
        }
    }

    use super::*;

    fn symbol(name: &str) -> Expr {
        Expr::symbol(name)
    }

    #[test]
    fn automatic_normal_forms_find_pythagorean_and_double_angle_reductions() {
        let mixed_case = Expr::add([
            square(function("Sin", symbol("z"))).unwrap(),
            square(function("cos", symbol("z"))).unwrap(),
        ]);
        assert_eq!(trigsimp(&mixed_case), Expr::integer(1));

        let x = symbol("x");
        let sin = function("sin", x.clone());
        let cos = function("cos", x.clone());
        let sin_sq = square(sin.clone()).unwrap();
        let cos_sq = square(cos.clone()).unwrap();
        let twice_x = Expr::mul([Expr::integer(2), x]);
        assert_eq!(
            trigsimp(&Expr::add([sin_sq.clone(), cos_sq.clone()])),
            Expr::integer(1)
        );
        assert_eq!(
            trigsimp(&subtract(cos_sq, sin_sq)),
            function("cos", twice_x.clone())
        );
        assert_eq!(
            trigsimp(&Expr::mul([Expr::integer(2), sin.clone(), cos.clone()])),
            function("sin", twice_x.clone())
        );
        let product = Expr::mul([sin, cos]);
        let half_angle = Expr::mul([Expr::rational(1, 2).unwrap(), function("sin", twice_x)]);
        assert_eq!(trigsimp(&product), half_angle);
        assert_eq!(trigsimp(&half_angle), half_angle);
    }

    #[test]
    fn automatic_normal_forms_use_product_to_sum_only_when_cheaper() {
        let x = symbol("x");
        let y = symbol("y");
        let sin_product = Expr::mul([function("sin", x.clone()), function("sin", y.clone())]);
        assert_eq!(trigsimp(&sin_product), sin_product);
        let cos_product = Expr::mul([function("cos", x.clone()), function("cos", y.clone())]);
        let condition = DomainCondition::NonZero(y.clone());
        let source = Expr::add([sin_product, cos_product]).with_domain_condition(condition.clone());
        let target = function("cos", subtract(x, y)).with_domain_condition(condition);
        assert_eq!(trigsimp(&source), target);
    }

    #[test]
    fn automatic_trig_rebuild_keeps_an_expression_with_undefined_denominator() {
        let x = symbol("x");
        let sin_sq = square(function("sin", x.clone())).unwrap();
        let cos_sq = square(function("cos", x)).unwrap();
        let source = reciprocal(Expr::add([sin_sq, cos_sq, Expr::integer(-1)])).unwrap();
        assert_eq!(trigsimp(&source), source);
    }

    fn function_power(name: &str, argument: Expr) -> Expr {
        Expr::pow(function(name, argument), BigInt::from(2)).expect("nonnegative square is defined")
    }

    fn expected_quotient(numerator: Expr, denominator: Expr) -> Expr {
        Expr::mul([
            numerator,
            Expr::pow(denominator, BigInt::from(-1)).expect("symbolic denominator is guarded"),
        ])
    }

    #[test]
    fn pythagorean_reductions_are_exact_and_add_tangent_pole_guards() {
        let x = symbol("x");
        let trig = Expr::add([
            function_power("sin", x.clone()),
            function_power("cos", x.clone()),
        ]);
        let trig_result = trig_identity(&trig, TrigIdentityGoal::PythagoreanReduction)
            .expect("Pythagorean identity is in the table");
        assert_eq!(trig_result.expression, Expr::integer(1));
        assert_eq!(trig_result.rewrites, 1);

        let tangent = Expr::add([Expr::integer(1), function_power("tan", x.clone())]);
        let tangent_result = trig_identity(&tangent, TrigIdentityGoal::PythagoreanReduction)
            .expect("tangent Pythagorean identity is in the table");
        let cosine = function("cos", x.clone());
        let expected = Expr::pow(cosine.clone(), BigInt::from(-2))
            .expect("cosine reciprocal square has a nonzero guard");
        assert_eq!(tangent_result.expression, expected);
        assert_eq!(tangent_result.added_domain_conditions, 1);
        assert!(
            tangent_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(cosine))
        );

        let hyperbolic = Expr::add([
            function_power("cosh", x.clone()),
            Expr::mul([Expr::integer(-1), function_power("sinh", x.clone())]),
        ]);
        let hyperbolic_result = trig_identity(&hyperbolic, TrigIdentityGoal::PythagoreanReduction)
            .expect("hyperbolic Pythagorean identity is in the table");
        assert_eq!(hyperbolic_result.expression, Expr::integer(1));

        let cotangent = Expr::add([Expr::integer(1), function_power("cot", x.clone())]);
        let cotangent_result = trig_identity(&cotangent, TrigIdentityGoal::PythagoreanReduction)
            .expect("cotangent Pythagorean identity is in the table");
        let sine = function("sin", x);
        assert_eq!(
            cotangent_result.expression,
            Expr::pow(sine.clone(), BigInt::from(-2))
                .expect("sine reciprocal square retains a guard")
        );
        assert!(
            cotangent_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(sine))
        );
    }

    #[test]
    fn addition_expansion_matches_real_angle_formulas_and_preserves_guards() {
        let x = symbol("x");
        let y = symbol("y");
        let angle = Expr::add([x.clone(), y.clone()]);
        let source_guard = DomainCondition::predicate("client::assumption", [x.clone()]);
        let sine_source =
            function("sin", angle.clone()).with_domain_condition(source_guard.clone());
        let sine_result = trig_identity(&sine_source, TrigIdentityGoal::AdditionExpansion)
            .expect("sine addition formula is in the table");
        let sine_expected = Expr::add([
            Expr::mul([function("sin", x.clone()), function("cos", y.clone())]),
            Expr::mul([function("cos", x.clone()), function("sin", y.clone())]),
        ])
        .with_domain_condition(source_guard.clone());
        assert_eq!(sine_result.expression, sine_expected);
        assert_eq!(sine_result.added_domain_conditions, 0);
        let reversed_source = function("sin", Expr::add([y.clone(), x.clone()]))
            .with_domain_condition(source_guard.clone());
        let reversed_result = trig_identity(&reversed_source, TrigIdentityGoal::AdditionExpansion)
            .expect("canonical term ordering is deterministic");
        assert_eq!(reversed_result.expression, sine_result.expression);

        let angle_three = Expr::add([x.clone(), y.clone(), symbol("z")]);
        let ExprView::Add(terms) = angle_three.view() else {
            panic!("three distinct symbols remain an exact sum");
        };
        let first = terms[0].clone();
        let second = terms[1].clone();
        let third = terms[2].clone();
        let sine_first_two = Expr::add([
            Expr::mul([
                function("sin", first.clone()),
                function("cos", second.clone()),
            ]),
            Expr::mul([
                function("cos", first.clone()),
                function("sin", second.clone()),
            ]),
        ]);
        let cosine_first_two = Expr::add([
            Expr::mul([
                function("cos", first.clone()),
                function("cos", second.clone()),
            ]),
            Expr::mul([
                Expr::integer(-1),
                function("sin", first),
                function("sin", second),
            ]),
        ]);
        let expected_three_term_sine = Expr::add([
            Expr::mul([sine_first_two, function("cos", third.clone())]),
            Expr::mul([cosine_first_two, function("sin", third)]),
        ]);
        let three_term_result = trig_identity(
            &function("sin", angle_three),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("three-term addition is expanded by the fixed recurrence");
        assert_eq!(three_term_result.expression, expected_three_term_sine);

        let tan_result = trig_identity(
            &function("tan", angle.clone()),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("tangent addition formula is in the table");
        let numerator = Expr::add([
            Expr::mul([function("sin", x.clone()), function("cos", y.clone())]),
            Expr::mul([function("cos", x.clone()), function("sin", y.clone())]),
        ]);
        let denominator = Expr::add([
            Expr::mul([function("cos", x.clone()), function("cos", y.clone())]),
            Expr::mul([
                Expr::integer(-1),
                function("sin", x.clone()),
                function("sin", y.clone()),
            ]),
        ]);
        assert_eq!(
            tan_result.expression,
            expected_quotient(numerator.clone(), denominator.clone())
                .with_domain_condition(DomainCondition::NonZero(function("cos", angle.clone())))
        );
        assert!(
            tan_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(function("cos", angle.clone())))
        );
        assert!(
            tan_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(denominator.clone()))
        );
        assert_eq!(tan_result.added_domain_conditions, 2);

        let cot_result = trig_identity(
            &function("cot", angle.clone()),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("cotangent addition formula is in the table");
        assert_eq!(
            cot_result.expression,
            expected_quotient(denominator, numerator)
                .with_domain_condition(DomainCondition::NonZero(function("sin", angle.clone())))
        );
        assert!(
            cot_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(function("sin", angle.clone())))
        );
        assert_eq!(cot_result.added_domain_conditions, 2);

        let hyperbolic_sine = Expr::add([
            Expr::mul([function("sinh", x.clone()), function("cosh", y.clone())]),
            Expr::mul([function("cosh", x.clone()), function("sinh", y.clone())]),
        ]);
        let hyperbolic_cosine = Expr::add([
            Expr::mul([function("cosh", x.clone()), function("cosh", y.clone())]),
            Expr::mul([function("sinh", x.clone()), function("sinh", y.clone())]),
        ]);
        let sinh_result = trig_identity(
            &function("sinh", Expr::add([x.clone(), y.clone()])),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("hyperbolic sine addition formula is in the table");
        assert_eq!(sinh_result.expression, hyperbolic_sine);
        let cosh_result = trig_identity(
            &function("cosh", Expr::add([x.clone(), y.clone()])),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("hyperbolic cosine addition formula is in the table");
        assert_eq!(cosh_result.expression, hyperbolic_cosine);
        let tanh_result = trig_identity(
            &function("tanh", Expr::add([x.clone(), y.clone()])),
            TrigIdentityGoal::AdditionExpansion,
        )
        .expect("hyperbolic tangent addition formula is in the table");
        assert_eq!(tanh_result.rewrites, 1);
        assert_eq!(
            tanh_result.expression,
            expected_quotient(hyperbolic_sine, hyperbolic_cosine.clone())
        );
        assert!(
            tanh_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(hyperbolic_cosine))
        );
    }

    #[test]
    fn double_angle_expansion_avoids_tangent_of_the_half_angle() {
        let x = symbol("x");
        let doubled = Expr::mul([Expr::integer(2), x.clone()]);
        let result = trig_identity(
            &function("tan", doubled.clone()),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("tangent double-angle formula is in the table");
        let sine = function("sin", x.clone());
        let cosine = function("cos", x.clone());
        let numerator = Expr::mul([Expr::integer(2), sine.clone(), cosine.clone()]);
        let denominator = Expr::add([
            Expr::pow(cosine, BigInt::from(2)).expect("square is defined"),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(sine, BigInt::from(2)).expect("square is defined"),
            ]),
        ]);
        assert_eq!(
            result.expression,
            expected_quotient(numerator, denominator)
                .with_domain_condition(DomainCondition::NonZero(function("cos", doubled.clone())))
        );
        assert!(
            result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(function("cos", doubled)))
        );
        let mut has_half_angle_tan = false;
        result.expression.visit_unique(|node| {
            if let Some((name, argument)) = unary_function(node)
                && name == "tan"
                && argument == &x
            {
                has_half_angle_tan = true;
            }
        });
        assert!(!has_half_angle_tan);

        let doubled = Expr::mul([Expr::integer(2), x.clone()]);
        let sin_x = function("sin", x.clone());
        let cos_x = function("cos", x.clone());
        let sin_square = Expr::pow(sin_x.clone(), BigInt::from(2)).expect("square is defined");
        let cos_square = Expr::pow(cos_x.clone(), BigInt::from(2)).expect("square is defined");
        let cosine_result = trig_identity(
            &function("cos", doubled.clone()),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("cosine double-angle formula is in the table");
        assert_eq!(
            cosine_result.expression,
            subtract(cos_square.clone(), sin_square.clone())
        );

        let sinh_x = function("sinh", x.clone());
        let cosh_x = function("cosh", x.clone());
        let sinh_result = trig_identity(
            &function("sinh", doubled.clone()),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("hyperbolic sine double-angle formula is in the table");
        assert_eq!(
            sinh_result.expression,
            Expr::mul([Expr::integer(2), sinh_x.clone(), cosh_x.clone()])
        );
        let cosh_result = trig_identity(
            &function("cosh", doubled.clone()),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("hyperbolic cosine double-angle formula is in the table");
        assert_eq!(
            cosh_result.expression,
            Expr::add([
                Expr::pow(cosh_x.clone(), BigInt::from(2)).expect("square is defined"),
                Expr::pow(sinh_x.clone(), BigInt::from(2)).expect("square is defined"),
            ])
        );

        let cot_result = trig_identity(
            &function("cot", doubled.clone()),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("cotangent double-angle formula is in the table");
        let sin_double = Expr::mul([Expr::integer(2), sin_x.clone(), cos_x.clone()]);
        assert_eq!(
            cot_result.expression,
            expected_quotient(subtract(cos_square, sin_square), sin_double,)
                .with_domain_condition(DomainCondition::NonZero(function("sin", doubled.clone())))
        );

        let tanh_result = trig_identity(
            &function("tanh", doubled),
            TrigIdentityGoal::DoubleAngleExpansion,
        )
        .expect("hyperbolic tangent double-angle formula is in the table");
        let hyperbolic_numerator = Expr::mul([Expr::integer(2), sinh_x.clone(), cosh_x.clone()]);
        let hyperbolic_denominator = Expr::add([
            Expr::pow(cosh_x, BigInt::from(2)).expect("square is defined"),
            Expr::pow(sinh_x, BigInt::from(2)).expect("square is defined"),
        ]);
        assert_eq!(
            tanh_result.expression,
            expected_quotient(hyperbolic_numerator, hyperbolic_denominator.clone())
        );
        assert!(
            tanh_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(hyperbolic_denominator))
        );
    }

    #[test]
    fn power_reduction_and_tanh_pythagorean_forms_are_guarded() {
        let x = symbol("x");
        let sin_square = function_power("sin", x.clone());
        let reduced = trig_identity(&sin_square, TrigIdentityGoal::PowerReduction)
            .expect("sine power reduction is in the table");
        let expected = Expr::mul([
            Expr::rational(1, 2).expect("one half is exact"),
            Expr::add([
                Expr::integer(1),
                Expr::mul([
                    Expr::integer(-1),
                    function("cos", Expr::mul([Expr::integer(2), x.clone()])),
                ]),
            ]),
        ]);
        assert_eq!(reduced.expression, expected);

        let tanh_pyth = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), function_power("tanh", x.clone())]),
        ]);
        let tanh_result = trig_identity(&tanh_pyth, TrigIdentityGoal::PythagoreanReduction)
            .expect("tanh Pythagorean identity is in the table");
        let cosh = function("cosh", x);
        assert_eq!(
            tanh_result.expression,
            Expr::pow(cosh.clone(), BigInt::from(-2))
                .expect("cosh reciprocal square retains a guard")
        );
        assert!(
            tanh_result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(cosh))
        );
    }

    #[test]
    fn limits_are_transactional_and_unknown_heads_remain_unchanged() {
        let x = symbol("x");
        let source = function("sin", Expr::add([x.clone(), symbol("y")]));
        let error = trig_identity_with_limits(
            &source,
            TrigIdentityGoal::AdditionExpansion,
            TrigIdentityLimits {
                max_expression_nodes: DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT,
                max_rewrites: 0,
            },
        )
        .expect_err("the selected rewrite exceeds the zero rewrite budget");
        assert_eq!(
            error,
            TrigIdentityError::ResourceLimit {
                resource: TrigIdentityResource::Rewrites,
                limit: 0,
            }
        );

        let unknown = function("custom", Expr::add([x, symbol("y")]));
        let unchanged = trig_identity(&unknown, TrigIdentityGoal::AdditionExpansion)
            .expect("unknown function heads are left intact");
        assert_eq!(unchanged.expression, unknown);
        assert_eq!(unchanged.rewrites, 0);

        let oversized = trig_identity_with_limits(
            &source,
            TrigIdentityGoal::AdditionExpansion,
            TrigIdentityLimits {
                max_expression_nodes: 1,
                max_rewrites: DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT,
            },
        )
        .expect_err("the input exceeds the node budget before rewriting");
        assert_eq!(
            oversized,
            TrigIdentityError::ResourceLimit {
                resource: TrigIdentityResource::ExpressionNodes,
                limit: 1,
            }
        );
    }
}
