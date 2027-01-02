//! Compare cost only on value nodes; the source guards survive every rewrite.

use std::collections::{BTreeMap, HashMap};

use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::{BallEvalLimits, RealBall, evaluate_expr};
use symrs_core::{Expr, ExprView, check_cancelled};

use super::{rewrite_bottom_up, square_root};

/// The producer proves the power identity. The independent enclosure selects
/// its real branch, including the zero case and differences of close roots.
pub(super) fn accept(source: &Expr, candidate: Expr) -> Option<Expr> {
    if cost(&candidate)? >= cost(source)? {
        return None;
    }
    let expected = enclosure(source, 128)?;
    let result = enclosure(&candidate, 128)?;
    if !expected.overlaps(&result) {
        return None;
    }
    if square_root(source).is_some()
        && !result.is_exact_zero()
        && !result.is_strictly_positive()
        && is_negative(&candidate)?
    {
        return None;
    }
    Some(candidate.without_conditions())
}

/// A nonzero real algebraic number eventually separates from zero.
pub(super) fn is_negative(value: &Expr) -> Option<bool> {
    let mut bits = 128;
    loop {
        check_cancelled().ok()?;
        let ball = enclosure(value, bits)?;
        if ball.is_exact_zero() || !ball.contains_zero() {
            return Some(ball.is_strictly_negative());
        }
        bits = bits.checked_mul(2)?;
    }
}

pub(crate) fn enclosure(value: &Expr, bits: u32) -> Option<RealBall> {
    let bare = value.without_conditions();
    let normalized = rewrite_bottom_up(&bare, |node| match node.view() {
        ExprView::Function {
            function,
            args: [base],
        } if function.name() == "Sqrt" => Some(Expr::apply("sqrt", [base.clone()])),
        ExprView::Function {
            function,
            args: [base, power],
        } if function.name() == "real_power" => {
            Expr::pow_rational(base.clone(), power.as_rational()?.clone()).ok()
        }
        _ => None,
    });
    evaluate_expr(
        &normalized,
        BinaryPrecision::new(bits).ok()?,
        &BTreeMap::new(),
        BallEvalLimits::unbounded(),
    )
    .ok()
}

fn cost(value: &Expr) -> Option<(usize, usize)> {
    let mut depth = HashMap::new();
    let mut stack = vec![(value, false)];
    while let Some((node, ready)) = stack.pop() {
        check_cancelled().ok()?;
        if depth.contains_key(node) {
            continue;
        }
        if !ready {
            stack.push((node, true));
            stack.extend(node.children().iter().map(|e| (e, false)));
            continue;
        }
        let nested = node
            .children()
            .iter()
            .map(|e| depth[e])
            .max()
            .unwrap_or(0usize);
        let radical = matches!(node.view(), ExprView::RationalPow { .. })
            || matches!(node.view(), ExprView::Function { function, .. } if matches!(function.name(), "sqrt" | "Sqrt" | "real_power" | "root" | "Root"));
        depth.insert(node, nested.checked_add(usize::from(radical))?);
    }
    Some((depth[value], depth.len()))
}
