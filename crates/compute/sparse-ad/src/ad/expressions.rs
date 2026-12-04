//! Bounded DAG analysis and symbolic directional products.

#![allow(clippy::mutable_key_type)] // Expr caches its structural hash without changing equality.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ptr::from_ref;

use symrs::math::{differentiate, simplify_full};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, substitute};

use super::{MAX_EXPRESSION_DEPTH, SparseAdError, Variables, WorkBudget};

pub(super) fn collect_symbols(
    expr: &Expr,
    symbols: &mut BTreeSet<Symbol>,
    work: &mut WorkBudget,
) -> Result<(), SparseAdError> {
    inspect(expr, work, |symbol| {
        symbols.insert(symbol.clone());
    })?;
    Ok(())
}

struct ExpressionCost {
    walking: usize,
    derivative: usize,
}

fn inspect(
    expr: &Expr,
    work: &mut WorkBudget,
    mut visit_symbol: impl FnMut(&Symbol),
) -> Result<ExpressionCost, SparseAdError> {
    let mut walking = 0usize;
    let mut derivative = 0usize;
    let mut heights = HashMap::<*const (), usize>::new();
    let mut pending = vec![(expr, 1, false)];
    while let Some((node, depth, expanded)) = pending.pop() {
        let key = node_key(node);
        let cached = heights.get(&key).copied();
        if depth + cached.unwrap_or(1) - 1 > MAX_EXPRESSION_DEPTH {
            return Err(SparseAdError::ExpressionDepth);
        }
        if cached.is_some() {
            continue;
        }
        if expanded {
            let height = 1 + all_children(node)
                .map(|child| heights[&node_key(child)])
                .max()
                .unwrap_or(0);
            heights.insert(key, height);
            continue;
        }
        let extra = match node.view() {
            ExprView::Rational(r) => (r.numer().bits() + r.denom().bits()) / 64,
            ExprView::Pow { exponent, .. } => exponent.bits() / 64,
            ExprView::RationalPow { exponent, .. } => {
                (exponent.numer().bits() + exponent.denom().bits()) / 64
            }
            ExprView::Symbol(symbol) => {
                visit_symbol(symbol);
                (symbol.name().len() / 16) as u64
            }
            ExprView::Function { function, .. } => (function.name().len() / 16) as u64,
            _ => 0,
        };
        let conditions = node.domain_conditions();
        let guard_work = conditions.iter().fold(0usize, |sum, cond| {
            let units = match cond {
                DomainCondition::NonZero(_) => 2,
                DomainCondition::Predicate { name, args } => 1 + name.len() / 16 + args.len(),
            };
            sum.saturating_add(units)
        });
        let units = 1usize
            .saturating_add(node.children().len())
            .saturating_add(guard_work)
            .saturating_add(usize::try_from(extra).unwrap_or(usize::MAX));
        work.charge(units)?;
        walking += units;
        let arity = node.children().len();
        if matches!(node.view(), ExprView::Mul(_)) {
            derivative = derivative.saturating_add(arity.saturating_mul(arity));
        }
        pending.push((node, depth, true));
        pending.extend(all_children(node).map(|child| (child, depth + 1, false)));
    }
    Ok(ExpressionCost {
        walking,
        derivative: walking.saturating_add(derivative),
    })
}

pub(super) fn value_support(
    expr: &Expr,
    variables: &Variables<'_>,
    work: &mut WorkBudget,
) -> Result<BTreeSet<usize>, SparseAdError> {
    let mut pending = vec![expr];
    let mut visited = HashSet::new();
    let mut columns = BTreeSet::new();
    while let Some(node) = pending.pop() {
        if visited.insert(node_key(node)) {
            work.charge(1 + node.children().len())?;
            if let Some(column) = node
                .as_symbol()
                .and_then(|symbol| variables.indices.get(symbol))
            {
                columns.insert(*column);
            }
            pending.extend(node.children());
        }
    }
    Ok(columns)
}

pub(super) fn gradient(
    objective: &Expr,
    variables: &Variables<'_>,
    work: &mut WorkBudget,
) -> Result<Vec<Expr>, SparseAdError> {
    inspect(objective, work, |_| {})?;
    let n = variables.symbols.len();
    let guards = objective.domain_conditions();
    work.charge(n.saturating_mul(guards.len() + 1))?;
    let mut rows = vec![Vec::new(); n];
    let terms = match objective.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(objective),
    };
    for expr in terms {
        let support = value_support(expr, variables, work)?;
        if support.is_empty() {
            continue;
        }
        let cost = inspect(expr, work, |_| {})?;
        for col in support {
            work.charge(cost.derivative)?;
            rows[col].push(differentiate(expr, &variables.symbols[col])?);
        }
    }
    Ok(rows
        .into_iter()
        .map(|row| Expr::add(row).with_conditions(guards.iter().cloned()))
        .collect())
}

pub(super) fn directional(
    expr: &Expr,
    symbols: &[&Symbol],
    seed: &Symbol,
    work: &mut WorkBudget,
) -> Result<Expr, SparseAdError> {
    let seed_expr = Expr::symbol(seed.name());
    // For a unit direction, ordinary differentiation at t=0 is exactly the JVP.
    let cost = inspect(expr, work, |_| {})?;
    work.charge(cost.walking.saturating_mul(symbols.len()))?;
    let replacements = symbols
        .iter()
        .map(|symbol| {
            let original = Expr::symbol(symbol.name());
            let perturbed = Expr::add([original.clone(), seed_expr.clone()]);
            (original, perturbed)
        })
        .collect();
    let shifted = substitute(expr, &replacements)?;
    let shifted_cost = inspect(&shifted, work, |_| {})?;
    work.charge(shifted_cost.derivative)?;
    let derivative = differentiate(&shifted, seed)?;
    let derivative_cost = inspect(&derivative, work, |_| {})?;
    work.charge(derivative_cost.walking)?;
    let result = substitute(&derivative, &HashMap::from([(seed_expr, Expr::integer(0))]))?;
    simplify_derivative(&result, work)
}

pub(super) fn simplify_derivative(
    value: &Expr,
    work: &mut WorkBudget,
) -> Result<Expr, SparseAdError> {
    let cost = inspect(value, work, |_| {})?;
    work.charge(cost.walking)?;
    Ok(simplify_full(value, None))
}

fn all_children(expr: &Expr) -> impl Iterator<Item = &Expr> {
    expr.children()
        .iter()
        .chain(
            expr.domain_conditions()
                .iter()
                .flat_map(|condition| match condition {
                    DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
                    DomainCondition::Predicate { args, .. } => args.as_ref(),
                }),
        )
}

// Addresses are used only during a borrow of the DAG, never in the output or
// as a substitute for structural equality. Canonical sums/products are nonempty.
fn node_key(expr: &Expr) -> *const () {
    match expr.view() {
        ExprView::Rational(value) => from_ref(value).cast(),
        ExprView::Symbol(symbol) => from_ref(symbol).cast(),
        ExprView::Pow { exponent, .. } => from_ref(exponent).cast(),
        ExprView::RationalPow { exponent, .. } => from_ref(exponent).cast(),
        ExprView::Add(children) | ExprView::Mul(children) => children.as_ptr().cast(),
        ExprView::Function { function, .. } => from_ref(function).cast(),
    }
}
