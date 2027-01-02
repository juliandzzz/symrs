//! Bounded DAG analysis and symbolic directional products.

#![allow(clippy::mutable_key_type)] // Expr caches its structural hash without changing equality.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use symrs::math::{differentiate, simplify_full};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, substitute};

use super::{AdContext, SparseAdError, Variables};

pub(super) fn check_limits(expr: &Expr, ctx: &mut AdContext) -> Result<(), SparseAdError> {
    inspect(expr, ctx, |_| {})?;
    Ok(())
}

pub(super) fn collect_symbols(
    expr: &Expr,
    symbols: &mut BTreeSet<Symbol>,
    ctx: &mut AdContext,
) -> Result<(), SparseAdError> {
    inspect(expr, ctx, |symbol| {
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
    ctx: &mut AdContext,
    mut visit_symbol: impl FnMut(&Symbol),
) -> Result<ExpressionCost, SparseAdError> {
    let mut walking = 0usize;
    let mut derivative = 0usize;
    let mut heights = HashMap::<usize, usize>::new();
    let mut pending = vec![(expr, 1, false)];
    while let Some((node, depth, expanded)) = pending.pop() {
        let key = node_key(node);
        let cached = heights.get(&key).copied();
        if depth + cached.unwrap_or(1) - 1 > ctx.max_expression_depth {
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
        ctx.work.charge(units)?;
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
    ctx: &mut AdContext,
) -> Result<BTreeSet<usize>, SparseAdError> {
    let mut pending = vec![expr];
    let mut visited = HashSet::new();
    let mut columns = BTreeSet::new();
    while let Some(node) = pending.pop() {
        if visited.insert(node_key(node)) {
            ctx.work.charge(1 + node.children().len())?;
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
    ctx: &mut AdContext,
) -> Result<Vec<Expr>, SparseAdError> {
    inspect(objective, ctx, |_| {})?;
    let n = variables.symbols.len();
    let guards = objective.domain_conditions();
    ctx.work.charge(n.saturating_mul(guards.len() + 1))?;
    let mut rows = vec![Vec::new(); n];
    let terms = match objective.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(objective),
    };
    for expr in terms {
        let support = value_support(expr, variables, ctx)?;
        if support.is_empty() {
            continue;
        }
        let cost = inspect(expr, ctx, |_| {})?;
        for col in support {
            ctx.work.charge(cost.derivative)?;
            rows[col].push(differentiate(expr, &variables.symbols[col])?);
        }
    }
    Ok(rows
        .into_iter()
        .map(|row| Expr::add(row).with_conditions(guards.iter().cloned()))
        .collect())
}

pub(super) fn partial(
    expr: &Expr,
    variable: &Symbol,
    ctx: &mut AdContext,
) -> Result<Expr, SparseAdError> {
    let cost = inspect(expr, ctx, |_| {})?;
    ctx.work.charge(cost.derivative)?;
    Ok(differentiate(expr, variable)?)
}

/// One masked VJP: seed the selected roots together and accumulate their
/// adjoints before visiting each shared operand. Only requested columns are
/// active; a forward-recovered column may occur in multiple seeded rows.
pub(super) fn reverse_product(
    equations: &[Expr],
    rows: &[usize],
    targets: &BTreeMap<&Symbol, usize>,
    seed: &Symbol,
    values: &mut [Expr],
    ctx: &mut AdContext,
) -> Result<(), SparseAdError> {
    let mut active = HashMap::new();
    let mut order = Vec::new();
    let mut adjoints = HashMap::<usize, Vec<Expr>>::new();
    for &row in rows {
        let root = &equations[row];
        let mut pending = vec![(root, false)];
        while let Some((node, expanded)) = pending.pop() {
            let key = node_key(node);
            if active.contains_key(&key) {
                continue;
            }
            if !expanded && !node.children().is_empty() {
                ctx.work.charge(node.children().len())?;
                pending.push((node, true));
                pending.extend(node.children().iter().map(|child| (child, false)));
                continue;
            }
            ctx.work.tick()?;
            let needed = node.as_symbol().is_some_and(|s| targets.contains_key(s))
                || node.children().iter().any(|child| active[&node_key(child)]);
            active.insert(key, needed);
            if needed {
                order.push(node);
            }
        }
        // Even a zero derivative may introduce a guard (e.g. log of an
        // inactive parameter). Keep those guards local to the source row.
        let unit = if root.is_unguarded_polynomial() {
            Expr::integer(1)
        } else {
            let constant = partial(root, seed, ctx)?;
            Expr::integer(1).with_conditions(constant.domain_conditions().iter().cloned())
        };
        adjoints.entry(node_key(root)).or_default().push(unit);
    }
    let mut contributions = HashMap::<usize, Vec<Expr>>::new();
    for node in order.into_iter().rev() {
        ctx.work.charge(1 + node.children().len())?;
        let terms = adjoints
            .remove(&node_key(node))
            .expect("seeded active path");
        let adjoint = sum_adjoints(terms);
        if let Some(symbol) = node.as_symbol() {
            contributions
                .entry(targets[symbol])
                .or_default()
                .push(adjoint);
            continue;
        }
        for (i, child) in node.children().iter().enumerate() {
            let key = node_key(child);
            if active[&key] {
                let value = pullback(node, i, &adjoint, seed, ctx)?;
                adjoints.entry(key).or_default().push(value);
            }
        }
    }
    for (slot, terms) in contributions {
        values[slot] = sum_adjoints(terms);
    }
    Ok(())
}

fn sum_adjoints(mut terms: Vec<Expr>) -> Expr {
    if terms.len() == 1 {
        terms.pop().unwrap()
    } else {
        Expr::add(terms)
    }
}

fn pullback(
    node: &Expr,
    index: usize,
    adjoint: &Expr,
    seed: &Symbol,
    ctx: &mut AdContext,
) -> Result<Expr, SparseAdError> {
    // Reuse calculus rules and their domain checks on the local operator,
    // not on the entire input DAG once per independent variable.
    let local = match node.view() {
        ExprView::Add(_) => return Ok(adjoint.clone()),
        ExprView::Mul(factors) => {
            ctx.work.charge(factors.len())?;
            return Ok(Expr::mul(
                factors[..index]
                    .iter()
                    .chain(&factors[index + 1..])
                    .chain([adjoint])
                    .cloned(),
            ));
        }
        ExprView::Pow { exponent, .. } => Expr::pow(Expr::symbol(seed.name()), exponent.clone())?,
        ExprView::RationalPow { exponent, .. } => {
            Expr::pow_rational(Expr::symbol(seed.name()), exponent.clone())?
        }
        ExprView::Function { function, args } => {
            let mut args = args.to_vec();
            args[index] = Expr::symbol(seed.name());
            Expr::apply(function.name(), args)
        }
        ExprView::Rational(_) | ExprView::Symbol(_) => unreachable!("leaves have no pullback"),
    };
    let derivative = partial(&local, seed, ctx)?;
    check_limits(&derivative, ctx)?;
    let factor = symrs_core::traversal::substitute_symbols(
        &derivative,
        &HashMap::from([(seed.clone(), node.children()[index].clone())]),
        |name, args| Ok(Expr::apply(name, args)),
    )?;
    Ok(Expr::mul([adjoint.clone(), factor]))
}

pub(super) fn directional(
    expr: &Expr,
    symbols: &[&Symbol],
    seed: &Symbol,
    ctx: &mut AdContext,
) -> Result<Expr, SparseAdError> {
    let seed_expr = Expr::symbol(seed.name());
    // For a unit direction, ordinary differentiation at t=0 is exactly the JVP.
    let cost = inspect(expr, ctx, |_| {})?;
    ctx.work
        .charge(cost.walking.saturating_mul(symbols.len()))?;
    let replacements = symbols
        .iter()
        .map(|symbol| {
            let original = Expr::symbol(symbol.name());
            let perturbed = Expr::add([original.clone(), seed_expr.clone()]);
            (original, perturbed)
        })
        .collect();
    let shifted = substitute(expr, &replacements)?;
    let shifted_cost = inspect(&shifted, ctx, |_| {})?;
    ctx.work.charge(shifted_cost.derivative)?;
    let derivative = differentiate(&shifted, seed)?;
    let derivative_cost = inspect(&derivative, ctx, |_| {})?;
    ctx.work.charge(derivative_cost.walking)?;
    let result = substitute(&derivative, &HashMap::from([(seed_expr, Expr::integer(0))]))?;
    simplify_derivative(&result, ctx)
}

pub(super) fn simplify_derivative(
    value: &Expr,
    ctx: &mut AdContext,
) -> Result<Expr, SparseAdError> {
    let cost = inspect(value, ctx, |_| {})?;
    if value.domain_conditions().is_empty()
        && matches!(value.view(), ExprView::Rational(_) | ExprView::Symbol(_))
    {
        return Ok(value.clone());
    }
    ctx.work.charge(cost.walking)?;
    Ok(simplify_full(value, None))
}

/// Evaluate a value-only DAG bottom up. Guards are handled by the rewrite,
/// not transformed as ordinary arithmetic operands.
pub(super) fn fold_values<T>(
    root: &Expr,
    combine: impl Fn(&Expr, &HashMap<usize, T>) -> Result<T, SparseAdError>,
) -> Result<T, SparseAdError> {
    let mut values = HashMap::new();
    let mut pending = vec![(root, false)];
    while let Some((node, expanded)) = pending.pop() {
        let key = node_key(node);
        if values.contains_key(&key) {
            continue;
        }
        if expanded || node.children().is_empty() {
            values.insert(key, combine(node, &values)?);
        } else {
            pending.push((node, true));
            pending.extend(node.children().iter().rev().map(|child| (child, false)));
        }
    }
    Ok(values.remove(&node_key(root)).expect("root was evaluated"))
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
pub(super) fn node_key(expr: &Expr) -> usize {
    expr.value_node_id()
}
