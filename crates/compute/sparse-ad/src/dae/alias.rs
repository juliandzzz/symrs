//! Exact proportional aliases on the complete derivative array. Only algebraic
//! slots may be eliminated: the independent initial coordinates stay inputs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::One;
use symrs::{Expr, ExprView, Symbol, check_cancelled, traversal::substitute_symbols};

use super::pantelides::{PantelidesError, PantelidesLimits};

/// The weighted forest represents `child = scale * parent`. Flattening it
/// before substitution also makes reconstruction independent of row order.
#[derive(Default)]
struct Forest(BTreeMap<Symbol, (Symbol, BigRational)>);

pub(super) fn eliminate(
    residuals: &mut Vec<Expr>,
    unknowns: &mut Vec<Symbol>,
    limits: PantelidesLimits,
) -> Result<BTreeMap<Symbol, Expr>, PantelidesError> {
    let variables: BTreeSet<_> = unknowns.iter().cloned().collect();
    let mut forest = Forest::default();
    // Revisit only users of newly merged roots. A sum such as x+y-z
    // can expose a second alias after substituting x=y.
    let mut users = BTreeMap::<Symbol, BTreeSet<usize>>::new();
    let mut pending = (0..residuals.len()).collect::<BTreeSet<_>>();
    let mut rows = residuals.drain(..).map(Some).collect::<Vec<_>>();
    while let Some(i) = pending.pop_first() {
        check_cancelled()?;
        let Some(row) = rows[i].take() else { continue };
        let replacements = row
            .free_symbols_iter()
            .filter_map(|x| forest.replacement(x).map(|value| (x.clone(), value)))
            .collect::<HashMap<_, _>>();
        let value = substitute_symbols(&row, &replacements, |head, args| {
            Ok(Expr::apply(head, args))
        })?;
        limits.check_expression(&value)?;
        if let Some(removed) = forest.merge(&value, &variables) {
            if let Some(indices) = users.remove(&removed) {
                pending.extend(indices);
            }
        } else {
            for symbol in value.free_symbols_iter().filter(|x| variables.contains(*x)) {
                users.entry(symbol.clone()).or_default().insert(i);
            }
            rows[i] = Some(value);
        }
    }
    residuals.extend(rows.into_iter().flatten());
    let mut aliases = BTreeMap::new();
    for jet in unknowns.iter() {
        if let Some(value) = forest.replacement(jet) {
            limits.check_expression(&value)?;
            aliases.insert(jet.clone(), value);
        }
    }
    unknowns.retain(|jet| !aliases.contains_key(jet));
    Ok(aliases)
}

impl Forest {
    fn merge(&mut self, row: &Expr, variables: &BTreeSet<Symbol>) -> Option<Symbol> {
        if !row.domain_conditions().is_empty() {
            return None;
        }
        let ExprView::Add([a, b]) = row.view() else {
            return None;
        };
        let (x, left) = term(a)?;
        let (y, right) = term(b)?;
        if x == y {
            return None;
        }
        let ratio = -right / left;
        let (child, parent, scale) = if variables.contains(x) && (!variables.contains(y) || x > y) {
            (x, y, ratio)
        } else if variables.contains(y) {
            (y, x, ratio.recip())
        } else {
            return None;
        };
        self.0.insert(child.clone(), (parent.clone(), scale));
        Some(child.clone())
    }

    fn replacement(&mut self, jet: &Symbol) -> Option<Expr> {
        if !self.0.contains_key(jet) {
            return None;
        }
        let mut path = Vec::new();
        let mut root = jet;
        while let Some((parent, _)) = self.0.get(root) {
            path.push(root.clone());
            root = parent;
        }
        let root = root.clone();
        let mut scale = BigRational::one();
        for node in path.into_iter().rev() {
            let edge = self.0.get_mut(&node).expect("forest edge on path");
            scale *= &edge.1;
            *edge = (root.clone(), scale.clone());
        }
        Some(Expr::from(scale) * Expr::from(root))
    }
}

fn term(value: &Expr) -> Option<(&Symbol, BigRational)> {
    match value.view() {
        ExprView::Symbol(x) => Some((x, BigRational::one())),
        ExprView::Mul([a, b]) if a.as_symbol().is_some() => {
            Some((a.as_symbol()?, b.as_rational()?.clone()))
        }
        ExprView::Mul([a, b]) => Some((b.as_symbol()?, a.as_rational()?.clone())),
        _ => None,
    }
}
