//! Coefficient normalization in a formal rational-function field.

#![allow(clippy::mutable_key_type)] // Expr keys are immutable apart from the structural hash cache.

use std::collections::{BTreeSet, HashMap};

use num_traits::ToPrimitive;
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprView, substitute};

pub(super) const COEFFICIENT_ERROR: &str =
    "CFT coefficients must be representable formal rational functions";

pub(super) fn normalize(expr: Expr) -> Expr {
    try_normalize(expr).expect(COEFFICIENT_ERROR)
}

pub(super) fn try_normalize(expr: Expr) -> Result<Expr, RationalFunctionError> {
    let expr = expr.without_conditions();
    match expr.view() {
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Function { .. }
        | ExprView::RationalPow { .. } => Ok(expr),
        _ => Ok(normalize_rational_expression(&expr)?.without_conditions()),
    }
}

fn normalize_rational_expression(expr: &Expr) -> Result<Expr, RationalFunctionError> {
    let mut atoms = BTreeSet::new();
    let mut has_opaque_atom = false;
    expr.visit_unique(|node| match node.view() {
        ExprView::Symbol(_) => {
            atoms.insert(node.clone());
        }
        ExprView::Function { .. } | ExprView::RationalPow { .. } => {
            has_opaque_atom = true;
            atoms.insert(node.clone());
        }
        _ => {}
    });
    if !has_opaque_atom {
        return RationalFunction::from_expr_algebraic(expr)?.to_expr();
    }

    // Give all atoms order-preserving fresh names, so real symbol names can never
    // collide with placeholders and the monic denominator is independent of traversal.
    let encode: HashMap<_, _> = atoms
        .into_iter()
        .enumerate()
        .map(|(index, atom)| (atom, Expr::symbol(format!("{index:020}"))))
        .collect();
    let decode = encode
        .iter()
        .map(|(atom, variable)| (variable.clone(), atom.clone()))
        .collect();
    let encoded = substitute(expr, &encode)?;
    let normalized = RationalFunction::from_expr_algebraic(&encoded)?.to_expr()?;
    decode_atom_products(&normalized, decode)
}

fn decode_atom_products(
    encoded: &Expr,
    mut atoms: HashMap<Expr, Expr>,
) -> Result<Expr, RationalFunctionError> {
    let mut powers = Vec::new();
    encoded.visit_unique(|node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && let Some(atom) = atoms.get(base)
            && let Some(power) = exponent.to_u32()
        {
            // Polynomial exponents stand for repeated products. Rebuild them with
            // the same constructor as field scaling, not as opaque nested powers.
            powers.push((node.clone(), product_power(atom.clone(), power)));
        }
    });
    atoms.extend(powers);
    Ok(substitute(encoded, &atoms)?)
}

fn product_power(mut base: Expr, mut exponent: u32) -> Expr {
    let mut result = Expr::integer(1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &base;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = Expr::mul([base.clone(), base]);
        }
    }
    result
}

#[cfg(test)]
mod tests;
