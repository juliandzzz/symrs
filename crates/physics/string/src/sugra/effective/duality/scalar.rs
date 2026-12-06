use std::collections::{BTreeMap, HashMap};

use num_traits::ToPrimitive;
use symrs_algebra::{RationalFunction, RationalFunctionError, RationalFunctionMatrix};
use symrs_core::{Expr, ExprView, Symbol, substitute};

use super::{DualityError, Matrix};

/// A local exact field for the rational operations on real background components.
/// Functions and radicals are opaque generators; nothing assumes identities between them.
#[derive(Default)]
pub(super) struct FormalScalars {
    atoms: BTreeMap<Expr, Symbol>,
}

impl FormalScalars {
    pub(super) fn lower(
        &mut self,
        value: &Expr,
    ) -> Result<RationalFunction, RationalFunctionError> {
        match value.view() {
            ExprView::Rational(r) => Ok(RationalFunction::from_rational(r.clone())),
            ExprView::Add(terms) => terms
                .iter()
                .try_fold(RationalFunction::zero(), |sum, term| {
                    sum.add(&self.lower(term)?)
                }),
            ExprView::Mul(factors) => factors
                .iter()
                .try_fold(RationalFunction::one(), |product, factor| {
                    product.mul(&self.lower(factor)?)
                }),
            ExprView::Pow { base, exponent } => {
                let power = exponent
                    .magnitude()
                    .to_u32()
                    .ok_or(RationalFunctionError::ExponentOverflow)?;
                let value = self.lower(base)?.pow(power)?;
                if exponent.sign() == num_bigint::Sign::Minus {
                    value.reciprocal()
                } else {
                    Ok(value)
                }
            }
            ExprView::Symbol(_) | ExprView::Function { .. } | ExprView::RationalPow { .. } => {
                // Remap *all* atoms, so user symbols cannot collide with generated names.
                let index = self.atoms.len();
                let symbol = self
                    .atoms
                    .entry(value.without_conditions())
                    .or_insert_with(|| Symbol::new(format!("sugra_duality_{index}")));
                Ok(RationalFunction::variable(symbol.clone()))
            }
        }
    }

    pub(super) fn lower_matrix(
        &mut self,
        matrix: &Matrix,
    ) -> Result<RationalFunctionMatrix, DualityError> {
        let (rows, columns) = matrix.shape();
        let mut entries = Vec::new();
        for r in 0..rows {
            for c in 0..columns {
                entries.push(match matrix.get(r, c) {
                    Some(value) => self.lower(value)?,
                    None => RationalFunction::zero(),
                });
            }
        }
        Ok(RationalFunctionMatrix::new(rows, columns, entries)?)
    }

    /// Lifting substitutes once, including denominator guards. The caller restores source guards.
    pub(super) fn into_lifter(self) -> impl Fn(&RationalFunction) -> Result<Expr, DualityError> {
        #[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
        let replacements: HashMap<Expr, Expr> = self
            .atoms
            .into_iter()
            .map(|(value, symbol)| (Expr::symbol(symbol.name()), value))
            .collect();
        move |value| Ok(substitute(&value.to_expr()?, &replacements)?)
    }
}

pub(super) fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

pub(super) fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, negate(right)])
}

pub(super) fn square(value: &Expr) -> Expr {
    Expr::mul([value.clone(), value.clone()])
}
