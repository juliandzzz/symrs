//! Algebraic rational-function operations: `together`, `apart`, and `cancel`.

use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_traits::Signed;
use pyo3::prelude::*;
use symrs::{
    Expr, ExprView, RationalFunction, Symbol, partial_fraction_decomposition,
    partial_fraction_decomposition_parametric, substitute,
};

use crate::support::symrs_error;

/// Replaces opaque subexpressions with fresh symbols so rational arithmetic applies.
pub(crate) struct AtomProtector {
    atoms: Vec<(Symbol, Expr)>,
}

impl AtomProtector {
    fn protect(expression: &Expr, reserved: &[Symbol]) -> PyResult<(Expr, Self)> {
        let (mut protected, protector) =
            Self::protect_all(std::slice::from_ref(expression), reserved)?;
        let value = protected.remove(0);
        Ok((value, protector))
    }

    pub(crate) fn protect_all(
        expressions: &[Expr],
        reserved: &[Symbol],
    ) -> PyResult<(Vec<Expr>, Self)> {
        let reserved = reserved
            .iter()
            .chain(expressions.iter().flat_map(Expr::free_symbols_iter))
            .collect::<HashSet<_>>();
        let mut fresh_symbols = (0usize..)
            .map(|index| Symbol::new(format!("__cas_atom_{index}")))
            .filter(|symbol| !reserved.contains(symbol));
        let mut atoms = Vec::new();
        let protected = expressions
            .iter()
            .map(|expression| protect_node(expression, &mut atoms, &mut fresh_symbols))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((protected, Self { atoms }))
    }

    pub(crate) fn restore(&self, expression: &Expr) -> PyResult<Expr> {
        if self.atoms.is_empty() {
            return Ok(expression.clone());
        }
        let mapping = self
            .atoms
            .iter()
            .map(|(symbol, value)| (Expr::symbol(symbol.name()), value.clone()))
            .collect::<HashMap<_, _>>();
        substitute(expression, &mapping).map_err(symrs_error)
    }
}

fn protect_node(
    expression: &Expr,
    atoms: &mut Vec<(Symbol, Expr)>,
    fresh_symbols: &mut impl Iterator<Item = Symbol>,
) -> PyResult<Expr> {
    match expression.view() {
        ExprView::Function { .. } | ExprView::RationalPow { .. } => {
            let key = expression.without_conditions();
            if let Some((existing, _)) = atoms
                .iter()
                .find(|(_, value)| value.without_conditions() == key)
            {
                return Ok(Expr::symbol(existing.name()));
            }
            let symbol = fresh_symbols
                .next()
                .expect("fresh symbol stream is unbounded");
            atoms.push((symbol.clone(), expression.clone()));
            Ok(Expr::symbol(symbol.name()))
        }
        ExprView::Add(terms) => Ok(Expr::add(
            terms
                .iter()
                .map(|term| protect_node(term, atoms, fresh_symbols))
                .collect::<PyResult<Vec<_>>>()?,
        )),
        ExprView::Mul(factors) => Ok(Expr::mul(
            factors
                .iter()
                .map(|factor| protect_node(factor, atoms, fresh_symbols))
                .collect::<PyResult<Vec<_>>>()?,
        )),
        ExprView::Pow { base, exponent } => {
            Expr::pow(protect_node(base, atoms, fresh_symbols)?, exponent.clone())
                .map_err(symrs_error)
        }
        _ => Ok(expression.clone()),
    }
}

fn rational_form(expression: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)
}

/// Combines an additive expression over a single common denominator.
pub(crate) fn together(expression: &Expr) -> PyResult<Expr> {
    let normalized = symrs::combine_fractional_powers(expression, None);
    let (protected, protector) = AtomProtector::protect(&normalized, &[])?;
    let combined = rational_form(&protected)?.to_expr().map_err(symrs_error)?;
    let restored = protector.restore(&combined)?;
    Ok(symrs::combine_fractional_powers(&restored, None))
}

/// Cancels common polynomial factors in every rational subexpression.
pub(crate) fn cancel(expression: &Expr) -> PyResult<Expr> {
    let normalized = symrs::combine_fractional_powers(expression, None);
    let (protected, protector) = AtomProtector::protect(&normalized, &[])?;
    let cancelled = rational_form(&protected)?.to_expr().map_err(symrs_error)?;
    let restored = protector.restore(&cancelled)?;
    Ok(symrs::combine_fractional_powers(&restored, None))
}

/// Splits an expression into `(numerator, denominator)` over a common denominator.
///
/// Negative rational powers such as `(1 + x^2)^(-3/2)` are placed in the denominator
/// with positive exponent so FOC numerator extraction works directly on radical derivatives.
pub(crate) fn as_numer_denom(expression: &Expr) -> PyResult<(Expr, Expr)> {
    let normalized = symrs::combine_fractional_powers(expression, None);
    let reserved: HashSet<Symbol> = normalized.free_symbols_iter().cloned().collect();
    let mut fresh_symbols = (0usize..)
        .map(|index| Symbol::new(format!("__cas_atom_{index}")))
        .filter(|symbol| !reserved.contains(symbol));
    let mut atoms: Vec<(Symbol, Expr)> = Vec::new();
    let protected = protect_for_fraction(&normalized, &mut atoms, &mut fresh_symbols)?;
    let rational = rational_form(&protected)?;
    let protector = AtomProtector { atoms };
    let num_raw = protector.restore(&rational.numerator().to_expr())?;
    let den_raw = protector.restore(&rational.denominator().to_expr())?;
    let conds = expression.domain_conditions().iter().cloned();
    Ok((
        symrs::combine_fractional_powers(&num_raw, None).with_conditions(conds.clone()),
        symrs::combine_fractional_powers(&den_raw, None).with_conditions(conds),
    ))
}

fn protect_for_fraction(
    expression: &Expr,
    atoms: &mut Vec<(Symbol, Expr)>,
    fresh_symbols: &mut impl Iterator<Item = Symbol>,
) -> PyResult<Expr> {
    match expression.view() {
        ExprView::RationalPow { base, exponent } if exponent.is_negative() => {
            let positive =
                Expr::pow_rational(base.clone(), -exponent.clone()).map_err(symrs_error)?;
            let atom = intern_atom(&positive, atoms, fresh_symbols);
            Expr::pow(atom, -1).map_err(symrs_error)
        }
        ExprView::Function {
            function,
            args: [base, exponent],
        } if matches!(function.name(), "real_power" | "principal_power")
            && exponent.as_rational().is_some_and(Signed::is_negative) =>
        {
            let exp = exponent.as_rational().unwrap();
            let positive = Expr::apply(
                function.name(),
                [base.clone(), Expr::from_normalized_rational(-exp.clone())],
            );
            let atom = intern_atom(&positive, atoms, fresh_symbols);
            Expr::pow(atom, -1).map_err(symrs_error)
        }
        ExprView::Function { .. } | ExprView::RationalPow { .. } => {
            Ok(intern_atom(expression, atoms, fresh_symbols))
        }
        ExprView::Add(terms) => Ok(Expr::add(
            terms
                .iter()
                .map(|term| protect_for_fraction(term, atoms, fresh_symbols))
                .collect::<PyResult<Vec<_>>>()?,
        )),
        ExprView::Mul(factors) => Ok(Expr::mul(
            factors
                .iter()
                .map(|factor| protect_for_fraction(factor, atoms, fresh_symbols))
                .collect::<PyResult<Vec<_>>>()?,
        )),
        ExprView::Pow { base, exponent } => Expr::pow(
            protect_for_fraction(base, atoms, fresh_symbols)?,
            exponent.clone(),
        )
        .map_err(symrs_error),
        _ => Ok(expression.clone()),
    }
}

fn intern_atom(
    expression: &Expr,
    atoms: &mut Vec<(Symbol, Expr)>,
    fresh_symbols: &mut impl Iterator<Item = Symbol>,
) -> Expr {
    let key = expression.without_conditions();
    if let Some((existing, _)) = atoms
        .iter()
        .find(|(_, value)| value.without_conditions() == key)
    {
        return Expr::symbol(existing.name());
    }
    let symbol = fresh_symbols
        .next()
        .expect("fresh symbol stream is unbounded");
    atoms.push((symbol.clone(), expression.clone()));
    Expr::symbol(symbol.name())
}

fn fraction_piece(numerator: &Expr, denominator: &Expr, multiplicity: u32) -> PyResult<Expr> {
    let power = Expr::pow(denominator.clone(), -BigInt::from(multiplicity)).map_err(symrs_error)?;
    Ok(Expr::mul([numerator.clone(), power]))
}

/// Decomposes a rational expression into partial fractions with respect to `variable`.
pub(crate) fn apart(expression: &Expr, variable: &Symbol) -> PyResult<Expr> {
    let (protected, protector) =
        AtomProtector::protect(expression, std::slice::from_ref(variable))?;
    let rational = rational_form(&protected)?;
    let univariate = [rational.numerator(), rational.denominator()]
        .iter()
        .all(|polynomial| {
            polynomial
                .variables()
                .iter()
                .all(|symbol| symbol == variable)
        });
    let decomposition = if univariate {
        let decomposition =
            partial_fraction_decomposition(&rational, variable).map_err(symrs_error)?;
        let mut pieces = vec![decomposition.polynomial_part.to_expr()];
        for term in &decomposition.terms {
            pieces.push(fraction_piece(
                &term.numerator.to_expr(),
                &term.denominator.to_expr(),
                term.multiplicity,
            )?);
        }
        Expr::add(pieces)
    } else {
        let decomposition =
            partial_fraction_decomposition_parametric(&rational, variable).map_err(symrs_error)?;
        let mut pieces = vec![decomposition.polynomial_part];
        for term in &decomposition.terms {
            pieces.push(fraction_piece(
                &term.numerator,
                &term.denominator,
                term.multiplicity,
            )?);
        }
        Expr::add(pieces)
    };
    protector.restore(&decomposition)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_atom_names_do_not_collide_with_source_or_reserved_symbols() {
        let existing = Expr::symbol("__cas_atom_0");
        let variable = Symbol::new("__cas_atom_1");
        let opaque = Expr::apply("f", [existing.clone()]);
        let input = Expr::add([existing.clone(), opaque]);
        let (protected, protector) =
            AtomProtector::protect_all(std::slice::from_ref(&input), &[variable]).unwrap();
        assert_eq!(
            protected,
            [Expr::add([existing, Expr::symbol("__cas_atom_2")])]
        );
        assert_eq!(protector.restore(&protected[0]).unwrap(), input);
    }
}
