//! Exact coefficient extraction for scalar differential equations and Lie symmetries.

mod linear_equation;

pub use linear_equation::{
    LinearDeCoefficients, LinearDeError, LinearDeLimits, linear_de_coefficients,
};

use std::collections::BTreeMap;

use num_traits::One;
use symrs_core::TryFold;

use crate::math::{RationalFunctionError, SparseMatrixError, SparseMatrixLimits};
use crate::{
    Expr, ExprError, ExprView, Polynomial, RationalFunction, SparseRationalFunctionMatrix, Symbol,
};

/// Splits a remainder into the coefficient of the dependent variable and the constant term.
pub(super) fn affine_coefficients(
    expression: &Expr,
    dependent: &Symbol,
) -> Result<Option<(Expr, Expr)>, symrs_core::Cancelled> {
    Affine(dependent).try_fold(expression)
}

struct Affine<'a>(&'a Symbol);

impl TryFold for Affine<'_> {
    type Output = Option<(Expr, Expr)>;
    type Error = symrs_core::Cancelled;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<Self::Output>, Self::Error> {
        if !node.contains_symbol(self.0) {
            return Ok(Some(Some((Expr::integer(0), node.clone()))));
        }
        Ok(None)
    }

    fn fold(
        &mut self,
        node: &Expr,
        children: Vec<Self::Output>,
    ) -> Result<Self::Output, Self::Error> {
        let Some(mut parts) = children.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        Ok(match node.view() {
            ExprView::Symbol(symbol) if symbol == self.0 => {
                Some((Expr::integer(1), Expr::integer(0)))
            }
            ExprView::Add(_) => {
                let (linear, constant): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
                Some((Expr::add(linear), Expr::add(constant)))
            }
            ExprView::Mul(factors) => {
                let mut selected = factors
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.contains_symbol(self.0));
                let Some((index, _)) = selected.next() else {
                    return Ok(None);
                };
                if selected.next().is_some() {
                    return Ok(None);
                }
                let (linear, constant) = parts.swap_remove(index);
                let scale = Expr::mul(parts.into_iter().map(|(_, c)| c));
                Some((&scale * linear, scale * constant))
            }
            ExprView::Pow { exponent, .. } if exponent.is_one() => parts.pop(),
            _ => None,
        })
    }
}

/// Each component of a point generator has its own block of monomial coefficients.
pub(super) fn symmetry_basis<const N: usize, G, E>(
    monomials: &[Expr],
    jet_symbols: &[Symbol],
    limits: SparseMatrixLimits,
    resource_limit: E,
    generator: impl Fn([Expr; N]) -> G,
    residual: impl Fn(&G) -> Result<Polynomial, E>,
) -> Result<Vec<G>, E>
where
    E: From<ExprError> + From<RationalFunctionError> + From<SparseMatrixError>,
{
    let Some(count) = N.checked_mul(monomials.len()) else {
        return Err(resource_limit);
    };
    let columns = (0..count).map(|column| {
        symrs_core::check_cancelled().map_err(SparseMatrixError::from)?;
        let mut components = std::array::from_fn(|_| Expr::integer(0));
        components[column / monomials.len()] = monomials[column % monomials.len()].clone();
        residual(&generator(components))
    });
    let matrix = determining_matrix(columns, jet_symbols, limits, resource_limit)?;
    let basis = matrix.nullspace_basis_with_limits(limits)?;
    let mut generators = Vec::with_capacity(basis.columns());
    for column in 0..basis.columns() {
        symrs_core::check_cancelled().map_err(SparseMatrixError::from)?;
        let mut terms: [Vec<Expr>; N] = std::array::from_fn(|_| Vec::new());
        for (component, terms) in terms.iter_mut().enumerate() {
            for (index, monomial) in monomials.iter().enumerate() {
                if let Some(coefficient) = basis.get(component * monomials.len() + index, column) {
                    terms.push(Expr::mul([coefficient.to_expr()?, monomial.clone()]));
                }
            }
        }
        generators.push(generator(terms.map(Expr::add)));
    }
    Ok(generators)
}

// Match jet monomials row by row, retaining all other symbols in the coefficient field.
pub(super) fn determining_matrix<E>(
    columns: impl ExactSizeIterator<Item = Result<Polynomial, E>>,
    jet_symbols: &[Symbol],
    limits: SparseMatrixLimits,
    resource_limit: E,
) -> Result<SparseRationalFunctionMatrix, E>
where
    E: From<ExprError> + From<RationalFunctionError> + From<SparseMatrixError>,
{
    let column_count = columns.len();
    let mut row_indices = BTreeMap::new();
    let mut entries: BTreeMap<(usize, usize), Vec<Expr>> = BTreeMap::new();
    let mut remaining_terms = limits.max_input_entries;
    for (column, polynomial) in columns.enumerate() {
        let polynomial = polynomial?;
        let Some(remaining) = remaining_terms.checked_sub(polynomial.term_count()) else {
            return Err(resource_limit);
        };
        remaining_terms = remaining;
        let positions: Vec<_> = polynomial
            .variables()
            .iter()
            .map(|symbol| jet_symbols.iter().position(|jet| jet == symbol))
            .collect();
        let mut jet_powers = vec![0; jet_symbols.len()];
        for (powers, coefficient) in polynomial.terms() {
            symrs_core::check_cancelled().map_err(SparseMatrixError::from)?;
            let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
            for ((symbol, &power), &position) in
                polynomial.variables().iter().zip(powers).zip(&positions)
            {
                if let Some(position) = position {
                    jet_powers[position] = power;
                } else if power != 0 {
                    factors.push(Expr::pow(Expr::symbol(symbol.name()), power)?);
                }
            }
            let row = match row_indices.get(&jet_powers) {
                Some(&row) => row,
                None => {
                    let row = row_indices.len();
                    row_indices.insert(jet_powers.clone(), row);
                    row
                }
            };
            entries
                .entry((row, column))
                .or_default()
                .push(Expr::mul(factors));
        }
    }
    let entries = entries
        .into_iter()
        .map(|((row, column), terms)| {
            Ok((
                row,
                column,
                RationalFunction::from_expr_algebraic(&Expr::add(terms))?,
            ))
        })
        .collect::<Result<Vec<_>, RationalFunctionError>>()?;
    Ok(SparseRationalFunctionMatrix::from_triplets_with_limits(
        row_indices.len(),
        column_count,
        entries,
        limits,
    )?)
}
