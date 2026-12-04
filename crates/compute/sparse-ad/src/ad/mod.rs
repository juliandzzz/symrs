//! Structural and graph-compressed symbolic differentiation.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::DifferentiationError;
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

use super::coloring::{Coloring, WorkBudget, WorkLimit};

mod expressions;

use expressions::{collect_symbols, directional, gradient, simplify_derivative, value_support};

pub use super::coloring::{MAX_DIMENSION, MAX_NONZEROS, MAX_WORK, SparsityError, SparsityPattern};

/// Maximum depth of the value-and-restriction expression DAG.
pub const MAX_EXPRESSION_DEPTH: usize = 128;

/// Failure to build or evaluate a sparse derivative.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SparseAdError {
    #[error("duplicate differentiation variable {0:?}")]
    DuplicateVariable(Symbol),
    #[error("expression DAG depth exceeds {MAX_EXPRESSION_DEPTH}")]
    ExpressionDepth,
    #[error(transparent)]
    Sparsity(#[from] SparsityError),
    #[error(transparent)]
    Budget(#[from] WorkLimit),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Exact derivative values stored in the matching CSR entry order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseMatrix {
    pattern: SparsityPattern,
    values: Vec<Expr>,
}

impl SparseMatrix {
    pub fn pattern(&self) -> &SparsityPattern {
        &self.pattern
    }

    pub fn values(&self) -> &[Expr] {
        &self.values
    }
}

/// Finds the potential Jacobian entries from the expression value DAG.
/// Symbols occurring only in restrictions do not introduce structural entries.
///
/// # Errors
/// Returns a typed error for repeated variables or exceeded resource limits.
pub fn jacobian_pattern(
    equations: &[Expr],
    variables: &[Symbol],
) -> Result<SparsityPattern, SparseAdError> {
    let variables = Variables::new(equations.len(), variables)?;
    Ok(analyze(equations, &variables, &mut WorkBudget::new())?.0)
}

/// Computes the sparse Jacobian using one directional seed per column color.
/// Structurally present entries can simplify to zero. A missing entry is zero
/// wherever the corresponding source equation is defined.
///
/// # Errors
/// Returns an error for repeated variables, exceeded resource limits, or failed
/// symbolic differentiation or substitution.
pub fn sparse_jacobian(
    equations: &[Expr],
    variables: &[Symbol],
) -> Result<SparseMatrix, SparseAdError> {
    let mut work = WorkBudget::new();
    let variables = Variables::new(equations.len(), variables)?;
    let (pattern, occupied) = analyze(equations, &variables, &mut work)?;
    let colors = pattern.color_columns_with_budget(&mut work)?;
    let seed = fresh_seed(&occupied);
    let packed = compress(
        equations,
        &pattern,
        &colors,
        variables.symbols,
        &seed,
        &mut work,
    )?;
    let colors = colors.colors();
    let values = (0..pattern.rows())
        .flat_map(|row| {
            let slots = &packed[row];
            pattern
                .row(row)
                .iter()
                .map(move |&col| slots[&colors[col]].value.clone())
        })
        .collect();
    Ok(SparseMatrix { pattern, values })
}

/// Computes a row-compressed Jacobian through symbolic vector–Jacobian
/// products. A row color supplies a unit covector on its rows, so its packed
/// values are the gradient of the sum of those equations. Each column has
/// at most one contributor per color and is recovered without subtraction.
/// This form is defined on the joint source domain of the residual vector.
pub fn sparse_jacobian_by_rows(
    equations: &[Expr],
    variables: &[Symbol],
) -> Result<SparseMatrix, SparseAdError> {
    let mut work = WorkBudget::new();
    let layout = Variables::new(equations.len(), variables)?;
    let (pattern, _) = analyze(equations, &layout, &mut work)?;
    let coloring = pattern.transpose().color_columns_with_budget(&mut work)?;
    let mut seeds = vec![Vec::new(); coloring.color_count()];
    for (row, &color) in coloring.colors().iter().enumerate() {
        if !pattern.row(row).is_empty() {
            seeds[color].push(row);
        }
    }
    let mut values = vec![Expr::integer(0); pattern.column_indices().len()];
    for rows in seeds.into_iter().filter(|rows| !rows.is_empty()) {
        unpack_row_seed(
            &rows,
            equations,
            &pattern,
            variables,
            &mut values,
            &mut work,
        )?;
    }
    Ok(SparseMatrix { pattern, values })
}

/// Computes the full symmetric sparse Hessian via star-colored gradient directions.
/// For each edge, the star property provides a singleton slot at one endpoint;
/// that exact expression is used for both symmetric entries without subtraction.
/// Missing entries are zero on the domain of the derivatives.
///
/// # Errors
/// Returns an error for repeated variables, exceeded resource limits, or failed
/// symbolic differentiation or substitution.
pub fn sparse_hessian(
    objective: &Expr,
    variables: &[Symbol],
) -> Result<SparseMatrix, SparseAdError> {
    let mut work = WorkBudget::new();
    let variables = Variables::new(variables.len(), variables)?;
    let gradient = gradient(objective, &variables, &mut work)?;
    let (pattern, occupied) = analyze(&gradient, &variables, &mut work)?;
    let pattern = symmetric_union(pattern, &mut work)?;
    let colors = pattern.star_color_symmetric(&mut work)?;
    let seed = fresh_seed(&occupied);
    let packed = compress(
        &gradient,
        &pattern,
        &colors,
        variables.symbols,
        &seed,
        &mut work,
    )?;
    let values = recover_hessian(&pattern, &colors, &packed);
    Ok(SparseMatrix { pattern, values })
}

pub(crate) fn sparse_gradient(
    objective: &Expr,
    variables: &[Symbol],
) -> Result<Vec<Expr>, SparseAdError> {
    let variables = Variables::new(variables.len(), variables)?;
    gradient(objective, &variables, &mut WorkBudget::new())
}

pub(crate) fn bounded_free_symbols(
    expressions: &[Expr],
) -> Result<BTreeSet<Symbol>, SparseAdError> {
    let mut work = WorkBudget::new();
    let mut symbols = BTreeSet::new();
    for expr in expressions {
        collect_symbols(expr, &mut symbols, &mut work)?;
    }
    Ok(symbols)
}

struct Variables<'a> {
    symbols: &'a [Symbol],
    indices: BTreeMap<&'a Symbol, usize>,
}

impl<'a> Variables<'a> {
    fn new(rows: usize, symbols: &'a [Symbol]) -> Result<Self, SparseAdError> {
        SparsityPattern::check_dimensions(rows, symbols.len())?;
        let mut indices = BTreeMap::new();
        for (index, symbol) in symbols.iter().enumerate() {
            if indices.insert(symbol, index).is_some() {
                return Err(SparseAdError::DuplicateVariable(symbol.clone()));
            }
        }
        Ok(Self { symbols, indices })
    }
}

fn analyze(
    equations: &[Expr],
    variables: &Variables<'_>,
    work: &mut WorkBudget,
) -> Result<(SparsityPattern, BTreeSet<Symbol>), SparseAdError> {
    work.charge(equations.len() + variables.symbols.len())?;
    let mut occupied = variables.symbols.iter().cloned().collect::<BTreeSet<_>>();
    let mut rows = Vec::with_capacity(equations.len());
    let mut nonzeros = 0;
    for eq in equations {
        collect_symbols(eq, &mut occupied, work)?;
        let row = value_support(eq, variables, work)?;
        nonzeros += row.len();
        SparsityPattern::check_nonzeros(nonzeros)?;
        rows.push(row);
    }
    Ok((
        SparsityPattern::from_sorted_rows(variables.symbols.len(), rows),
        occupied,
    ))
}

fn symmetric_union(
    pattern: SparsityPattern,
    work: &mut WorkBudget,
) -> Result<SparsityPattern, SparseAdError> {
    let n = pattern.rows();
    let mut rows = vec![BTreeSet::new(); n];
    let mut nonzeros = 0;
    for row in 0..n {
        work.charge(2 * pattern.row(row).len())?;
        for &col in pattern.row(row) {
            nonzeros += usize::from(rows[row].insert(col)) + usize::from(rows[col].insert(row));
            SparsityPattern::check_nonzeros(nonzeros)?;
        }
    }
    Ok(SparsityPattern::from_sorted_rows(n, rows))
}

fn fresh_seed(occupied: &BTreeSet<Symbol>) -> Symbol {
    (0..=occupied.len())
        .map(|index| Symbol::new(format!("__symrs_sparse_seed_{index}")))
        .find(|seed| !occupied.contains(seed))
        .expect("one more candidate than the number of occupied names")
}

fn unpack_row_seed(
    rows: &[usize],
    equations: &[Expr],
    pattern: &SparsityPattern,
    variables: &[Symbol],
    values: &mut [Expr],
    work: &mut WorkBudget,
) -> Result<(), SparseAdError> {
    let mut targets = BTreeMap::new();
    for &row in rows {
        let columns = pattern.row(row);
        work.charge(columns.len())?;
        for (index, &column) in columns.iter().enumerate() {
            let prior = targets.insert(column, pattern.row_offsets()[row] + index);
            assert!(
                prior.is_none(),
                "row coloring certifies one contributor per column"
            );
        }
    }
    let symbols = targets
        .keys()
        .map(|&column| variables[column].clone())
        .collect::<Vec<_>>();
    let active = Variables::new(1, &symbols)?;
    let source = rows.iter().map(|&row| &equations[row]).sum();
    for (slot, expression) in targets.into_values().zip(gradient(&source, &active, work)?) {
        values[slot] = simplify_derivative(&expression, work)?;
    }
    Ok(())
}

struct Slot {
    value: Expr,
    singleton: bool,
}

fn compress(
    equations: &[Expr],
    pattern: &SparsityPattern,
    colors: &Coloring,
    variables: &[Symbol],
    seed: &Symbol,
    work: &mut WorkBudget,
) -> Result<Vec<BTreeMap<usize, Slot>>, SparseAdError> {
    work.charge(pattern.column_indices().len())?;
    equations
        .iter()
        .enumerate()
        .map(|(row, eq)| {
            // This row only needs the part of each global seed in its support.
            let mut groups = BTreeMap::<usize, Vec<&Symbol>>::new();
            for &column in pattern.row(row) {
                groups
                    .entry(colors.colors()[column])
                    .or_default()
                    .push(&variables[column]);
            }
            groups
                .into_iter()
                .map(|(color, symbols)| {
                    Ok((
                        color,
                        Slot {
                            value: directional(eq, &symbols, seed, work)?,
                            singleton: symbols.len() == 1,
                        },
                    ))
                })
                .collect()
        })
        .collect()
}

fn recover_hessian(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    packed: &[BTreeMap<usize, Slot>],
) -> Vec<Expr> {
    let colors = coloring.colors();
    (0..pattern.rows())
        .flat_map(|row| {
            pattern.row(row).iter().map(move |&col| {
                let (a, b) = (row.min(col), row.max(col));
                let direct = &packed[a][&colors[b]];
                if direct.singleton {
                    direct.value.clone()
                } else {
                    let transposed = &packed[b][&colors[a]];
                    // Two nonsingleton endpoints would give a bichromatic P4.
                    assert!(
                        transposed.singleton,
                        "star coloring certifies a singleton at one endpoint"
                    );
                    transposed.value.clone()
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
