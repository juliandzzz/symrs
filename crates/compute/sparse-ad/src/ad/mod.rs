//! Structural and graph-compressed symbolic differentiation.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::DifferentiationError;
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

use super::coloring::{Coloring, WorkBudget, WorkLimit};

mod absolute;
mod expressions;

pub use super::coloring::{MAX_DIMENSION, MAX_NONZEROS, MAX_WORK, SparsityError, SparsityPattern};
use expressions::{collect_symbols, directional, gradient, simplify_derivative, value_support};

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
    #[error("absolute value requires a real argument: {0}")]
    NonrealAbsolute(Expr),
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
    let equations = realified(equations)?;
    let variables = Variables::new(equations.len(), variables)?;
    Ok(analyze(&equations, &variables, &mut WorkBudget::new())?.0)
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
    let sources = equations;
    let provenances: Vec<_> = sources
        .iter()
        .map(|source| absolute::Provenance::new(std::slice::from_ref(source), 1))
        .collect();
    let equations = realified(equations)?;
    let variables = Variables::new(equations.len(), variables)?;
    let (pattern, occupied) = analyze(&equations, &variables, &mut work)?;
    let colors = pattern.color_columns_with_budget(&mut work)?;
    let seed = fresh_seed(&occupied);
    let packed = compress(
        &equations,
        &pattern,
        &colors,
        variables.symbols,
        &seed,
        &mut work,
    )?;
    let colors = colors.colors();
    let mut values = Vec::with_capacity(pattern.column_indices().len());
    for row in 0..pattern.rows() {
        let slots = &packed[row];
        for &column in pattern.row(row) {
            values.push(absolute::normalize(
                &slots[&colors[column]].value,
                &provenances[row],
            )?);
        }
    }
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
    let sources = equations;
    let provenance = absolute::Provenance::new(sources, 1);
    let equations = realified(equations)?;
    let layout = Variables::new(equations.len(), variables)?;
    let (pattern, _) = analyze(&equations, &layout, &mut work)?;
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
            &equations,
            &pattern,
            variables,
            &mut values,
            &mut work,
        )?;
    }
    Ok(SparseMatrix {
        pattern,
        values: normalized(values, &provenance)?,
    })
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
    let source = objective;
    let provenance = absolute::Provenance::new(std::slice::from_ref(source), 2);
    let objective = absolute::realify(objective)?;
    let variables = Variables::new(variables.len(), variables)?;
    let gradient = gradient(&objective, &variables, &mut work)?;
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
    let values = normalized(recover_hessian(&pattern, &colors, &packed), &provenance)?;
    Ok(SparseMatrix { pattern, values })
}

pub(crate) fn sparse_gradient(
    objective: &Expr,
    variables: &[Symbol],
) -> Result<Vec<Expr>, SparseAdError> {
    let source = objective;
    let provenance = absolute::Provenance::new(std::slice::from_ref(source), 1);
    let objective = absolute::realify(objective)?;
    let variables = Variables::new(variables.len(), variables)?;
    let values = gradient(&objective, &variables, &mut WorkBudget::new())?;
    normalized(values, &provenance)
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

fn realified(expressions: &[Expr]) -> Result<Vec<Expr>, SparseAdError> {
    expressions.iter().map(absolute::realify).collect()
}

fn normalized(
    values: impl IntoIterator<Item = Expr>,
    provenance: &absolute::Provenance,
) -> Result<Vec<Expr>, SparseAdError> {
    values
        .into_iter()
        .map(|value| absolute::normalize(&value, provenance))
        .collect()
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
mod tests {
    use super::*;
    use crate::coloring::{color_columns, color_rows, star_color_hessian};
    use symrs::math::{differentiate, simplify_full};
    use symrs_core::DomainCondition;

    #[test]
    fn rectangular_chain_jacobian_uses_two_colors_and_exact_entries() {
        let (x, vars) = symbols(25);
        let equations = x
            .windows(2)
            .map(|pair| Expr::add([square(&pair[0]), Expr::apply("sin", [pair[1].clone()])]))
            .collect::<Vec<_>>();
        let result = sparse_jacobian(&equations, &vars).unwrap();
        assert_eq!(
            result.pattern(),
            &jacobian_pattern(&equations, &vars).unwrap()
        );
        assert_eq!(result.pattern().rows(), 24);
        assert_eq!(result.pattern().cols(), 25);
        assert_eq!(result.values().len(), 48);
        assert_eq!(color_columns(result.pattern()).unwrap().color_count(), 2);
        assert_matches_entrywise(&result, &equations, &vars);
        assert_eq!(color_rows(result.pattern()).unwrap().color_count(), 2);
        assert_eq!(sparse_jacobian_by_rows(&equations, &vars).unwrap(), result);
    }

    #[test]
    fn nonlinear_tridiagonal_hessian_recovers_bit_exactly_in_three_colors() {
        let (x, vars) = symbols(24);
        let objective = Expr::add(x.windows(2).map(|pair| {
            let u = &pair[0];
            let v = &pair[1];
            Expr::add([
                Expr::pow(u.clone(), 3).unwrap(),
                Expr::mul([square(u), v.clone()]),
                Expr::mul([u.clone(), square(v)]),
            ])
        }));
        let result = sparse_hessian(&objective, &vars).unwrap();
        assert_eq!(result.values().len(), 3 * vars.len() - 2);
        let colors = star_color_hessian(result.pattern()).unwrap();
        assert!(colors.color_count() <= 3);
        let direct_gradient = vars
            .iter()
            .map(|v| differentiate(&objective, v).unwrap())
            .collect::<Vec<_>>();
        assert_matches_entrywise(&result, &direct_gradient, &vars);
        let gradient = Variables::new(vars.len(), &vars)
            .and_then(|v| super::gradient(&objective, &v, &mut WorkBudget::new()))
            .unwrap();
        let packed = compress(
            &gradient,
            result.pattern(),
            &colors,
            &vars,
            &Symbol::new("test_seed"),
            &mut WorkBudget::new(),
        )
        .unwrap();
        let [first, middle, last, ..] = colors.colors() else {
            unreachable!("24 variables")
        };
        assert_eq!(first, last);
        assert_ne!(first, middle);
        assert!(!packed[1][first].singleton);
        let expected_sum = Expr::add([
            differentiate(&direct_gradient[1], &vars[0]).unwrap(),
            differentiate(&direct_gradient[1], &vars[2]).unwrap(),
        ]);
        assert_eq!(packed[1][first].value, expected_sum);
    }

    #[test]
    fn sparse_nlp_has_exact_hessian_and_jacobian_through_star_center() {
        let (x, vars) = symbols(6);
        let center = &x[1];
        let constraints = vec![
            Expr::add([square(&x[0]), x[1].clone()]),
            Expr::add([
                x[1].clone(),
                Expr::apply("sin", [x[3].clone()]),
                x[4].clone(),
            ]),
            Expr::integer(2),
        ];
        let objective = Expr::add(
            (0..x.len())
                .filter(|&i| i != 1 && i != 4)
                .map(|i| Expr::mul([Expr::apply("sin", [center.clone()]), square(&x[i])])),
        );
        let jacobian = sparse_jacobian(&constraints, &vars).unwrap();
        assert_eq!(jacobian.pattern().row_offsets(), &[0, 2, 5, 5]);
        assert_matches_entrywise(&jacobian, &constraints, &vars);
        let hessian = sparse_hessian(&objective, &vars).unwrap();
        assert_eq!(
            star_color_hessian(hessian.pattern()).unwrap().color_count(),
            2
        );
        let gradient = vars
            .iter()
            .map(|v| differentiate(&objective, v).unwrap())
            .collect::<Vec<_>>();
        assert_matches_entrywise(&hessian, &gradient, &vars);
    }

    #[test]
    fn ignores_guard_only_symbols_but_preserves_source_domains_and_seed_collision() {
        let reserved_seed = Expr::symbol("__symrs_sparse_seed_0");
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let expr =
            Expr::pow(x.clone(), -1)
                .unwrap()
                .with_domain_condition(DomainCondition::predicate(
                    "example::independent",
                    [reserved_seed.clone(), y.clone()],
                ));
        let vars = [
            x.as_symbol().unwrap().clone(),
            y.as_symbol().unwrap().clone(),
        ];
        let complete = bounded_free_symbols(std::slice::from_ref(&expr)).unwrap();
        assert_eq!(
            complete,
            vars.iter()
                .cloned()
                .chain(reserved_seed.as_symbol().cloned())
                .collect()
        );
        let jac = sparse_jacobian(std::slice::from_ref(&expr), &vars).unwrap();
        assert_eq!(jac.pattern().column_indices(), &[0]);
        assert_matches_entrywise(&jac, std::slice::from_ref(&expr), &vars);
        let hessian = sparse_hessian(&expr, &vars).unwrap();
        assert_eq!(hessian.pattern().column_indices(), &[0]);
        assert_matches_entrywise(
            &hessian,
            &[differentiate(&expr, &vars[0]).unwrap(), Expr::integer(0)],
            &vars,
        );
    }

    #[test]
    fn empty_inputs_and_duplicate_variables_have_explicit_contracts() {
        let (exprs, vars) = symbols(2);
        let no_rows = sparse_jacobian(&[], &vars).unwrap();
        assert_eq!(no_rows.pattern().row_offsets(), &[0]);
        assert_eq!(no_rows.pattern().cols(), 2);
        let no_cols = sparse_jacobian(&exprs, &[]).unwrap();
        assert_eq!(no_cols.pattern().row_offsets(), &[0, 0, 0]);
        assert_eq!(no_cols.pattern().cols(), 0);
        assert!(no_cols.values().is_empty());
        let duplicated = [vars[0].clone(), vars[0].clone()];
        assert_eq!(
            jacobian_pattern(&exprs, &duplicated),
            Err(SparseAdError::DuplicateVariable(vars[0].clone()))
        );
        assert_eq!(
            sparse_hessian(&exprs[0], &duplicated),
            Err(SparseAdError::DuplicateVariable(vars[0].clone()))
        );
        let unknown = Expr::apply("unknown_head", [exprs[0].clone()]);
        assert!(matches!(
            sparse_jacobian(&[unknown], &vars),
            Err(SparseAdError::Differentiation(
                DifferentiationError::UnsupportedFunction { .. }
            ))
        ));
    }

    #[test]
    fn limits_check_guard_depth_and_product_work_before_calculus() {
        let (atoms, vars) = symbols(2_900);
        let deep = (0..MAX_EXPRESSION_DEPTH)
            .fold(atoms[0].clone(), |child, _| Expr::apply("opaque", [child]));
        let guarded = atoms[0].with_domain_condition(DomainCondition::NonZero(deep));
        assert_eq!(
            sparse_jacobian(&[guarded], &vars[..1]),
            Err(SparseAdError::ExpressionDepth)
        );
        let wide_product = Expr::mul(atoms);
        assert_eq!(
            sparse_jacobian(&[wide_product], &vars[..1]),
            Err(SparseAdError::Budget(WorkLimit))
        );
    }

    #[test]
    fn structural_analysis_visits_shared_dags_without_expanding_paths() {
        let (atoms, vars) = symbols(1);
        let shared = (0..96).fold(atoms[0].clone(), |node, _| {
            Expr::apply("opaque", [node.clone(), node])
        });
        let pattern = jacobian_pattern(std::slice::from_ref(&shared), &vars).unwrap();
        assert_eq!(pattern.column_indices(), &[0]);

        let deep = (0..32).fold(shared.clone(), |node, _| Expr::apply("opaque", [node]));
        let shared_on_two_paths = Expr::apply("opaque", [deep, shared]);
        assert_eq!(
            jacobian_pattern(&[shared_on_two_paths], &vars),
            Err(SparseAdError::ExpressionDepth)
        );
    }

    fn symbols(n: usize) -> (Vec<Expr>, Vec<Symbol>) {
        let vars = (0..n)
            .map(|i| Symbol::new(format!("x{i}")))
            .collect::<Vec<_>>();
        let expressions = vars.iter().map(|var| Expr::symbol(var.name())).collect();
        (expressions, vars)
    }

    fn square(expr: &Expr) -> Expr {
        Expr::pow(expr.clone(), 2).unwrap()
    }

    fn assert_matches_entrywise(matrix: &SparseMatrix, functions: &[Expr], vars: &[Symbol]) {
        for (row, function) in functions.iter().enumerate() {
            let start = matrix.pattern().row_offsets()[row];
            let columns = matrix.pattern().row(row);
            for (col, var) in vars.iter().enumerate() {
                let expected = simplify_full(&differentiate(function, var).unwrap(), None);
                match columns.binary_search(&col) {
                    Ok(offset) => assert_eq!(
                        matrix.values()[start + offset],
                        expected,
                        "entry ({row}, {col})"
                    ),
                    Err(_) => assert_eq!(
                        expected.as_rational(),
                        Expr::integer(0).as_rational(),
                        "missing ({row}, {col})"
                    ),
                }
            }
        }
    }
}
