//! Structural and graph-compressed symbolic differentiation.

use std::collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry};

use symrs::math::DifferentiationError;
use symrs_core::{BudgetExceeded, Expr, ExprError, Symbol, WorkGuard};
use thiserror::Error;

use super::coloring::{Coloring, JacobianColoring, JacobianSeed};

mod absolute;
mod batch;
mod expressions;

pub use super::coloring::{
    MAX_DIMENSION, MAX_NONZEROS, SparseAdLimits, SparsityError, SparsityPattern,
};
pub use batch::SparseBatchError;
use expressions::{collect_symbols, directional, gradient, simplify_derivative, value_support};

/// Failure to build or evaluate a sparse derivative.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SparseAdError {
    #[error("duplicate differentiation variable {0:?}")]
    DuplicateVariable(Symbol),
    #[error("expression DAG depth exceeds the configured limit")]
    ExpressionDepth,
    #[error(transparent)]
    Sparsity(#[from] SparsityError),
    #[error(transparent)]
    Budget(#[from] BudgetExceeded),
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
    /// Stores one entry per row (including zeros) so a vector kernel preserves
    /// the original output positions, even for identically zero equations.
    pub fn column(values: Vec<Expr>) -> Result<Self, SparseAdError> {
        let rows = values.len();
        SparsityPattern::check_dimensions(rows, 1)?;
        let pattern = SparsityPattern::from_csr(rows, 1, (0..=rows).collect(), vec![0; rows])?;
        Ok(Self { pattern, values })
    }

    /// Remove exactly zero entries without dropping restrictions carried by a
    /// guarded zero. The remaining values preserve their original CSR order.
    pub fn without_exact_zeros(self) -> Result<Self, SparseAdError> {
        let mut offsets = Vec::with_capacity(self.pattern.rows() + 1);
        let mut columns = Vec::new();
        let mut values = Vec::new();
        let mut source = self.values.into_iter();
        offsets.push(0);
        for row in 0..self.pattern.rows() {
            symrs_core::check_cancelled().map_err(BudgetExceeded::from)?;
            for &column in self.pattern.row(row) {
                let value = source.next().expect("one value per CSR entry");
                if !value.is_zero() || !value.domain_conditions().is_empty() {
                    columns.push(column);
                    values.push(value);
                }
            }
            offsets.push(values.len());
        }
        let pattern =
            SparsityPattern::from_csr(self.pattern.rows(), self.pattern.cols(), offsets, columns)?;
        Ok(Self { pattern, values })
    }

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
    jacobian_pattern_with_limits(equations, variables, SparseAdLimits::default())
}

/// Like [`jacobian_pattern`], with explicit work and expression depth limits.
pub fn jacobian_pattern_with_limits(
    equations: &[Expr],
    variables: &[Symbol],
    limits: SparseAdLimits,
) -> Result<SparsityPattern, SparseAdError> {
    let mut ctx = AdContext::new(limits);
    let variables = Variables::new(equations.len(), variables)?;
    let equations = realified(equations, &mut ctx)?;
    Ok(analyze(&equations, &variables, &mut ctx)?.0)
}

/// Computes the sparse Jacobian with the selected forward, reverse or mixed
/// [`SparsityPattern::color_jacobian`] plan, preserving per-row domains.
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
    sparse_jacobian_with_limits(equations, variables, SparseAdLimits::default())
}

/// Like [`sparse_jacobian`], with explicit work and expression depth limits.
pub fn sparse_jacobian_with_limits(
    equations: &[Expr],
    variables: &[Symbol],
    limits: SparseAdLimits,
) -> Result<SparseMatrix, SparseAdError> {
    jacobian(
        equations,
        variables,
        limits,
        SparsityPattern::color_jacobian_with_budget,
    )
}

/// Computes a row-compressed Jacobian through symbolic vector–Jacobian
/// products. A row color supplies a unit covector on its rows, so its packed
/// values are the gradient of the sum of those equations. Each column has
/// at most one contributor per color and is recovered without subtraction.
/// As with [`sparse_jacobian`], source restrictions remain local to each row.
pub fn sparse_jacobian_by_rows(
    equations: &[Expr],
    variables: &[Symbol],
) -> Result<SparseMatrix, SparseAdError> {
    sparse_jacobian_by_rows_with_limits(equations, variables, SparseAdLimits::default())
}

/// Like [`sparse_jacobian_by_rows`], with explicit work and expression depth limits.
pub fn sparse_jacobian_by_rows_with_limits(
    equations: &[Expr],
    variables: &[Symbol],
    limits: SparseAdLimits,
) -> Result<SparseMatrix, SparseAdError> {
    jacobian(
        equations,
        variables,
        limits,
        SparsityPattern::reverse_jacobian_with_budget,
    )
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
    sparse_hessian_with_limits(objective, variables, SparseAdLimits::default())
}

/// Like [`sparse_hessian`], with explicit work and expression depth limits.
pub fn sparse_hessian_with_limits(
    objective: &Expr,
    variables: &[Symbol],
    limits: SparseAdLimits,
) -> Result<SparseMatrix, SparseAdError> {
    let mut ctx = AdContext::new(limits);
    let source = objective;
    let variables = Variables::new(variables.len(), variables)?;
    let objective = absolute::realify(source, &mut ctx)?;
    let provenance = absolute::Provenance::new(std::slice::from_ref(source), 2);
    let gradient = gradient(&objective, &variables, &mut ctx)?;
    let (pattern, occupied) = analyze(&gradient, &variables, &mut ctx)?;
    let pattern = symmetric_union(pattern, &mut ctx)?;
    let colors = pattern.star_color_symmetric(&mut ctx.work)?;
    let seed = fresh_seed(&occupied);
    let packed = compress(
        &gradient,
        &pattern,
        &colors,
        variables.symbols,
        &seed,
        &mut ctx,
    )?;
    let values = normalized(recover_hessian(&pattern, &colors, &packed), &provenance)?;
    Ok(SparseMatrix { pattern, values })
}

pub(crate) fn sparse_gradient(
    objective: &Expr,
    variables: &[Symbol],
) -> Result<Vec<Expr>, SparseAdError> {
    let mut ctx = AdContext::new(SparseAdLimits::unbounded());
    let source = objective;
    let variables = Variables::new(variables.len(), variables)?;
    let objective = absolute::realify(source, &mut ctx)?;
    let provenance = absolute::Provenance::new(std::slice::from_ref(source), 1);
    let values = gradient(&objective, &variables, &mut ctx)?;
    normalized(values, &provenance)
}

pub(crate) fn bounded_free_symbols(
    expressions: &[Expr],
) -> Result<BTreeSet<Symbol>, SparseAdError> {
    let mut ctx = AdContext::new(SparseAdLimits::unbounded());
    let mut symbols = BTreeSet::new();
    for expr in expressions {
        collect_symbols(expr, &mut symbols, &mut ctx)?;
    }
    Ok(symbols)
}

struct AdContext {
    work: WorkGuard,
    max_expression_depth: usize,
}

impl AdContext {
    fn new(limits: SparseAdLimits) -> Self {
        Self {
            work: limits.work_guard(),
            max_expression_depth: limits.max_expression_depth,
        }
    }
}

struct Variables<'a> {
    symbols: &'a [Symbol],
    indices: BTreeMap<&'a Symbol, usize>,
}

fn realified(expressions: &[Expr], ctx: &mut AdContext) -> Result<Vec<Expr>, SparseAdError> {
    expressions
        .iter()
        .map(|expr| absolute::realify(expr, ctx))
        .collect()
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
    ctx: &mut AdContext,
) -> Result<(SparsityPattern, BTreeSet<Symbol>), SparseAdError> {
    ctx.work.charge(equations.len() + variables.symbols.len())?;
    let mut occupied = variables.symbols.iter().cloned().collect::<BTreeSet<_>>();
    let mut rows = Vec::with_capacity(equations.len());
    let mut nonzeros = 0usize;
    for eq in equations {
        collect_symbols(eq, &mut occupied, ctx)?;
        let row = value_support(eq, variables, ctx)?;
        nonzeros = nonzeros
            .checked_add(row.len())
            .ok_or(BudgetExceeded::Overflow)?;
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
    ctx: &mut AdContext,
) -> Result<SparsityPattern, SparseAdError> {
    let n = pattern.rows();
    let mut rows = vec![BTreeSet::new(); n];
    let mut nonzeros = 0usize;
    for row in 0..n {
        ctx.work.charge(2 * pattern.row(row).len())?;
        for &col in pattern.row(row) {
            let added = usize::from(rows[row].insert(col)) + usize::from(rows[col].insert(row));
            nonzeros = nonzeros
                .checked_add(added)
                .ok_or(BudgetExceeded::Overflow)?;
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

fn jacobian(
    sources: &[Expr],
    variables: &[Symbol],
    limits: SparseAdLimits,
    color: fn(&SparsityPattern, &mut WorkGuard) -> Result<JacobianColoring, BudgetExceeded>,
) -> Result<SparseMatrix, SparseAdError> {
    let mut ctx = AdContext::new(limits);
    let layout = Variables::new(sources.len(), variables)?;
    let equations = realified(sources, &mut ctx)?;
    let (pattern, occupied) = analyze(&equations, &layout, &mut ctx)?;
    let plan = color(&pattern, &mut ctx.work)?;
    let mut forward = vec![Vec::new(); plan.forward_color_count()];
    let mut reverse = vec![Vec::new(); plan.reverse_color_count()];
    for row in 0..pattern.rows() {
        ctx.work.charge(1 + pattern.row(row).len())?;
        for slot in pattern.row_offsets()[row]..pattern.row_offsets()[row + 1] {
            match plan.seeds()[slot] {
                JacobianSeed::Forward(c) => forward[c].push((row, slot)),
                JacobianSeed::Reverse(c) => reverse[c].push((row, slot)),
            }
        }
    }
    let mut values = vec![Expr::integer(0); plan.seeds().len()];
    for direction in forward {
        // Each requested row intersects this unit seed in exactly one variable.
        for (row, slot) in direction {
            let variable = &variables[pattern.column_indices()[slot]];
            values[slot] = expressions::partial(&equations[row], variable, &mut ctx)?;
        }
    }
    let seed = fresh_seed(&occupied);
    for direction in reverse {
        let mut targets = BTreeMap::new();
        let mut rows = Vec::new();
        for (row, slot) in direction {
            let variable = &variables[pattern.column_indices()[slot]];
            let previous = targets.insert(variable, slot);
            debug_assert!(previous.is_none(), "one recovered row per column and seed");
            if rows.last() != Some(&row) {
                rows.push(row);
            }
        }
        expressions::reverse_product(&equations, &rows, &targets, &seed, &mut values, &mut ctx)?;
    }
    let values = normalize_jacobian(sources, &pattern, &values, &mut ctx)?;
    Ok(SparseMatrix { pattern, values })
}

fn normalize_jacobian(
    sources: &[Expr],
    pattern: &SparsityPattern,
    values: &[Expr],
    ctx: &mut AdContext,
) -> Result<Vec<Expr>, SparseAdError> {
    let mut result = Vec::with_capacity(values.len());
    for (row, source) in sources.iter().enumerate() {
        let provenance = absolute::Provenance::new(std::slice::from_ref(source), 1);
        // Reverse accumulation can broadcast one large shared adjoint to many
        // variables. Normalize it once, without merging different row domains.
        let mut cache = HashMap::new();
        for value in &values[pattern.row_offsets()[row]..pattern.row_offsets()[row + 1]] {
            ctx.work.tick()?;
            let normalized = match cache.entry(value.value_node_id()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let simplified = simplify_derivative(value, ctx)?;
                    entry.insert(absolute::normalize(&simplified, &provenance)?)
                }
            };
            result.push(normalized.clone());
        }
    }
    Ok(result)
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
    ctx: &mut AdContext,
) -> Result<Vec<BTreeMap<usize, Slot>>, SparseAdError> {
    ctx.work.charge(pattern.column_indices().len())?;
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
                            value: directional(eq, &symbols, seed, ctx)?,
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
    fn compacted_zeros_retain_domain_and_row_boundaries() {
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let zero = Expr::integer(0).with_conditions([guard]);
        let local = SparseMatrix::column(vec![Expr::integer(0), zero.clone(), Expr::integer(2)])
            .unwrap()
            .without_exact_zeros()
            .unwrap();
        assert_eq!(local.pattern().row_offsets(), &[0, 0, 1, 2]);
        assert_eq!(local.values(), &[zero, Expr::integer(2)]);
    }

    #[test]
    fn vector_columns_keep_zero_rows_at_large_scales() {
        let values = vec![Expr::integer(0), Expr::symbol("x"), Expr::integer(0)];
        let vector = SparseMatrix::column(values.clone()).unwrap();
        assert_eq!(vector.values(), values);
        assert_eq!(vector.pattern().row_offsets(), &[0, 1, 2, 3]);
        assert_eq!(vector.pattern().column_indices(), &[0, 0, 0]);
        let empty = SparseMatrix::column(Vec::new()).unwrap();
        assert_eq!((empty.pattern().rows(), empty.pattern().cols()), (0, 1));
        let large = SparseMatrix::column(vec![Expr::integer(0); 100_001]).unwrap();
        assert_eq!(large.pattern().rows(), 100_001);
    }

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
            .and_then(|v| {
                super::gradient(
                    &objective,
                    &v,
                    &mut AdContext::new(SparseAdLimits::unbounded()),
                )
            })
            .unwrap();
        let packed = compress(
            &gradient,
            result.pattern(),
            &colors,
            &vars,
            &Symbol::new("test_seed"),
            &mut AdContext::new(SparseAdLimits::unbounded()),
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
        let deep = (0..1024).fold(atoms[0].clone(), |child, _| Expr::apply("opaque", [child]));
        let guarded = atoms[0].with_domain_condition(DomainCondition::NonZero(deep));
        assert_eq!(
            sparse_jacobian_with_limits(
                &[guarded],
                &vars[..1],
                SparseAdLimits::default().with_max_expression_depth(1024)
            ),
            Err(SparseAdError::ExpressionDepth)
        );
        let wide_product = Expr::mul(atoms);
        assert_eq!(
            sparse_jacobian_with_limits(
                &[wide_product],
                &vars[..1],
                SparseAdLimits::default().with_max_work(8_000_000)
            ),
            Err(SparseAdError::Budget(BudgetExceeded::Exhausted {
                limit: 8_000_000
            }))
        );
    }

    #[test]
    fn expression_limits_precede_absolute_rewriting() {
        let imaginary = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
        let limits = SparseAdLimits::default().with_max_expression_depth(1024);
        let source = (0..1024).fold(Expr::apply("Abs", [imaginary]), |node, _| {
            Expr::apply("opaque", [node])
        });
        let equations = std::slice::from_ref(&source);
        let vars = [Symbol::new("x")];
        assert_eq!(
            jacobian_pattern_with_limits(equations, &vars, limits),
            Err(SparseAdError::ExpressionDepth)
        );
        for result in [
            sparse_jacobian_with_limits(equations, &vars, limits),
            sparse_jacobian_by_rows_with_limits(equations, &vars, limits),
            sparse_hessian_with_limits(&source, &vars, limits),
        ] {
            assert_eq!(result, Err(SparseAdError::ExpressionDepth));
        }
    }

    #[test]
    fn absolute_rewrite_preserves_shared_structural_support() {
        let (atoms, vars) = symbols(2);
        let leaf = Expr::apply("Abs", [atoms[1].clone()]);
        let shared = (0..512).fold(leaf, |node, _| Expr::apply("opaque", [node.clone(), node]));
        let pattern = jacobian_pattern(&[shared], &vars).unwrap();
        assert_eq!(pattern.column_indices(), &[1]);
    }

    #[test]
    fn structural_analysis_visits_shared_dags_without_expanding_paths() {
        let (atoms, vars) = symbols(1);
        for depth in [200, 400, 800, 1200] {
            let shared = (1..depth).fold(atoms[0].clone(), |node, _| {
                Expr::apply("opaque", [node.clone(), node])
            });
            let equations = std::slice::from_ref(&shared);
            let limits = SparseAdLimits::default()
                .with_max_work(10 * depth)
                .with_max_expression_depth(depth);
            let pattern = jacobian_pattern_with_limits(equations, &vars, limits).unwrap();
            assert_eq!(pattern.column_indices(), &[0]);
            assert_eq!(jacobian_pattern(equations, &vars).unwrap(), pattern);
            // Visit the shared subtree first by the shorter route. Its cached
            // height must still count in full along the longer path.
            let deep = Expr::apply("opaque", [shared.clone()]);
            let root = Expr::apply("opaque", [deep, shared]);
            assert_eq!(
                jacobian_pattern_with_limits(
                    &[root],
                    &vars,
                    limits.with_max_expression_depth(depth + 1)
                ),
                Err(SparseAdError::ExpressionDepth)
            );
        }
    }

    #[test]
    fn derivative_operations_share_the_caller_budget() {
        let (x, vars) = symbols(1);
        let equations = [square(&x[0])];
        let limits = SparseAdLimits::default().with_max_work(1);
        for result in [
            sparse_jacobian_with_limits(&equations, &vars, limits),
            sparse_jacobian_by_rows_with_limits(&equations, &vars, limits),
            sparse_hessian_with_limits(&equations[0], &vars, limits),
        ] {
            assert_eq!(
                result,
                Err(SparseAdError::Budget(BudgetExceeded::Exhausted {
                    limit: 1
                }))
            );
        }
    }

    #[test]
    fn cancellation_precedes_sparse_work_exhaustion() {
        let (x, vars) = symbols(1);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let limits = SparseAdLimits::unbounded().with_max_work(0);
        let result = symrs_core::with_cancellation(&token, || {
            sparse_jacobian_with_limits(&x, &vars, limits)
        });
        assert!(matches!(
            result,
            Err(SparseAdError::Budget(BudgetExceeded::Cancelled(_)))
        ));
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
