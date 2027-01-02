//! Column-major numerical sweeps over sparse stored expressions.

use std::collections::HashMap;

use rayon::prelude::*;
use symrs::math::{OptimizationError, OptimizedEvaluationError, optimize_for_evaluation};
use symrs_core::Symbol;
use thiserror::Error;

use super::SparseMatrix;

const MAX_OUTPUT_VALUES: usize = 1 << 24;

/// A malformed sweep, unsupported expression or oversized result.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SparseBatchError {
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Evaluation(#[from] OptimizedEvaluationError),
    #[error("sparse batch exceeds {MAX_OUTPUT_VALUES} output values; split the point grid")]
    OutputLimit,
}

impl SparseMatrix {
    /// Evaluates each stored entry once per point, returning `[entry][point]` in
    /// CSR order. Each supplied variable has one equally long column. No inputs
    /// denotes a single constant point. As in `OptimizedProgram`, guards are
    /// rejected at compilation and binary64 arithmetic follows IEEE semantics.
    ///
    /// Compilation projects each expression onto its own support; an n-component
    /// diagonal system needs n variable slots, not n². The result is bounded to
    /// 2²⁴ scalars per call. Split larger grids along the point axis.
    pub fn eval_batch_columns_f64(
        &self,
        variables: &[Symbol],
        columns: &[&[f64]],
    ) -> Result<Vec<Vec<f64>>, SparseBatchError> {
        if variables.len() != columns.len() {
            return Err(OptimizedEvaluationError::ColumnCountMismatch {
                expected: variables.len(),
                actual: columns.len(),
            }
            .into());
        }
        let points = columns.first().map_or(1, |column| column.len());
        if columns.iter().any(|column| column.len() != points) {
            return Err(OptimizedEvaluationError::RaggedColumns.into());
        }
        let entries = self.values();
        let size = points.saturating_mul(entries.len());
        if size > MAX_OUTPUT_VALUES {
            return Err(SparseBatchError::OutputLimit);
        }
        let mut inputs = HashMap::with_capacity(variables.len());
        for (variable, &column) in variables.iter().zip(columns) {
            if inputs.insert(variable, column).is_some() {
                return Err(OptimizationError::DuplicateVariable {
                    name: variable.name().to_owned(),
                }
                .into());
            }
        }

        let evaluate = |value: &symrs_core::Expr| -> Result<_, SparseBatchError> {
            let program = optimize_for_evaluation(value)?;
            if program.variables().is_empty() {
                return Ok(vec![program.eval_point_f64(&[])?; points]);
            }
            let projected = program
                .variables()
                .iter()
                .map(|symbol| {
                    inputs
                        .get(symbol)
                        .copied()
                        .ok_or_else(|| OptimizationError::UndeclaredSymbol {
                            name: symbol.name().to_owned(),
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(program.eval_batch_columns_f64(&projected)?)
        };

        // A single large column already uses the optimizer’s point-parallel path.
        if entries.len() >= 64 || (entries.len() >= 4 && size >= 4096) {
            // Collect in CSR order before propagating errors, independent of scheduling.
            let results: Vec<_> = entries.par_iter().map(evaluate).collect();
            results.into_iter().collect()
        } else {
            entries.iter().map(evaluate).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn projections_preserve_order_and_broadcast_constants_across_batch_sizes() {
        for n in [2, 64, 512] {
            let vars: Vec<_> = (0..n).map(|i| Symbol::new(format!("x{i}"))).collect();
            let mut values: Vec<_> = vars.iter().rev().map(|v| Expr::symbol(v.name())).collect();
            values.push(Expr::integer(7));
            let vector = SparseMatrix::column(values).unwrap();
            let grid: Vec<_> = (0..n).map(|i| vec![i as f64, -(i as f64)]).collect();
            let columns: Vec<_> = grid.iter().map(Vec::as_slice).collect();
            let output = vector.eval_batch_columns_f64(&vars, &columns).unwrap();
            assert!(output[..n].iter().eq(grid.iter().rev()));
            assert_eq!(output[n], [7.0, 7.0]);
        }
    }

    #[test]
    fn checks_grid_before_evaluation_and_reports_the_first_failing_entry() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let vector = SparseMatrix::column(vec![Expr::integer(5)]).unwrap();
        assert_eq!(vector.eval_batch_columns_f64(&[], &[]).unwrap(), [[5.0]]);
        assert!(
            vector
                .eval_batch_columns_f64(std::slice::from_ref(&x), &[&[]])
                .unwrap()[0]
                .is_empty()
        );
        assert!(
            vector
                .eval_batch_columns_f64(&[x.clone(), x.clone()], &[&[], &[]])
                .is_err()
        );
        assert!(
            vector
                .eval_batch_columns_f64(&[x.clone(), y], &[&[1.0], &[]])
                .is_err()
        );
        let mut values = vec![Expr::symbol("b"); 128];
        values[0] = Expr::symbol("a");
        let vector = SparseMatrix::column(values).unwrap();
        assert_eq!(
            vector.eval_batch_columns_f64(&[x], &[&vec![0.0; MAX_OUTPUT_VALUES / 128 + 1]]),
            Err(SparseBatchError::OutputLimit)
        );
        assert_eq!(
            vector.eval_batch_columns_f64(&[], &[]),
            Err(SparseBatchError::Optimization(
                OptimizationError::UndeclaredSymbol { name: "a".into() }
            ))
        );
    }
}
