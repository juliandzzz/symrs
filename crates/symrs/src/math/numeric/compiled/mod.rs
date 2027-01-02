//! Source-domain-preserving binary64 evaluation, with exact fallback.

mod guards;

use super::eval::{NumericEvaluationError, binary64_work_precision};
use super::{
    CompiledEvaluator, CompiledEvaluatorCompileError, OptimizationError, OptimizedEvaluationError,
    OptimizedMultiProgram, OptimizedProgram,
};
use crate::math::HighPrecisionError;
use crate::{Expr, Symbol};
use guards::Guards;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CompiledError {
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Compilation(#[from] CompiledEvaluatorCompileError),
    #[error(transparent)]
    Evaluation(#[from] NumericEvaluationError),
    #[error(transparent)]
    Optimized(#[from] OptimizedEvaluationError),
    #[error(transparent)]
    Precision(#[from] HighPrecisionError),
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("{0}")]
    Layout(String),
    #[error("{0}")]
    Unsupported(&'static str),
}

type Result<T> = std::result::Result<T, CompiledError>;

/// A single result plus its source-domain obligations, in declared input order.
pub struct CompiledExpression {
    backend: CompiledBackend,
    variables: Vec<Symbol>,
}

enum CompiledBackend {
    Value(OptimizedProgram),
    Guarded(GuardedProgram),
    Exact(CompiledEvaluator),
}

impl CompiledExpression {
    pub fn compile(expression: &Expr, variables: Vec<Symbol>, strict_domain: bool) -> Result<Self> {
        let backend = match CompiledBackend::optimize(expression, &variables, strict_domain) {
            Ok(backend) => backend,
            Err(CompiledError::Optimization(OptimizationError::UnsupportedExpression))
                if strict_domain =>
            {
                CompiledBackend::Exact(CompiledEvaluator::compile(expression)?)
            }
            Err(error) => return Err(error),
        };
        Ok(Self { backend, variables })
    }

    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Available for callers with exact bindings rather than positional f64 inputs.
    pub fn exact(&self) -> Option<&CompiledEvaluator> {
        match &self.backend {
            CompiledBackend::Exact(exact) => Some(exact),
            _ => None,
        }
    }

    pub fn uses_fallback(&self) -> bool {
        self.exact().is_some()
    }

    pub fn instruction_count(&self) -> usize {
        match &self.backend {
            CompiledBackend::Value(program) => program.instruction_count(),
            CompiledBackend::Guarded(guarded) => guarded.program.instruction_count(),
            CompiledBackend::Exact(exact) => exact.instruction_count(),
        }
    }

    pub fn scratch_slots(&self) -> Option<usize> {
        match &self.backend {
            CompiledBackend::Value(program) => Some(program.scratch_slots()),
            CompiledBackend::Guarded(guarded) => Some(guarded.program.scratch_slots()),
            CompiledBackend::Exact(_) => None,
        }
    }

    pub fn recommended_stream_chunk_size(&self) -> NonZeroUsize {
        match &self.backend {
            CompiledBackend::Value(program) => program.recommended_stream_chunk_size(),
            CompiledBackend::Guarded(guarded) => guarded.program.recommended_stream_chunk_size(),
            CompiledBackend::Exact(_) => OptimizedProgram::DEFAULT_STREAM_CHUNK_SIZE,
        }
    }

    pub fn recommended_point_block_width(&self) -> Option<usize> {
        match &self.backend {
            CompiledBackend::Value(program) => Some(program.recommended_point_block_width()),
            CompiledBackend::Guarded(guarded) => {
                Some(guarded.program.recommended_point_block_width())
            }
            CompiledBackend::Exact(_) => None,
        }
    }

    pub fn op_counts(&self) -> Option<crate::math::OpCounts> {
        match &self.backend {
            CompiledBackend::Value(program) => Some(program.op_counts()),
            CompiledBackend::Guarded(guarded) => Some(guarded.program.op_counts()),
            CompiledBackend::Exact(_) => None,
        }
    }

    pub fn evaluate_point(&self, values: &[f64]) -> Result<f64> {
        match &self.backend {
            CompiledBackend::Value(program) => Ok(program.eval_point_f64(values)?),
            CompiledBackend::Guarded(guarded) => guarded.eval_point(values),
            CompiledBackend::Exact(exact) => self.exact_point(exact, values),
        }
    }

    pub fn evaluate_rows(&self, flat: &[f64], count: usize) -> Result<Vec<f64>> {
        let stride = self.variables.len();
        if count.checked_mul(stride) != Some(flat.len()) {
            return Err(OptimizedEvaluationError::RowShapeMismatch {
                buffer: "input",
                length: flat.len(),
                points: count,
                stride,
            }
            .into());
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        if stride == 0 {
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)
                .map_err(|error| CompiledError::Layout(error.to_string()))?;
            rows.resize(count, self.evaluate_point(&[])?);
            return Ok(rows);
        }
        match &self.backend {
            CompiledBackend::Value(program) => Ok(program.eval_batch_rows_f64(flat, stride)?),
            CompiledBackend::Guarded(guarded) => guarded.eval_rows(flat, count),
            CompiledBackend::Exact(exact) => flat
                .chunks_exact(stride)
                .map(|row| self.exact_point(exact, row))
                .collect(),
        }
    }

    pub fn evaluate_columns(&self, columns: &[&[f64]]) -> Result<Vec<f64>> {
        match &self.backend {
            CompiledBackend::Value(program) => Ok(program.eval_batch_columns_f64(columns)?),
            CompiledBackend::Guarded(guarded) => guarded.eval_columns(columns),
            CompiledBackend::Exact(exact) => self.evaluate_exact_columns(exact, columns),
        }
    }

    pub fn codegen_program(&self) -> Result<&OptimizedProgram> {
        match &self.backend {
            CompiledBackend::Value(program) => Ok(program),
            CompiledBackend::Guarded(_) => Err(CompiledError::Unsupported(
                "code generation cannot preserve source domain conditions",
            )),
            CompiledBackend::Exact(_) => Err(CompiledError::Unsupported(
                "expression is outside the optimized code-generation subset",
            )),
        }
    }

    fn exact_point(&self, exact: &CompiledEvaluator, values: &[f64]) -> Result<f64> {
        if values.len() != self.variables.len() {
            return Err(CompiledError::Layout(format!(
                "compiled expression expects {} values but received {}",
                self.variables.len(),
                values.len()
            )));
        }
        symrs_core::check_cancelled()?;
        let precision = binary64_work_precision();
        let mut bindings = BTreeMap::new();
        for (symbol, value) in self.variables.iter().zip(values) {
            bindings.insert(
                symbol.clone(),
                crate::math::HighPrecisionReal::from_f64(*value, precision)?,
            );
        }
        exact.evaluate_binary64(&bindings).map_err(Into::into)
    }
    fn evaluate_exact_columns(
        &self,
        exact: &CompiledEvaluator,
        columns: &[&[f64]],
    ) -> Result<Vec<f64>> {
        if columns.len() != self.variables.len() {
            return Err(CompiledError::Layout(format!(
                "compiled expression expects {} columns but received {}",
                self.variables.len(),
                columns.len()
            )));
        }
        if columns.is_empty() {
            return Ok(vec![self.exact_point(exact, &[])?]);
        }
        let length = columns[0].len();
        if columns.iter().any(|column| column.len() != length) {
            return Err(CompiledError::Layout(
                "batch columns must all have the same length".to_owned(),
            ));
        }
        let mut results = Vec::with_capacity(length);
        let mut values = Vec::with_capacity(columns.len());
        for index in 0..length {
            values.clear();
            values.extend(columns.iter().map(|column| column[index]));
            results.push(self.exact_point(exact, &values)?);
        }
        Ok(results)
    }
}

impl CompiledBackend {
    fn optimize(expression: &Expr, variables: &[Symbol], strict_domain: bool) -> Result<Self> {
        let program = if strict_domain
            && let Some((program, guards)) = Guards::compile(expression, variables)?
        {
            Self::Guarded(GuardedProgram { program, guards })
        } else {
            Self::Value(crate::math::optimize_for_evaluation_with_variables(
                &expression.without_conditions(),
                variables,
            )?)
        };
        Ok(program)
    }
}

const INLINE_POINT_VALUES: usize = 16;
struct GuardedProgram {
    program: OptimizedMultiProgram,
    guards: Guards,
}

impl GuardedProgram {
    fn eval_point(&self, values: &[f64]) -> Result<f64> {
        let mut inline = [0.0; INLINE_POINT_VALUES];
        let mut heap;
        let width = self.program.output_count();
        let output = if let Some(slice) = inline.get_mut(..width) {
            slice
        } else {
            heap = vec![0.0; width];
            &mut heap
        };
        self.program.eval_point_f64(values, output)?;
        Ok(self.guards.checked_value(|i| output[i])?)
    }

    // Keep guard scratch bounded even when a large input has many distinct taps.
    fn batch_size(&self, points: usize) -> usize {
        const OUTPUT_SLOTS: usize = 64 * 1024;
        (OUTPUT_SLOTS / self.program.output_count())
            .min(points)
            .max(1)
    }

    fn eval_rows(&self, rows: &[f64], count: usize) -> Result<Vec<f64>> {
        let width = self.program.output_count();
        let stride = self.program.variables().len();
        let batch = self.batch_size(count);
        let mut scratch = vec![0.0; batch * width];
        let mut result = Vec::with_capacity(count);
        for block in rows.chunks(batch * stride) {
            symrs_core::check_cancelled()?;
            let points = block.len() / stride;
            let outputs = &mut scratch[..points * width];
            self.program.eval_batch_rows_f64(block, points, outputs)?;
            for row in outputs.chunks_exact(width) {
                result.push(self.guards.checked_value(|i| row[i])?);
            }
        }
        Ok(result)
    }

    fn eval_columns(&self, columns: &[&[f64]]) -> Result<Vec<f64>> {
        let expected = self.program.variables().len();
        if columns.len() != expected {
            return Err(CompiledError::Optimized(
                OptimizedEvaluationError::ColumnCountMismatch {
                    expected,
                    actual: columns.len(),
                },
            ));
        }
        let count = columns.first().map_or(1, |column| column.len());
        if columns.iter().any(|column| column.len() != count) {
            return Err(CompiledError::Optimized(
                OptimizedEvaluationError::RaggedColumns,
            ));
        }
        let batch = self.batch_size(count);
        let mut scratch = vec![0.0; batch * self.program.output_count()];
        let mut result = vec![0.0; count];
        for start in (0..count).step_by(batch) {
            symrs_core::check_cancelled()?;
            let points = (count - start).min(batch);
            let inputs = columns
                .iter()
                .map(|column| &column[start..start + points])
                .collect::<Vec<_>>();
            let mut outputs = scratch
                .chunks_exact_mut(batch)
                .map(|column| &mut column[..points])
                .collect::<Vec<_>>();
            self.program.eval_batch_columns_f64(&inputs, &mut outputs)?;
            for (point, slot) in result[start..start + points].iter_mut().enumerate() {
                *slot = self.guards.checked_value(|i| outputs[i][point])?;
            }
        }
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_batches_validate_shapes_and_zero_width_rows() -> Result<()> {
        let x = Expr::symbol("x");
        let guarded = x.with_domain_condition(crate::DomainCondition::NonZero(x.clone()));
        let compiled = CompiledExpression::compile(&guarded, vec![Symbol::new("x")], true)?;
        assert!(matches!(
            compiled.evaluate_rows(&[1.0], 2),
            Err(CompiledError::Optimized(
                OptimizedEvaluationError::RowShapeMismatch { .. }
            ))
        ));
        let constant = CompiledExpression::compile(&Expr::integer(7), vec![], true)?;
        assert_eq!(constant.evaluate_rows(&[], 3)?, [7.0; 3]);
        assert!(constant.evaluate_rows(&[], usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn binary64_predicates_cover_signs_endpoints_assumptions_and_multi_argument_guards()
    -> Result<()> {
        use crate::DomainCondition;
        use crate::math::{self, SymbolAssumptionKind};
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        for (predicate, args, good, bad) in [
            (
                math::REAL_POSITIVE_DOMAIN_PREDICATE,
                vec![x.clone()],
                [1.0, 0.0],
                [0.0, 0.0],
            ),
            (
                math::REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                vec![x.clone()],
                [0.0, 0.0],
                [-1.0, 0.0],
            ),
            (
                math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                vec![x.clone()],
                [-0.5, 0.0],
                [1.0, 0.0],
            ),
            (
                math::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                vec![x.clone()],
                [1.0, 0.0],
                [-1.01, 0.0],
            ),
            (
                math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                vec![x.clone(), Expr::rational(-1, 3).unwrap()],
                [-1.0, 0.0],
                [0.0, 0.0],
            ),
            (
                math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                vec![x.clone(), Expr::rational(-1, 2).unwrap()],
                [1.0, 0.0],
                [0.0, 0.0],
            ),
            (
                math::SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
                vec![
                    x.clone(),
                    Expr::integer(SymbolAssumptionKind::Integer.encode(false)),
                ],
                [0.5, 0.0],
                [1.0, 0.0],
            ),
            (
                math::REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
                vec![x.clone(), y.clone()],
                [-1.0, 0.1],
                [-1.0, 0.0],
            ),
            (
                math::REAL_POWER_DOMAIN_PREDICATE,
                vec![x.clone(), y.clone()],
                [1.0, 0.0],
                [1.0, f64::NAN],
            ),
        ] {
            let value =
                Expr::integer(7).with_domain_condition(DomainCondition::predicate(predicate, args));
            let compiled = CompiledExpression::compile(
                &value,
                vec![Symbol::new("x"), Symbol::new("y")],
                true,
            )?;
            assert!(!compiled.uses_fallback(), "{predicate}");
            assert_eq!(compiled.evaluate_rows(&good, 1)?, [7.0]);
            let err = compiled.evaluate_rows(&bad, 1).unwrap_err();
            assert!(err.to_string().ends_with(predicate));
        }
        Ok(())
    }

    #[test]
    fn optimized_intrinsic_domains_are_checked_even_without_source_predicates() -> Result<()> {
        let x = Expr::symbol("x");
        for (head, good, bad) in [
            ("ArcSin", 1.0, -1.5),
            ("ArcCos", -1.0, 1.5),
            ("ArcCosh", 1.0, 0.9),
            ("ArcTanh", 0.5, 1.0),
            ("log", 1.0, 0.0),
            ("log_abs", -1.0, -0.0),
            ("sqrt", 0.0, -1.0),
        ] {
            let value = Expr::apply(head, [x.clone()]).without_conditions();
            let compiled = CompiledExpression::compile(&value, vec![Symbol::new("x")], true)?;
            assert!(!compiled.uses_fallback(), "{head}");
            assert!(compiled.evaluate_rows(&[good], 1)?[0].is_finite(), "{head}");
            assert!(
                compiled.evaluate_columns(&[&[good, bad]]).is_err(),
                "{head}"
            );
        }
        for head in ["ArcCoth", "ArcSech", "ArcCsch", "ArcSec", "ArcCsc"] {
            let value = Expr::apply(head, [x.clone()]);
            let compiled = CompiledExpression::compile(&value, vec![Symbol::new("x")], true)?;
            assert!(compiled.uses_fallback(), "{head}");
            assert!(compiled.evaluate_rows(&[0.0], 1).is_err(), "{head}");
        }
        Ok(())
    }

    #[test]
    fn shared_guarded_dags_lower_once_and_run_binary64_batches() -> Result<()> {
        let x = Expr::symbol("x");
        let guard = crate::DomainCondition::NonZero(x.clone());
        for depth in [10, 20, 32] {
            let mut dag = x.with_domain_condition(guard.clone());
            for _ in 0..depth {
                dag = Expr::add([
                    Expr::apply("sin", [dag.clone()]),
                    Expr::pow(dag, 2).unwrap(),
                ]);
            }
            let compiled = CompiledExpression::compile(&dag, vec![Symbol::new("x")], true)?;
            let CompiledBackend::Guarded(guarded) = &compiled.backend else {
                panic!("the source restriction must be evaluated");
            };
            assert_eq!(guarded.program.output_count(), 2);
            assert!(compiled.instruction_count() <= 4 * depth + 2);
            let mut rows = vec![0.001; 16_384];
            let expected = compiled.evaluate_point(&[rows[0]])?;
            assert!(expected.is_finite());
            assert_eq!(
                compiled.evaluate_rows(&rows, rows.len())?,
                vec![expected; rows.len()]
            );
            rows[8193] = 0.0;
            assert!(compiled.evaluate_columns(&[&rows]).is_err());
        }
        Ok(())
    }

    #[test]
    fn guard_only_arguments_are_checked_recursively_and_cannot_be_ignored() -> Result<()> {
        let x = Expr::symbol("x");
        let nested =
            Expr::integer(2).with_domain_condition(crate::DomainCondition::NonZero(x.clone()));
        let value = Expr::integer(7).with_domain_condition(crate::DomainCondition::NonZero(nested));
        let compiled = CompiledExpression::compile(&value, vec![Symbol::new("x")], true)?;
        assert!(!compiled.uses_fallback());
        assert!(compiled.evaluate_rows(&[0.0], 1).is_err());
        assert_eq!(compiled.evaluate_rows(&[1.0], 1)?, [7.0]);
        assert!(CompiledExpression::compile(&value, vec![], true).is_err());
        for condition in [
            crate::DomainCondition::NonZero(Expr::apply("erf", [x.clone()])),
            crate::DomainCondition::predicate("unknown", [x]),
        ] {
            let value = Expr::integer(7).with_domain_condition(condition);
            let compiled = CompiledExpression::compile(&value, vec![Symbol::new("x")], true)?;
            assert!(compiled.uses_fallback());
            assert!(compiled.evaluate_rows(&[0.0], 1).is_err());
        }
        Ok(())
    }
}
