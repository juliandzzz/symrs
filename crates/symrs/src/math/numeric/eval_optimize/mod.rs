//! Evaluation-oriented optimization for scalar expressions.
//!
//! [`OptimizedProgram`] retains a flat SSA register program for code generation.
//! Its binary64 evaluator uses a separate, liveness-recycled execution schedule
//! and binds variables positionally without symbol lookups.

use thiserror::Error;

mod builder;
mod graph;
mod kernel;
mod linearizer;
mod program;
mod tuning;

pub use builder::{optimize_for_evaluation, optimize_for_evaluation_with_variables};
pub use program::OptimizedProgram;
pub use tuning::CacheGeometry;

/// Maximum number of SSA instructions or scalar evaluation steps.
pub const MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS: usize = 1_048_576;
/// Maximum expression nesting depth accepted by the optimizer.
pub const MAX_OPTIMIZED_EVALUATION_DEPTH: usize = 1_048_576;
/// Maximum number of value edges and nodes visited during lowering.
pub const MAX_OPTIMIZED_EVALUATION_VISITS: usize = 2_097_152;

/// A real unary or binary function supported by the optimized evaluator.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OptFunction {
    /// Exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// Natural logarithm of the absolute value.
    LogAbs,
    /// Square root.
    Sqrt,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Inverse sine.
    ArcSin,
    /// Inverse cosine.
    ArcCos,
    /// Inverse tangent.
    ArcTan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic tangent.
    Tanh,
    /// Inverse hyperbolic sine.
    ArcSinh,
    /// Inverse hyperbolic cosine.
    ArcCosh,
    /// Inverse hyperbolic tangent.
    ArcTanh,
    /// Two-argument inverse tangent.
    Atan2,
}

impl OptFunction {
    /// Returns the function for a canonical expression head.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "exp" => Some(Self::Exp),
            "log" => Some(Self::Log),
            "log_abs" => Some(Self::LogAbs),
            "sqrt" => Some(Self::Sqrt),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "ArcSin" => Some(Self::ArcSin),
            "ArcCos" => Some(Self::ArcCos),
            "ArcTan" => Some(Self::ArcTan),
            "sinh" => Some(Self::Sinh),
            "cosh" => Some(Self::Cosh),
            "tanh" => Some(Self::Tanh),
            "ArcSinh" => Some(Self::ArcSinh),
            "ArcCosh" => Some(Self::ArcCosh),
            "ArcTanh" => Some(Self::ArcTanh),
            "atan2" | "Atan2" | "ArcTan2" => Some(Self::Atan2),
            _ => None,
        }
    }

    /// Returns the canonical expression head for this function.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Log => "log",
            Self::LogAbs => "log_abs",
            Self::Sqrt => "sqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::ArcSin => "ArcSin",
            Self::ArcCos => "ArcCos",
            Self::ArcTan => "ArcTan",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::ArcSinh => "ArcSinh",
            Self::ArcCosh => "ArcCosh",
            Self::ArcTanh => "ArcTanh",
            Self::Atan2 => "atan2",
        }
    }

    /// Returns the number of arguments accepted by this function.
    #[must_use]
    pub fn arity(self) -> usize {
        if self == Self::Atan2 { 2 } else { 1 }
    }
}

/// One flat SSA instruction of an [`OptimizedProgram`].
#[derive(Clone, Debug, PartialEq)]
pub enum OptOp {
    /// A binary64 literal.
    Constant(f64),
    /// The positional program variable with the given index.
    Variable(usize),
    /// Sum of earlier registers, folded left to right.
    Add(Vec<usize>),
    /// Product of earlier registers, folded left to right.
    Multiply(Vec<usize>),
    /// An integer power that was not decomposed into a multiplication chain.
    Power {
        /// Register holding the base.
        base: usize,
        /// Signed integer exponent.
        exponent: i32,
    },
    /// A supported unary or binary function call.
    Call {
        /// Called function.
        function: OptFunction,
        /// Argument registers in argument order.
        arguments: Vec<usize>,
    },
}

/// Primitive operation counts of an [`OptimizedProgram`].
///
/// A single n-ary addition with `n` operands contributes `n - 1` additions,
/// and likewise for multiplication, so the counts measure scalar work rather
/// than instruction nodes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OpCounts {
    /// Scalar multiplications.
    pub muls: usize,
    /// Scalar additions.
    pub adds: usize,
    /// Function calls.
    pub calls: usize,
    /// Integer powers emitted with a runtime power operation.
    pub pows: usize,
}

impl OpCounts {
    /// Returns the total number of counted primitive operations.
    #[must_use]
    pub fn total(self) -> usize {
        self.muls + self.adds + self.calls + self.pows
    }

    fn of(instructions: &[OptOp]) -> Self {
        let mut counts = Self::default();
        for instruction in instructions {
            match instruction {
                OptOp::Add(operands) => counts.adds += operands.len().saturating_sub(1),
                OptOp::Multiply(operands) => counts.muls += operands.len().saturating_sub(1),
                OptOp::Call { .. } => counts.calls += 1,
                OptOp::Power { .. } => counts.pows += 1,
                OptOp::Constant(_) | OptOp::Variable(_) => {}
            }
        }
        counts
    }
}

/// A failure while building an [`OptimizedProgram`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum OptimizationError {
    /// The expression carries exact domain conditions.
    #[error("expression carries domain conditions and requires the exact evaluator")]
    DomainConditions,
    /// The expression uses a head or node outside the optimized subset.
    #[error("expression is outside the optimized evaluation subset")]
    UnsupportedExpression,
    /// A declared symbol is repeated in the positional variable list.
    #[error("positional variable {name} is declared more than once")]
    DuplicateVariable {
        /// Repeated symbol name.
        name: String,
    },
    /// The positional variable list does not cover a free symbol.
    #[error("positional variable list does not declare symbol {name}")]
    UndeclaredSymbol {
        /// Missing symbol name.
        name: String,
    },
    /// The source exceeded an optimizer bound.
    #[error("optimized evaluation {resource} exceeds limit {limit}")]
    ResourceLimit {
        /// Name of the exceeded resource.
        resource: &'static str,
        /// Maximum accepted amount.
        limit: usize,
    },
}

/// A failure while evaluating an [`OptimizedProgram`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum OptimizedEvaluationError {
    /// A point has the wrong number of positional values.
    #[error("optimized program expects {expected} values but received {actual}")]
    ArityMismatch {
        /// Number of program variables.
        expected: usize,
        /// Number of supplied values.
        actual: usize,
    },
    /// A column batch has the wrong number of columns.
    #[error("optimized program expects {expected} columns but received {actual}")]
    ColumnCountMismatch {
        /// Number of program variables.
        expected: usize,
        /// Number of supplied columns.
        actual: usize,
    },
    /// Batch columns do not all have the same length.
    #[error("optimized program requires equal-length columns")]
    RaggedColumns,
    /// A row stride cannot hold one row of variables.
    #[error("row stride {stride} is smaller than the {variables} program variables")]
    InvalidStride {
        /// Supplied stride.
        stride: usize,
        /// Number of program variables.
        variables: usize,
    },
    /// A flat row buffer length is not a multiple of its stride.
    #[error("row buffer length {length} is not a multiple of stride {stride}")]
    InvalidRowBuffer {
        /// Supplied buffer length.
        length: usize,
        /// Supplied stride.
        stride: usize,
    },
}

#[cfg(test)]
mod tests {
    use crate::Expr;

    use super::*;

    fn expanded_quartic() -> Expr {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let base = Expr::add([x, y, z, Expr::integer(1)]);
        let powered = Expr::pow(base, 4).expect("supported exponent");
        crate::math::Polynomial::from_expr(&powered)
            .expect("expanded polynomial")
            .to_expr()
    }

    #[test]
    fn expanded_polynomial_reduces_multiplications() {
        let expression = expanded_quartic();
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        let naive_source = crate::math::generate_rust_source(&expression).expect("naive codegen");
        let naive_multiplications = naive_source.matches('*').count();
        assert!(
            program.op_counts().muls < naive_multiplications,
            "optimized muls {} vs naive {}",
            program.op_counts().muls,
            naive_multiplications
        );
        assert!(program.op_counts().muls < 40);
    }

    #[test]
    fn cse_and_shared_powers_reduce_instruction_count() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sum = Expr::add([x.clone(), y.clone()]);
        let expression = Expr::add([
            Expr::pow(sum.clone(), 4).expect("small exponent"),
            Expr::apply("sin", [sum.clone()]),
            Expr::apply("cos", [sum.clone()]),
            Expr::apply("exp", [sum]),
            Expr::pow(x, 3).expect("small exponent"),
            Expr::pow(y, 3).expect("small exponent"),
        ]);
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        let variable_instructions = program
            .instructions()
            .iter()
            .filter(|instruction| matches!(instruction, OptOp::Variable(_)))
            .count();
        assert_eq!(variable_instructions, 2);
        assert_eq!(program.op_counts().calls, 3);
        assert_eq!(program.op_counts().pows, 0);
    }

    #[test]
    fn point_batch_and_row_evaluation_agree() {
        let expression = expanded_quartic();
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        let columns = [
            vec![0.25, 0.5, 1.0],
            vec![-0.5, 0.25, 2.0],
            vec![1.5, -1.0, 0.0],
        ];
        let references = program
            .eval_batch_columns_f64(&[&columns[0], &columns[1], &columns[2]])
            .expect("evaluates columns");
        for (index, expected) in references.iter().enumerate() {
            let values = [columns[0][index], columns[1][index], columns[2][index]];
            let point = program.eval_point_f64(&values).expect("evaluates point");
            assert_eq!(point, *expected);
        }
        let mut rows = Vec::new();
        for index in 0..3 {
            rows.push(columns[0][index]);
            rows.push(columns[1][index]);
            rows.push(columns[2][index]);
        }
        let row_values = program
            .eval_batch_rows_f64(&rows, 3)
            .expect("evaluates rows");
        assert_eq!(row_values, references);
    }

    #[test]
    fn exact_pi_lowers_to_binary64_constant_in_both_emitters() {
        let x = Expr::symbol("x");
        let expression = Expr::mul([crate::pi(), x]);
        let program = optimize_for_evaluation(&expression).expect("optimizes pi");
        assert_eq!(
            program.eval_point_f64(&[4.0]).unwrap(),
            4.0 * std::f64::consts::PI
        );
        for source in [
            crate::math::numeric::emit_optimized_c(&program, "half_circumference").unwrap(),
            crate::math::numeric::emit_optimized_rust(&program, "half_circumference").unwrap(),
        ] {
            assert!(source.contains("half_circumference"));
            assert!(source.contains("3.141592653589793"));
        }
    }

    #[test]
    fn optimized_evaluation_matches_exact_kernel() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let expression = Expr::add([
            Expr::pow(Expr::add([x.clone(), Expr::integer(1)]), 4).expect("small exponent"),
            Expr::apply("sin", [x.clone()]),
            Expr::apply("exp", [Expr::mul([y.clone(), Expr::integer(2)])]),
        ]);
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        let values = [0.3, -0.7];
        let actual = program.eval_point_f64(&values).expect("evaluates");
        let precision = crate::math::BinaryPrecision::new(192).expect("valid precision");
        let bindings = program
            .variables()
            .iter()
            .cloned()
            .zip(values)
            .map(|(symbol, value)| {
                (
                    symbol,
                    crate::math::HighPrecisionReal::from_f64(value, precision)
                        .expect("finite binding"),
                )
            })
            .collect();
        let expected = crate::math::CompiledEvaluator::compile(&expression)
            .expect("compiles")
            .evaluate_real(&bindings, precision)
            .expect("valid domain")
            .to_f64()
            .expect("fits binary64");
        assert!((actual - expected).abs() < 1.0e-13 * expected.abs().max(1.0));
    }

    #[test]
    fn unsupported_and_guarded_expressions_are_rejected() {
        let x = Expr::symbol("x");
        let mystery = Expr::apply("mystery", [x.clone()]);
        assert_eq!(
            optimize_for_evaluation(&mystery),
            Err(OptimizationError::UnsupportedExpression)
        );
        let guarded = x.with_domain_condition(crate::DomainCondition::predicate(
            "test::domain",
            std::iter::empty(),
        ));
        assert_eq!(
            optimize_for_evaluation(&guarded),
            Err(OptimizationError::DomainConditions)
        );
    }

    #[test]
    fn positive_powers_share_a_squaring_chain() {
        let x = Expr::symbol("x");
        let expression = Expr::add([
            Expr::pow(x.clone(), 2).expect("small exponent"),
            Expr::pow(x.clone(), 4).expect("small exponent"),
            Expr::pow(x, 8).expect("small exponent"),
        ]);
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        assert_eq!(program.op_counts().pows, 0);
        assert_eq!(program.op_counts().muls, 3);
    }

    fn smooth_expression() -> Expr {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let base = Expr::add([x.clone(), y.clone(), z.clone(), Expr::integer(1)]);
        Expr::add([
            Expr::pow(base, 4).expect("supported exponent"),
            Expr::apply("sin", [x]),
            Expr::apply("cos", [Expr::mul([y, Expr::integer(3)])]),
            Expr::apply("exp", [Expr::mul([z, Expr::integer(-1)])]),
        ])
    }

    fn assert_bit_identical(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "batch length differs");
        for (point, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual_value.to_bits(),
                expected_value.to_bits(),
                "point {point}: {actual_value:?} != {expected_value:?}"
            );
        }
    }

    #[test]
    fn batch_evaluation_is_bit_exact_across_pools_and_thresholds() {
        let expression = smooth_expression();
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        for points in [4_095, 4_096, 10_000] {
            let scale = points as f64;
            let x: Vec<f64> = (0..points)
                .map(|index| -2.0 + 4.0 * index as f64 / scale)
                .collect();
            let y: Vec<f64> = (0..points)
                .map(|index| 0.75 * (index % 97) as f64 - 36.0)
                .collect();
            let z: Vec<f64> = (0..points)
                .map(|index| 0.001 * index as f64 - 5.0)
                .collect();
            let expected: Vec<f64> = (0..points)
                .map(|index| {
                    program
                        .eval_point_f64(&[x[index], y[index], z[index]])
                        .expect("evaluates point")
                })
                .collect();
            let columns: [&[f64]; 3] = [&x, &y, &z];
            let stride = 5;
            let mut rows = vec![f64::NAN; points * stride];
            for index in 0..points {
                rows[index * stride] = x[index];
                rows[index * stride + 1] = y[index];
                rows[index * stride + 2] = z[index];
            }

            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("builds scoped pool");
                assert_eq!(pool.install(rayon::current_num_threads), threads);
                let column_results = pool.install(|| {
                    program
                        .eval_batch_columns_f64(&columns)
                        .expect("evaluates columns")
                });
                let row_results = pool.install(|| {
                    program
                        .eval_batch_rows_f64(&rows, stride)
                        .expect("evaluates rows")
                });
                assert_bit_identical(&column_results, &expected);
                assert_bit_identical(&row_results, &expected);
            }
        }
    }

    #[test]
    fn batch_evaluation_preserves_empty_constant_and_error_behavior() {
        let program = optimize_for_evaluation(&smooth_expression()).expect("optimizes");
        let empty_columns: [&[f64]; 3] = [&[], &[], &[]];
        let columns = program
            .eval_batch_columns_f64(&empty_columns)
            .expect("evaluates empty columns");
        let rows = program
            .eval_batch_rows_f64(&[], 4)
            .expect("evaluates empty rows");
        assert!(columns.is_empty());
        assert!(rows.is_empty());

        let constant = optimize_for_evaluation(&Expr::integer(7)).expect("optimizes constant");
        let constant_columns = constant
            .eval_batch_columns_f64(&[])
            .expect("evaluates constant");
        let constant_rows = constant
            .eval_batch_rows_f64(&[0.0; 9], 3)
            .expect("evaluates constant rows");
        assert_eq!(constant_columns, vec![7.0]);
        assert_eq!(constant_rows, vec![7.0; 3]);

        assert_eq!(
            program.eval_batch_columns_f64(&[&[0.0], &[0.0]]),
            Err(OptimizedEvaluationError::ColumnCountMismatch {
                expected: 3,
                actual: 2,
            })
        );
        assert_eq!(
            program.eval_batch_rows_f64(&[0.0; 12], 2),
            Err(OptimizedEvaluationError::InvalidStride {
                stride: 2,
                variables: 3,
            })
        );
        assert_eq!(
            program.eval_batch_rows_f64(&[0.0; 13], 4),
            Err(OptimizedEvaluationError::InvalidRowBuffer {
                length: 13,
                stride: 4,
            })
        );
        assert_eq!(
            program.eval_batch_columns_f64(&[&[0.0, 1.0], &[0.0], &[0.0]]),
            Err(OptimizedEvaluationError::RaggedColumns)
        );
    }

    #[test]
    fn large_independent_sum_uses_few_slots_and_preserves_binary64_order() {
        let expression = wide_sum(50_003, Expr::symbol("x"));
        assert!(expression.node_count() > 100_000);
        let program = optimize_for_evaluation(&expression).expect("large sum compiles");
        assert!(program.instruction_count() > 100_000);
        // Independent terms can reuse the same single scratch slot.
        assert_eq!(program.scratch_slots(), 1);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let parallel = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for input in [0.0625, -17.25, 1.0e-12] {
            let expected = reference_ssa(&program, &[input]);
            for pool in [&single, &parallel] {
                let actual = pool.install(|| program.eval_point_f64(&[input]).unwrap());
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn liveness_recycles_slots_while_retaining_values_shared_across_terms() {
        let argument = (0..256).fold(Expr::symbol("x"), |value, _| Expr::apply("cos", [value]));
        let program = optimize_for_evaluation(&wide_sum(12_000, argument)).unwrap();
        assert!(program.instruction_count() > 32_768);
        assert_eq!(program.partition_shape(), Some((1, 12_000, false)));
        // The full shared chain needs only one exported value and recycled scratch.
        assert!(program.scratch_slots() <= 4);
        let input = 0.125;
        let actual = program.eval_point_f64(&[input]).unwrap();
        assert_eq!(
            actual.to_bits(),
            reference_ssa(&program, &[input]).to_bits()
        );
    }

    #[test]
    fn deep_left_and_right_chains_do_not_use_the_call_stack() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let mut left = vec![x.clone()];
        let mut right = vec![x];
        let mut expected_left: f64 = 0.25;
        let mut expected_right: f64 = 0.25;
        let other: f64 = 0.5;
        for _ in 0..100_001 {
            left.push(Expr::apply(
                "atan2",
                [left.last().unwrap().clone(), y.clone()],
            ));
            right.push(Expr::apply(
                "atan2",
                [y.clone(), right.last().unwrap().clone()],
            ));
            expected_left = expected_left.atan2(other);
            expected_right = other.atan2(expected_right);
        }
        let expression = Expr::apply(
            "atan2",
            [left.last().unwrap().clone(), right.last().unwrap().clone()],
        );
        let result = optimize_for_evaluation(&expression);
        // Release Expr chains iteratively: this test is about optimizer/evaluator
        // stack usage, not the Arc-based destruction of an owned source chain.
        drop(expression);
        while left.pop().is_some() {}
        while right.pop().is_some() {}
        let program = result.unwrap();
        assert!(program.scratch_slots() <= 2);
        assert_eq!(
            program.eval_point_f64(&[0.25, other]).unwrap().to_bits(),
            expected_left.atan2(expected_right).to_bits()
        );
    }

    #[test]
    fn visit_count_tracks_dag_edges_not_unfolded_paths() {
        let mut expression = Expr::symbol("x");
        let mut expected: f64 = 1.0;
        for _ in 0..256 {
            expression = Expr::apply("atan2", [expression.clone(), expression]);
            expected = expected.atan2(expected);
        }
        let program = optimize_for_evaluation(&expression).unwrap();
        assert_eq!(program.instruction_count(), 257);
        assert_eq!(program.scratch_slots(), 1);
        assert_eq!(
            program.eval_point_f64(&[1.0]).unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn streaming_million_point_batch_reuses_fixed_buffer_and_preserves_bits() {
        let x = Expr::symbol("x");
        let expression = Expr::add([Expr::pow(x, 3).unwrap(), Expr::integer(11)]);
        let program = optimize_for_evaluation(&expression).unwrap();
        let input: Vec<_> = (0..1_000_003)
            .map(|point| f64::from(point) / 13.0 - 20_000.0)
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let chunk_size = OptimizedProgram::DEFAULT_STREAM_CHUNK_SIZE;
        pool.install(|| {
            let rows = program.eval_batch_rows_f64(&input, 1).unwrap();
            let columns = program.eval_batch_columns_f64(&[&input]).unwrap();
            assert_bit_identical(&columns, &rows);
            check_stream(&rows, chunk_size, |sink| {
                program
                    .eval_stream_rows_f64(&input, 1, chunk_size, sink)
                    .unwrap();
            });
            let odd_chunk = std::num::NonZeroUsize::new(4_099).unwrap();
            check_stream(&columns, odd_chunk, |sink| {
                program
                    .eval_stream_columns_f64(&[&input], odd_chunk, sink)
                    .unwrap();
            });
        });
    }

    #[test]
    fn streaming_matches_batch_layout_validation_and_constant_behavior() {
        let chunk = OptimizedProgram::DEFAULT_STREAM_CHUNK_SIZE;
        let variable = optimize_for_evaluation(&Expr::symbol("x")).unwrap();
        let not_emitted = |_: &[f64]| panic!("layout error or empty input must not emit a chunk");
        assert_eq!(
            variable.eval_stream_rows_f64(&[2.0], 2, chunk, not_emitted),
            Err(OptimizedEvaluationError::InvalidRowBuffer {
                length: 1,
                stride: 2
            })
        );
        assert_eq!(
            variable.eval_stream_columns_f64(&[], chunk, not_emitted),
            Err(OptimizedEvaluationError::ColumnCountMismatch {
                expected: 1,
                actual: 0
            })
        );
        variable
            .eval_stream_columns_f64(&[&[]], chunk, not_emitted)
            .unwrap();
        let constant = optimize_for_evaluation(&Expr::integer(7)).unwrap();
        check_stream(&[7.0], chunk, |sink| {
            constant.eval_stream_columns_f64(&[], chunk, sink).unwrap();
        });
    }

    #[test]
    fn every_block_width_matches_serial_ssa() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let multiply_then_add = Expr::add([Expr::mul([x.clone(), y.clone()]), z]);
        let shared = Expr::apply("atan2", [x.clone(), y.clone()]);
        let shared_dag = Expr::add([
            Expr::apply("sin", [shared.clone()]),
            Expr::apply("cos", [shared.clone()]),
            Expr::pow(Expr::add([shared, Expr::integer(4)]), 2).unwrap(),
        ]);
        let variables: Vec<_> = (0..96)
            .map(|index| Expr::symbol(format!("arg_{index:03}")))
            .collect();
        let high_arity = Expr::add([Expr::mul(variables.iter().cloned()), Expr::add(variables)]);

        let pools = [1, 4].map(eval_pool);
        let epsilon = 2.0_f64.powi(-27);
        for (expression, points, first_row) in [
            (
                multiply_then_add,
                4_099,
                Some([1.0 + epsilon, 1.0 - epsilon, -1.0]),
            ),
            (shared_dag, 4_097, None),
            (smooth_expression(), 4_113, None),
            (high_arity, 4_103, None),
            (wide_sum(12_000, x), 83, None),
        ] {
            let program = optimize_for_evaluation(&expression).unwrap();
            let stride = program.variables().len();
            let mut rows: Vec<_> = (0..points * stride)
                .map(|index| 0.75 + f64::from((index % 127) as u16) / 256.0)
                .collect();
            if let Some(first_row) = first_row {
                rows[..3].copy_from_slice(&first_row);
                assert_eq!(
                    reference_ssa(&program, &rows[..3]).to_bits(),
                    0.0_f64.to_bits()
                );
            }
            assert_every_block_width_matches_ssa(&program, &rows, &pools);
        }
    }

    const SHARED_REDUCTION_TERMS: usize = 12_001;

    #[test]
    fn shared_cse_reductions_and_epilogues_match_serial_ssa() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let radius = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(y.clone(), 2).unwrap(),
        ]);
        let sin_x = Expr::apply("sin", [x]);
        let cos_y = Expr::apply("cos", [y]);
        let phases: Vec<_> = (1..=SHARED_REDUCTION_TERMS)
            .map(|index| {
                let scaled_radius =
                    Expr::mul([Expr::rational(index, 16_384).unwrap(), radius.clone()]);
                let phase = Expr::add([scaled_radius, sin_x.clone()]);
                Expr::apply("atan2", [phase, cos_y.clone()])
            })
            .collect();
        let sum = Expr::add(phases.iter().cloned());
        let wrapped = Expr::apply("atan2", [sum.clone(), phases[0].clone()]);
        let product = Expr::mul(phases.into_iter().map(|phase| {
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::rational(1, 65_536).unwrap(), phase]),
            ])
        }));
        // Scale numerator and denominator by two so canonical Add keeps the radius node.
        let denominator = Expr::add([Expr::mul([Expr::integer(2), radius]), Expr::integer(2)]);
        let quotient = Expr::mul([
            Expr::integer(2),
            sum.clone(),
            Expr::pow(denominator, -1).unwrap(),
        ]);
        let quotient = symrs_core::AlgebraicRewrite
            .simplify(&quotient, &[], 0)
            .unwrap()
            .expression;

        let [sum, product, quotient, wrapped] =
            [sum, product, quotient, wrapped].map(|expr| optimize_for_evaluation(&expr).unwrap());
        assert!(matches!(
            &sum.instructions()[sum.output_register()],
            OptOp::Add(operands) if operands.len() == SHARED_REDUCTION_TERMS
        ));
        assert!(matches!(
            &product.instructions()[product.output_register()],
            OptOp::Multiply(operands) if operands.len() == SHARED_REDUCTION_TERMS
        ));
        assert_quotient_radius_reuse(&quotient);
        let instructions = wrapped.instructions();
        assert!(matches!(
            &instructions[wrapped.output_register()],
            OptOp::Call { function: OptFunction::Atan2, arguments }
                if matches!(&instructions[arguments[0]],
                    OptOp::Add(operands) if operands.len() == SHARED_REDUCTION_TERMS
                        && operands.contains(&arguments[1]))
        ));

        // Four full width-16 blocks and a tail keep width 16 even in the four-worker pool.
        let rows: [[f64; 2]; 65] = std::array::from_fn(|point| {
            [
                (point as f64 - 32.0) / 32.0,
                (((point * 13 + 1) % 31) as f64 - 15.0) / 16.0,
            ]
        });
        let pools = [1, 4].map(eval_pool);
        for (program, exports, epilogue, extra_calls) in [
            (sum, 3, false, 0),
            (product, 3, false, 0),
            (quotient, 3, true, 0),
            (wrapped, 4, true, 1),
        ] {
            assert!(program.instruction_count() >= 32_768);
            assert!(program.op_counts().total() >= 32_768);
            assert_eq!(
                program.op_counts().calls,
                SHARED_REDUCTION_TERMS + 2 + extra_calls
            );
            assert_eq!(
                program.partition_shape(),
                Some((exports, SHARED_REDUCTION_TERMS, epilogue)),
            );
            assert_every_block_width_matches_ssa(&program, rows.as_flattened(), &pools);
        }
    }

    #[test]
    fn huge_unpartitioned_shared_dag_parallelizes_64_points() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        const CHAIN_CALLS: usize = 32_768;
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let mut chain = vec![x.clone()];
        for _ in 0..CHAIN_CALLS {
            chain.push(Expr::apply(
                "atan2",
                [chain.last().unwrap().clone(), y.clone()],
            ));
        }
        let shared = chain.last().unwrap();
        let expression = Expr::apply(
            "atan2",
            [
                Expr::apply("atan2", [shared.clone(), x]),
                Expr::apply("atan2", [y, shared.clone()]),
            ],
        );
        let compiled = optimize_for_evaluation(&expression);
        // Release the owned Expr chain iteratively, independently of optimizer success.
        drop(expression);
        while chain.pop().is_some() {}
        let program = compiled.unwrap();
        assert_eq!(program.op_counts().calls, CHAIN_CALLS + 3);
        assert_eq!(program.partition_shape(), None);

        let rows: [[f64; 2]; 64] = std::array::from_fn(|point| [0.25 + point as f64 / 64.0, 0.5]);
        let expected = rows.map(|row| reference_ssa(&program, &row));
        assert!(expected.windows(2).all(|pair| pair[0] > pair[1]));
        for threads in [1, 4] {
            let workers = AtomicUsize::new(0);
            let mut actual = [0.0; 64];
            let read = |point: usize, index: usize| {
                // Observe a worker without instrumenting the chain's repeated reads of y.
                if index == 0 {
                    let worker = rayon::current_thread_index().unwrap();
                    workers.fetch_or(1 << worker, Ordering::Relaxed);
                }
                rows[point][index]
            };
            eval_pool(threads).install(|| {
                program.eval_points_into(&mut actual, super::tuning::PointBlock::Sixteen, &read);
            });
            assert_bit_identical(&actual, &expected);
            let workers = workers.into_inner().count_ones();
            if threads == 4 {
                assert!(workers > 1, "64 points ran on just {workers} worker");
            } else {
                assert_eq!(workers, 1);
            }
        }
    }

    fn assert_quotient_radius_reuse(program: &OptimizedProgram) {
        let ops = program.instructions();
        let OptOp::Multiply(factors) = &ops[program.output_register()] else {
            panic!("expected a product of the numerator and reciprocal");
        };
        assert!(factors.iter().any(|&id| matches!(&ops[id],
        OptOp::Add(terms) if terms.len() == SHARED_REDUCTION_TERMS)));
        let denominator = factors
            .iter()
            .find_map(|&id| match ops[id] {
                OptOp::Power { base, exponent: -1 } => Some(base),
                _ => None,
            })
            .expect("expected a reciprocal");
        let OptOp::Add(terms) = &ops[denominator] else {
            panic!("expected an addition in the denominator");
        };
        let radius = terms
            .iter()
            .find_map(|&id| match &ops[id] {
                OptOp::Multiply(factors) => factors
                    .iter()
                    .copied()
                    .find(|&id| matches!(ops[id], OptOp::Add(_))),
                _ => None,
            })
            .expect("expected a scaled radius in the denominator");
        assert_eq!(
            ops.iter()
                .filter(|op| matches!(op, OptOp::Multiply(factors) if factors.contains(&radius)))
                .count(),
            SHARED_REDUCTION_TERMS + 1,
            "every numerator operand and the denominator must use the same radius register",
        );
    }

    fn eval_pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    fn assert_every_block_width_matches_ssa(
        program: &OptimizedProgram,
        rows: &[f64],
        pools: &[rayon::ThreadPool],
    ) {
        let stride = program.variables().len();
        let expected: Vec<_> = rows
            .chunks_exact(stride)
            .map(|row| reference_ssa(program, row))
            .collect();
        for pool in pools {
            pool.install(|| {
                let scalar: Vec<_> = rows
                    .chunks_exact(stride)
                    .map(|row| program.eval_point_f64(row).unwrap())
                    .collect();
                assert_bit_identical(&scalar, &expected);
                for block in [
                    super::tuning::PointBlock::Scalar,
                    super::tuning::PointBlock::Four,
                    super::tuning::PointBlock::Eight,
                    super::tuning::PointBlock::Sixteen,
                ] {
                    let mut actual = vec![0.0; expected.len()];
                    program.eval_points_into(&mut actual, block, &|point, index| {
                        rows[point * stride + index]
                    });
                    assert_bit_identical(&actual, &expected);
                }
            });
        }
    }

    #[test]
    fn tuning_accounts_for_live_slots_worker_count_and_io() {
        let program = optimize_for_evaluation(&smooth_expression()).unwrap();
        let slots = program.scratch_slots();
        for (lane_budget, expected) in [(16, 16), (15, 8), (8, 8), (7, 4), (4, 4), (3, 1), (0, 1)] {
            let geometry = CacheGeometry {
                l1d_bytes: slots * lane_budget * 8 * 2,
                ..CacheGeometry::DEFAULT
            };
            assert_eq!(
                program.recommended_point_block_width_for(geometry),
                expected
            );
        }

        let geometry = CacheGeometry::DEFAULT;
        let block_width = program.recommended_point_block_width_for(geometry);
        let chunk = |threads| {
            program
                .recommended_stream_chunk_size_for(geometry, threads)
                .get()
        };
        assert_eq!(chunk(0), chunk(1));
        assert_eq!(chunk(4), 4 * chunk(1));
        assert!(chunk(1).is_multiple_of(block_width));
        let worker_bytes = chunk(1) * (program.variables().len() + 1) * 8 + slots * block_width * 8;
        assert!(worker_bytes <= geometry.l2_bytes / 2);

        let small = CacheGeometry {
            l2_bytes: 4096,
            ..geometry
        };
        assert!(program.recommended_stream_chunk_size_for(small, 4).get() < chunk(1));
        assert_eq!(
            program.recommended_stream_chunk_size_for(small, 1),
            program.recommended_stream_chunk_size_for(small, 4)
        );
        let tiny = CacheGeometry {
            l2_bytes: 1,
            ..geometry
        };
        assert_eq!(program.recommended_stream_chunk_size_for(tiny, 4).get(), 1);
        let huge = CacheGeometry {
            l2_bytes: usize::MAX,
            ..geometry
        };
        assert_eq!(
            program
                .recommended_stream_chunk_size_for(huge, usize::MAX)
                .get(),
            65_536
        );

        let host = CacheGeometry::detect();
        assert_eq!(
            program.recommended_point_block_width(),
            program.recommended_point_block_width_for(host)
        );
        assert_eq!(
            program.recommended_stream_chunk_size(),
            program.recommended_stream_chunk_size_for(host, rayon::current_num_threads())
        );
    }

    fn check_stream(
        expected: &[f64],
        size: std::num::NonZeroUsize,
        run: impl FnOnce(&mut dyn FnMut(&[f64])),
    ) {
        let mut start = 0;
        let mut buffer = None;
        run(&mut |chunk| {
            assert_eq!(chunk.len(), (expected.len() - start).min(size.get()));
            let address = chunk.as_ptr();
            assert_eq!(*buffer.get_or_insert(address), address);
            let end = start + chunk.len();
            assert_bit_identical(chunk, &expected[start..end]);
            start = end;
        });
        assert_eq!(start, expected.len());
    }

    fn wide_sum(count: u32, argument: Expr) -> Expr {
        Expr::add(
            (1..=count).map(|scale| {
                Expr::apply("sin", [Expr::mul([Expr::integer(scale), argument.clone()])])
            }),
        )
    }

    fn reference_ssa(program: &OptimizedProgram, point: &[f64]) -> f64 {
        let mut values: Vec<f64> = Vec::with_capacity(program.instruction_count());
        for op in program.instructions() {
            let result = match op {
                OptOp::Constant(value) => *value,
                OptOp::Variable(index) => point[*index],
                OptOp::Add(operands) => operands.iter().fold(0.0, |sum, &id| sum + values[id]),
                OptOp::Multiply(operands) => operands
                    .iter()
                    .fold(1.0, |product, &id| product * values[id]),
                OptOp::Power { base, exponent } => values[*base].powi(*exponent),
                OptOp::Call {
                    function,
                    arguments,
                } => {
                    let x = values[arguments[0]];
                    match function {
                        OptFunction::Exp => x.exp(),
                        OptFunction::Log => x.ln(),
                        OptFunction::LogAbs => x.abs().ln(),
                        OptFunction::Sqrt => x.sqrt(),
                        OptFunction::Sin => x.sin(),
                        OptFunction::Cos => x.cos(),
                        OptFunction::Tan => x.tan(),
                        OptFunction::ArcSin => x.asin(),
                        OptFunction::ArcCos => x.acos(),
                        OptFunction::ArcTan => x.atan(),
                        OptFunction::Sinh => x.sinh(),
                        OptFunction::Cosh => x.cosh(),
                        OptFunction::Tanh => x.tanh(),
                        OptFunction::ArcSinh => x.asinh(),
                        OptFunction::ArcCosh => x.acosh(),
                        OptFunction::ArcTanh => x.atanh(),
                        OptFunction::Atan2 => x.atan2(values[arguments[1]]),
                    }
                }
            };
            values.push(result);
        }
        values[program.output_register()]
    }
}
