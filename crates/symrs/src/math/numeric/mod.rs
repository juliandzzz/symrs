//! Numerical evaluation, optimized binary64 programs, and code generation.

pub mod codegen;
pub mod compiled;
pub mod compiled_eval;
pub mod discretize;
pub mod eval;
pub mod eval_engine;
pub mod eval_optimize;
pub mod ode;
pub mod plotting;
pub mod roots;
pub mod special_eval;
pub mod vegas;

pub use codegen::{
    CodegenError, emit_optimized_c, emit_optimized_rust, generate_c_source, generate_rust_source,
};
pub use compiled_eval::{CompiledEvaluator, CompiledEvaluatorCompileError};
pub use eval::{evaluate_complex, evaluate_real};
pub use eval_optimize::{
    OptimizationError, OptimizedEvaluationError, OptimizedMultiProgram, OptimizedProgram,
    optimize_for_evaluation, optimize_for_evaluation_with_variables,
    optimize_many_for_evaluation_with_variables,
};
