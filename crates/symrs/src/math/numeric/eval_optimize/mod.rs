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
mod tests;
