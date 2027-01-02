//! Exact symbolic algebra, calculus, equation solving, and numerical evaluation.
//!
//! Start with [`prelude`] for expression constructors and the [`ExprExt`] methods.
//! The crate root also provides common operations on expressions, polynomials,
//! matrices, equations, and physical quantities. Import specialized algorithms,
//! limits, and diagnostics from [`math`] or a domain module.
//!
//! ```
//! use symrs::prelude::*;
//! use symrs::parse_expr;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let f = parse_expr("x^2 + 3*x")?;
//! assert_eq!(f.diff("x")?, 2 * &sym("x") + 3);
//! # Ok(())
//! # }
//! ```
//!
//! [`simplify`] applies caller-provided rewrite rules. The prelude names
//! [`simplify_elementary`] `simplify` for use without a rule set. For a specific
//! algebraic goal, use [`simplification::simplify`].

#![allow(clippy::mutable_key_type)]

mod elementary;
mod expr_ext;

/// Expression parsing, formatting, and interchange.
pub mod io;
/// Mathematical algorithms and their domain-specific types.
pub mod math;
/// Everyday exact symbolic algebra and calculus.
pub mod prelude;
/// Goal-directed simplification of symbolic expressions.
pub mod simplification;
/// Exact finite sums of integer powers.
pub mod summation;
/// Conditional transformations with independently checked evidence.
pub mod transform;

// Domain entrypoints.
pub use math::{
    calculus, clifford, discretize, holonomic, lie, logic, numeric as numerics, pde, q_hypergeom,
    real_geometry, solving as solvers, special, tensor_ir, units, vector_calculus,
};
pub use symrs_algebra::polynomial;
pub use symrs_core::{
    attributes, budget, cancel, conditional_matching, expr, graph, pattern, replacement, rewrite,
    transformer, traversal,
};

// Expressions and symbols.
pub use attributes::{SymbolAttribute, SymbolAttributes, SymbolRegistry};
pub use elementary::{abs, cos, exp, ln, pi, sin, sqrt, tan};
pub use expr::{
    AtomKind, DomainCondition, ExactConstant, Expr, ExprError, ExprView, FunctionSymbol,
    IntoSymbol, Symbol, int, rat, sym,
};
pub use expr_ext::{ExprExt, FactorExprError, SeriesAtPointError, compile, diff};
pub use traversal::{free_symbols, substitute};

// Assumptions, matching, and rewriting.
pub use math::{Assumptions, GuardResult, Piecewise, Predicate, simplify_elementary};
pub use pattern::{Bindings, Pattern};
pub use rewrite::{AlgebraicRewrite, RewriteRule, SimplifyResult, simplify};
pub use simplification::simplify_full;
pub use transformer::{Transformer, expand};

// Algebra and equation solving.
pub use math::SymbolicExprMatrix;
pub use math::{
    Equation, RealAlgebraic, SolveSet, nsolve, real_roots, solve_equation_set,
    solve_equation_set_with,
};
pub use symrs_algebra::{
    CoefficientDomain, CompactPoly, GroebnerBasis, Monomial, MonomialOrder, Polynomial,
    PolynomialError, PolynomialIdeal, RationalFunction, SparseRationalFunctionMatrix,
    UniPolynomial,
};

// Calculus and physical quantities.
pub use math::cert::ObstructionWitness;
pub use math::{
    GeneralLimitOutcome, LimitDirection, LimitError, LimitTarget, LimitValue, TaylorSeries,
    differentiate, limit, taylor_series,
};
pub use units::{BaseDimension, Dimension, Quantity, Unit};

// Evaluation and cooperative cancellation.
pub use cancel::{
    ActiveCancellation, CancelReason, CancellationToken, Cancelled, check_cancelled,
    check_cancelled_now, is_cancelled, with_cancellation, with_timeout,
};
pub use math::{CompiledEvaluator, OptimizedProgram};

// Expression I/O.
pub use io::{
    ExprIoError, ExprIoLimits, FormatOptions, ParseMode, ParseOptions, format_expr, parse_expr,
    parse_expr_with, pretty_expr, to_mathematica, to_mathml,
};
