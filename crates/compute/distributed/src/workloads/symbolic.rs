//! Ordered distributed transformations of exact expressions and binary64 evaluation grids.

use symrs::ExprExt;
use symrs::math::numeric::optimize_for_evaluation_with_variables;
use symrs_algebra::{GroebnerBasis, GroebnerLimits, Polynomial};
use symrs_core::{Expr, Symbol};

use crate::coordination::prepare_on_each_rank;
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::codecs::{expr_codec, f64_codec, pair_codec, symbol_codec, vec_codec};
use crate::{Communicator, DistError, Result};

/// Applies the same fallible operation to independent expressions on all ranks.
///
/// Call collectively. Rank zero supplies the expressions and schedule partition
/// settings and receives the ordered results. Every rank supplies an equivalent
/// operation; it must not use the communicator and may run concurrently on Rayon.
///
/// # Errors
/// An operation or expression codec error terminates the schedule collectively.
pub fn distributed_expr_map(
    comm: &(impl Communicator + ?Sized),
    expressions: &[Expr],
    operation: impl Fn(&Expr) -> Result<Expr> + Sync,
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Expr>>> {
    distributed_rayon_map(
        comm,
        expressions,
        expr_codec(),
        operation,
        expr_codec(),
        schedule,
    )
}

/// Differentiates each expression with respect to the same rank-zero symbol.
///
/// Call collectively; only rank zero supplies inputs and gets ordered results.
///
/// # Errors
/// Differentiation and codec failures are reported collectively.
pub fn distributed_diff_batch(
    comm: &(impl Communicator + ?Sized),
    expressions: &[Expr],
    variable: &Symbol,
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Expr>>> {
    let codec = symbol_codec();
    let variable =
        prepare_on_each_rank(comm, || codec.encode(variable), |bytes| codec.decode(bytes))?;
    distributed_expr_map(
        comm,
        expressions,
        |expr| expr.diff(&variable).map_err(workload_error),
        schedule,
    )
}

/// Expands each expression, retaining domain restrictions.
///
/// Call collectively; only rank zero supplies inputs and gets ordered results.
///
/// # Errors
/// Expansion and codec failures are reported collectively.
pub fn distributed_expand_batch(
    comm: &(impl Communicator + ?Sized),
    expressions: &[Expr],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Expr>>> {
    distributed_expr_map(
        comm,
        expressions,
        |expr| expr.expand().map_err(workload_error),
        schedule,
    )
}

/// Applies bounded exact elementary simplification to each expression.
///
/// Call collectively; only rank zero supplies inputs and gets ordered results.
///
/// # Errors
/// Simplification and codec failures are reported collectively.
pub fn distributed_simplify_batch(
    comm: &(impl Communicator + ?Sized),
    expressions: &[Expr],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Expr>>> {
    distributed_expr_map(
        comm,
        expressions,
        |expr| expr.simplify().map_err(workload_error),
        schedule,
    )
}

/// Factors each rational polynomial over ℚ, retaining domain restrictions.
///
/// Call collectively; only rank zero supplies inputs and gets ordered results.
///
/// # Errors
/// Nonpolynomial expressions, incomplete factorizations, and codec failures
/// are reported collectively.
pub fn distributed_factor_batch(
    comm: &(impl Communicator + ?Sized),
    expressions: &[Expr],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Expr>>> {
    distributed_expr_map(
        comm,
        expressions,
        |expr| expr.factor().map_err(workload_error),
        schedule,
    )
}

/// Compiles the rank-zero expression once per rank and evaluates an ordered grid.
///
/// Call collectively; only rank zero supplies inputs and gets ordered results.
/// Each point supplies one coordinate per variable, in the declared order.
/// An empty grid yields no results; for a constant with no declared variables,
/// each empty point produces one result. Evaluation uses the optimizer's normal
/// binary64 semantics without rejecting IEEE NaNs or infinities.
///
/// # Errors
/// Codec and compilation failures, including guarded expressions and missing or
/// duplicate variables, are collective. A point with the wrong arity is also a
/// collective error.
pub fn distributed_eval_grid(
    comm: &(impl Communicator + ?Sized),
    expression: &Expr,
    variables: &[Symbol],
    points: &[Vec<f64>],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<f64>>> {
    let codec = pair_codec::<Expr, Vec<Symbol>>();
    let program = prepare_on_each_rank(
        comm,
        || codec.encode(&(expression.clone(), variables.to_vec())),
        |bytes| {
            let (expression, variables) = codec.decode(bytes)?;
            optimize_for_evaluation_with_variables(&expression, &variables).map_err(workload_error)
        },
    )?;
    distributed_rayon_map(
        comm,
        points,
        vec_codec::<f64>(),
        |point| program.eval_point_f64(point).map_err(workload_error),
        f64_codec(),
        schedule,
    )
}

/// Computes one reduced lexicographic Gröbner basis over the rationals per ideal.
///
/// Rank zero supplies the generator lists and receives the bases in input order.
/// Solves have no configured work limit. A failed solve or codec error
/// terminates the schedule collectively.
pub fn distributed_groebner_batch(
    comm: &(impl Communicator + ?Sized),
    ideals: &[Vec<Polynomial>],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<Vec<Polynomial>>>> {
    distributed_rayon_map(
        comm,
        ideals,
        vec_codec::<Polynomial>(),
        |generators| {
            GroebnerBasis::compute_with_limits(
                generators.iter().cloned(),
                GroebnerLimits::unbounded(),
            )
            .map(|basis| basis.cloned_polynomials_where(|_| true))
            .map_err(workload_error)
        },
        vec_codec::<Polynomial>(),
        schedule,
    )
}

fn workload_error(error: impl std::error::Error) -> DistError {
    DistError::Workload(error.to_string())
}
