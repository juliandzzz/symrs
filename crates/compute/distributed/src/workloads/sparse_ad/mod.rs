//! Distributed sparse derivative sweeps and nonlinear multistart optimization.

mod multistart;

use std::collections::BTreeMap;

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::ad::{SparseAdError, SparseMatrix, sparse_hessian, sparse_jacobian};
use symrs_sparse_ad::coloring::SparsityPattern;

use crate::coordination::prepare_on_each_rank;
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::WireCodec;
use crate::{Communicator, DistError, Result};

pub use multistart::{MultiStartSolution, distributed_nlp_multistart};

/// One fixed CSR structure and the values of its entries at each grid point.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseDerivativeGrid {
    pub pattern: SparsityPattern,
    /// One row-major CSR value vector per point, in input order.
    pub values: Vec<Vec<f64>>,
}

/// Evaluates the sparse Jacobian of `equations` at each point.
///
/// Call collectively. Rank zero supplies the expressions, variable order, fixed
/// parameters used by the derivative entries, and points in variable order. Each
/// rank compiles the same derivative once. Only rank zero receives the ordered
/// results; an empty grid returns the structure with no values.
///
/// # Errors
/// Codec, differentiation, compilation, and point evaluation failures are
/// returned collectively when the transport remains intact.
pub fn distributed_sparse_jacobian_grid(
    comm: &(impl Communicator + ?Sized),
    equations: &[Expr],
    variables: &[Symbol],
    parameters: &BTreeMap<Symbol, f64>,
    points: &[Vec<f64>],
    schedule: &ScheduleOptions,
) -> Result<Option<SparseDerivativeGrid>> {
    distributed_derivative_grid(
        comm,
        || equations.to_vec(),
        |equations, variables| sparse_jacobian(equations, variables),
        variables,
        parameters,
        points,
        schedule,
    )
}

/// Evaluates the full symmetric sparse Hessian of `objective` at each point.
///
/// Uses the same collective, parameter, and error semantics as
/// [`distributed_sparse_jacobian_grid`].
pub fn distributed_sparse_hessian_grid(
    comm: &(impl Communicator + ?Sized),
    objective: &Expr,
    variables: &[Symbol],
    parameters: &BTreeMap<Symbol, f64>,
    points: &[Vec<f64>],
    schedule: &ScheduleOptions,
) -> Result<Option<SparseDerivativeGrid>> {
    distributed_derivative_grid(
        comm,
        || objective.clone(),
        sparse_hessian,
        variables,
        parameters,
        points,
        schedule,
    )
}

fn distributed_derivative_grid<D: WireCodec>(
    comm: &(impl Communicator + ?Sized),
    source: impl FnOnce() -> D,
    differentiate: impl FnOnce(&D, &[Symbol]) -> std::result::Result<SparseMatrix, SparseAdError>,
    variables: &[Symbol],
    parameters: &BTreeMap<Symbol, f64>,
    points: &[Vec<f64>],
    schedule: &ScheduleOptions,
) -> Result<Option<SparseDerivativeGrid>> {
    let codec = <(D, (Vec<Symbol>, BTreeMap<Symbol, f64>))>::CODEC;
    let (evaluator, pattern) = prepare_on_each_rank(
        comm,
        || codec.encode(&(source(), (variables.to_vec(), parameters.clone()))),
        |bytes| {
            let (source, (variables, parameters)) = codec.decode(bytes)?;
            let derivative = differentiate(&source, &variables).map_err(workload_error)?;
            let evaluator = derivative
                .compile_numeric(&variables, &parameters)
                .map_err(workload_error)?;
            let pattern = (comm.rank() == 0).then(|| derivative.pattern().clone());
            Ok((evaluator, pattern))
        },
    )?;
    let values = distributed_rayon_map(
        comm,
        points,
        Vec::<f64>::CODEC,
        |point| evaluator.values(point).map_err(workload_error),
        Vec::<f64>::CODEC,
        schedule,
    )?;
    Ok(pattern
        .zip(values)
        .map(|(pattern, values)| SparseDerivativeGrid { pattern, values }))
}

fn workload_error(error: impl std::fmt::Display) -> DistError {
    DistError::Workload(error.to_string())
}
