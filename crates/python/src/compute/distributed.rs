//! Python bindings for SYMR frames and in-process collective workloads.

use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::One;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use symrs::{Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::transport::LocalCommunicator;
use symrs_distributed::wire::codecs::vec_codec;
use symrs_distributed::wire::{MAX_PAYLOAD, WireError, WireReader, WireWriter};
use symrs_distributed::workloads::{
    integrate::{self, DistributedIntegral},
    reasoning::{self, SmtPortfolioDecision, SmtStatus},
    symbolic,
};
use symrs_distributed::{Communicator, LocalCluster};
use symrs_logic::LogicLimits;
use symrs_tcs::{TcsLimits, spectral_graph::WeightedGraph};
use symrs_verify::{SmtBackend, SmtLimits};

use crate::algebra::poly::PyPolynomial;
use crate::coerce;
use crate::core::PyExpr;
use crate::domains::cs::{PyPresburgerFormula, PySmtLimits, coerce_smt_formula};
use crate::support::symrs_error;

const F64_BATCH_KIND: u16 = 0x500;
const STRING_BATCH_KIND: u16 = 0x501;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wire_max_payload, module)?)?;
    module.add_function(wrap_pyfunction!(encode_frame, module)?)?;
    module.add_function(wrap_pyfunction!(decode_frame, module)?)?;
    module.add_function(wrap_pyfunction!(encode_f64_batch, module)?)?;
    module.add_function(wrap_pyfunction!(decode_f64_batch, module)?)?;
    module.add_function(wrap_pyfunction!(encode_string_batch, module)?)?;
    module.add_function(wrap_pyfunction!(decode_string_batch, module)?)?;
    module.add_function(wrap_pyfunction!(decode_expr_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_diff_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_eval_grid, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_expand_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_factor_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_integrate_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_presburger_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_simplify_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_smt_batch, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_smt_portfolio, module)?)?;
    module.add_function(wrap_pyfunction!(distributed_tutte_batch, module)?)?;
    module.add_function(wrap_pyfunction!(encode_expr_batch, module)?)?;
    Ok(())
}

/// Maximum SYMR body length in bytes, excluding the header.
#[pyfunction]
fn wire_max_payload() -> usize {
    MAX_PAYLOAD
}

/// Wrap an opaque payload in a versioned, checksummed SYMR frame.
#[pyfunction]
fn encode_frame<'py>(
    py: Python<'py>,
    kind: u16,
    payload_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let frame = py
        .detach(|| symrs_distributed::wire::encode_frame(kind, payload_bytes))
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &frame))
}

/// Validate a SYMR frame and return (kind, payload) without interpreting its body.
#[pyfunction(signature = (frame_bytes, expected_kind=None))]
fn decode_frame<'py>(
    py: Python<'py>,
    frame_bytes: &[u8],
    expected_kind: Option<u16>,
) -> PyResult<(u16, Bound<'py, PyBytes>)> {
    let (kind, payload) = py
        .detach(|| symrs_distributed::wire::decode_frame(frame_bytes, expected_kind))
        .map_err(symrs_error)?;
    Ok((kind, PyBytes::new(py, payload)))
}

/// Encode IEEE 754 binary64 values as a little-endian array in a SYMR frame.
#[pyfunction]
fn encode_f64_batch(py: Python<'_>, values: Vec<f64>) -> PyResult<Bound<'_, PyBytes>> {
    if values.len() > MAX_PAYLOAD / size_of::<f64>() {
        return Err(symrs_error(WireError::Limit));
    }
    let frame = py
        .detach(move || {
            let mut writer = WireWriter::new(F64_BATCH_KIND);
            for value in values {
                writer.put_f64(value)?;
            }
            Ok::<_, WireError>(writer.finish())
        })
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &frame))
}

/// Decode a SYMR binary64 array, preserving signed zeros and NaN bits.
#[pyfunction]
fn decode_f64_batch(py: Python<'_>, frame_bytes: &[u8]) -> PyResult<Vec<f64>> {
    py.detach(|| {
        let (_, payload) = symrs_distributed::wire::decode_frame(frame_bytes, Some(F64_BATCH_KIND))
            .map_err(symrs_error)?;
        let (values, tail) = payload.as_chunks::<8>();
        if !tail.is_empty() {
            return Err(symrs_error(WireError::Truncated));
        }
        Ok(values
            .iter()
            .map(|bytes| f64::from_le_bytes(*bytes))
            .collect())
    })
}

/// Encode a counted sequence of length-prefixed UTF-8 strings.
#[pyfunction]
fn encode_string_batch(py: Python<'_>, values: Vec<String>) -> PyResult<Bound<'_, PyBytes>> {
    let frame = py
        .detach(move || {
            if values.len() >= MAX_PAYLOAD / size_of::<u32>() {
                return Err(WireError::Limit);
            }
            let mut writer = WireWriter::new(STRING_BATCH_KIND);
            writer.put_u32(values.len() as u32)?;
            for value in values {
                writer.put_bytes(value.as_bytes())?;
            }
            Ok(writer.finish())
        })
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &frame))
}

/// Decode UTF-8 strings, checking lengths, UTF-8 validity and trailing bytes.
#[pyfunction]
fn decode_string_batch(py: Python<'_>, frame_bytes: &[u8]) -> PyResult<Vec<String>> {
    py.detach(|| {
        let mut reader = WireReader::new(STRING_BATCH_KIND, frame_bytes).map_err(symrs_error)?;
        let count = reader.get_u32().map_err(symrs_error)? as usize;
        if count > frame_bytes.len() / size_of::<u32>() {
            return Err(symrs_error(WireError::Truncated));
        }
        let mut values = Vec::new();
        for _ in 0..count {
            let bytes = reader.get_bytes().map_err(symrs_error)?;
            let value = str::from_utf8(bytes).map_err(symrs_error)?;
            values.push(value.to_owned());
        }
        reader.finish().map_err(symrs_error)?;
        Ok(values)
    })
}

/// Encode exact expressions in a versioned, checksummed SYMR frame.
///
/// Parameters
/// ----------
/// exprs : iterable of ExprLike
///     Expressions, integers, or fractions, in their original order.
///
/// Returns
/// -------
/// bytes
///     Complete SYMR frame preserving exact expressions and domain conditions.
///
/// Raises
/// ------
/// ValueError
///     If a value cannot be encoded within the wire format limits.
#[pyfunction]
fn encode_expr_batch<'py>(
    py: Python<'py>,
    exprs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let exprs = exact_exprs(exprs)?;
    let frame = py
        .detach(|| vec_codec::<Expr>().encode(&exprs))
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &frame))
}

/// Decode exact expressions from a SYMR frame.
///
/// Parameters
/// ----------
/// frame_bytes : bytes
///     Complete expression batch frame from ``encode_expr_batch``.
///
/// Returns
/// -------
/// list of Expr
///     Decoded expressions in their original order, with domain conditions.
///
/// Raises
/// ------
/// ValueError
///     If the frame is malformed, incompatible, or not an expression batch.
#[pyfunction]
fn decode_expr_batch(py: Python<'_>, frame_bytes: &[u8]) -> PyResult<Vec<PyExpr>> {
    py.detach(|| vec_codec::<Expr>().decode(frame_bytes))
        .map(coerce::wrap_exprs)
        .map_err(symrs_error)
}

/// Differentiate a batch with respect to the same symbol.
///
/// Parameters
/// ----------
/// exprs : iterable of ExprLike
///     Exact expressions to differentiate.
/// var : SymbolLike
///     Differentiation symbol or its name.
/// ranks : int, optional
///     Number of in-process ranks (default 2; 1 runs on a single rank).
/// chunk_size : int, optional
///     Maximum number of expressions per scheduled chunk (default 16).
///
/// Returns
/// -------
/// list of Expr
///     Derivatives in input order.
///
/// Raises
/// ------
/// ValueError
///     If a rank or chunk count is zero or the workload fails.
#[pyfunction(signature = (exprs, var, *, ranks=2, chunk_size=16))]
fn distributed_diff_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<PyExpr>> {
    let var = PyExpr::coerce_symbol(var)?;
    run_expr_batch(py, exprs, ranks, chunk_size, |comm, items, schedule| {
        symbolic::distributed_diff_batch(comm, items, &var, schedule)
    })
}

/// Algebraically expand each expression in a batch.
///
/// Parameters
/// ----------
/// exprs : iterable of ExprLike
///     Exact expressions to expand.
/// ranks : int, optional
///     Number of in-process ranks (default 2; 1 runs on a single rank).
/// chunk_size : int, optional
///     Maximum number of expressions per scheduled chunk (default 16).
///
/// Returns
/// -------
/// list of Expr
///     Expanded expressions in input order.
///
/// Raises
/// ------
/// ValueError
///     If a rank or chunk count is zero or the workload fails.
#[pyfunction(signature = (exprs, *, ranks=2, chunk_size=16))]
fn distributed_expand_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<PyExpr>> {
    run_expr_batch(
        py,
        exprs,
        ranks,
        chunk_size,
        symbolic::distributed_expand_batch,
    )
}

/// Simplify a batch using exact elementary rewrites.
///
/// Parameters
/// ----------
/// exprs : iterable of ExprLike
///     Exact expressions to simplify, without additional assumptions.
/// ranks : int, optional
///     Number of in-process ranks (default 2; 1 runs on a single rank).
/// chunk_size : int, optional
///     Maximum number of expressions per scheduled chunk (default 16).
///
/// Returns
/// -------
/// list of Expr
///     Simplified expressions in input order.
///
/// Raises
/// ------
/// ValueError
///     If a rank or chunk count is zero or the workload fails.
#[pyfunction(signature = (exprs, *, ranks=2, chunk_size=16))]
fn distributed_simplify_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<PyExpr>> {
    run_expr_batch(
        py,
        exprs,
        ranks,
        chunk_size,
        symbolic::distributed_simplify_batch,
    )
}

/// Factor each polynomial in a batch over the rationals.
///
/// Parameters
/// ----------
/// exprs : iterable of ExprLike
///     Rational polynomials to factor.
/// ranks : int, optional
///     Number of in-process ranks (default 2; 1 runs on a single rank).
/// chunk_size : int, optional
///     Maximum number of expressions per scheduled chunk (default 16).
///
/// Returns
/// -------
/// list of Expr
///     Factored expressions in input order.
///
/// Raises
/// ------
/// ValueError
///     If a rank or chunk count is zero or the workload fails.
#[pyfunction(signature = (exprs, *, ranks=2, chunk_size=16))]
fn distributed_factor_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<PyExpr>> {
    run_expr_batch(
        py,
        exprs,
        ranks,
        chunk_size,
        symbolic::distributed_factor_batch,
    )
}

/// Evaluate an expression at a grid of real points.
///
/// Parameters
/// ----------
/// expr : ExprLike
///     Expression supported by the real-valued compiled evaluator, without
///     domain conditions.
/// variables : iterable of SymbolLike
///     Distinct variable symbols or names, in coordinate order.
///     Must include every free symbol in the expression.
/// points : iterable of iterable of float
///     One row per evaluation point, with one coordinate per variable.
/// ranks : int, optional
///     Number of in-process ranks (default 2; 1 runs on a single rank).
/// chunk_size : int, optional
///     Maximum number of points per scheduled chunk (default 64).
///
/// Returns
/// -------
/// list of float
///     Binary64 values in point order.
///     IEEE 754 infinities and NaNs are not rejected.
///
/// Raises
/// ------
/// ValueError
///     If a rank or chunk count is zero or the workload fails.
#[pyfunction(signature = (expr, variables, points, *, ranks=2, chunk_size=64))]
fn distributed_eval_grid(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<f64>> {
    let expr = PyExpr::coerce_expr(expr)?;
    let variables = coerce::symbols(variables)?;
    let points = coerce::items(points)?
        .map(|row| {
            coerce::items(&row?)?
                .map(|coordinate| coordinate?.extract::<f64>())
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    run_batch(py, &points, ranks, chunk_size, |comm, points, schedule| {
        symbolic::distributed_eval_grid(comm, &expr, &variables, points, schedule)
    })
}

/// Integrate each exact expression with respect to the same symbol.
///
/// Return elementary or special-function primitives in input order. Inputs
/// without a known primitive yield None; cancellation raises an exception.
#[pyfunction(signature = (exprs, var, *, ranks=2, chunk_size=16))]
fn distributed_integrate_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<Option<PyExpr>>> {
    let (var, conditions) = PyExpr::coerce_symbol_with_conditions(var)?;
    let items = coerce::items(exprs)?
        .map(|expr| {
            let expr = PyExpr::coerce_expr(&expr?)?.with_conditions(conditions.iter().cloned());
            Ok((expr, var.clone()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let active = symrs::ActiveCancellation::snapshot();
    let results = run_batch(py, &items, ranks, chunk_size, |comm, items, schedule| {
        active.enter(|| integrate::distributed_integrate_batch(comm, items, schedule))
    })?;
    results
        .into_iter()
        .map(|result| match result {
            DistributedIntegral::Elementary(expr) | DistributedIntegral::Special(expr) => {
                Ok(Some(PyExpr::from_expr(expr)))
            }
            DistributedIntegral::NonElementary | DistributedIntegral::Unsupported => Ok(None),
            DistributedIntegral::Cancelled => {
                Err(symrs_error(symrs::cancel::Cancelled::requested()))
            }
        })
        .collect()
}

/// Decide each closed Presburger formula using exact Cooper elimination.
///
/// Return Boolean decisions in input order. Open formulas and exhausted
/// solver budgets raise ValueError rather than returning False.
#[pyfunction(signature = (formulas, *, ranks=2, chunk_size=16))]
fn distributed_presburger_batch(
    py: Python<'_>,
    formulas: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<bool>> {
    let formulas = coerce::items(formulas)?
        .map(|formula| {
            Ok(formula?
                .cast::<PyPresburgerFormula>()?
                .get()
                .as_native()
                .clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let limits = LogicLimits::default();
    run_batch(
        py,
        &formulas,
        ranks,
        chunk_size,
        |comm, formulas, schedule| {
            reasoning::distributed_presburger_batch(comm, formulas, &limits, schedule)
        },
    )
}

/// Decide each quantifier-free SMT formula independently using exact CAD.
///
/// Accept the same formula types as symrs.verify.smt_solve. Return "sat",
/// "unsat", or "unknown" in input order, without models. An unknown result
/// does not establish unsatisfiability.
#[pyfunction(signature = (formulas, *, ranks=2, chunk_size=16, limits=None))]
fn distributed_smt_batch(
    py: Python<'_>,
    formulas: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
    limits: Option<&PySmtLimits>,
) -> PyResult<Vec<&'static str>> {
    let formulas = coerce::items(formulas)?
        .map(|formula| coerce_smt_formula(py, &formula?))
        .collect::<PyResult<Vec<_>>>()?;
    let limits = limits.map_or_else(SmtLimits::default, |value| value.0);
    let statuses = run_batch(
        py,
        &formulas,
        ranks,
        chunk_size,
        |comm, formulas, schedule| {
            reasoning::distributed_smt_batch(comm, formulas, limits, schedule)
        },
    )?;
    Ok(statuses
        .into_iter()
        .map(|status| match status {
            SmtStatus::Sat => "sat",
            SmtStatus::Unsat => "unsat",
            SmtStatus::Unknown(_) => "unknown",
        })
        .collect())
}

/// Run the exact CAD and NLSAT backends on one quantifier-free SMT formula.
///
/// Accept the same formula types as symrs.verify.smt_solve. Return the
/// certified (status, backend) pair, preferring CAD to NLSAT when both
/// certify a decision. Return None if neither backend certifies a decision.
#[pyfunction(signature = (formula, *, ranks=2, limits=None))]
fn distributed_smt_portfolio(
    py: Python<'_>,
    formula: &Bound<'_, PyAny>,
    ranks: usize,
    limits: Option<&PySmtLimits>,
) -> PyResult<Option<(&'static str, &'static str)>> {
    let formula = coerce_smt_formula(py, formula)?;
    let limits = limits.map_or_else(SmtLimits::default, |value| value.0);
    let schedule = ScheduleOptions::new(ScheduleMode::Dynamic, NonZeroUsize::MIN);
    let decision = run_local(py, ranks, |comm| {
        let is_root = comm.rank() == 0;
        let backends: &[_] = if is_root {
            &[SmtBackend::Cad, SmtBackend::Nlsat]
        } else {
            &[]
        };
        reasoning::distributed_smt_portfolio(
            comm,
            is_root.then_some(&formula),
            backends,
            limits,
            &schedule,
        )
    })?;
    Ok(decision.map(|decision| {
        let (status, backend) = match decision {
            SmtPortfolioDecision::Sat(backend) => ("sat", backend),
            SmtPortfolioDecision::Unsat(backend) => ("unsat", backend),
        };
        (
            status,
            match backend {
                SmtBackend::Cad => "cad",
                SmtBackend::Nlsat => "nlsat",
                SmtBackend::Calc => "calc",
            },
        )
    }))
}

/// Compute exact Tutte polynomials for a batch of undirected edge lists.
///
/// Each input is an iterable of (u, v) tuples of nonnegative vertex indices.
/// Loops and parallel edges count separately. Return polynomials in Q[x, y]
/// in input order; an empty edge list yields the constant polynomial 1.
#[pyfunction(signature = (edge_lists, *, ranks=2, chunk_size=16))]
fn distributed_tutte_batch(
    py: Python<'_>,
    edge_lists: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
) -> PyResult<Vec<PyPolynomial>> {
    let graphs = coerce::items(edge_lists)?
        .map(|edges| unweighted_graph(&edges?))
        .collect::<PyResult<Vec<_>>>()?;
    run_batch(py, &graphs, ranks, chunk_size, |comm, graphs, schedule| {
        reasoning::distributed_tutte_batch(comm, graphs, TcsLimits::default(), schedule)
    })?
    .into_iter()
    .map(|polynomial| {
        PyPolynomial::from_polynomial(polynomial, vec![Symbol::new("x"), Symbol::new("y")])
    })
    .collect()
}

fn unweighted_graph(edges: &Bound<'_, PyAny>) -> PyResult<WeightedGraph> {
    let mut order = 0;
    let mut weighted = Vec::new();
    for edge in coerce::items(edges)? {
        let (u, v) = edge?.extract::<(usize, usize)>()?;
        let endpoint_order = u
            .max(v)
            .checked_add(1)
            .ok_or_else(|| PyValueError::new_err("graph vertex count overflows usize"))?;
        order = order.max(endpoint_order);
        weighted.push((u, v, BigRational::one()));
    }
    WeightedGraph::new(order, weighted).map_err(symrs_error)
}

fn exact_exprs(exprs: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    coerce::items(exprs)?
        .map(|expr| PyExpr::coerce_expr(&expr?))
        .collect()
}

fn run_expr_batch(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    ranks: usize,
    chunk_size: usize,
    workload: impl Fn(
        &LocalCommunicator,
        &[Expr],
        &ScheduleOptions,
    ) -> symrs_distributed::Result<Option<Vec<Expr>>>
    + Sync,
) -> PyResult<Vec<PyExpr>> {
    let exprs = exact_exprs(exprs)?;
    run_batch(py, &exprs, ranks, chunk_size, workload).map(coerce::wrap_exprs)
}

fn run_batch<I: Sync, O: Send>(
    py: Python<'_>,
    items: &[I],
    ranks: usize,
    chunk_size: usize,
    workload: impl Fn(
        &LocalCommunicator,
        &[I],
        &ScheduleOptions,
    ) -> symrs_distributed::Result<Option<O>>
    + Sync,
) -> PyResult<O> {
    let chunk_size = NonZeroUsize::new(chunk_size)
        .ok_or_else(|| PyValueError::new_err("chunk_size must be positive"))?;
    let schedule = ScheduleOptions::new(ScheduleMode::Dynamic, chunk_size);
    run_local(py, ranks, |comm| {
        let items = if comm.rank() == 0 { items } else { &[] };
        workload(comm, items, &schedule)
    })
    .map(|root| root.expect("rank zero returns the workload output"))
}

fn run_local<O: Send>(
    py: Python<'_>,
    ranks: usize,
    run_rank: impl Fn(&LocalCommunicator) -> symrs_distributed::Result<O> + Send + Sync,
) -> PyResult<O> {
    let ranks =
        NonZeroUsize::new(ranks).ok_or_else(|| PyValueError::new_err("ranks must be positive"))?;
    py.detach(|| -> symrs_distributed::Result<O> {
        let mut results = LocalCluster::run(ranks.get(), run_rank).into_iter();
        let root = results.next().expect("local cluster includes rank zero")?;
        for worker in results {
            worker?;
        }
        Ok(root)
    })
    .map_err(symrs_error)
}
