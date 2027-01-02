//! Exact fusion, braiding, Chern–Simons, and Levin–Wen constructions.

use pyo3::prelude::*;
use symrs::{Expr, SymbolicExprMatrix};
use symrs_condmat::topological_order::TopologicalOrderLimits as NativeLimits;

use crate::coerce::{Rows, wrap_exprs};
use crate::core::latex::{inline_math, matrix_latex};
use crate::display::html::{Tone, badge};
use crate::support::symrs_error;

mod braiding;
mod fusion;
mod k_matrix;
mod string_net;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TopologicalOrderLimits>()?;
    fusion::register(module)?;
    k_matrix::register(module)?;
    braiding::register(module)?;
    string_net::register(module)
}

/// Resource bounds for exact topological-order calculations.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct TopologicalOrderLimits(NativeLimits);

crate::support::py_limits! {
    TopologicalOrderLimits(NativeLimits);
    fields {
        max_rank: usize,
        max_k_matrix_dim: usize,
        max_group_order: usize,
        max_lagrangian_search_order: usize,
        max_groebner_degree: usize,
        max_groebner_basis: usize,
        max_hilbert_dim: usize,
        max_tube_dim: usize,
    }
}

fn expr_rows(rows: &[Vec<Expr>]) -> Rows {
    rows.iter()
        .map(|row| wrap_exprs(row.iter().cloned()))
        .collect()
}

fn modular_latex(s: &[Vec<Expr>], t: &[Expr]) -> PyResult<String> {
    let s = SymbolicExprMatrix::from_rows(s.to_vec()).map_err(symrs_error)?;
    let t = SymbolicExprMatrix::from_rows(
        t.iter()
            .enumerate()
            .map(|(i, value)| {
                let mut row = vec![Expr::integer(0); t.len()];
                row[i] = value.clone();
                row
            })
            .collect(),
    )
    .map_err(symrs_error)?;
    Ok(inline_math(&format!(
        r"S = {},\quad T = {}",
        matrix_latex(&s),
        matrix_latex(&t)
    )))
}

fn check_badge(label: &str, passed: bool) -> String {
    if passed {
        badge(&format!("{label}: pass"), Tone::Success)
    } else {
        badge(&format!("{label}: fail"), Tone::Caution)
    }
}
