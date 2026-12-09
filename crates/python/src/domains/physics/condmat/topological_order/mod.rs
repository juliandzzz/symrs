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

#[pymethods]
impl TopologicalOrderLimits {
    #[new]
    #[pyo3(signature = (*, max_rank=None, max_k_matrix_dim=None, max_group_order=None,
        max_lagrangian_search_order=None, max_groebner_degree=None, max_groebner_basis=None,
        max_hilbert_dim=None, max_tube_dim=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python API names each independent resource bound"
    )]
    fn new(
        max_rank: Option<usize>,
        max_k_matrix_dim: Option<usize>,
        max_group_order: Option<usize>,
        max_lagrangian_search_order: Option<usize>,
        max_groebner_degree: Option<usize>,
        max_groebner_basis: Option<usize>,
        max_hilbert_dim: Option<usize>,
        max_tube_dim: Option<usize>,
    ) -> Self {
        let defaults = NativeLimits::default();
        Self(NativeLimits {
            max_rank: max_rank.unwrap_or(defaults.max_rank),
            max_k_matrix_dim: max_k_matrix_dim.unwrap_or(defaults.max_k_matrix_dim),
            max_group_order: max_group_order.unwrap_or(defaults.max_group_order),
            max_lagrangian_search_order: max_lagrangian_search_order
                .unwrap_or(defaults.max_lagrangian_search_order),
            max_groebner_degree: max_groebner_degree.unwrap_or(defaults.max_groebner_degree),
            max_groebner_basis: max_groebner_basis.unwrap_or(defaults.max_groebner_basis),
            max_hilbert_dim: max_hilbert_dim.unwrap_or(defaults.max_hilbert_dim),
            max_tube_dim: max_tube_dim.unwrap_or(defaults.max_tube_dim),
        })
    }

    #[getter]
    fn max_rank(&self) -> usize {
        self.0.max_rank
    }

    #[getter]
    fn max_k_matrix_dim(&self) -> usize {
        self.0.max_k_matrix_dim
    }

    #[getter]
    fn max_group_order(&self) -> usize {
        self.0.max_group_order
    }

    #[getter]
    fn max_lagrangian_search_order(&self) -> usize {
        self.0.max_lagrangian_search_order
    }

    #[getter]
    fn max_groebner_degree(&self) -> usize {
        self.0.max_groebner_degree
    }

    #[getter]
    fn max_groebner_basis(&self) -> usize {
        self.0.max_groebner_basis
    }

    #[getter]
    fn max_hilbert_dim(&self) -> usize {
        self.0.max_hilbert_dim
    }

    #[getter]
    fn max_tube_dim(&self) -> usize {
        self.0.max_tube_dim
    }
}

fn limits(options: Option<&TopologicalOrderLimits>) -> NativeLimits {
    options.map(|limits| limits.0).unwrap_or_default()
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
