//! Link paths and group variations.

use pyo3::prelude::*;
use symrs_qft::lattice::hmc::LinkPath;

use crate::display::html::card;
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::support::symrs_error;

use super::{LinkFactor, Matrix, PyGaugeField, factors, matrix, parse_side, rows};

/// Ordered nearest-neighbor path with signed one-based directions.
///
/// Direction +1 hops forward along axis 0; -1 hops back and uses the adjoint.
/// Starting coordinates wrap when the path is placed on a periodic lattice.
#[pyclass(frozen, name = "LinkPath", module = "symrs.qft.lattice")]
pub(super) struct PyLinkPath(LinkPath);

#[pymethods]
impl PyLinkPath {
    #[new]
    fn new(start: Vec<i64>, steps: Vec<i32>) -> PyResult<Self> {
        LinkPath::new(start, &steps).map(Self).map_err(symrs_error)
    }

    /// Starting coordinates before periodic reduction.
    #[getter]
    fn start(&self) -> Vec<i64> {
        self.0.start().to_vec()
    }

    /// Signed directions in multiplication order.
    #[getter]
    fn steps(&self) -> Vec<i32> {
        self.0.steps().collect()
    }

    /// Resolve to (dense forward-link index, use adjoint) pairs.
    fn oriented_links(&self, py: Python<'_>, shape: Vec<usize>) -> PyResult<Vec<LinkFactor>> {
        py.detach(|| self.0.oriented_links(&shape).map(|links| factors(&links)))
            .map_err(symrs_error)
    }

    /// Evaluate the path product, returning identity for an empty word.
    fn evaluate(&self, py: Python<'_>, field: &PyGaugeField) -> PyResult<Matrix> {
        py.detach(|| self.0.evaluate(&field.0))
            .map(|out| rows(&out))
            .map_err(symrs_error)
    }

    /// Exact product-rule terms as (sign, zero-based generator insertion index).
    /// Every occurrence of the varied periodic link contributes a term.
    #[pyo3(signature = (shape, site, axis, side="left"))]
    fn derivative_terms(
        &self,
        py: Python<'_>,
        shape: Vec<usize>,
        site: Vec<i64>,
        axis: usize,
        side: &str,
    ) -> PyResult<Vec<(i8, usize)>> {
        let side = parse_side(side)?;
        py.detach(|| {
            self.0
                .derivative_terms(&shape, &site, axis, side)
                .map(|terms| {
                    terms
                        .into_iter()
                        .map(|term| (term.sign, term.insertion))
                        .collect()
                })
        })
        .map_err(symrs_error)
    }

    /// Evaluate the directional derivative at one forward link.
    /// Use a traceless anti-Hermitian generator H. Left means exp(t H) U;
    /// right means U exp(t H). Axis is zero-based.
    #[pyo3(signature = (field, site, axis, generator, side="left"))]
    fn derivative(
        &self,
        py: Python<'_>,
        field: &PyGaugeField,
        site: Vec<i64>,
        axis: usize,
        generator: Matrix,
        side: &str,
    ) -> PyResult<Matrix> {
        let side = parse_side(side)?;
        py.detach(|| {
            self.0
                .derivative(&field.0, &site, axis, &matrix(generator)?, side)
                .map(|out| rows(&out))
                .map_err(symrs_error)
        })
    }

    fn _repr_svg_(&self) -> String {
        let mut nodes = vec![format!("{:?}", self.0.start())];
        let edges: Vec<_> = self
            .0
            .steps()
            .enumerate()
            .map(|(i, step)| {
                nodes.push((i + 1).to_string());
                (i, i + 1, format!("{step:+}"), Arrow::Directed)
            })
            .collect();
        directed_graph_svg(
            "Ordered gauge transporter",
            &nodes,
            &edges,
            &[nodes.len() - 1],
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "LinkPath",
            "Ordered gauge transporter",
            &[
                ("Start", format!("{:?}", self.0.start())),
                ("Steps", format!("{:?}", self.steps())),
            ],
        )
    }
}
