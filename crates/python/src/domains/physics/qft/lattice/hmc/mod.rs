//! Periodic link paths and pure-gauge action kernels.

use num_complex::Complex64;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::hmc::{
    self, GaugeField, GaugeForce, GaugeMatrix, LoopGaugeAction, MultiplicationSide, OrientedLink,
};

use super::perturbation::PyGaugeAction;
use crate::coerce::rational;
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::symrs_error;

mod path;

use path::PyLinkPath;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGaugeField>()?;
    module.add_class::<PyLinkPath>()?;
    module.add_class::<PyLoopGaugeAction>()?;
    module.add_class::<PyGaugeForce>()?;
    module.add_function(wrap_pyfunction!(project_su, module)?)?;
    module.add_function(wrap_pyfunction!(clover_tensor, module)?)?;
    Ok(())
}

/// Forward-link matrices of a periodic SU(N) field.
///
/// Pass one square matrix per site and zero-based axis, in lexicographic site
/// order (last coordinate fastest), then axis. Shapes and finite entries are
/// checked; unitarity and determinant one are caller invariants.
#[pyclass(frozen, name = "GaugeField", module = "symrs.qft.lattice")]
struct PyGaugeField(GaugeField);

#[pymethods]
impl PyGaugeField {
    #[new]
    fn new(py: Python<'_>, shape: Vec<usize>, links: Vec<Matrix>) -> PyResult<Self> {
        py.detach(|| {
            let links = links.into_iter().map(matrix).collect::<PyResult<_>>()?;
            GaugeField::new(shape, links).map(Self).map_err(symrs_error)
        })
    }

    /// Periodic lattice extents.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.0.shape().to_vec()
    }

    /// Number of colors in each link matrix.
    #[getter]
    fn colors(&self) -> usize {
        self.0.colors()
    }

    /// Copy of the forward-link matrices in dense field order.
    #[getter]
    fn links(&self, py: Python<'_>) -> Vec<Matrix> {
        py.detach(|| self.0.links().iter().map(rows).collect())
    }

    fn _repr_html_(&self) -> String {
        card(
            "GaugeField",
            "Periodic forward links",
            &[
                ("Shape", format!("{:?}", self.0.shape())),
                ("Colors", self.colors().to_string()),
                ("Links", self.0.links().len().to_string()),
            ],
        )
    }
}

/// Periodic loop action S = beta * sum(c * (1 - Re Tr(W) / N)).
///
/// Each (signed steps, exact rational coefficient) template must be nonempty
/// and close after periodic wrapping. It is counted once per lattice site.
#[pyclass(frozen, name = "LoopGaugeAction", module = "symrs.qft.lattice")]
struct PyLoopGaugeAction(LoopGaugeAction);

#[pymethods]
impl PyLoopGaugeAction {
    #[new]
    fn new(
        py: Python<'_>,
        shape: Vec<usize>,
        loops: Vec<(Vec<i32>, Bound<'_, PyAny>)>,
    ) -> PyResult<Self> {
        let loops = loops
            .into_iter()
            .map(|(steps, c)| Ok((steps, rational(&c)?)))
            .collect::<PyResult<_>>()?;
        py.detach(|| LoopGaugeAction::new(shape, loops))
            .map(Self)
            .map_err(symrs_error)
    }

    /// One unit-weight oriented plaquette per plane and site.
    #[staticmethod]
    fn wilson(py: Python<'_>, shape: Vec<usize>) -> PyResult<Self> {
        py.detach(|| LoopGaugeAction::wilson(shape))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Plaquettes and both 1-by-2 rectangle elongations, with exact weights.
    #[staticmethod]
    fn rectangular(
        py: Python<'_>,
        shape: Vec<usize>,
        plaquette: &Bound<'_, PyAny>,
        rectangle: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (plaquette, rectangle) = (rational(plaquette)?, rational(rectangle)?);
        py.detach(|| LoopGaugeAction::rectangular(shape, plaquette, rectangle))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Use an improved GaugeAction; nonzero chair or parallelogram terms are unsupported.
    #[staticmethod]
    fn from_improvement(
        py: Python<'_>,
        shape: Vec<usize>,
        action: &PyGaugeAction,
    ) -> PyResult<Self> {
        py.detach(|| LoopGaugeAction::from_improvement(shape, &action.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Periodic lattice extents.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.0.shape().to_vec()
    }

    /// Evaluate the signed action with the supplied finite coupling beta.
    #[pyo3(signature = (field, beta=1.0))]
    fn evaluate(&self, py: Python<'_>, field: &PyGaugeField, beta: f64) -> PyResult<f64> {
        py.detach(|| self.0.evaluate(&field.0, beta))
            .map_err(symrs_error)
    }

    /// Build the exact local staple and force plan at a zero-based axis.
    #[pyo3(signature = (site, axis, side="left"))]
    fn force(
        &self,
        py: Python<'_>,
        site: Vec<i64>,
        axis: usize,
        side: &str,
    ) -> PyResult<PyGaugeForce> {
        let side = parse_side(side)?;
        py.detach(|| self.0.force(&site, axis, side))
            .map(PyGaugeForce)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "LoopGaugeAction",
            "Periodic pure-gauge loop action",
            &[("Shape", format!("{:?}", self.0.shape()))],
        )
    }
}

/// Exact staple plan and negative Lie-algebra gradient at one forward link.
#[pyclass(frozen, name = "GaugeForce", module = "symrs.qft.lattice")]
struct PyGaugeForce(GaugeForce);

#[pymethods]
impl PyGaugeForce {
    /// Dense forward-link index of the varied link.
    #[getter]
    fn target_link(&self) -> usize {
        self.0.target_link()
    }

    /// Group multiplication side: "left" or "right".
    #[getter]
    fn side(&self) -> &'static str {
        match self.0.side() {
            MultiplicationSide::Left => "left",
            MultiplicationSide::Right => "right",
        }
    }

    /// Exact (coefficient Expr, oriented link word) pairs, one per occurrence.
    #[getter]
    fn staples(&self, py: Python<'_>) -> Vec<(PyExpr, Vec<LinkFactor>)> {
        py.detach(|| {
            self.0
                .staples()
                .iter()
                .map(|term| {
                    (
                        PyExpr::from_expr(Expr::from_normalized_rational(term.coefficient.clone())),
                        factors(&term.links),
                    )
                })
                .collect()
        })
    }

    /// Sorted dense forward-link indices in generated-kernel input order.
    #[getter]
    fn links(&self) -> Vec<usize> {
        self.0.links().to_vec()
    }

    /// Evaluate the weighted open staple sum, without beta.
    fn staple(&self, py: Python<'_>, field: &PyGaugeField) -> PyResult<Matrix> {
        py.detach(|| self.0.staple(&field.0))
            .map(|out| rows(&out))
            .map_err(symrs_error)
    }

    /// Evaluate the negative gradient F; dS/dt = Re Tr(H F) on the selected side.
    #[pyo3(signature = (field, beta=1.0))]
    fn evaluate(&self, py: Python<'_>, field: &PyGaugeField, beta: f64) -> PyResult<Matrix> {
        py.detach(|| self.0.evaluate(&field.0, beta))
            .map(|out| rows(&out))
            .map_err(symrs_error)
    }

    /// Emit C99 source: void name(const double *links, double beta, double *out).
    /// Pack matrices in self.links order, row-major with interleaved real/imaginary parts.
    #[pyo3(signature = (colors, name="gauge_force"))]
    fn to_c(&self, py: Python<'_>, colors: usize, name: &str) -> PyResult<String> {
        py.detach(|| self.0.to_c(colors, name)).map_err(symrs_error)
    }

    /// Emit Rust source taking the packed fixed-size f64 array by reference and beta.
    /// The returned array uses the same interleaved layout for one output matrix.
    #[pyo3(signature = (colors, name="gauge_force"))]
    fn to_rust(&self, py: Python<'_>, colors: usize, name: &str) -> PyResult<String> {
        py.detach(|| self.0.to_rust(colors, name))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "GaugeForce",
            "Negative Lie-algebra gradient",
            &[
                ("Target link", self.target_link().to_string()),
                ("Side", self.side().to_owned()),
                ("Staple terms", self.0.staples().len().to_string()),
            ],
        )
    }
}

/// Project a complex matrix onto the traceless anti-Hermitian Lie algebra.
#[pyfunction]
fn project_su(py: Python<'_>, entries: Matrix) -> PyResult<Matrix> {
    py.detach(|| {
        hmc::project_su(&matrix(entries)?)
            .map(|out| rows(&out))
            .map_err(symrs_error)
    })
}

/// Anti-Hermitian clover field strength at a site with unit lattice spacing.
/// Axes mu and nu are distinct and zero-based.
#[pyfunction]
fn clover_tensor(
    py: Python<'_>,
    field: &PyGaugeField,
    site: Vec<i64>,
    mu: usize,
    nu: usize,
) -> PyResult<Matrix> {
    py.detach(|| hmc::clover_tensor(&field.0, &site, mu, nu))
        .map(|out| rows(&out))
        .map_err(symrs_error)
}

fn matrix(entries: Matrix) -> PyResult<GaugeMatrix> {
    let colors = entries.len();
    if entries.iter().any(|row| row.len() != colors) {
        return Err(symrs_error(hmc::GaugeError::MatrixData));
    }
    let entries = entries
        .into_iter()
        .flatten()
        .map(|z| [z.re, z.im])
        .collect();
    GaugeMatrix::new(colors, entries).map_err(symrs_error)
}

fn rows(matrix: &GaugeMatrix) -> Matrix {
    matrix
        .entries()
        .chunks_exact(matrix.colors())
        .map(|row| row.iter().map(|&[re, im]| Complex64::new(re, im)).collect())
        .collect()
}

fn factors(links: &[OrientedLink]) -> Vec<LinkFactor> {
    links.iter().map(|link| (link.index, link.dagger)).collect()
}

fn parse_side(side: &str) -> PyResult<MultiplicationSide> {
    match side {
        "left" => Ok(MultiplicationSide::Left),
        "right" => Ok(MultiplicationSide::Right),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "side must be 'left' or 'right'",
        )),
    }
}

type LinkFactor = (usize, bool);
type Matrix = Vec<Vec<Complex64>>;
