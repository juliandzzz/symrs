//! Certified continuation for square rational systems in the complex torus.

use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::prelude::*;
use symrs::Polynomial;
use symrs::math::solving::homotopy::{self, CertifiedRoot, HomotopyError, HomotopyLimits};
use symrs_algebra::ball::{Error as BallError, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;

use crate::coerce::{exprs, symbols};
use crate::display::html;
use crate::numerics::PyComplexBall;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCertifiedRoot>()?;
    module.add_function(wrap_pyfunction!(polyhedral_homotopy, module)?)
}

/// A box enclosing exactly one nonsingular torus root.
#[pyclass(frozen, name = "CertifiedRoot", module = "symrs.solvers")]
struct PyCertifiedRoot(CertifiedRoot);

#[pymethods]
impl PyCertifiedRoot {
    /// Exact complex coordinate balls in the requested variable order.
    #[getter]
    fn coordinates(&self, py: Python<'_>) -> Vec<PyComplexBall> {
        py.detach(|| {
            self.0
                .coordinates()
                .iter()
                .cloned()
                .map(Into::into)
                .collect()
        })
    }

    /// Whether a coordinate separates the boxes, or their dimensions differ.
    fn disjoint(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.disjoint(&other.0))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let bounds =
                |interval: &RealBall| format!("[{}, {}]", interval.lower(), interval.upper());
            let rows = self
                .0
                .coordinates()
                .iter()
                .enumerate()
                .map(|(index, coordinate)| {
                    vec![
                        index.to_string(),
                        bounds(coordinate.real()),
                        bounds(coordinate.imaginary()),
                    ]
                })
                .collect::<Vec<_>>();
            html::details(
                "Certified torus root — Exactly one nonsingular root in this box",
                &html::table(
                    &["Coordinate index", "Real bounds", "Imaginary bounds"],
                    &rows,
                ),
            )
        })
    }
}

/// Certify all simple torus roots of a square rational polynomial system.
///
/// Expressions are set to zero. A successful result attains the exact BKK
/// bound and gives pairwise disjoint boxes in the stated variable order.
/// It does not describe solutions on coordinate hyperplanes and does not
/// return partial answers when certification fails.
#[pyfunction]
#[pyo3(signature = (equations, variables, *, max_paths = None, precision_bits = None))]
fn polyhedral_homotopy(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    max_paths: Option<usize>,
    precision_bits: Option<u32>,
) -> PyResult<Vec<PyCertifiedRoot>> {
    let mut limits = HomotopyLimits::default();
    if let Some(paths) = max_paths {
        limits = limits.with_max_paths(paths);
    }
    if let Some(bits) = precision_bits {
        limits = limits.with_precision(BinaryPrecision::new(bits).map_err(symrs_error)?);
    }
    let variables = symbols(variables)?;
    let expressions = exprs(equations)?;
    py.detach(|| {
        let polynomials = expressions
            .iter()
            .map(Polynomial::from_expr)
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?;
        homotopy::polyhedral_homotopy(&polynomials, &variables, limits)
            .map(|roots| roots.into_iter().map(PyCertifiedRoot).collect())
            .map_err(homotopy_error)
    })
}

fn homotopy_error(error: HomotopyError) -> PyErr {
    match error {
        HomotopyError::ResourceLimit(_)
        | HomotopyError::DegenerateLifting
        | HomotopyError::ExponentOverflow
        | HomotopyError::Ball(BallError::Limit(_)) => PyOverflowError::new_err(error.to_string()),
        HomotopyError::PathTracking { .. } | HomotopyError::OverlappingRoots => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}
