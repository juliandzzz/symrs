//! Exact unnormalized primitive Gaussian integrals and Boys functions.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_amo_optics::amo::integrals::{self, CartesianGaussian as NativePrimitive};

use crate::coerce::{Scalar, fraction, rational};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, rational_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CartesianGaussian>()?;
    module.add_function(wrap_pyfunction!(boys_expr, module)?)?;
    module.add_function(wrap_pyfunction!(boys_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(boys_recurrence_rhs, module)?)?;
    module.add_function(wrap_pyfunction!(boys_f64, module)?)?;
    module.add_function(wrap_pyfunction!(boys_table_f64, module)?)?;
    module.add_function(wrap_pyfunction!(overlap_exact, module)?)?;
    module.add_function(wrap_pyfunction!(kinetic_exact, module)?)?;
    module.add_function(wrap_pyfunction!(nuclear_attraction_exact, module)?)?;
    module.add_function(wrap_pyfunction!(electron_repulsion_exact, module)?)?;
    Ok(())
}

/// An unnormalized Cartesian Gaussian with rational exponent and center.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct CartesianGaussian(NativePrimitive<BigRational>);

#[pymethods]
impl CartesianGaussian {
    #[new]
    #[pyo3(signature = (exponent, center, powers=[0, 0, 0]))]
    fn new(
        exponent: &Bound<'_, PyAny>,
        center: [Bound<'_, PyAny>; 3],
        powers: [u8; 3],
    ) -> PyResult<Self> {
        NativePrimitive::new_exact(rational(exponent)?, rational_center(&center)?, powers)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.exponent())
    }

    #[getter]
    fn center(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        let [x, y, z] = self.0.center();
        Ok((fraction(py, x)?, fraction(py, y)?, fraction(py, z)?))
    }

    #[getter]
    fn powers(&self) -> (u8, u8, u8) {
        let [x, y, z] = self.0.powers();
        (x, y, z)
    }

    fn normalization_exact(&self) -> PyResult<PyExpr> {
        self.0
            .normalization_exact()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let (lx, ly, lz) = self.powers();
        inline_math(&format!(
            r"\begin{{aligned}}\alpha &= {}\\ \boldsymbol{{A}} &= {}\\ (l_x,l_y,l_z) &= ({lx}, {ly}, {lz})\end{{aligned}}",
            rational_latex(self.0.exponent()),
            bmatrix(self.0.center().iter().map(|value| [rational_latex(value)])),
        ))
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.0.center();
        format!(
            "CartesianGaussian(exponent={}, center=({x}, {y}, {z}), powers={:?})",
            self.0.exponent(),
            self.powers()
        )
    }
}

#[pyfunction]
fn boys_expr(order: u16, argument: Scalar) -> PyResult<PyExpr> {
    integrals::boys_expr(order, argument.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn boys_derivative(order: u16, argument: Scalar) -> PyResult<PyExpr> {
    integrals::boys_derivative(order, argument.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn boys_recurrence_rhs(order: u16, argument: Scalar) -> PyResult<PyExpr> {
    integrals::boys_recurrence_rhs(order, argument.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn boys_f64(order: u16, argument: f64) -> PyResult<f64> {
    integrals::boys_f64(order, argument).map_err(symrs_error)
}

#[pyfunction]
fn boys_table_f64(max_order: u16, argument: f64) -> PyResult<Vec<f64>> {
    integrals::boys_table_f64(max_order, argument).map_err(symrs_error)
}

#[pyfunction]
fn overlap_exact(py: Python<'_>, a: &CartesianGaussian, b: &CartesianGaussian) -> PyResult<PyExpr> {
    py.detach(|| integrals::overlap_exact(&a.0, &b.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn kinetic_exact(py: Python<'_>, a: &CartesianGaussian, b: &CartesianGaussian) -> PyResult<PyExpr> {
    py.detach(|| integrals::kinetic_exact(&a.0, &b.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn nuclear_attraction_exact(
    py: Python<'_>,
    a: &CartesianGaussian,
    b: &CartesianGaussian,
    center: [Bound<'_, PyAny>; 3],
    charge: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let center = rational_center(&center)?;
    let charge = rational(charge)?;
    py.detach(|| integrals::nuclear_attraction_exact(&a.0, &b.0, &center, charge))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn electron_repulsion_exact(
    py: Python<'_>,
    a: &CartesianGaussian,
    b: &CartesianGaussian,
    c: &CartesianGaussian,
    d: &CartesianGaussian,
) -> PyResult<PyExpr> {
    py.detach(|| integrals::electron_repulsion_exact(&a.0, &b.0, &c.0, &d.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

fn rational_center([x, y, z]: &[Bound<'_, PyAny>; 3]) -> PyResult<[BigRational; 3]> {
    Ok([rational(x)?, rational(y)?, rational(z)?])
}
