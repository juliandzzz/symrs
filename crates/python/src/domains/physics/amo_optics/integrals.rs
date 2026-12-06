//! Exact unnormalized primitive Gaussian integrals and Boys functions.

use std::borrow::Cow;

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_amo_optics::amo::integrals::{
    self, CartesianGaussian as NativePrimitive, IntegralError, SymbolicSGaussian,
};

use crate::coerce::{Scalar, fraction, rational};
use crate::core::PyExpr;
use crate::core::assumptions::kernel_assumptions;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex};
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

/// An unnormalized Cartesian Gaussian with rational center and positive exact exponent.
/// Symbolic exponents are supported for s primitives (powers=(0, 0, 0)).
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct CartesianGaussian(ExactPrimitive);

enum ExactPrimitive {
    Rational(NativePrimitive<BigRational>),
    Symbolic(SymbolicSGaussian),
}

#[pymethods]
impl CartesianGaussian {
    #[new]
    #[pyo3(signature = (exponent, center, powers=[0, 0, 0]))]
    fn new(exponent: Scalar, center: [Bound<'_, PyAny>; 3], powers: [u8; 3]) -> PyResult<Self> {
        let exponent = exponent.0;
        let center = rational_center(&center)?;
        if let Some(value) = exponent
            .as_rational()
            .filter(|_| exponent.domain_conditions().is_empty())
        {
            return NativePrimitive::new_exact(value.clone(), center, powers)
                .map(|primitive| Self(ExactPrimitive::Rational(primitive)))
                .map_err(symrs_error);
        }
        if powers != [0; 3] {
            return Err(symrs_error(IntegralError::SymbolicAngularMomentum));
        }
        let assumptions = kernel_assumptions(None, [&exponent])?;
        SymbolicSGaussian::new(exponent, center, &assumptions)
            .map(|primitive| Self(ExactPrimitive::Symbolic(primitive)))
            .map_err(symrs_error)
    }

    /// Positive exponent, returned as Fraction for unconditional rationals and Expr otherwise.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            ExactPrimitive::Rational(value) => fraction(py, value.exponent()),
            ExactPrimitive::Symbolic(value) => {
                Ok(Py::new(py, PyExpr::from_expr(value.exponent().clone()))?.into_any())
            }
        }
    }

    #[getter]
    fn center(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        let [x, y, z] = self.0.center();
        Ok((fraction(py, x)?, fraction(py, y)?, fraction(py, z)?))
    }

    #[getter]
    fn powers(&self) -> (u8, u8, u8) {
        let [x, y, z] = match &self.0 {
            ExactPrimitive::Rational(primitive) => primitive.powers(),
            ExactPrimitive::Symbolic(_) => [0; 3],
        };
        (x, y, z)
    }

    /// Return the exact factor that normalizes this primitive to unit L² norm.
    fn normalization_exact(&self) -> PyResult<PyExpr> {
        match &self.0 {
            ExactPrimitive::Rational(value) => value.normalization_exact(),
            ExactPrimitive::Symbolic(value) => value.normalization_exact(),
        }
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let (lx, ly, lz) = self.powers();
        let exponent = match &self.0 {
            ExactPrimitive::Rational(value) => rational_latex(value.exponent()),
            ExactPrimitive::Symbolic(value) => latex(value.exponent()),
        };
        inline_math(&format!(
            r"\begin{{aligned}}\alpha &= {exponent}\\ \boldsymbol{{A}} &= {}\\ (l_x,l_y,l_z) &= ({lx}, {ly}, {lz})\end{{aligned}}",
            bmatrix(self.0.center().iter().map(|value| [rational_latex(value)])),
        ))
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.0.center();
        let exponent = match &self.0 {
            ExactPrimitive::Rational(value) => value.exponent().to_string(),
            ExactPrimitive::Symbolic(value) => value.exponent().to_string(),
        };
        format!(
            "CartesianGaussian(exponent={exponent}, center=({x}, {y}, {z}), powers={:?})",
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

/// Exact overlap of unnormalized primitives. Symbolic exponents require both primitives to be s type.
#[pyfunction]
fn overlap_exact(py: Python<'_>, a: &CartesianGaussian, b: &CartesianGaussian) -> PyResult<PyExpr> {
    py.detach(|| match (&a.0, &b.0) {
        (ExactPrimitive::Rational(a), ExactPrimitive::Rational(b)) => {
            integrals::overlap_exact(a, b)
        }
        (a, b) => a.as_s()?.overlap_exact(b.as_s()?.as_ref()),
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

#[pyfunction]
fn kinetic_exact(py: Python<'_>, a: &CartesianGaussian, b: &CartesianGaussian) -> PyResult<PyExpr> {
    py.detach(|| integrals::kinetic_exact(a.0.as_rational()?, b.0.as_rational()?))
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
    py.detach(|| {
        integrals::nuclear_attraction_exact(a.0.as_rational()?, b.0.as_rational()?, &center, charge)
    })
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
    py.detach(|| {
        integrals::electron_repulsion_exact(
            a.0.as_rational()?,
            b.0.as_rational()?,
            c.0.as_rational()?,
            d.0.as_rational()?,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

impl ExactPrimitive {
    fn center(&self) -> &[BigRational; 3] {
        match self {
            Self::Rational(value) => value.center(),
            Self::Symbolic(value) => value.center(),
        }
    }

    fn as_rational(&self) -> Result<&NativePrimitive<BigRational>, IntegralError> {
        match self {
            Self::Rational(value) => Ok(value),
            Self::Symbolic(_) => Err(IntegralError::SymbolicIntegral),
        }
    }

    fn as_s(&self) -> Result<Cow<'_, SymbolicSGaussian>, IntegralError> {
        match self {
            Self::Rational(value) => SymbolicSGaussian::try_from(value).map(Cow::Owned),
            Self::Symbolic(value) => Ok(Cow::Borrowed(value)),
        }
    }
}

fn rational_center([x, y, z]: &[Bound<'_, PyAny>; 3]) -> PyResult<[BigRational; 3]> {
    Ok([rational(x)?, rational(y)?, rational(z)?])
}
