//! Exact Newman–Penrose tetrads, Weyl scalars, and Petrov classification.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_diffgeom::{ComplexExpr, NullTetrad, PetrovError, PetrovType, WeylScalars};

use super::{PyCurvature, PyMetricTensor, geometry_error};
use crate::coerce::{self as exact, Scalar};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNullTetrad>()?;
    module.add_class::<PyWeylScalars>()?;
    module.add_class::<PyPetrovType>()
}

/// A normalized Newman–Penrose tetrad for a four-dimensional Lorentzian metric.
#[pyclass(frozen, name = "NullTetrad", module = "symrs.diffgeom")]
struct PyNullTetrad(NullTetrad);

#[pymethods]
impl PyNullTetrad {
    fn _repr_latex_(&self) -> String {
        let matrix = bmatrix(
            self.0
                .vectors()
                .iter()
                .map(|row| row.iter().map(complex_latex)),
        );
        inline_math(&format!(
            r"\text{{Rows }}(l, n, m, \bar m)\colon\quad {matrix}"
        ))
    }

    /// Supply four contravariant components per vector, in chart order.
    /// The vectors l and n are real; m and m_bar contain (real, imaginary) pairs.
    #[new]
    fn new(
        py: Python<'_>,
        metric: &PyMetricTensor,
        l: &Bound<'_, PyAny>,
        n: &Bound<'_, PyAny>,
        m: &Bound<'_, PyAny>,
        m_bar: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let l = fixed_components(l, exact::expr)?;
        let n = fixed_components(n, exact::expr)?;
        let m = fixed_components(m, complex_component)?;
        let m_bar = fixed_components(m_bar, complex_component)?;
        py.detach(|| NullTetrad::new(&metric.0, l, n, m, m_bar))
            .map(Self)
            .map_err(petrov_error)
    }

    /// Contract the Weyl tensor from the same metric with this tetrad.
    fn weyl_scalars(&self, py: Python<'_>, curvature: &PyCurvature) -> PyResult<PyWeylScalars> {
        py.detach(|| self.0.weyl_scalars(&curvature.0))
            .map(PyWeylScalars)
            .map_err(petrov_error)
    }
}

/// Five Newman–Penrose scalars Ψ₀ through Ψ₄ as exact (real, imaginary) pairs.
#[pyclass(frozen, name = "WeylScalars", module = "symrs.diffgeom")]
struct PyWeylScalars(WeylScalars);

fn complex_latex(component: &ComplexExpr) -> String {
    if component.imaginary().is_zero() {
        latex(component.real())
    } else if component.real().is_zero() {
        format!(r"\left({}\right)\mathrm{{i}}", latex(component.imaginary()))
    } else {
        format!(
            r"{} + \left({}\right)\mathrm{{i}}",
            latex(component.real()),
            latex(component.imaginary())
        )
    }
}

type ComplexPair = (PyExpr, PyExpr);
type WeylComponents = (
    ComplexPair,
    ComplexPair,
    ComplexPair,
    ComplexPair,
    ComplexPair,
);

#[pymethods]
impl PyWeylScalars {
    fn _repr_latex_(&self) -> String {
        let rows = self
            .0
            .components()
            .iter()
            .enumerate()
            .map(|(i, component)| format!(r"\Psi_{{{i}}} &= {}", complex_latex(component)))
            .collect::<Vec<_>>()
            .join(r" \\ ");
        inline_math(&format!(r"\begin{{aligned}} {rows} \end{{aligned}}"))
    }

    #[new]
    fn new(py: Python<'_>, scalars: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scalars = fixed_components(scalars, complex_component)?;
        py.detach(|| WeylScalars::new(scalars))
            .map(Self)
            .map_err(geometry_error)
    }

    /// The exact scalars in order Ψ₀, Ψ₁, Ψ₂, Ψ₃, Ψ₄.
    #[getter]
    fn components(&self) -> WeylComponents {
        let [a, b, c, d, e] = self.0.components();
        (
            complex_pair(a),
            complex_pair(b),
            complex_pair(c),
            complex_pair(d),
            complex_pair(e),
        )
    }

    /// Return the invariants (I, J) as exact (real, imaginary) pairs.
    fn invariants(&self, py: Python<'_>) -> PyResult<(ComplexPair, ComplexPair)> {
        py.detach(|| self.0.invariants())
            .map(|(i, j)| (complex_pair(&i), complex_pair(&j)))
            .map_err(geometry_error)
    }

    /// Classify the Weyl tensor, generically in any symbolic parameters.
    fn petrov_type(&self, py: Python<'_>) -> PyResult<PyPetrovType> {
        py.detach(|| self.0.petrov_type())
            .map(PyPetrovType::from)
            .map_err(geometry_error)
    }
}

/// Algebraic type of the self-dual Weyl operator.
#[pyclass(frozen, eq, name = "PetrovType", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
enum PyPetrovType {
    O,
    N,
    #[pyo3(name = "III")]
    Iii,
    D,
    II,
    I,
}

impl From<PetrovType> for PyPetrovType {
    fn from(value: PetrovType) -> Self {
        match value {
            PetrovType::O => Self::O,
            PetrovType::N => Self::N,
            PetrovType::III => Self::Iii,
            PetrovType::D => Self::D,
            PetrovType::II => Self::II,
            PetrovType::I => Self::I,
        }
    }
}

fn fixed_components<'py, T, const N: usize>(
    values: &Bound<'py, PyAny>,
    convert: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<[T; N]> {
    exact::items(values)?
        .take(N + 1)
        .map(|value| convert(&value?))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("expected exactly {N} components")))
}

fn complex_component(value: &Bound<'_, PyAny>) -> PyResult<ComplexExpr> {
    let (Scalar(real), Scalar(imaginary)) = value.extract()?;
    Ok(ComplexExpr::new(real, imaginary))
}

fn complex_pair(value: &ComplexExpr) -> ComplexPair {
    (
        PyExpr::from_expr(value.real().clone()),
        PyExpr::from_expr(value.imaginary().clone()),
    )
}

fn petrov_error(error: PetrovError) -> PyErr {
    match error {
        PetrovError::Geometry(error) => geometry_error(error),
        _ => symrs_error(error),
    }
}
