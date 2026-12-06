//! Paraxial ray transfer and Gaussian-beam propagation.

use pyo3::prelude::*;
use symrs::math::PredicateDecision;
use symrs_amo_optics::optics::paraxial;

use crate::coerce::{Rows, Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::assumptions::kernel_assumptions;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AbcdMatrix>()?;
    module.add_class::<Ray>()?;
    module.add_class::<GaussianQ>()?;
    Ok(())
}

/// Paraxial ray-transfer matrix in the height/angle convention.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct AbcdMatrix(paraxial::AbcdMatrix);

#[pymethods]
impl AbcdMatrix {
    #[new]
    fn new(entries: [[Scalar; 2]; 2]) -> Self {
        Self(paraxial::AbcdMatrix::new(
            entries.map(|row| row.map(|value| value.0)),
        ))
    }

    #[staticmethod]
    fn free_space(distance: Scalar) -> Self {
        Self(paraxial::AbcdMatrix::free_space(distance.0))
    }

    #[staticmethod]
    fn thin_lens(focal_length: Scalar) -> PyResult<Self> {
        paraxial::AbcdMatrix::thin_lens(focal_length.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn entries(&self) -> Rows {
        self.0
            .entries()
            .iter()
            .map(|row| wrap_exprs(row.iter().cloned()))
            .collect()
    }

    /// Compose two elements: apply this matrix first, then next.
    fn then(&self, next: &Self) -> Self {
        Self(self.0.then(&next.0))
    }

    fn determinant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.determinant())
    }

    /// Return whether the real round-trip matrix has a unique stable Gaussian mode.
    /// Return None if realness or strict stability is undecidable, or the entries are complex.
    fn resonator_stability(&self) -> PyResult<Option<bool>> {
        let facts = kernel_assumptions(None, self.0.entries().iter().flatten())?;
        Ok(match self.0.resonator_stability(&facts) {
            PredicateDecision::True => Some(true),
            PredicateDecision::False => Some(false),
            PredicateDecision::Unknown => None,
        })
    }

    /// Return the fixed point with positive imaginary part, or None if strict stability is not proved.
    fn resonator_mode(&self) -> PyResult<Option<GaussianQ>> {
        let facts = kernel_assumptions(None, self.0.entries().iter().flatten())?;
        self.0
            .resonator_mode(&facts)
            .map(|mode| mode.map(GaussianQ))
            .map_err(symrs_error)
    }

    fn propagate_ray(&self, ray: &Ray) -> Ray {
        Ray(self.0.propagate_ray(&ray.0))
    }

    fn propagate_q(&self, q: &GaussianQ) -> PyResult<GaussianQ> {
        self.0.propagate_q(&q.0).map(GaussianQ).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"M = {}",
            bmatrix(self.0.entries().iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> String {
        let [[a, b], [c, d]] = self.0.entries();
        format!("AbcdMatrix([[{a}, {b}], [{c}, {d}]])")
    }
}

/// Paraxial ray with signed transverse height and angle (radians).
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct Ray(paraxial::Ray);

#[pymethods]
impl Ray {
    #[new]
    fn new(height: Scalar, angle: Scalar) -> Self {
        Self(paraxial::Ray {
            height: height.0,
            angle: angle.0,
        })
    }

    #[getter]
    fn height(&self) -> PyExpr {
        PyExpr::from_expr(self.0.height.clone())
    }

    #[getter]
    fn angle(&self) -> PyExpr {
        PyExpr::from_expr(self.0.angle.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{pmatrix}}y\\\theta\end{{pmatrix}} = {}",
            bmatrix([[latex(&self.0.height)], [latex(&self.0.angle)]])
        ))
    }

    fn __repr__(&self) -> String {
        format!("Ray(height={}, angle={})", self.0.height, self.0.angle)
    }
}

/// Gaussian beam parameter in the upper-half-plane convention.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct GaussianQ(paraxial::GaussianQ);

#[pymethods]
impl GaussianQ {
    #[new]
    fn new(real: Scalar, imaginary: Scalar) -> PyResult<Self> {
        paraxial::GaussianQ::new(real.0, imaginary.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn parts(&self) -> (PyExpr, PyExpr) {
        let (real, imaginary) = self.0.parts();
        (
            PyExpr::from_expr(real.clone()),
            PyExpr::from_expr(imaginary.clone()),
        )
    }

    fn _repr_latex_(&self) -> String {
        let (real, imaginary) = self.0.parts();
        inline_math(&format!(r"q = {}", super::complex_latex(real, imaginary)))
    }

    fn __repr__(&self) -> String {
        let (real, imaginary) = self.0.parts();
        format!("GaussianQ(real={real}, imaginary={imaginary})")
    }
}
