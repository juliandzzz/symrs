//! Exact elliptic curves, pairings, and Vélu isogenies over finite fields.

use std::num::NonZeroU64;

use num_bigint::BigUint;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::ecc::{
    EccError, ExtensionCurve, ExtensionPoint, PrimeCurve, PrimePoint, VeluIsogeny,
};
use symrs_crypto::ext_field::ExtFieldElem;

use super::extension::{PyExtFieldElem, PyFiniteExtField};
use crate::core::latex::inline_math;
use crate::support::symrs_error;

/// The nonsingular curve y² = x³ + ax + b over F_p, p > 3.
#[pyclass(frozen, eq, name = "PrimeCurve", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyPrimeCurve(PrimeCurve);

/// A point on a particular PrimeCurve, including the point at infinity.
#[pyclass(frozen, eq, name = "PrimePoint", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyPrimePoint(pub(super) PrimePoint);

/// A nonsingular curve y² = x³ + ax + b over a verified finite extension.
#[pyclass(frozen, eq, name = "ExtensionCurve", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyExtensionCurve(ExtensionCurve);

/// A point on a particular ExtensionCurve, including the point at infinity.
#[pyclass(frozen, eq, name = "ExtensionPoint", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyExtensionPoint(ExtensionPoint);

/// A separable isogeny determined by its certified kernel.
#[pyclass(frozen, name = "VeluIsogeny", module = "symrs.crypto")]
pub(super) struct PyVeluIsogeny(VeluIsogeny);

#[pymethods]
impl PyPrimeCurve {
    #[new]
    fn new(characteristic: u64, a: u64, b: u64) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        PrimeCurve::new(field, a, b).map(Self).map_err(symrs_error)
    }

    #[getter]
    fn characteristic(&self) -> u64 {
        self.0.field().characteristic()
    }

    /// Return the curve coefficients (a, b).
    #[getter]
    fn coefficients(&self) -> (u64, u64) {
        self.0.coefficients()
    }

    fn _repr_latex_(&self) -> String {
        let (a, b) = self.0.coefficients();
        let p = self.0.field().characteristic();
        inline_math(&format!(
            r"y^{{2}} = x^{{3}} + {a}x + {b},\qquad (x,y) \in \mathbb{{F}}_{{{p}}}^{{2}}"
        ))
    }

    /// Return the point at infinity, the identity for addition.
    fn identity(&self) -> PyPrimePoint {
        PyPrimePoint(self.0.identity())
    }

    /// Validate and construct an affine point.
    fn point(&self, x: u64, y: u64) -> PyResult<PyPrimePoint> {
        self.0.point(x, y).map(PyPrimePoint).map_err(symrs_error)
    }

    /// Add two points of this curve.
    fn add(&self, left: &PyPrimePoint, right: &PyPrimePoint) -> PyResult<PyPrimePoint> {
        self.0
            .add(&left.0, &right.0)
            .map(PyPrimePoint)
            .map_err(symrs_error)
    }

    /// Return the additive inverse of a point of this curve.
    fn negate(&self, point: &PyPrimePoint) -> PyResult<PyPrimePoint> {
        self.0
            .negate(&point.0)
            .map(PyPrimePoint)
            .map_err(symrs_error)
    }

    /// Multiply a point by a nonnegative integer scalar.
    fn mul(&self, py: Python<'_>, point: &PyPrimePoint, scalar: BigUint) -> PyResult<PyPrimePoint> {
        py.detach(|| self.0.scalar_mul(&point.0, &scalar))
            .map(PyPrimePoint)
            .map_err(symrs_error)
    }

    /// Find the exact additive order, using at most bound successive additions.
    fn point_order(&self, py: Python<'_>, point: &PyPrimePoint, bound: u64) -> PyResult<u64> {
        let bound = order_bound(bound)?;
        py.detach(|| self.0.point_order(&point.0, bound))
            .map_err(order_error)
    }

    /// Base-change to a finite extension of this curve’s prime field.
    fn extend(&self, field: &PyFiniteExtField) -> PyResult<PyExtensionCurve> {
        self.0
            .extend(field.0.clone())
            .map(PyExtensionCurve)
            .map_err(symrs_error)
    }

    /// Compute the Weil pairing of two points killed by order.
    fn weil_pairing(
        &self,
        py: Python<'_>,
        left: &PyPrimePoint,
        right: &PyPrimePoint,
        order: u64,
    ) -> PyResult<u64> {
        py.detach(|| self.0.weil_pairing(&left.0, &right.0, order))
            .map_err(symrs_error)
    }

    /// Compute the reduced Tate pairing, requiring order to divide p - 1.
    /// Only the first point must be killed by order.
    fn tate_pairing(
        &self,
        py: Python<'_>,
        left: &PyPrimePoint,
        right: &PyPrimePoint,
        order: u64,
    ) -> PyResult<u64> {
        py.detach(|| self.0.tate_pairing(&left.0, &right.0, order))
            .map_err(symrs_error)
    }

    /// Construct the Vélu isogeny with the given subgroup, including the identity.
    fn velu_isogeny(
        &self,
        py: Python<'_>,
        kernel: Vec<Py<PyPrimePoint>>,
    ) -> PyResult<PyVeluIsogeny> {
        let kernel: Vec<_> = kernel.iter().map(|point| point.get().0).collect();
        py.detach(|| self.0.velu_isogeny(&kernel))
            .map(PyVeluIsogeny)
            .map_err(symrs_error)
    }
}

#[pymethods]
impl PyPrimePoint {
    #[getter]
    fn curve(&self) -> PyPrimeCurve {
        PyPrimeCurve(self.0.curve())
    }

    /// Return (x, y) as canonical residues, or None at infinity.
    #[getter]
    fn coordinates(&self) -> Option<(u64, u64)> {
        self.0.coordinates()
    }

    #[getter]
    fn is_identity(&self) -> bool {
        self.0.is_identity()
    }
}

#[pymethods]
impl PyExtensionCurve {
    #[new]
    fn new(field: &PyFiniteExtField, a: &PyExtFieldElem, b: &PyExtFieldElem) -> PyResult<Self> {
        ExtensionCurve::new(field.0.clone(), a.0.clone(), b.0.clone())
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn field(&self) -> PyFiniteExtField {
        PyFiniteExtField(self.0.field().clone())
    }

    #[getter]
    fn coefficients(&self) -> (PyExtFieldElem, PyExtFieldElem) {
        let (a, b) = self.0.coefficients();
        (PyExtFieldElem(a.clone()), PyExtFieldElem(b.clone()))
    }

    fn _repr_latex_(&self) -> String {
        let (a, b) = self.0.coefficients();
        let size = self.0.field().cardinality();
        let (a, b) = (element_latex(a), element_latex(b));
        inline_math(&format!(
            r"y^{{2}} = x^{{3}} + \left({a}\right)x + \left({b}\right),\qquad (x,y) \in \mathbb{{F}}_{{{size}}}^{{2}}"
        ))
    }

    fn identity(&self) -> PyExtensionPoint {
        PyExtensionPoint(self.0.identity())
    }

    /// Validate and construct an affine point over the extension field.
    fn point(&self, x: &PyExtFieldElem, y: &PyExtFieldElem) -> PyResult<PyExtensionPoint> {
        self.0
            .point(x.0.clone(), y.0.clone())
            .map(PyExtensionPoint)
            .map_err(symrs_error)
    }

    /// Embed a point from a prime curve whose base change is this curve.
    fn embed_prime(&self, point: &PyPrimePoint) -> PyResult<PyExtensionPoint> {
        self.0
            .embed_prime(&point.0)
            .map(PyExtensionPoint)
            .map_err(symrs_error)
    }

    fn add(&self, left: &PyExtensionPoint, right: &PyExtensionPoint) -> PyResult<PyExtensionPoint> {
        self.0
            .add(&left.0, &right.0)
            .map(PyExtensionPoint)
            .map_err(symrs_error)
    }

    fn negate(&self, point: &PyExtensionPoint) -> PyResult<PyExtensionPoint> {
        self.0
            .negate(&point.0)
            .map(PyExtensionPoint)
            .map_err(symrs_error)
    }

    fn mul(
        &self,
        py: Python<'_>,
        point: &PyExtensionPoint,
        scalar: BigUint,
    ) -> PyResult<PyExtensionPoint> {
        py.detach(|| self.0.scalar_mul(&point.0, &scalar))
            .map(PyExtensionPoint)
            .map_err(symrs_error)
    }

    /// Find the exact additive order, using at most bound successive additions.
    fn point_order(&self, py: Python<'_>, point: &PyExtensionPoint, bound: u64) -> PyResult<u64> {
        let bound = order_bound(bound)?;
        py.detach(|| self.0.point_order(&point.0, bound))
            .map_err(order_error)
    }

    /// Compute the Weil pairing of two points killed by order.
    fn weil_pairing(
        &self,
        py: Python<'_>,
        left: &PyExtensionPoint,
        right: &PyExtensionPoint,
        order: u64,
    ) -> PyResult<PyExtFieldElem> {
        py.detach(|| self.0.weil_pairing(&left.0, &right.0, order))
            .map(PyExtFieldElem)
            .map_err(symrs_error)
    }

    /// Compute the reduced Tate pairing, requiring order to divide the field size minus one.
    fn tate_pairing(
        &self,
        py: Python<'_>,
        left: &PyExtensionPoint,
        right: &PyExtensionPoint,
        order: u64,
    ) -> PyResult<PyExtFieldElem> {
        py.detach(|| self.0.tate_pairing(&left.0, &right.0, order))
            .map(PyExtFieldElem)
            .map_err(symrs_error)
    }
}

#[pymethods]
impl PyExtensionPoint {
    #[getter]
    fn curve(&self) -> PyExtensionCurve {
        PyExtensionCurve(self.0.curve().clone())
    }

    #[getter]
    fn coordinates(&self) -> Option<(PyExtFieldElem, PyExtFieldElem)> {
        self.0
            .coordinates()
            .map(|(x, y)| (PyExtFieldElem(x.clone()), PyExtFieldElem(y.clone())))
    }

    #[getter]
    fn is_identity(&self) -> bool {
        self.0.is_identity()
    }

    fn _repr_latex_(&self) -> String {
        match self.0.coordinates() {
            None => inline_math(r"\mathcal{O}"),
            Some((x, y)) => inline_math(&format!(
                r"\left({},{}\right)",
                element_latex(x),
                element_latex(y),
            )),
        }
    }
}

#[pymethods]
impl PyVeluIsogeny {
    /// Construct the quotient by the cyclic group generated by a point of exact order.
    #[staticmethod]
    fn from_generator(py: Python<'_>, generator: &PyPrimePoint, order: usize) -> PyResult<Self> {
        py.detach(|| VeluIsogeny::from_generator(&generator.0, order))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn source(&self) -> PyPrimeCurve {
        PyPrimeCurve(self.0.source())
    }

    #[getter]
    fn target(&self) -> PyPrimeCurve {
        PyPrimeCurve(self.0.target())
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    #[getter]
    fn kernel(&self) -> Vec<PyPrimePoint> {
        self.0.kernel().iter().copied().map(PyPrimePoint).collect()
    }

    /// Map a point from the source to the target curve.
    fn evaluate(&self, py: Python<'_>, point: &PyPrimePoint) -> PyResult<PyPrimePoint> {
        py.detach(|| self.0.evaluate(&point.0))
            .map(PyPrimePoint)
            .map_err(symrs_error)
    }
}

fn order_bound(bound: u64) -> PyResult<NonZeroU64> {
    NonZeroU64::new(bound)
        .ok_or_else(|| PyValueError::new_err("point order bound must be positive"))
}

fn order_error(error: EccError) -> PyErr {
    match error {
        EccError::PointOrderLimit { .. } => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn element_latex(element: &ExtFieldElem) -> String {
    if element.is_zero() {
        return "0".into();
    }
    element
        .coefficients()
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, coefficient)| coefficient != 0)
        .map(|(power, coefficient)| match (power, coefficient) {
            (0, c) => c.to_string(),
            (1, 1) => "t".into(),
            (1, c) => format!("{c}t"),
            (n, 1) => format!("t^{{{n}}}"),
            (n, c) => format!("{c}t^{{{n}}}"),
        })
        .collect::<Vec<_>>()
        .join(" + ")
}
