//! Exact sparse Clifford algebra and its PGA/CGA models.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs::clifford::{Cga3d, MetricSignature, Multivector, Pga3d};

use crate::core::PyExpr;
use crate::core::assumptions::kernel_assumptions;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

use crate::coerce::{expr, items};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMetricSignature>()?;
    module.add_class::<PyMultivector>()?;
    module.add_class::<PyPga3d>()?;
    module.add_class::<PyCga3d>()
}

/// Diagonal metric: positive basis vectors, then negative, then null.
#[pyclass(frozen, eq, name = "MetricSignature", module = "symrs.clifford")]
#[derive(Clone, Copy, PartialEq)]
struct PyMetricSignature(MetricSignature);

#[pymethods]
impl PyMetricSignature {
    fn _repr_latex_(&self) -> String {
        let mut counts = [0; 3];
        for index in 0..self.0.dimension() {
            match self
                .0
                .basis_square(index)
                .expect("index is within the metric dimension")
            {
                1 => counts[0] += 1,
                -1 => counts[1] += 1,
                0 => counts[2] += 1,
                _ => unreachable!("basis squares are -1, 0, or 1"),
            }
        }
        let [positive, negative, null] = counts;
        inline_math(&format!(r"\mathrm{{Cl}}_{{{positive},{negative},{null}}}"))
    }

    #[new]
    #[pyo3(signature = (positive, negative = 0, null = 0))]
    fn new(positive: usize, negative: usize, null: usize) -> PyResult<Self> {
        MetricSignature::new(positive, negative, null)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn euclidean(dimension: usize) -> PyResult<Self> {
        Self::new(dimension, 0, 0)
    }

    #[staticmethod]
    fn sta() -> Self {
        Self(MetricSignature::STA)
    }

    #[staticmethod]
    fn pga3d() -> Self {
        Self(MetricSignature::PGA_3D)
    }

    #[staticmethod]
    fn cga3d() -> Self {
        Self(MetricSignature::CGA_3D)
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn basis_square(&self, index: usize) -> PyResult<i32> {
        self.0.basis_square(index).map_err(symrs_error)
    }

    #[getter]
    fn pseudoscalar_mask(&self) -> u16 {
        self.0.pseudoscalar_mask()
    }
}

/// Sparse Clifford element; a mask bit denotes a zero-based basis vector.
#[pyclass(frozen, eq, name = "Multivector", module = "symrs.clifford")]
#[derive(Clone, PartialEq)]
struct PyMultivector(Multivector);

#[pymethods]
impl PyMultivector {
    fn _repr_latex_(&self) -> String {
        let parts = self
            .0
            .terms()
            .map(|(mask, coefficient)| {
                if mask == 0 {
                    return latex(&coefficient);
                }
                let blade = (0..self.0.signature().dimension())
                    .filter(|&index| mask & (1u16 << index) != 0)
                    .map(|index| format!("e_{{{index}}}"))
                    .collect::<Vec<_>>()
                    .join(r" \wedge ");
                if coefficient
                    .as_rational()
                    .is_some_and(num_traits::One::is_one)
                {
                    blade
                } else {
                    format!(r"\left({}\right)\,{blade}", latex(&coefficient))
                }
            })
            .collect::<Vec<_>>();
        inline_math(&if parts.is_empty() {
            "0".to_owned()
        } else {
            parts.join(" + ")
        })
    }

    /// Construct from (blade mask, coefficient) pairs; mask zero is scalar.
    #[new]
    fn new(
        py: Python<'_>,
        signature: &PyMetricSignature,
        terms: Vec<(u16, Bound<'_, PyAny>)>,
    ) -> PyResult<Self> {
        let terms = terms
            .into_iter()
            .map(|(mask, value)| Ok((mask, expr(&value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| Multivector::from_terms(signature.0, terms))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn zero(signature: &PyMetricSignature) -> Self {
        Self(Multivector::zero(signature.0))
    }

    #[staticmethod]
    fn scalar(signature: &PyMetricSignature, coefficient: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Multivector::scalar(signature.0, expr(coefficient)?)))
    }

    #[staticmethod]
    fn basis_vector(signature: &PyMetricSignature, index: usize) -> PyResult<Self> {
        Multivector::basis_vector(signature.0, index)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn basis_blade(signature: &PyMetricSignature, mask: u16) -> PyResult<Self> {
        Multivector::basis_blade(signature.0, mask)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn signature(&self) -> PyMetricSignature {
        PyMetricSignature(self.0.signature())
    }

    #[getter]
    fn terms(&self) -> Vec<(u16, PyExpr)> {
        self.0
            .terms()
            .map(|(mask, value)| (mask, PyExpr::from_expr(value)))
            .collect()
    }

    fn coefficient(&self, mask: u16) -> PyResult<PyExpr> {
        self.0
            .coefficient(mask)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn scale(&self, py: Python<'_>, scalar: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scalar = expr(scalar)?;
        Ok(Self(py.detach(|| self.0.scale(scalar))))
    }

    /// Add multivectors of the same signature.
    fn add(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The Clifford product, including metric signs.
    fn geometric_product(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.geometric_product(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The exterior (wedge) product.
    fn outer_product(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.outer_product(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The grade-difference inner product.
    fn inner_product(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.inner_product(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Contract the left grades into the right grades.
    fn left_contraction(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.left_contraction(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Contract the right grades into the left grades.
    fn right_contraction(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.right_contraction(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The dual exterior (regressive) product.
    fn regressive_product(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.regressive_product(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return self * element * reverse(self).
    fn sandwich(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.sandwich(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Reflect an element using this vector as the normal.
    fn reflect(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.0.reflect(&rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn scalar_product(&self, py: Python<'_>, rhs: &Self) -> PyResult<PyExpr> {
        py.detach(|| self.0.scalar_product(&rhs.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn grade(&self, grade: u32) -> Self {
        Self(self.0.grade(grade))
    }

    fn is_pure_grade(&self, grade: u32) -> bool {
        self.0.is_pure_grade(grade)
    }

    /// Reverse the basis vector order in each blade.
    fn reverse(&self) -> Self {
        Self(self.0.reverse())
    }

    /// Take the exterior complement, including for degenerate signatures.
    fn dual(&self) -> Self {
        Self(self.0.dual())
    }

    /// Invert the exterior complement.
    fn undual(&self) -> Self {
        Self(self.0.undual())
    }

    /// Negate the odd grades.
    fn grade_involution(&self) -> Self {
        Self(self.0.grade_involution())
    }

    /// Apply grade involution and reversion.
    fn conjugate(&self) -> Self {
        Self(self.0.conjugate())
    }

    /// Compute a certified two-sided inverse for a supported scalar-norm construction.
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.inverse())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Multiply by the inverse pseudoscalar (requires a nondegenerate metric).
    fn metric_dual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.metric_dual())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Invert the metric dual by multiplying by the pseudoscalar.
    fn metric_undual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.metric_undual())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Simplify each symbolic Clifford coefficient.
    fn simplified(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.simplified())
            .map(Self)
            .map_err(symrs_error)
    }

    fn norm_squared(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.norm_squared()))
    }

    /// Construct exp(-angle * B / 2) from this simple bivector B.
    fn rotor(&self, py: Python<'_>, angle: &Bound<'_, PyAny>) -> PyResult<Self> {
        let angle = expr(angle)?;
        let terms: Vec<_> = self.0.terms().map(|(_, value)| value).collect();
        let assumptions = kernel_assumptions(None, &terms)?;
        py.detach(|| self.0.rotor_with_assumptions(angle, &assumptions))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Exponentiate scale times a sum of disjoint basis bivectors without normalization.
    fn bivector_exp(&self, py: Python<'_>, scale: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scale = expr(scale)?;
        py.detach(|| self.0.bivector_exp(scale))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Recover the principal bivector logarithm of a unit elliptic planar rotor.
    fn log(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.log()).map(Self).map_err(symrs_error)
    }

    fn __add__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.add(py, rhs)
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.geometric_product(py, rhs)
    }

    fn __getitem__(&self, mask: u16) -> PyResult<PyExpr> {
        self.coefficient(mask)
    }
}

/// Geometric constructions in three-dimensional projective GA.
#[pyclass(frozen, name = "Pga3d", module = "symrs.clifford")]
struct PyPga3d;

#[pymethods]
impl PyPga3d {
    #[staticmethod]
    fn point(position: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Pga3d::point(coordinates(position)?)))
    }

    #[staticmethod]
    fn homogeneous_point(
        position: &Bound<'_, PyAny>,
        weight: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Pga3d::homogeneous_point(
            coordinates(position)?,
            expr(weight)?,
        )))
    }

    #[staticmethod]
    fn point_coordinates(
        py: Python<'_>,
        point: &PyMultivector,
    ) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        let [x, y, z] = py
            .detach(|| Pga3d::point_coordinates(&point.0))
            .map_err(symrs_error)?;
        Ok((
            PyExpr::from_expr(x),
            PyExpr::from_expr(y),
            PyExpr::from_expr(z),
        ))
    }

    #[staticmethod]
    fn plane(normal: &Bound<'_, PyAny>, offset: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Pga3d::plane(
            coordinates(normal)?,
            expr(offset)?,
        )))
    }

    #[staticmethod]
    fn line(
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        let (first, second) = (coordinates(first)?, coordinates(second)?);
        py.detach(|| Pga3d::line(first, second))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn meet(
        py: Python<'_>,
        first: &PyMultivector,
        second: &PyMultivector,
    ) -> PyResult<PyMultivector> {
        py.detach(|| Pga3d::meet(&first.0, &second.0))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn join(
        py: Python<'_>,
        first: &PyMultivector,
        second: &PyMultivector,
    ) -> PyResult<PyMultivector> {
        py.detach(|| Pga3d::join(&first.0, &second.0))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn translator(displacement: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Pga3d::translator(coordinates(displacement)?)))
    }

    #[staticmethod]
    fn motor(
        py: Python<'_>,
        rotation_plane: &PyMultivector,
        angle: &Bound<'_, PyAny>,
        displacement: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        let (angle, displacement) = (expr(angle)?, coordinates(displacement)?);
        py.detach(|| Pga3d::motor(&rotation_plane.0, angle, displacement))
            .map(PyMultivector)
            .map_err(symrs_error)
    }
}

/// Geometric constructions in three-dimensional conformal GA.
#[pyclass(frozen, name = "Cga3d", module = "symrs.clifford")]
struct PyCga3d;

#[pymethods]
impl PyCga3d {
    #[staticmethod]
    fn origin() -> PyMultivector {
        PyMultivector(Cga3d::origin())
    }

    #[staticmethod]
    fn infinity() -> PyMultivector {
        PyMultivector(Cga3d::infinity())
    }

    #[staticmethod]
    fn point(position: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Cga3d::point(coordinates(position)?)))
    }

    /// Decode the Cartesian coordinates of a finite null point.
    #[staticmethod]
    fn point_coordinates(
        py: Python<'_>,
        point: &PyMultivector,
    ) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        let [x, y, z] = py
            .detach(|| Cga3d::point_coordinates(&point.0))
            .map_err(symrs_error)?;
        Ok((
            PyExpr::from_expr(x),
            PyExpr::from_expr(y),
            PyExpr::from_expr(z),
        ))
    }

    #[staticmethod]
    fn sphere(
        center: &Bound<'_, PyAny>,
        radius_squared: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Cga3d::sphere(
            coordinates(center)?,
            expr(radius_squared)?,
        )))
    }

    #[staticmethod]
    fn plane(normal: &Bound<'_, PyAny>, offset: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Cga3d::plane(
            coordinates(normal)?,
            expr(offset)?,
        )))
    }

    #[staticmethod]
    fn line(
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        let (first, second) = (coordinates(first)?, coordinates(second)?);
        py.detach(|| Cga3d::line(first, second))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn circle(
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        third: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        let (first, second, third) = (
            coordinates(first)?,
            coordinates(second)?,
            coordinates(third)?,
        );
        py.detach(|| Cga3d::circle(first, second, third))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn plane_through(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        let points = fixed_points(points)?;
        py.detach(|| Cga3d::plane_through(points))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn sphere_through(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        let points = fixed_points(points)?;
        py.detach(|| Cga3d::sphere_through(points))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn meet(
        py: Python<'_>,
        first: &PyMultivector,
        second: &PyMultivector,
    ) -> PyResult<PyMultivector> {
        py.detach(|| Cga3d::meet(&first.0, &second.0))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn join(
        py: Python<'_>,
        first: &PyMultivector,
        second: &PyMultivector,
    ) -> PyResult<PyMultivector> {
        py.detach(|| Cga3d::join(&first.0, &second.0))
            .map(PyMultivector)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn translator(displacement: &Bound<'_, PyAny>) -> PyResult<PyMultivector> {
        Ok(PyMultivector(Cga3d::translator(coordinates(displacement)?)))
    }

    #[staticmethod]
    fn motor(
        py: Python<'_>,
        rotation_plane: &PyMultivector,
        angle: &Bound<'_, PyAny>,
        displacement: &Bound<'_, PyAny>,
    ) -> PyResult<PyMultivector> {
        let (angle, displacement) = (expr(angle)?, coordinates(displacement)?);
        py.detach(|| Cga3d::motor(&rotation_plane.0, angle, displacement))
            .map(PyMultivector)
            .map_err(symrs_error)
    }
}

fn coordinates(values: &Bound<'_, PyAny>) -> PyResult<[Expr; 3]> {
    items(values)?
        .take(4)
        .map(|value| expr(&value?))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err("expected exactly three coordinates"))
}

fn fixed_points<const N: usize>(values: &Bound<'_, PyAny>) -> PyResult<[[Expr; 3]; N]> {
    items(values)?
        .take(N + 1)
        .map(|value| coordinates(&value?))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("expected exactly {N} points")))
}
