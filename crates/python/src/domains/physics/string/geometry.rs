//! Exact lattice polytopes, Batyrev-Hodge numbers, and one-parameter mirror symmetry.

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_string::geometry::periods::PicardFuchs;
use symrs_string::geometry::polytope::{CalabiYauInvariants, LatticePolytope};

use crate::coerce;
use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::card;
use crate::support::{symrs_error, type_error};

const QUINTIC_RAYS: [[i64; 4]; 5] = [
    [-1, -1, -1, -1],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [1, 0, 0, 0],
];

const OCTIC_RAYS: [[i64; 4]; 5] = [
    [-1, -2, -2, -2],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
];

const BICUBIC_POLYGON: [[i64; 2]; 3] = [[-1, -1], [-1, 2], [2, -1]];

/// Registers the geometry submodule on the string module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCalabiYauInvariants>()?;
    module.add_class::<PyLatticePolytope>()?;
    module.add_class::<PyPicardFuchs>()?;
    Ok(())
}

/// Hodge and Euler invariants of a resolved generic toric Calabi-Yau hypersurface.
#[pyclass(frozen, eq, name = "CalabiYauInvariants", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyCalabiYauInvariants(CalabiYauInvariants);

#[pymethods]
impl PyCalabiYauInvariants {
    #[getter]
    fn h11(&self) -> BigInt {
        self.0.h11().clone()
    }

    #[getter]
    fn h21(&self) -> BigInt {
        self.0.h21().clone()
    }

    #[getter]
    fn euler_characteristic(&self) -> BigInt {
        self.0.euler_characteristic().clone()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"h^{{1,1}}={},\quad h^{{2,1}}={},\quad \chi={}"#,
            self.0.h11(),
            self.0.h21(),
            self.0.euler_characteristic()
        ))
    }
}

/// A full-dimensional convex lattice polytope in ambient dimensions zero through four.
#[pyclass(frozen, eq, name = "LatticePolytope", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyLatticePolytope(LatticePolytope);

#[pymethods]
impl PyLatticePolytope {
    /// Constructs the exact convex hull of integer points.
    #[new]
    fn new(points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let points = integer_points(points)?;
        LatticePolytope::new(points).map(Self).map_err(symrs_error)
    }

    /// The quintic Newton polytope in P^4; `(h11, h21, chi) = (1, 101, -200)`.
    #[staticmethod]
    fn quintic() -> PyResult<Self> {
        polar_simplex(&QUINTIC_RAYS)
    }

    /// The quintic fan simplex, polar to [`Self::quintic`]; `(101, 1, 200)`.
    #[staticmethod]
    fn mirror_quintic() -> PyResult<Self> {
        simplex(&QUINTIC_RAYS)
    }

    /// The weighted-octic Newton polytope in P(1,1,1,1,2); `(2, 86, -168)`.
    #[staticmethod]
    fn octic() -> PyResult<Self> {
        polar_simplex(&OCTIC_RAYS)
    }

    /// The P^2 x P^2 bidegree-(3,3) Newton polytope; `(2, 83, -162)`.
    ///
    /// This is not the (3,3) complete intersection in P^5 exposed by
    /// [`PyPicardFuchs::bicubic`](PyPicardFuchs).
    #[staticmethod]
    fn bicubic() -> PyResult<Self> {
        let points: Vec<[i64; 4]> = BICUBIC_POLYGON
            .iter()
            .flat_map(|left| {
                BICUBIC_POLYGON
                    .iter()
                    .map(move |right| [left[0], left[1], right[0], right[1]])
            })
            .collect();
        LatticePolytope::new(points).map(Self).map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// The distinct hull vertices in lexicographic order.
    fn vertices(&self) -> Vec<Vec<BigInt>> {
        self.0.vertices().to_vec()
    }

    /// All lattice points of the closed polytope in lexicographic order.
    fn lattice_points(&self, py: Python<'_>) -> Vec<Vec<BigInt>> {
        py.detach(|| self.0.lattice_points())
    }

    /// Whether the origin is strictly interior and the polar is integral.
    fn is_reflexive(&self) -> bool {
        self.0.is_reflexive()
    }

    /// The integral polar dual; errors when the polytope is not reflexive.
    fn polar_dual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.polar_dual())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Batyrev Hodge numbers `(h11, h21)` of the toric Calabi-Yau hypersurface.
    fn batyrev_hodge_numbers(&self, py: Python<'_>) -> PyResult<(BigInt, BigInt)> {
        let invariants = py
            .detach(|| self.0.calabi_yau_invariants())
            .map_err(symrs_error)?;
        Ok((invariants.h11().clone(), invariants.h21().clone()))
    }

    /// The full Hodge and Euler invariants, including `chi = 2 (h11 - h21)`.
    fn calabi_yau_invariants(&self, py: Python<'_>) -> PyResult<PyCalabiYauInvariants> {
        py.detach(|| self.0.calabi_yau_invariants())
            .map(PyCalabiYauInvariants)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Lattice polytope",
            "Exact convex hull",
            &[
                ("Dimension", self.0.dimension().to_string()),
                ("Vertices", self.0.vertices().len().to_string()),
                (
                    "Reflexive",
                    if self.0.is_reflexive() { "Yes" } else { "No" }.to_owned(),
                ),
            ],
        )
    }
}

/// A one-parameter hypergeometric Picard-Fuchs operator and its normalization.
#[pyclass(frozen, eq, name = "PicardFuchs", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyPicardFuchs(PicardFuchs);

#[pymethods]
impl PyPicardFuchs {
    /// Construct from four exact exponents, the discriminant scale, and the intersection.
    #[new]
    fn new(
        alphas: &Bound<'_, PyAny>,
        scale: &Bound<'_, PyAny>,
        classical_intersection: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let alphas = rationals(alphas)?;
        let alphas: [BigRational; 4] = alphas.try_into().map_err(|values: Vec<BigRational>| {
            PyValueError::new_err(format!("expected four exponents, got {}", values.len()))
        })?;
        let scale = coerce::rational(scale)?;
        let classical_intersection = coerce::rational(classical_intersection)?;
        PicardFuchs::new(alphas, scale, classical_intersection)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Degree-five hypersurface in P^4; `kappa = 5`.
    #[staticmethod]
    fn quintic() -> Self {
        Self(PicardFuchs::quintic())
    }

    /// Degree-six hypersurface in P(1,1,1,1,2); `kappa = 3`.
    #[staticmethod]
    fn sextic() -> Self {
        Self(PicardFuchs::sextic())
    }

    /// Degree-eight hypersurface in P(1,1,1,1,4); `kappa = 2`.
    #[staticmethod]
    fn octic() -> Self {
        Self(PicardFuchs::octic())
    }

    /// Degree-ten hypersurface in P(1,1,1,2,5); `kappa = 1`.
    #[staticmethod]
    fn decic() -> Self {
        Self(PicardFuchs::decic())
    }

    /// Quadric and quartic complete intersection in P^5; `kappa = 8`.
    #[staticmethod]
    fn quartic_quadric() -> Self {
        Self(PicardFuchs::quartic_quadric())
    }

    /// Two cubics in P^5; `kappa = 9`.
    ///
    /// This is not the P^2 x P^2 bidegree-(3,3) Newton polytope exposed by
    /// [`PyLatticePolytope::bicubic`](PyLatticePolytope).
    #[staticmethod]
    fn bicubic() -> Self {
        Self(PicardFuchs::bicubic())
    }

    /// Cubic and two quadrics in P^6; `kappa = 12`.
    #[staticmethod]
    fn cubic_two_quadrics() -> Self {
        Self(PicardFuchs::cubic_two_quadrics())
    }

    /// Four quadrics in P^7; `kappa = 16`.
    #[staticmethod]
    fn four_quadrics() -> Self {
        Self(PicardFuchs::four_quadrics())
    }

    /// Sorted exact exponents of the four linear factors.
    #[getter]
    fn alphas(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.alphas())
    }

    /// Scale `C` of the discriminant `1 - C z`.
    #[getter]
    fn scale(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        coerce::fraction(py, self.0.scale())
    }

    /// Classical triple intersection `kappa` in the specified normalization.
    #[getter]
    fn classical_intersection(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        coerce::fraction(py, self.0.classical_intersection())
    }

    /// Coefficients of the holomorphic fundamental period through `z^max_degree`.
    fn fundamental_period(&self, py: Python<'_>, max_degree: usize) -> PyResult<Vec<Py<PyAny>>> {
        let periods = py
            .detach(|| self.0.frobenius_periods(max_degree))
            .map_err(symrs_error)?;
        fractions(py, periods.fundamental())
    }

    /// Coefficients of the mirror map `q(z) = z exp(g / omega_0)` through `z^max_degree`.
    fn mirror_map(&self, py: Python<'_>, max_degree: usize) -> PyResult<Vec<Py<PyAny>>> {
        let coefficients = py
            .detach(|| self.0.mirror_map(max_degree))
            .map_err(symrs_error)?;
        fractions(py, &coefficients)
    }

    /// Coefficients of the flat-coordinate Yukawa coupling through `q^max_degree`.
    fn yukawa_coupling(&self, py: Python<'_>, max_degree: usize) -> PyResult<Vec<Py<PyAny>>> {
        let coefficients = py
            .detach(|| self.0.yukawa_coupling(max_degree))
            .map_err(symrs_error)?;
        fractions(py, &coefficients)
    }

    /// Degree-one through `max_degree` genus-zero Gopakumar-Vafa counts.
    fn gv_invariants(&self, py: Python<'_>, max_degree: usize) -> PyResult<Vec<BigInt>> {
        py.detach(|| self.0.genus_zero_gv(max_degree))
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let factors = self
            .0
            .alphas()
            .iter()
            .map(|alpha| format!(r#"\left(\theta+{}\right)"#, rational_latex(alpha)))
            .collect::<String>();
        inline_math(&format!(
            r#"\theta^4-{}z{factors},\quad \theta=z\frac{{d}}{{dz}},\quad \kappa={}"#,
            rational_latex(self.0.scale()),
            rational_latex(self.0.classical_intersection())
        ))
    }
}

fn simplex<const N: usize>(rays: &[[i64; 4]; N]) -> PyResult<PyLatticePolytope> {
    LatticePolytope::new(rays.iter().map(|ray| ray.to_vec()))
        .map(PyLatticePolytope)
        .map_err(symrs_error)
}

fn polar_simplex<const N: usize>(rays: &[[i64; 4]; N]) -> PyResult<PyLatticePolytope> {
    let simplex = simplex(rays)?;
    simplex
        .0
        .polar_dual()
        .map(PyLatticePolytope)
        .map_err(symrs_error)
}

fn integer_points(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigInt>>> {
    coerce::items(value)?
        .map(|point| {
            let point = point?;
            coerce::items(&point)?
                .map(|coordinate| {
                    let coordinate = coordinate?;
                    coordinate
                        .extract::<BigInt>()
                        .map_err(|_| type_error(&coordinate, "an integer coordinate"))
                })
                .collect()
        })
        .collect()
}

fn rationals(value: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    coerce::items(value)?
        .map(|entry| coerce::rational(&entry?))
        .collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values
        .iter()
        .map(|value| coerce::fraction(py, value))
        .collect()
}
