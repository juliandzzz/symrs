//! Baikov representations, critical-point master counting, and Landau singularities.

use std::borrow::Cow;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_algebra::{Polynomial, RationalFunction, Symbol};
use symrs_hep::baikov::{
    BaikovError, BaikovRepresentation, CriticalPointSystem, KinematicPoint, LandauKind,
    LandauLocus, LandauSingularity, LoopByLoopIsp, LoopByLoopRepresentation, LoopByLoopStage,
    MaximalCut, count_lee_pomeransky_masters as rust_count_lee_pomeransky_masters,
    landau_singularities as rust_landau_singularities,
    lee_pomeransky_polynomial as rust_lee_pomeransky_polynomial,
};

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{self, Variable};
use crate::core::{Expr, PyExpr};
use crate::support::symrs_error;

use super::super::graph::{PyFeynmanGraph, PySymanzikPolynomials, gram_matrix};
use super::super::ibp::{PyIntegralFamily, propagators};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBaikovRepresentation>()?;
    module.add_class::<PyMaximalCut>()?;
    module.add_class::<PyLoopByLoopRepresentation>()?;
    module.add_class::<PyCriticalPointSystem>()?;
    module.add_class::<PyLandauSingularity>()?;
    module.add_function(wrap_pyfunction!(lee_pomeransky_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(count_lee_pomeransky_masters, module)?)?;
    module.add_function(wrap_pyfunction!(landau_singularities, module)?)?;
    Ok(())
}

/// Standard Baikov representation in independent family base denominators.
///
/// The algebraic measure includes the absolute inverse Jacobian and the given
/// determinant powers. It omits angular constants, phases, contours, and
/// propagator powers and assumes a nondegenerate external Gram determinant.
#[pyclass(frozen, name = "BaikovRepresentation", module = "symrs.hep")]
struct PyBaikovRepresentation(BaikovRepresentation);

#[pymethods]
impl PyBaikovRepresentation {
    /// Construct the representation of an integral family.
    #[staticmethod]
    fn from_family(py: Python<'_>, family: &PyIntegralFamily) -> PyResult<Self> {
        py.detach(|| BaikovRepresentation::from_family(&family.inner))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Route a graph into its integral family, or return None for a scaleless graph.
    /// The dimension is a symbol or its name; None selects d.
    #[staticmethod]
    #[pyo3(signature = (graph, gram, completion = None, dimension = None))]
    fn from_graph(
        py: Python<'_>,
        graph: &PyFeynmanGraph,
        gram: &Bound<'_, PyAny>,
        completion: Option<&Bound<'_, PyAny>>,
        dimension: Option<Variable>,
    ) -> PyResult<Option<Self>> {
        let gram = gram_matrix(gram)?;
        let completion = propagators(completion)?;
        let dimension = dimension.map_or_else(|| Symbol::new("d"), |value| value.0);
        py.detach(move || {
            let family = graph
                .routed_ibp_family(gram, completion, dimension)
                .map_err(BaikovError::from)?;
            family
                .as_ref()
                .map(BaikovRepresentation::from_family)
                .transpose()
        })
        .map(|representation| representation.map(Self))
        .map_err(symrs_error)
    }

    /// List of coordinate symbols in family base-line order.
    #[getter]
    fn coordinates(&self) -> Vec<PyExpr> {
        coordinate_exprs(self.0.coordinates())
    }

    /// Gram determinant of all loop and external momenta, as an Expr.
    #[getter]
    fn polynomial(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.polynomial()))
    }

    /// Gram determinant of the external momenta, as an Expr.
    #[getter]
    fn external_gram(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.external_gram()))
    }

    /// Signed determinant of the inverse coordinate change, as an Expr.
    #[getter]
    fn inverse_jacobian(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.inverse_jacobian()))
    }

    /// Exponent of the full Gram determinant.
    #[getter]
    fn polynomial_exponent(&self) -> PyExpr {
        PyExpr::from_expr(self.0.polynomial_exponent().clone())
    }

    /// Exponent of the external Gram determinant.
    #[getter]
    fn external_gram_exponent(&self) -> PyExpr {
        PyExpr::from_expr(self.0.external_gram_exponent().clone())
    }

    /// Set base coordinates selected by the sector bit mask to zero.
    fn maximal_cut(&self, py: Python<'_>, sector: u64) -> PyResult<PyMaximalCut> {
        py.detach(|| self.0.maximal_cut(sector))
            .map(PyMaximalCut)
            .map_err(symrs_error)
    }

    /// Form the one-loop projections in innermost-first order.
    /// None selects the next loop by minimal projection rank, ties by family index.
    #[pyo3(signature = (loop_order = None))]
    fn loop_by_loop(
        &self,
        py: Python<'_>,
        loop_order: Option<Vec<usize>>,
    ) -> PyResult<PyLoopByLoopRepresentation> {
        py.detach(|| self.0.loop_by_loop(loop_order.as_deref()))
            .map(PyLoopByLoopRepresentation)
            .map_err(symrs_error)
    }
}

/// Coordinate restriction of the Baikov polynomial; not a higher-power residue.
#[pyclass(frozen, name = "MaximalCut", module = "symrs.hep")]
struct PyMaximalCut(MaximalCut);

#[pymethods]
impl PyMaximalCut {
    /// Original sector bit mask.
    #[getter]
    fn sector(&self) -> u64 {
        self.0.sector()
    }

    /// Restricted Gram polynomial as an Expr, including for scaleless sectors.
    #[getter]
    fn polynomial(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.polynomial()))
    }

    /// List of coordinates set to zero, in family line order.
    #[getter]
    fn active_coordinates(&self) -> Vec<PyExpr> {
        coordinate_exprs(self.0.active_coordinates())
    }

    /// List of all uncut coordinates, even those absent from the polynomial.
    #[getter]
    fn remaining_coordinates(&self) -> Vec<PyExpr> {
        coordinate_exprs(self.0.remaining_coordinates())
    }

    /// Whether the family marks this sector as scaleless.
    #[getter]
    fn is_scaleless(&self) -> bool {
        self.0.is_scaleless()
    }

    /// Whether the restricted Gram polynomial is identically zero.
    #[getter]
    fn is_identically_zero(&self) -> bool {
        self.0.is_identically_zero()
    }

    /// Whether the sector is scaleless or its restricted polynomial is zero.
    #[getter]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

/// Ordered one-loop projections in propagator and supplementary ISP coordinates.
/// The stage factors apply where their Gram determinants are nonzero.
#[pyclass(frozen, name = "LoopByLoopRepresentation", module = "symrs.hep")]
struct PyLoopByLoopRepresentation(LoopByLoopRepresentation);

#[pymethods]
impl PyLoopByLoopRepresentation {
    /// List of coordinate symbols, first propagators and then supplementary ISPs.
    #[getter]
    fn coordinates(&self) -> Vec<PyExpr> {
        coordinate_exprs(self.0.coordinates())
    }

    /// List of zero-based family line indices corresponding to the propagator coordinates.
    #[getter]
    fn propagator_lines(&self) -> Vec<usize> {
        self.0.propagator_lines().to_vec()
    }

    /// List of innermost-first dicts with an integer loop_index, directions
    /// (list of lists of Expr), and polynomial, gram, polynomial_exponent and
    /// gram_exponent (all Expr). Direction coefficients list family loop
    /// momenta first, then external momenta.
    #[getter]
    fn stages<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0
            .stages()
            .iter()
            .map(|stage| stage_dict(py, stage))
            .collect()
    }

    /// List of dicts with an integer loop_index and direction (list of Expr).
    /// The direction coefficients list family loop momenta first, then external momenta.
    #[getter]
    fn isps<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.isps().iter().map(|isp| isp_dict(py, isp)).collect()
    }

    /// Signed inverse Jacobian from stage scalar products to the coordinates, as an Expr.
    #[getter]
    fn inverse_jacobian(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.inverse_jacobian()))
    }
}

/// Saturated critical system over the rationals at a specified kinematic point.
/// The point is a dict from kinematic symbol names to unconditional exact
/// rationals (such as int or fractions.Fraction), not floating-point samples.
#[pyclass(frozen, name = "CriticalPointSystem", module = "symrs.hep")]
struct PyCriticalPointSystem(CriticalPointSystem);

#[pymethods]
impl PyCriticalPointSystem {
    /// Construct from a Polynomial or polynomial expression and the integration
    /// variables (symbol expressions or names). The point supplies the other symbols.
    #[staticmethod]
    fn from_polynomial(
        py: Python<'_>,
        poly: &Bound<'_, PyAny>,
        variables: Vec<Variable>,
        point: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let polynomial = match poly.cast::<PyPolynomial>() {
            Ok(value) => Cow::Borrowed(&value.get().inner),
            Err(_) => Cow::Owned(coerce::polynomial(poly)?),
        };
        let variables = coerce::variables(variables);
        let point = kinematic_point(point)?;
        py.detach(|| CriticalPointSystem::from_polynomial(&polynomial, &variables, &point))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct for a sector of the Lee–Pomeransky polynomial (bit i selects parameter i).
    #[staticmethod]
    fn from_lee_pomeransky(
        py: Python<'_>,
        symanzik: &PySymanzikPolynomials,
        sector: u64,
        point: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let symanzik = symanzik.as_inner();
        let point = kinematic_point(point)?;
        py.detach(|| CriticalPointSystem::from_lee_pomeransky(symanzik, sector, &point))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct in the uncut coordinates. A zero cut gives the empty critical scheme.
    #[staticmethod]
    fn from_baikov(
        py: Python<'_>,
        cut: &PyMaximalCut,
        point: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let point = kinematic_point(point)?;
        py.detach(|| CriticalPointSystem::from_baikov(&cut.0, &point))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Count critical points with multiplicity; raise ValueError for a positive-dimensional scheme.
    fn count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.count()).map_err(symrs_error)
    }

    /// Count the invariant dimension under permutation generators preserving the polynomial.
    /// Each permutation lists the zero-based image of each coordinate slot.
    fn count_symmetry_invariants(
        &self,
        py: Python<'_>,
        permutations: Vec<Vec<usize>>,
    ) -> PyResult<usize> {
        py.detach(|| self.0.count_symmetry_invariants(&permutations))
            .map_err(symrs_error)
    }
}

/// An algebraic Landau locus and the parameter support producing it.
#[pyclass(frozen, name = "LandauSingularity", module = "symrs.hep")]
struct PyLandauSingularity(LandauSingularity);

#[pymethods]
impl PyLandauSingularity {
    /// Equation system: "leading", "subleading", or "second_type".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.kind() {
            LandauKind::Leading => "leading",
            LandauKind::Subleading => "subleading",
            LandauKind::SecondType => "second_type",
        }
    }

    /// List of zero-based active indices in Symanzik parameter order.
    #[getter]
    fn active_indices(&self) -> Vec<usize> {
        self.0.active_indices().to_vec()
    }

    /// Locus type: "hypersurface" or "joint_zero_set".
    #[getter]
    fn locus_kind(&self) -> &'static str {
        match self.0.locus() {
            LandauLocus::Hypersurface(_) => "hypersurface",
            LandauLocus::JointZeroSet(_) => "joint_zero_set",
        }
    }

    /// List of defining Exprs. A hypersurface has one equation; the equations
    /// of a joint zero set vanish simultaneously, not separately.
    #[getter]
    fn locus_polynomials(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| {
            let polynomials = match self.0.locus() {
                LandauLocus::Hypersurface(polynomial) => std::slice::from_ref(polynomial),
                LandauLocus::JointZeroSet(polynomials) => polynomials.as_slice(),
            };
            coerce::wrap_exprs(polynomials.iter().map(Polynomial::to_expr))
        })
    }
}

/// Return the unspecialized Lee–Pomeransky polynomial G = U + F as an Expr.
#[pyfunction]
fn lee_pomeransky_polynomial(py: Python<'_>, symanzik: &PySymanzikPolynomials) -> PyExpr {
    let symanzik = symanzik.as_inner();
    py.detach(|| PyExpr::from_expr(rust_lee_pomeransky_polynomial(symanzik).to_expr()))
}

/// Sum exact critical counts over sector orbits at a specified kinematic point.
/// The point is a dict of symbol names to exact rationals. Optional symmetries
/// are permutations of the zero-based parameter slots preserving the unspecialized
/// polynomial; None uses no generators.
#[pyfunction]
#[pyo3(signature = (symanzik, point, symmetries = None))]
fn count_lee_pomeransky_masters(
    py: Python<'_>,
    symanzik: &PySymanzikPolynomials,
    point: &Bound<'_, PyDict>,
    symmetries: Option<Vec<Vec<usize>>>,
) -> PyResult<usize> {
    let symanzik = symanzik.as_inner();
    let point = kinematic_point(point)?;
    py.detach(|| {
        rust_count_lee_pomeransky_masters(
            symanzik,
            &point,
            symmetries.as_deref().unwrap_or_default(),
        )
    })
    .map_err(symrs_error)
}

/// List the proper algebraic Landau loci, without testing reality, positivity,
/// or whether the locus lies on the physical sheet.
#[pyfunction]
fn landau_singularities(
    py: Python<'_>,
    symanzik: &PySymanzikPolynomials,
) -> PyResult<Vec<PyLandauSingularity>> {
    let symanzik = symanzik.as_inner();
    py.detach(|| rust_landau_singularities(symanzik))
        .map(|loci| loci.into_iter().map(PyLandauSingularity).collect())
        .map_err(symrs_error)
}

fn coordinate_exprs(symbols: &[Symbol]) -> Vec<PyExpr> {
    coerce::wrap_exprs(symbols.iter().map(|symbol| Expr::symbol(symbol.name())))
}

fn rational_expr(rational: &RationalFunction) -> PyResult<PyExpr> {
    rational
        .to_expr()
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

fn stage_dict<'py>(py: Python<'py>, stage: &LoopByLoopStage) -> PyResult<Bound<'py, PyDict>> {
    let (directions, polynomial, gram) = py.detach(|| {
        let directions = stage
            .directions()
            .iter()
            .map(|direction| direction_exprs(direction))
            .collect::<PyResult<Vec<_>>>()?;
        Ok::<_, PyErr>((
            directions,
            rational_expr(stage.polynomial())?,
            rational_expr(stage.gram())?,
        ))
    })?;
    let output = PyDict::new(py);
    output.set_item("loop_index", stage.loop_index())?;
    output.set_item("directions", directions)?;
    output.set_item("polynomial", polynomial)?;
    output.set_item("gram", gram)?;
    output.set_item(
        "polynomial_exponent",
        PyExpr::from_expr(stage.polynomial_exponent().clone()),
    )?;
    output.set_item(
        "gram_exponent",
        PyExpr::from_expr(stage.gram_exponent().clone()),
    )?;
    Ok(output)
}

fn isp_dict<'py>(py: Python<'py>, isp: &LoopByLoopIsp) -> PyResult<Bound<'py, PyDict>> {
    let direction = py.detach(|| direction_exprs(isp.direction()))?;
    let output = PyDict::new(py);
    output.set_item("loop_index", isp.loop_index())?;
    output.set_item("direction", direction)?;
    Ok(output)
}

fn direction_exprs(direction: &[RationalFunction]) -> PyResult<Vec<PyExpr>> {
    direction.iter().map(rational_expr).collect()
}

fn kinematic_point(point: &Bound<'_, PyDict>) -> PyResult<KinematicPoint> {
    point
        .iter()
        .map(|(key, value)| {
            Ok((
                Symbol::new(key.extract::<String>()?),
                coerce::rational(&value)?,
            ))
        })
        .collect()
}
