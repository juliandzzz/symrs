//! Exact Cartan data, highest-weight representations, and restriction.

use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs::lie::{
    self, Branch, Irrep, LieLimits, RegularEmbedding, Root, SimpleLieAlgebra, SimpleLieType,
};

use crate::core::latex::{bmatrix, inline_math};
use crate::support::symrs_error;

use crate::coerce::fraction;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySimpleLieAlgebra>()?;
    module.add_class::<PyRoot>()?;
    module.add_class::<PyIrrep>()?;
    module.add_class::<PyRegularEmbedding>()?;
    module.add_class::<PyBranch>()?;
    module.add_function(wrap_pyfunction!(tensor_product, module)?)?;
    module.add_function(wrap_pyfunction!(branching_rule, module)?)
}

fn cartan_latex(algebra: &SimpleLieAlgebra) -> String {
    format!("{}_{{{}}}", cartan_family(algebra.kind()), algebra.rank())
}

fn cartan_family(kind: SimpleLieType) -> char {
    match kind {
        SimpleLieType::A(_) => 'A',
        SimpleLieType::B(_) => 'B',
        SimpleLieType::C(_) => 'C',
        SimpleLieType::D(_) => 'D',
        SimpleLieType::E6 | SimpleLieType::E7 | SimpleLieType::E8 => 'E',
        SimpleLieType::F4 => 'F',
        SimpleLieType::G2 => 'G',
    }
}

fn irrep_latex(irrep: &Irrep) -> String {
    let labels = irrep
        .highest_weight()
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        r"V_{{{}}}\!\left({labels}\right)",
        cartan_latex(irrep.algebra())
    )
}

/// A simple Lie algebra specified by its Cartan type, e.g. "A4" or "E6".
#[pyclass(frozen, eq, name = "SimpleLieAlgebra", module = "symrs.lie")]
#[derive(Clone, PartialEq)]
struct PySimpleLieAlgebra(SimpleLieAlgebra);

#[pymethods]
impl PySimpleLieAlgebra {
    fn _repr_latex_(&self) -> String {
        let kind = cartan_latex(&self.0);
        let matrix = bmatrix(
            self.0
                .cartan_matrix()
                .iter()
                .map(|row| row.iter().map(i64::to_string)),
        );
        inline_math(&format!(
            r"{kind} \qquad \text{{Cartan matrix}}\quad {matrix}"
        ))
    }

    #[new]
    fn new(py: Python<'_>, cartan_type: &str) -> PyResult<Self> {
        let kind = parse_cartan_type(cartan_type)?;
        build_algebra(py, kind)
    }

    #[staticmethod]
    #[pyo3(name = "A")]
    fn a(py: Python<'_>, rank: usize) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::A(rank))
    }

    #[staticmethod]
    #[pyo3(name = "B")]
    fn b(py: Python<'_>, rank: usize) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::B(rank))
    }

    #[staticmethod]
    #[pyo3(name = "C")]
    fn c(py: Python<'_>, rank: usize) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::C(rank))
    }

    #[staticmethod]
    #[pyo3(name = "D")]
    fn d(py: Python<'_>, rank: usize) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::D(rank))
    }

    #[staticmethod]
    #[pyo3(name = "G2")]
    fn g2(py: Python<'_>) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::G2)
    }

    #[staticmethod]
    #[pyo3(name = "F4")]
    fn f4(py: Python<'_>) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::F4)
    }

    #[staticmethod]
    #[pyo3(name = "E6")]
    fn e6(py: Python<'_>) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::E6)
    }

    #[staticmethod]
    #[pyo3(name = "E7")]
    fn e7(py: Python<'_>) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::E7)
    }

    #[staticmethod]
    #[pyo3(name = "E8")]
    fn e8(py: Python<'_>) -> PyResult<Self> {
        build_algebra(py, SimpleLieType::E8)
    }

    #[getter]
    fn cartan_type(&self) -> String {
        format!("{}{}", cartan_family(self.0.kind()), self.0.rank())
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn cartan_matrix(&self) -> Vec<Vec<i64>> {
        self.0.cartan_matrix().to_vec()
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[getter]
    fn positive_roots(&self) -> Vec<PyRoot> {
        self.0
            .positive_roots()
            .iter()
            .cloned()
            .map(PyRoot)
            .collect()
    }

    #[getter]
    fn weyl_vector(&self) -> Vec<i64> {
        self.0.weyl_vector()
    }

    /// Reflect a Dynkin-label weight in the zero-based simple root.
    fn simple_reflection(&self, weight: Vec<i64>, node: usize) -> PyResult<Vec<i64>> {
        self.0.simple_reflection(&weight, node).map_err(symrs_error)
    }

    /// Compute the distinct Dynkin-label weights in a Weyl orbit.
    fn weyl_orbit(&self, py: Python<'_>, weight: Vec<i64>) -> PyResult<Vec<Vec<i64>>> {
        py.detach(|| self.0.weyl_orbit(&weight, LieLimits::default()))
            .map_err(symrs_error)
    }

    /// Invariant weight pairing with long roots of squared length two.
    fn inner_product(
        &self,
        py: Python<'_>,
        left: Vec<i64>,
        right: Vec<i64>,
    ) -> PyResult<Py<PyAny>> {
        let value = py
            .detach(|| self.0.inner_product(&left, &right))
            .map_err(symrs_error)?;
        fraction(py, &value)
    }

    fn __repr__(&self) -> String {
        format!("SimpleLieAlgebra({:?})", self.cartan_type())
    }
}

/// A root with both simple-root coordinates and Dynkin labels.
#[pyclass(frozen, eq, name = "Root", module = "symrs.lie")]
#[derive(Clone, PartialEq)]
struct PyRoot(Root);

#[pymethods]
impl PyRoot {
    fn _repr_latex_(&self) -> String {
        let coordinates = self
            .0
            .simple_coordinates()
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let labels = self
            .0
            .dynkin_labels()
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"\text{{Simple-root coordinates}}\ ( {coordinates} )\qquad \text{{Dynkin labels}}\ ( {labels} )"
        ))
    }

    #[getter]
    fn simple_coordinates(&self) -> Vec<i64> {
        self.0.simple_coordinates().to_vec()
    }

    #[getter]
    fn dynkin_labels(&self) -> Vec<i64> {
        self.0.dynkin_labels().to_vec()
    }

    #[getter]
    fn height(&self) -> i64 {
        self.0.height()
    }
}

/// A finite-dimensional irreducible representation with highest Dynkin labels.
#[pyclass(frozen, eq, name = "Irrep", module = "symrs.lie")]
#[derive(Clone, PartialEq)]
struct PyIrrep(Irrep);

#[pymethods]
impl PyIrrep {
    fn _repr_latex_(&self) -> String {
        inline_math(&irrep_latex(&self.0))
    }

    #[new]
    fn new(algebra: &PySimpleLieAlgebra, highest_weight: Vec<i64>) -> PyResult<Self> {
        Irrep::new(&algebra.0, highest_weight)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The fundamental representation at a zero-based Dynkin diagram node.
    #[staticmethod]
    fn fundamental(algebra: &PySimpleLieAlgebra, node: usize) -> PyResult<Self> {
        Irrep::fundamental(&algebra.0, node)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn adjoint(algebra: &PySimpleLieAlgebra) -> Self {
        Self(Irrep::adjoint(&algebra.0))
    }

    #[getter]
    fn algebra(&self) -> PySimpleLieAlgebra {
        PySimpleLieAlgebra(self.0.algebra().clone())
    }

    #[getter]
    fn highest_weight(&self) -> Vec<i64> {
        self.0.highest_weight().to_vec()
    }

    #[getter]
    fn dimension(&self, py: Python<'_>) -> BigInt {
        py.detach(|| self.0.dimension())
    }

    /// (λ, λ + 2ρ) with long roots of squared length two.
    #[getter]
    fn casimir(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.quadratic_casimir()))
    }

    /// The trace index in the long-root-length-two convention.
    #[getter]
    fn dynkin_index(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.dynkin_index()))
    }

    /// Map Dynkin-label tuples to their positive integer multiplicities.
    fn weight_multiplicities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let weights = py
            .detach(|| self.0.weight_system(LieLimits::default()))
            .map_err(symrs_error)?;
        let result = PyDict::new(py);
        for (weight, multiplicity) in weights {
            result.set_item(PyTuple::new(py, weight)?, multiplicity)?;
        }
        Ok(result)
    }

    /// Return the contragredient representation.
    fn dual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.dual(LieLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Decompose the symmetric square of this representation.
    fn symmetric_square(&self, py: Python<'_>) -> PyResult<Vec<(Self, usize)>> {
        irrep_terms(py.detach(|| self.0.symmetric_square(LieLimits::default())))
    }

    /// Decompose the exterior square of this representation.
    fn exterior_square(&self, py: Python<'_>) -> PyResult<Vec<(Self, usize)>> {
        irrep_terms(py.detach(|| self.0.exterior_square(LieLimits::default())))
    }

    /// Decompose the tensor product of two irreps of the same Lie algebra.
    fn tensor_product(&self, py: Python<'_>, other: &Self) -> PyResult<Vec<(Self, usize)>> {
        irrep_terms(py.detach(|| lie::tensor_product(&self.0, &other.0, LieLimits::default())))
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Vec<(Self, usize)>> {
        self.tensor_product(py, other)
    }

    /// Restrict this irrep along an embedding, retaining the central charges.
    fn branch(&self, py: Python<'_>, embedding: &PyRegularEmbedding) -> PyResult<Vec<PyBranch>> {
        py.detach(|| embedding.0.branch(&self.0, LieLimits::default()))
            .map(|branches| branches.into_iter().map(PyBranch).collect())
            .map_err(symrs_error)
    }

    /// Restrict a type-D irrep to the stabilizer of a unit vector (type B).
    fn branch_orthogonal_stabilizer(&self, py: Python<'_>) -> PyResult<Vec<PyBranch>> {
        py.detach(|| self.0.branch_orthogonal_stabilizer(LieLimits::default()))
            .map(|branches| branches.into_iter().map(PyBranch).collect())
            .map_err(symrs_error)
    }
}

/// A regular reductive embedding with an integral Dynkin-label projection.
#[pyclass(frozen, name = "RegularEmbedding", module = "symrs.lie")]
#[derive(Clone)]
struct PyRegularEmbedding(RegularEmbedding);

#[pymethods]
impl PyRegularEmbedding {
    fn _repr_latex_(&self) -> String {
        let matrix = bmatrix(
            self.0
                .projection_matrix()
                .iter()
                .map(|row| row.iter().map(i64::to_string)),
        );
        inline_math(&format!(
            r"\text{{Weight projection from }}{}\colon {matrix}",
            cartan_latex(self.0.source())
        ))
    }

    #[new]
    fn new(
        py: Python<'_>,
        source: &PySimpleLieAlgebra,
        factors: Vec<PyRef<'_, PySimpleLieAlgebra>>,
        projection: Vec<Vec<i64>>,
    ) -> PyResult<Self> {
        let kinds: Vec<_> = factors.iter().map(|factor| factor.0.kind()).collect();
        py.detach(|| RegularEmbedding::from_projection(&source.0, &kinds, projection))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn su5_to_sm(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::su5_to_sm)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn so10_to_su5(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::so10_to_su5)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn e6_to_so10(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::e6_to_so10)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn e7_to_e6_u1(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::e7_to_e6_u1)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn e8_to_e7_su2(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::e8_to_e7_su2)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn e8_to_e6_su3(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::e8_to_e6_su3)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn e8_to_so16(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::e8_to_so16)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn so10_to_pati_salam(py: Python<'_>) -> PyResult<Self> {
        py.detach(RegularEmbedding::so10_to_pati_salam)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn source(&self) -> PySimpleLieAlgebra {
        PySimpleLieAlgebra(self.0.source().clone())
    }

    #[getter]
    fn projection_matrix(&self) -> Vec<Vec<i64>> {
        self.0.projection_matrix().to_vec()
    }
}

/// A simple-factor tensor product carrying central charges and a multiplicity.
#[pyclass(frozen, eq, name = "Branch", module = "symrs.lie")]
#[derive(Clone, PartialEq)]
struct PyBranch(Branch);

#[pymethods]
impl PyBranch {
    fn _repr_latex_(&self) -> String {
        let product = self
            .0
            .factors()
            .iter()
            .map(irrep_latex)
            .collect::<Vec<_>>()
            .join(r" \otimes ");
        let representation = if product.is_empty() {
            r"\mathbf{1}"
        } else {
            &product
        };
        let charges = self
            .0
            .charges()
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let mut body = format!(r"{}\,\bigl({representation}\bigr)", self.0.multiplicity());
        if !charges.is_empty() {
            body.push_str(&format!("_{{({charges})}}"));
        }
        inline_math(&body)
    }

    #[getter]
    fn factors(&self) -> Vec<PyIrrep> {
        self.0.factors().iter().cloned().map(PyIrrep).collect()
    }

    #[getter]
    fn charges(&self) -> Vec<i64> {
        self.0.charges().to_vec()
    }

    #[getter]
    fn multiplicity(&self) -> BigInt {
        self.0.multiplicity().clone()
    }

    /// Dimension of one copy of this summand.
    #[getter]
    fn dimension(&self, py: Python<'_>) -> BigInt {
        py.detach(|| self.0.dimension())
    }
}

#[pyfunction]
fn tensor_product(
    py: Python<'_>,
    left: &PyIrrep,
    right: &PyIrrep,
) -> PyResult<Vec<(PyIrrep, usize)>> {
    left.tensor_product(py, right)
}

#[pyfunction]
fn branching_rule(
    py: Python<'_>,
    irrep: &PyIrrep,
    embedding: &PyRegularEmbedding,
) -> PyResult<Vec<PyBranch>> {
    irrep.branch(py, embedding)
}

fn irrep_terms(
    terms: Result<Vec<(Irrep, usize)>, lie::LieError>,
) -> PyResult<Vec<(PyIrrep, usize)>> {
    terms
        .map(|terms| {
            terms
                .into_iter()
                .map(|(irrep, copies)| (PyIrrep(irrep), copies))
                .collect()
        })
        .map_err(symrs_error)
}

fn build_algebra(py: Python<'_>, kind: SimpleLieType) -> PyResult<PySimpleLieAlgebra> {
    py.detach(|| SimpleLieAlgebra::new(kind))
        .map(PySimpleLieAlgebra)
        .map_err(symrs_error)
}

fn parse_cartan_type(name: &str) -> PyResult<SimpleLieType> {
    let invalid = || PyValueError::new_err(format!("invalid Cartan type {name:?}"));
    let (family, rank) = name.split_at_checked(1).ok_or_else(invalid)?;
    let rank = rank.parse::<usize>().map_err(|_| invalid())?;
    match (family, rank) {
        ("A", n) => Ok(SimpleLieType::A(n)),
        ("B", n) => Ok(SimpleLieType::B(n)),
        ("C", n) => Ok(SimpleLieType::C(n)),
        ("D", n) => Ok(SimpleLieType::D(n)),
        ("E", 6) => Ok(SimpleLieType::E6),
        ("E", 7) => Ok(SimpleLieType::E7),
        ("E", 8) => Ok(SimpleLieType::E8),
        ("F", 4) => Ok(SimpleLieType::F4),
        ("G", 2) => Ok(SimpleLieType::G2),
        _ => Err(invalid()),
    }
}
