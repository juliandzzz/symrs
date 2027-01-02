//! Fusion computations, exact modular data, and coherence certificates.
use crate::coerce::{Rows, Scalar, scalars, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs::math::fusion::{
    BraidedFusionCategory, FrobeniusAlgebra2D, FusionRing, ModularData, RSymbol,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFusionRing>()?;
    module.add_class::<PyModularData>()?;
    module.add_class::<PyBraidedFusionCategory>()?;
    Ok(())
}

#[pyclass(frozen, name = "FusionRing", module = "symrs.algebra")]
struct PyFusionRing(FusionRing);

#[pymethods]
impl PyFusionRing {
    #[new]
    fn new(py: Python<'_>, duals: Vec<usize>, coefficients: Vec<BigUint>) -> PyResult<Self> {
        py.detach(|| FusionRing::new(duals, coefficients))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn fibonacci() -> Self {
        Self(FusionRing::fibonacci())
    }
    #[staticmethod]
    fn ising() -> Self {
        Self(FusionRing::ising())
    }
    #[staticmethod]
    fn cyclic(py: Python<'_>, order: usize) -> PyResult<Self> {
        py.detach(|| FusionRing::cyclic(order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn su2(py: Python<'_>, level: usize) -> PyResult<Self> {
        py.detach(|| FusionRing::su2(level))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn coefficient(&self, a: usize, b: usize, c: usize) -> Option<BigUint> {
        self.0.coefficient(a, b, c).cloned()
    }
    fn fusion_matrix(&self, a: usize) -> Option<Vec<Vec<BigUint>>> {
        self.0.fusion_matrix(a)
    }
    fn quantum_dimensions(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.quantum_dimensions())
            .map(wrap_exprs)
            .map_err(symrs_error)
    }
    fn total_quantum_dimension(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.total_quantum_dimension())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Fusion ring",
            "Based ring of simple objects",
            &[("Rank", self.0.rank().to_string())],
        )
    }
}

#[pyclass(frozen, name = "ModularData", module = "symrs.algebra")]
struct PyModularData(ModularData);

#[pymethods]
impl PyModularData {
    #[new]
    fn new(
        py: Python<'_>,
        ring: &PyFusionRing,
        conductor: usize,
        s: Vec<Vec<Scalar>>,
        twists: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            ModularData::new(
                ring.0.clone(),
                conductor,
                s.into_iter().map(scalars).collect(),
                scalars(twists),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[staticmethod]
    fn fibonacci(py: Python<'_>) -> PyResult<Self> {
        py.detach(ModularData::fibonacci)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn ising(py: Python<'_>) -> PyResult<Self> {
        py.detach(ModularData::ising).map(Self).map_err(symrs_error)
    }
    #[staticmethod]
    fn semion(py: Python<'_>) -> PyResult<Self> {
        py.detach(ModularData::semion)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn primitive_root(conductor: usize) -> PyResult<PyExpr> {
        ModularData::primitive_root(conductor)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    #[getter]
    fn s(&self) -> Rows {
        self.0.s().into_iter().map(wrap_exprs).collect()
    }
    #[getter]
    fn t(&self) -> Rows {
        self.0.t().into_iter().map(wrap_exprs).collect()
    }
    fn verlinde_coefficient(
        &self,
        py: Python<'_>,
        a: usize,
        b: usize,
        c: usize,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.0.verlinde_coefficient(a, b, c))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn verify_unitarity(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_unitarity()).map_err(symrs_error)
    }
    fn verify_verlinde(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_verlinde()).map_err(symrs_error)
    }
    fn partition_function(&self, py: Python<'_>, genus: u32) -> PyResult<PyExpr> {
        py.detach(|| {
            FrobeniusAlgebra2D::from_modular_data(&self.0).and_then(|a| a.partition_function(genus))
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Modular data",
            "Exact modular transformations",
            &[("Rank", self.0.s().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "BraidedFusionCategory", module = "symrs.algebra")]
struct PyBraidedFusionCategory(BraidedFusionCategory);

#[pymethods]
impl PyBraidedFusionCategory {
    #[staticmethod]
    fn fibonacci(py: Python<'_>) -> PyResult<Self> {
        py.detach(BraidedFusionCategory::fibonacci)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn ising(py: Python<'_>) -> PyResult<Self> {
        py.detach(BraidedFusionCategory::ising)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn semion(py: Python<'_>) -> PyResult<Self> {
        py.detach(BraidedFusionCategory::semion)
            .map(Self)
            .map_err(symrs_error)
    }
    fn verify_pentagon(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.category().verify_pentagon())
            .map_err(symrs_error)
    }
    fn verify_hexagon(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_hexagon()).map_err(symrs_error)
    }
    fn r_symbol(&self, a: usize, b: usize, c: usize) -> Option<PyExpr> {
        self.0
            .r_symbol(RSymbol {
                inputs: [a, b],
                output: c,
            })
            .map(PyExpr::from_expr)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Braided fusion category",
            "Associator and braiding",
            &[("Rank", self.0.category().ring().rank().to_string())],
        )
    }
}
