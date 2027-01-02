//! Exact linear equivariance to a simultaneous permutation of tensor indices.

use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs_ml::equivariance::permutation::{
    PartitionTensor, PermutationBasis, SetPartition, bell_number as exact_bell_number,
};

use crate::coerce::{fractions, rationals};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySetPartition>()?;
    module.add_class::<PyPermutationBasis>()?;
    module.add_class::<PyPartitionTensor>()?;
    module.add_function(wrap_pyfunction!(bell_number, module)?)
}

/// A set partition in restricted-growth notation, numbering blocks from zero.
#[pyclass(frozen, eq, name = "SetPartition", module = "symrs.ml.equivariance")]
#[derive(PartialEq, Eq)]
struct PySetPartition(SetPartition);

#[pymethods]
impl PySetPartition {
    #[new]
    fn new(labels: Vec<usize>) -> PyResult<Self> {
        SetPartition::new(labels).map(Self).map_err(symrs_error)
    }

    #[getter]
    fn labels(&self) -> Vec<usize> {
        self.0.labels().to_vec()
    }
}

/// Equality-orbit basis of equivariant maps with no feature channels or bias.
#[pyclass(
    frozen,
    eq,
    name = "PermutationBasis",
    module = "symrs.ml.equivariance"
)]
#[derive(PartialEq, Eq)]
struct PyPermutationBasis(PermutationBasis);

#[pymethods]
impl PyPermutationBasis {
    #[new]
    fn new(nodes: usize, input_rank: usize, output_rank: usize) -> PyResult<Self> {
        PermutationBasis::new(nodes, input_rank, output_rank)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self, py: Python<'_>) -> BigUint {
        py.detach(|| self.0.dimension())
    }

    /// Iterate over the basis in lexicographic restricted-growth label order.
    fn tensors(&self) -> PyPartitionTensors {
        PyPartitionTensors(Box::new(self.0.tensors()))
    }

    /// Construct a specific orbit tensor, with labels ordered output then input.
    fn tensor(&self, partition: &PySetPartition) -> PyResult<PyPartitionTensor> {
        self.0
            .tensor(partition.0.clone())
            .map(PyPartitionTensor)
            .map_err(symrs_error)
    }
}

/// The indicator tensor of one joint permutation orbit.
#[pyclass(frozen, eq, name = "PartitionTensor", module = "symrs.ml.equivariance")]
#[derive(PartialEq, Eq)]
struct PyPartitionTensor(PartitionTensor);

#[pymethods]
impl PyPartitionTensor {
    #[getter]
    fn partition(&self) -> PySetPartition {
        PySetPartition(self.0.partition().clone())
    }

    fn contains(&self, output: Vec<usize>, input: Vec<usize>) -> PyResult<bool> {
        self.0.contains(&output, &input).map_err(symrs_error)
    }

    /// Apply to a flat rational tensor in lexicographic index order.
    fn apply(&self, py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let input = rationals(input)?;
        let output = py.detach(|| self.0.apply(&input)).map_err(symrs_error)?;
        fractions(py, &output)
    }
}

#[pyfunction]
fn bell_number(py: Python<'_>, order: usize) -> BigUint {
    py.detach(|| exact_bell_number(order))
}

#[pyclass(name = "_PartitionTensors", module = "symrs.ml.equivariance")]
struct PyPartitionTensors(Box<dyn Iterator<Item = PartitionTensor> + Send + Sync>);

#[pymethods]
impl PyPartitionTensors {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> Option<PyPartitionTensor> {
        py.detach(|| self.0.next()).map(PyPartitionTensor)
    }
}
