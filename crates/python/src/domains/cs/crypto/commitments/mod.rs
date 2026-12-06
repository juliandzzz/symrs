//! Reference polynomial commitments, FRI, and AIR composition.

mod sharing;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sha2::{Digest, Sha256};
use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, PrimeField};
use symrs_crypto::zk::commitments;

use super::curve::PyPrimePoint;
use super::table::PyAirCircuit;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KzgSrs>()?;
    module.add_class::<KzgOpening>()?;
    module.add_class::<FriDomain>()?;
    module.add_class::<FriProof>()?;
    module.add_function(wrap_pyfunction!(fri_commit, module)?)?;
    module.add_function(wrap_pyfunction!(fri_prove, module)?)?;
    module.add_function(wrap_pyfunction!(fri_verify, module)?)?;
    module.add_function(wrap_pyfunction!(air_composition_quotient, module)?)?;
    sharing::register(module)
}

#[pyclass(frozen, module = "symrs.crypto")]
struct KzgSrs {
    inner: commitments::KzgSrs,
    field: PrimeField,
}

#[pymethods]
impl KzgSrs {
    #[staticmethod]
    fn setup(
        py: Python<'_>,
        g1: &PyPrimePoint,
        g2: &PyPrimePoint,
        characteristic: u64,
        tau: u64,
        max_degree: usize,
        max_points: usize,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        let inner = py
            .detach(|| commitments::KzgSrs::setup(g1.0, g2.0, field, tau, max_degree, max_points))
            .map_err(symrs_error)?;
        Ok(Self { inner, field })
    }
    fn commit(&self, py: Python<'_>, coefficients: Vec<u64>) -> PyResult<PyPrimePoint> {
        py.detach(|| {
            let polynomial = FiniteFieldPolynomial::from_coefficients(self.field, &coefficients)?;
            self.inner.commit(&polynomial)
        })
        .map(PyPrimePoint)
        .map_err(symrs_error)
    }
    fn open(
        &self,
        py: Python<'_>,
        coefficients: Vec<u64>,
        points: Vec<u64>,
    ) -> PyResult<KzgOpening> {
        py.detach(|| {
            let polynomial = FiniteFieldPolynomial::from_coefficients(self.field, &coefficients)?;
            self.inner.open(&polynomial, &points)
        })
        .map(KzgOpening)
        .map_err(symrs_error)
    }
    fn verify(
        &self,
        py: Python<'_>,
        commitment: &PyPrimePoint,
        points: Vec<u64>,
        opening: &KzgOpening,
    ) -> PyResult<bool> {
        py.detach(|| self.inner.verify(&commitment.0, &points, &opening.0))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "KZG structured reference string",
            "Exact research implementation; not for production secrets",
            &[(
                "Field characteristic",
                self.field.characteristic().to_string(),
            )],
        )
    }
}
#[pyclass(frozen, module = "symrs.crypto")]
struct KzgOpening(commitments::KzgOpening);

#[pymethods]
impl KzgOpening {
    #[new]
    fn new(values: Vec<u64>, proof: &PyPrimePoint) -> Self {
        Self(commitments::KzgOpening {
            values,
            proof: proof.0,
        })
    }
    #[getter]
    fn values(&self) -> Vec<u64> {
        self.0.values.clone()
    }
    #[getter]
    fn proof(&self) -> PyPrimePoint {
        PyPrimePoint(self.0.proof)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "KZG opening",
            "One quotient commitment for one or more points",
            &[("Evaluations", format!("{:?}", self.0.values))],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct FriDomain(commitments::FriDomain);

#[pymethods]
impl FriDomain {
    #[new]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        size: usize,
        offset: u64,
        generator: u64,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| commitments::FriDomain::new(field, size, offset, generator))
            .map(Self)
            .map_err(symrs_error)
    }
    fn points(&self, py: Python<'_>) -> Vec<u64> {
        py.detach(|| self.0.points().collect())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "FRI evaluation domain",
            "Multiplicative coset in generator order",
            &[("Points", self.0.points().len().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct FriProof(commitments::FriProof);

#[pymethods]
impl FriProof {
    #[getter]
    fn round_commitments(&self, py: Python<'_>) -> Vec<Py<PyBytes>> {
        self.0
            .round_commitments()
            .iter()
            .map(|root| PyBytes::new(py, root).unbind())
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "FRI low-degree proof",
            "Merkle commitments and authenticated folding queries",
            &[("Rounds", self.0.round_commitments().len().to_string())],
        )
    }
}

#[pyfunction]
fn fri_commit(py: Python<'_>, domain: &FriDomain, values: Vec<u64>) -> PyResult<Py<PyBytes>> {
    let root = py
        .detach(|| commitments::fri_commit(domain.0, &values, sha256))
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &root).unbind())
}

#[pyfunction]
fn fri_prove(
    py: Python<'_>,
    domain: &FriDomain,
    degree: usize,
    values: Vec<u64>,
    query_count: usize,
) -> PyResult<FriProof> {
    py.detach(|| commitments::fri_prove(domain.0, degree, &values, query_count, sha256))
        .map(FriProof)
        .map_err(symrs_error)
}

#[pyfunction]
fn fri_verify(
    py: Python<'_>,
    domain: &FriDomain,
    degree: usize,
    commitment: &Bound<'_, PyBytes>,
    query_count: usize,
    proof: &FriProof,
) -> PyResult<bool> {
    let root = commitment
        .as_bytes()
        .try_into()
        .map_err(|_| PyValueError::new_err("FRI commitment must be 32 bytes"))?;
    py.detach(|| commitments::fri_verify(domain.0, degree, root, query_count, &proof.0, sha256))
        .map_err(symrs_error)
}

#[pyfunction]
fn air_composition_quotient(
    py: Python<'_>,
    circuit: &PyAirCircuit,
    public: Vec<u64>,
    trace: Vec<u64>,
    domain: &FriDomain,
    alpha: u64,
) -> PyResult<Vec<u64>> {
    py.detach(|| {
        commitments::air_composition_quotient(&circuit.0, &public, &trace, domain.0, alpha)
            .map(|p| p.coefficients().to_vec())
    })
    .map_err(symrs_error)
}

fn sha256(bytes: &[u8]) -> commitments::FriDigest {
    Sha256::digest(bytes).into()
}
