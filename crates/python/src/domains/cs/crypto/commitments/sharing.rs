//! Exact threshold and matrix sharing with one-use Beaver triples.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::zk::commitments;

use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LinearSecretSharing>()?;
    module.add_class::<Shamir>()?;
    module.add_class::<BeaverTriple>()?;
    Ok(())
}

type Share = (u64, u64);

#[pyclass(frozen, module = "symrs.crypto")]
struct LinearSecretSharing(commitments::LinearSecretSharing);

#[pymethods]
impl LinearSecretSharing {
    #[new]
    fn new(py: Python<'_>, characteristic: u64, rows: Vec<Vec<u64>>) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| commitments::LinearSecretSharing::new(field, rows))
            .map(Self)
            .map_err(symrs_error)
    }
    fn share(&self, py: Python<'_>, secret: u64, masks: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.share(secret, &masks))
            .map_err(symrs_error)
    }
    fn is_private(&self, py: Python<'_>, coalition: Vec<usize>) -> PyResult<bool> {
        py.detach(|| self.0.is_private(&coalition))
            .map_err(symrs_error)
    }
    fn reconstruct(&self, py: Python<'_>, coalition: Vec<(usize, u64)>) -> PyResult<Option<u64>> {
        py.detach(|| self.0.reconstruct(&coalition))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Linear secret sharing",
            "First column scales the secret; remaining columns scale independent masks",
            &[],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct Shamir(commitments::Shamir);

#[pymethods]
impl Shamir {
    #[new]
    fn new(characteristic: u64, threshold: usize, parties: usize) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        commitments::Shamir::new(field, threshold, parties)
            .map(Self)
            .map_err(symrs_error)
    }
    fn share(&self, py: Python<'_>, secret: u64, masks: Vec<u64>) -> PyResult<Vec<Share>> {
        py.detach(|| self.0.share(secret, &masks))
            .map(share_pairs)
            .map_err(symrs_error)
    }
    fn reconstruct(&self, py: Python<'_>, shares: Vec<Share>) -> PyResult<u64> {
        py.detach(|| self.0.reconstruct(&native_shares(shares)))
            .map_err(symrs_error)
    }
    fn verifies_uniform_privacy(&self, py: Python<'_>, points: Vec<u64>) -> PyResult<bool> {
        py.detach(|| self.0.verifies_uniform_privacy(&points))
            .map_err(symrs_error)
    }
    fn beaver_triple(
        &self,
        py: Python<'_>,
        a: u64,
        b: u64,
        masks: [Vec<u64>; 3],
    ) -> PyResult<BeaverTriple> {
        py.detach(|| {
            self.0
                .beaver_triple(a, b, masks.each_ref().map(Vec::as_slice))
        })
        .map(|triple| BeaverTriple(Some(triple)))
        .map_err(symrs_error)
    }
    fn multiply_with_triple(
        &self,
        py: Python<'_>,
        triple: &mut BeaverTriple,
        x: Vec<Share>,
        y: Vec<Share>,
    ) -> PyResult<Vec<Share>> {
        let triple = triple
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("Beaver triple already consumed"))?;
        py.detach(|| {
            self.0
                .multiply_with_triple(triple, &native_shares(x), &native_shares(y))
        })
        .map(share_pairs)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Shamir secret sharing",
            "Threshold sharing at consecutive nonzero field points",
            &[],
        )
    }
}

#[pyclass(module = "symrs.crypto")]
struct BeaverTriple(Option<commitments::BeaverTriple>);

#[pymethods]
impl BeaverTriple {
    #[getter]
    fn consumed(&self) -> bool {
        self.0.is_none()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Beaver triple",
            "One-use dealer preprocessing; share values are not displayed",
            &[("Consumed", self.0.is_none().to_string())],
        )
    }
}

fn native_shares(shares: Vec<Share>) -> Vec<commitments::ShamirShare> {
    shares
        .into_iter()
        .map(|(point, value)| commitments::ShamirShare { point, value })
        .collect()
}

fn share_pairs(shares: Vec<commitments::ShamirShare>) -> Vec<Share> {
    shares
        .into_iter()
        .map(|share| (share.point, share.value))
        .collect()
}
