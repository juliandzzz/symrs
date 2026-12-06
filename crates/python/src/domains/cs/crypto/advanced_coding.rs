//! List decoding, code constructions, and MacWilliams duality.

use num_bigint::BigUint;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, PrimeField};
use symrs_crypto::coding::advanced as code;

use super::coding::{PyLinearCode, PyReedSolomonCode};
use super::extension::{PyExtFieldElem, PyFiniteExtField};
use crate::coerce::rational;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CyclicCode>()?;
    module.add_class::<ReedMullerCode>()?;
    module.add_class::<TannerCode>()?;
    module.add_class::<WeightEnumerator>()?;
    module.add_function(wrap_pyfunction!(sudan_list_decode, module)?)?;
    module.add_function(wrap_pyfunction!(guruswami_sudan_list_decode, module)?)?;
    module.add_function(wrap_pyfunction!(johnson_radius, module)?)?;
    Ok(())
}

type Candidate = (Vec<u64>, Vec<u64>, usize);

#[pyclass(frozen, module = "symrs.crypto")]
struct CyclicCode(code::CyclicCode);

#[pymethods]
impl CyclicCode {
    #[new]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        length: usize,
        generator: Vec<u64>,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        let generator =
            FiniteFieldPolynomial::from_coefficients(field, &generator).map_err(symrs_error)?;
        py.detach(|| code::CyclicCode::new(length, generator))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn bch(
        py: Python<'_>,
        extension: &PyFiniteExtField,
        root: &PyExtFieldElem,
        length: usize,
        distance: usize,
    ) -> PyResult<Self> {
        py.detach(|| code::CyclicCode::narrow_sense_bch(&extension.0, &root.0, length, distance))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn linear_code(&self) -> PyLinearCode {
        PyLinearCode(self.0.linear_code().clone())
    }
    #[getter]
    fn generator(&self) -> Vec<u64> {
        self.0.generator().coefficients().to_vec()
    }
    #[getter]
    fn parity_check(&self) -> Vec<u64> {
        self.0.parity_check().coefficients().to_vec()
    }
    #[getter]
    fn designed_distance(&self) -> Option<usize> {
        self.0.designed_distance()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Cyclic code",
            "An ideal in the polynomial quotient ring",
            &[
                ("Length", self.0.linear_code().length().to_string()),
                (
                    "Generator coefficients",
                    format!("{:?}", self.0.generator().coefficients()),
                ),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct ReedMullerCode(code::ReedMullerCode);

#[pymethods]
impl ReedMullerCode {
    #[new]
    fn new(py: Python<'_>, order: u32, variables: u32) -> PyResult<Self> {
        py.detach(|| code::ReedMullerCode::new(order, variables))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn linear_code(&self) -> PyLinearCode {
        PyLinearCode(self.0.linear_code().clone())
    }
    #[getter]
    fn minimum_distance(&self) -> usize {
        self.0.minimum_distance()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Reed–Muller code",
            "Binary evaluations of bounded-degree Boolean polynomials",
            &[
                ("Minimum distance", self.0.minimum_distance().to_string()),
                ("Length", self.0.linear_code().length().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct TannerCode(code::TannerCode);

#[pymethods]
impl TannerCode {
    #[new]
    fn new(
        py: Python<'_>,
        vertices_per_side: usize,
        edges: Vec<(usize, usize)>,
        local: &PyLinearCode,
    ) -> PyResult<Self> {
        py.detach(|| code::TannerCode::new(vertices_per_side, &edges, &local.0))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn linear_code(&self) -> PyLinearCode {
        PyLinearCode(self.0.linear_code().clone())
    }
    fn mixing_distance_bound(
        &self,
        py: Python<'_>,
        local_distance: usize,
        second_singular_value: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let bound = rational(second_singular_value)?;
        py.detach(|| self.0.mixing_distance_bound(local_distance, &bound))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Tanner code",
            "Local check code at each bipartite graph vertex",
            &[
                ("Length", self.0.linear_code().length().to_string()),
                ("Dimension", self.0.linear_code().dimension().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.crypto")]
struct WeightEnumerator(code::WeightEnumerator);

#[pymethods]
impl WeightEnumerator {
    #[new]
    fn new(py: Python<'_>, linear_code: &PyLinearCode, max_codewords: u64) -> PyResult<Self> {
        py.detach(|| code::WeightEnumerator::from_code(&linear_code.0, max_codewords))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn coefficients(&self) -> Vec<BigUint> {
        self.0.coefficients().to_vec()
    }
    fn macwilliams_dual(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.macwilliams_dual()))
    }
    fn verifies_duality(&self, py: Python<'_>, dual: &Self) -> bool {
        py.detach(|| self.0.verifies_duality(&dual.0))
    }
    fn _repr_latex_(&self) -> String {
        let n = self.0.coefficients().len().saturating_sub(1);
        let terms = self
            .0
            .coefficients()
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(i, c)| format!("{c} x^{{{}}}y^{{{i}}}", n - i))
            .collect::<Vec<_>>();
        inline_math(&terms.join(" + "))
    }
}

#[pyfunction]
fn sudan_list_decode(
    py: Python<'_>,
    reed_solomon: &PyReedSolomonCode,
    received: Vec<u64>,
    radius: usize,
) -> PyResult<Vec<Candidate>> {
    py.detach(|| {
        code::sudan_list_decode(
            &reed_solomon.0,
            &received,
            radius,
            code::ListDecodingLimits::default(),
        )
    })
    .map(|results| {
        results
            .into_iter()
            .map(|c| (c.coefficients, c.codeword, c.distance))
            .collect()
    })
    .map_err(symrs_error)
}

#[pyfunction]
fn guruswami_sudan_list_decode(
    py: Python<'_>,
    reed_solomon: &PyReedSolomonCode,
    received: Vec<u64>,
    radius: usize,
) -> PyResult<Vec<Candidate>> {
    py.detach(|| {
        code::guruswami_sudan_list_decode(
            &reed_solomon.0,
            &received,
            radius,
            code::ListDecodingLimits::default(),
        )
    })
    .map(|results| {
        results
            .into_iter()
            .map(|c| (c.coefficients, c.codeword, c.distance))
            .collect()
    })
    .map_err(symrs_error)
}

#[pyfunction]
fn johnson_radius(reed_solomon: &PyReedSolomonCode) -> usize {
    code::johnson_radius(&reed_solomon.0)
}
