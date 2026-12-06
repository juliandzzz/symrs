//! Exact polynomial identity tests and prime-field sum-check transcripts.

use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_tcs::interactive;

use crate::coerce::{fraction, polynomial};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MultilinearExtension>()?;
    module.add_class::<SumCheckProver>()?;
    module.add_class::<SumCheckTranscript>()?;
    module.add_class::<SumCheckVerifier>()?;
    module.add_function(wrap_pyfunction!(schwartz_zippel_bound, module)?)?;
    module.add_function(wrap_pyfunction!(deterministic_pit, module)?)?;
    Ok(())
}

#[pyclass(frozen, module = "symrs.tcs.interactive")]
struct MultilinearExtension(interactive::MultilinearExtension);

#[pymethods]
impl MultilinearExtension {
    #[new]
    fn new(py: Python<'_>, characteristic: u64, evaluations: Vec<u64>) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| {
            interactive::MultilinearExtension::from_boolean_evaluations(field, evaluations)
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn variables(&self) -> usize {
        self.0.variables()
    }
    fn evaluate(&self, py: Python<'_>, point: Vec<u64>) -> PyResult<u64> {
        py.detach(|| self.0.evaluate(&point)).map_err(symrs_error)
    }
    fn prove(&self, py: Python<'_>, challenges: Vec<u64>) -> PyResult<SumCheckTranscript> {
        py.detach(|| self.0.prove(&challenges))
            .map(SumCheckTranscript)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Multilinear extension",
            "Tensor-product interpolation of Boolean evaluations",
            &[("Variables", self.0.variables().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.interactive")]
struct SumCheckProver(interactive::SumCheckProver);

#[pymethods]
impl SumCheckProver {
    #[new]
    fn new(py: Python<'_>, characteristic: u64, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        let value = polynomial(value)?;
        py.detach(|| interactive::SumCheckProver::from_polynomial(field, &value))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn degree_bounds(&self) -> Vec<u32> {
        self.0.degree_bounds().to_vec()
    }
    fn evaluate(&self, py: Python<'_>, point: Vec<u64>) -> PyResult<u64> {
        py.detach(|| self.0.evaluate(&point)).map_err(symrs_error)
    }
    fn round_polynomial(&self, py: Python<'_>, prefix: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.round_polynomial(&prefix))
            .map_err(symrs_error)
    }
    fn prove(&self, py: Python<'_>, challenges: Vec<u64>) -> PyResult<SumCheckTranscript> {
        py.detach(|| self.0.prove(&challenges))
            .map(SumCheckTranscript)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Sum-check prover",
            "Sparse polynomial over a prime field",
            &[(
                "Individual degrees",
                format!("{:?}", self.0.degree_bounds()),
            )],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.interactive")]
struct SumCheckTranscript(interactive::SumCheckTranscript);

#[pymethods]
impl SumCheckTranscript {
    #[new]
    fn new(initial_sum: u64, rounds: Vec<Vec<u64>>) -> Self {
        Self(interactive::SumCheckTranscript {
            initial_sum,
            rounds,
        })
    }
    #[getter]
    fn initial_sum(&self) -> u64 {
        self.0.initial_sum
    }
    #[getter]
    fn rounds(&self) -> Vec<Vec<u64>> {
        self.0.rounds.clone()
    }
    fn _repr_html_(&self) -> String {
        let rows = self
            .0
            .rounds
            .iter()
            .take(64)
            .enumerate()
            .map(|(i, round)| vec![(i + 1).to_string(), format!("{round:?}")])
            .collect::<Vec<_>>();
        let header = html::card(
            "Sum-check transcript",
            "Univariate round messages in ascending degree order",
            &[
                ("Claim", self.0.initial_sum.to_string()),
                ("Rounds", self.0.rounds.len().to_string()),
            ],
        );
        format!("{header}{}", html::table(&["Round", "Coefficients"], &rows))
    }
}

#[pyclass(frozen, module = "symrs.tcs.interactive")]
struct SumCheckVerifier(interactive::SumCheckVerifier);

#[pymethods]
impl SumCheckVerifier {
    #[new]
    fn new(characteristic: u64, degree_bounds: Vec<u32>) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        Ok(Self(interactive::SumCheckVerifier::new(
            field,
            degree_bounds,
        )))
    }
    fn soundness_error(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.soundness_error())
    }
    fn verify(
        &self,
        py: Python<'_>,
        claim: u64,
        challenges: Vec<u64>,
        transcript: &SumCheckTranscript,
        oracle_value: u64,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify(claim, &challenges, &transcript.0, |_| Ok(oracle_value))
        })
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Sum-check verifier",
            "Transcript replay with a trusted final oracle evaluation",
            &[("Soundness bound", self.0.soundness_error().to_string())],
        )
    }
}

#[pyfunction]
fn schwartz_zippel_bound(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    sample_size: u64,
) -> PyResult<(u64, Py<PyAny>)> {
    let value = polynomial(value)?;
    let bound = py
        .detach(|| interactive::schwartz_zippel_bound(&value, sample_size))
        .map_err(symrs_error)?;
    Ok((bound.total_degree, fraction(py, &bound.error_bound)?))
}

#[pyfunction]
fn deterministic_pit(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    max_evaluations: usize,
) -> PyResult<bool> {
    let value = polynomial(value)?;
    let result = py
        .detach(|| interactive::deterministic_pit(&value, max_evaluations))
        .map_err(symrs_error)?;
    Ok(matches!(result, interactive::PitResult::NoCounterexample))
}
