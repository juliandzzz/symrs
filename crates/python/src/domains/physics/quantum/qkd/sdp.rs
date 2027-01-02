//! Dense SDP witnesses and numerical Bell functional bounds.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_quantum::qkd::{npa, sdp};

use super::NpaMatrix;
use crate::support::symrs_error;

type NpaTerms<Party> = Vec<(Vec<(Party, usize)>, f64)>;
type NpaObservations = Vec<(NpaTerms<String>, f64)>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SdpProblem>()?;
    module.add_class::<SdpSolution>()?;
    module.add_class::<SdpaSolution>()?;
    module.add_function(wrap_pyfunction!(solve_npa_bound, module)?)?;
    module.add_function(wrap_pyfunction!(solve_npa_bound_with_constraints, module)?)?;
    module.add_function(wrap_pyfunction!(npa_to_sdpa_sparse, module)?)?;
    module.add_function(wrap_pyfunction!(parse_sdpa_solution, module)?)?;
    module.add_function(wrap_pyfunction!(tilted_chsh_terms, module)?)?;
    module.add_function(wrap_pyfunction!(i3322_terms, module)?)
}

/// Minimize the Frobenius inner product with a real symmetric objective over PSD matrices.
/// The objective and each (matrix, target) equality use flat row-major coefficients.
#[pyclass(frozen, module = "symrs.quantum")]
struct SdpProblem(sdp::SdpProblem);

#[pymethods]
impl SdpProblem {
    #[new]
    fn new(
        py: Python<'_>,
        dimension: usize,
        objective: Vec<f64>,
        constraints: Vec<(Vec<f64>, f64)>,
    ) -> PyResult<Self> {
        py.detach(|| sdp::SdpProblem::new(dimension, &objective, &constraints))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Export the problem in sparse SDPA (.dat-s) format.
    fn to_sdpa_sparse(&self, py: Python<'_>) -> String {
        py.detach(|| self.0.to_sdpa_sparse())
    }

    /// Parse a sparse SDPA (.dat-s) problem.
    #[staticmethod]
    fn from_sdpa_sparse(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| sdp::SdpProblem::from_sdpa_sparse(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Solve for primal and dual witnesses. Does not certify infeasibility or unboundedness.
    #[pyo3(signature = (tolerance=1e-8, max_iterations=200))]
    fn solve(
        &self,
        py: Python<'_>,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<SdpSolution> {
        py.detach(|| {
            self.0.solve(sdp::SdpOptions {
                tolerance,
                max_iterations,
            })
        })
        .map(SdpSolution)
        .map_err(symrs_error)
    }
}

/// Numerical SDP primal and dual witnesses. Primal and slack matrices are flat row-major lists.
#[pyclass(frozen, module = "symrs.quantum")]
struct SdpSolution(sdp::SdpSolution);

#[pymethods]
impl SdpSolution {
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension
    }

    #[getter]
    fn primal(&self) -> Vec<f64> {
        self.0.primal.clone()
    }

    #[getter]
    fn dual(&self) -> Vec<f64> {
        self.0.dual.clone()
    }

    #[getter]
    fn slack(&self) -> Vec<f64> {
        self.0.slack.clone()
    }

    #[getter]
    fn primal_objective(&self) -> f64 {
        self.0.primal_objective
    }

    #[getter]
    fn dual_objective(&self) -> f64 {
        self.0.dual_objective
    }

    #[getter]
    fn duality_gap(&self) -> f64 {
        self.0.duality_gap
    }

    #[getter]
    fn primal_residual(&self) -> f64 {
        self.0.primal_residual
    }

    #[getter]
    fn dual_residual(&self) -> f64 {
        self.0.dual_residual
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations
    }
}

/// Witnesses and feasibility errors printed in an optimal SDPA report.
/// Primal and slack matrices are flat row-major lists.
#[pyclass(frozen, get_all, module = "symrs.quantum")]
struct SdpaSolution {
    dimension: usize,
    primal: Vec<f64>,
    dual: Vec<f64>,
    slack: Vec<f64>,
    primal_objective: f64,
    dual_objective: f64,
    duality_gap: f64,
    primal_feasibility_error: f64,
    dual_feasibility_error: f64,
    iterations: usize,
}

impl From<sdp::SdpaSolution> for SdpaSolution {
    fn from(solution: sdp::SdpaSolution) -> Self {
        Self {
            dimension: solution.dimension,
            primal: solution.primal,
            dual: solution.dual,
            slack: solution.slack,
            primal_objective: solution.primal_objective,
            dual_objective: solution.dual_objective,
            duality_gap: solution.duality_gap,
            primal_feasibility_error: solution.primal_feasibility_error,
            dual_feasibility_error: solution.dual_feasibility_error,
            iterations: solution.iterations,
        }
    }
}

/// Maximize a real Bell functional on an NPA relaxation.
/// Each word is a sequence of ("A" or "B", zero-based setting) pairs.
/// The negative dual objective estimates the upper bound; it is not exact.
#[pyfunction]
#[pyo3(signature = (moments, terms, tolerance=1e-8, max_iterations=200))]
fn solve_npa_bound(
    py: Python<'_>,
    moments: &NpaMatrix,
    terms: NpaTerms<String>,
    tolerance: f64,
    max_iterations: usize,
) -> PyResult<SdpSolution> {
    py.detach(|| {
        let terms = parse_terms(terms)?;
        let options = sdp::SdpOptions {
            tolerance,
            max_iterations,
        };
        sdp::solve_npa_bound(&moments.0, &terms, options)
            .map(SdpSolution)
            .map_err(symrs_error)
    })
}

/// Maximize a real Bell functional subject to independent observations (terms, target).
/// As in solve_npa_bound, negate the dual objective for the approximate upper bound.
#[pyfunction]
#[pyo3(signature = (moments, terms, observations, tolerance=1e-8, max_iterations=200))]
fn solve_npa_bound_with_constraints(
    py: Python<'_>,
    moments: &NpaMatrix,
    terms: NpaTerms<String>,
    observations: NpaObservations,
    tolerance: f64,
    max_iterations: usize,
) -> PyResult<SdpSolution> {
    py.detach(|| {
        let terms = parse_terms(terms)?;
        let observations = parse_constraints(observations)?;
        let options = sdp::SdpOptions {
            tolerance,
            max_iterations,
        };
        sdp::solve_npa_bound_with_constraints(&moments.0, &terms, &observations, options)
            .map(SdpSolution)
            .map_err(symrs_error)
    })
}

/// Export an NPA Bell maximization problem in SDPA sparse format.
#[pyfunction]
#[pyo3(signature = (moments, terms, constraints=Vec::new()))]
fn npa_to_sdpa_sparse(
    py: Python<'_>,
    moments: &NpaMatrix,
    terms: NpaTerms<String>,
    constraints: NpaObservations,
) -> PyResult<String> {
    py.detach(|| {
        let terms = parse_terms(terms)?;
        let constraints = parse_constraints(constraints)?;
        sdp::npa_to_sdpa_sparse(&moments.0, &terms, &constraints).map_err(symrs_error)
    })
}

/// Read the primal and dual witnesses from an SDPA solver report.
#[pyfunction]
fn parse_sdpa_solution(py: Python<'_>, text: &str) -> PyResult<SdpaSolution> {
    py.detach(|| sdp::parse_sdpa_solution(text))
        .map(SdpaSolution::from)
        .map_err(symrs_error)
}

/// Return the weighted moment words of tilt * <A0> + CHSH.
#[pyfunction]
fn tilted_chsh_terms(tilt: f64) -> NpaTerms<&'static str> {
    export_terms(npa::tilted_chsh_terms(tilt))
}

/// Return the weighted moment words of I3322, including its constant (empty word) term.
#[pyfunction]
fn i3322_terms() -> NpaTerms<&'static str> {
    export_terms(npa::i3322_terms())
}

fn parse_constraints(constraints: NpaObservations) -> PyResult<Vec<sdp::NpaConstraint>> {
    constraints
        .into_iter()
        .map(|(terms, value)| {
            Ok(sdp::NpaConstraint {
                terms: parse_terms(terms)?,
                value,
            })
        })
        .collect()
}

fn parse_terms(terms: NpaTerms<String>) -> PyResult<Vec<(npa::NpaWord, f64)>> {
    terms
        .into_iter()
        .map(|(word, weight)| {
            let letters = word
                .into_iter()
                .map(|(party, setting)| match party.as_str() {
                    "A" => Ok(npa::Observable::Alice(setting)),
                    "B" => Ok(npa::Observable::Bob(setting)),
                    _ => Err(PyValueError::new_err("observable party must be A or B")),
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok((npa::NpaWord::new(&letters).map_err(symrs_error)?, weight))
        })
        .collect()
}

fn export_terms(terms: impl IntoIterator<Item = (npa::NpaWord, f64)>) -> NpaTerms<&'static str> {
    terms
        .into_iter()
        .map(|(word, weight)| {
            let letters = word
                .observables()
                .map(|observable| match observable {
                    npa::Observable::Alice(setting) => ("A", setting),
                    npa::Observable::Bob(setting) => ("B", setting),
                })
                .collect();
            (letters, weight)
        })
        .collect()
}
