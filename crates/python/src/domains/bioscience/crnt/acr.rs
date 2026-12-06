//! Structural and saturated-ideal concentration robustness.

use std::collections::BTreeMap;

use pyo3::{exceptions::PyNotImplementedError, prelude::*};
use symrs_crnt::{
    acr as native,
    network::{self, Species},
};

use super::{ReactionNetwork, complex_label, fraction_map, rational_point};
use crate::coerce::{Scalar, fraction};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex, symbol_latex},
};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ShinarFeinbergCandidate>()?;
    module.add_class::<AcrInvariant>()?;
    module.add_class::<PositiveSteadyState>()?;
    module.add_class::<ShinarFeinbergCertificate>()?;
    module.add_class::<AlgebraicAcrResult>()?;
    module.add_function(wrap_pyfunction!(shinar_feinberg_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(certify_shinar_feinberg, module)?)?;
    module.add_function(wrap_pyfunction!(certify_algebraic_acr, module)?)
}

#[pymethods]
impl ReactionNetwork {
    /// List structural deficiency-one ACR candidates, without asserting existence.
    fn shinar_feinberg_candidates(&self, py: Python<'_>) -> PyResult<Vec<ShinarFeinbergCandidate>> {
        shinar_feinberg_candidates(py, self)
    }

    /// Certify structural ACR at a supplied exact positive steady state.
    fn certify_shinar_feinberg(
        &self,
        py: Python<'_>,
        species: &str,
        point: BTreeMap<String, Scalar>,
    ) -> PyResult<Option<ShinarFeinbergCertificate>> {
        certify_shinar_feinberg(py, self, species, point)
    }

    /// Analyze saturated-ideal ACR with an optional exact positive steady state.
    #[pyo3(signature = (species, point=None))]
    fn certify_algebraic_acr(
        &self,
        py: Python<'_>,
        species: &str,
        point: Option<BTreeMap<String, Scalar>>,
    ) -> PyResult<AlgebraicAcrResult> {
        certify_algebraic_acr(py, self, species, point)
    }
}

/// List structural deficiency-one ACR candidates, without asserting existence.
#[pyfunction]
fn shinar_feinberg_candidates(
    py: Python<'_>,
    network: &ReactionNetwork,
) -> PyResult<Vec<ShinarFeinbergCandidate>> {
    py.detach(|| {
        native::shinar_feinberg_candidates(network.as_native(), native::AcrLimits::default())
            .map(|candidates| {
                candidates
                    .into_iter()
                    .map(|candidate| ShinarFeinbergCandidate::new(network.as_native(), candidate))
                    .collect()
            })
            .map_err(symrs_error)
    })
}

/// Certify structural ACR at a supplied exact positive steady state.
#[pyfunction]
fn certify_shinar_feinberg(
    py: Python<'_>,
    network: &ReactionNetwork,
    species: &str,
    point: BTreeMap<String, Scalar>,
) -> PyResult<Option<ShinarFeinbergCertificate>> {
    py.detach(|| {
        native::certify_shinar_feinberg(
            network.as_native(),
            &Species::new(species).map_err(symrs_error)?,
            &rational_point(point)?,
            native::AcrLimits::default(),
        )
        .map(|certificate| {
            certificate.map(|inner| ShinarFeinbergCertificate {
                labels: candidate_labels(network.as_native(), inner.candidate()),
                inner,
            })
        })
        .map_err(symrs_error)
    })
}

/// Analyze saturated-ideal ACR with an optional exact positive steady state.
#[pyfunction(signature = (network, species, point=None))]
fn certify_algebraic_acr(
    py: Python<'_>,
    network: &ReactionNetwork,
    species: &str,
    point: Option<BTreeMap<String, Scalar>>,
) -> PyResult<AlgebraicAcrResult> {
    py.detach(|| {
        let point = point.map(rational_point).transpose()?;
        let result = native::certify_algebraic_acr(
            network.as_native(),
            &Species::new(species).map_err(symrs_error)?,
            point.as_ref(),
            native::AcrLimits::default(),
        )
        .map_err(symrs_error)?;
        AlgebraicAcrResult::try_from(result)
    })
}

/// A deficiency-one nonterminal complex pair differing by a single species copy.
#[pyclass(frozen, module = "symrs.crnt")]
struct ShinarFeinbergCandidate {
    inner: native::ShinarFeinbergCandidate,
    labels: [String; 2],
}

impl ShinarFeinbergCandidate {
    fn new(network: &network::ReactionNetwork, inner: native::ShinarFeinbergCandidate) -> Self {
        let labels = candidate_labels(network, &inner);
        Self { inner, labels }
    }
}

#[pymethods]
impl ShinarFeinbergCandidate {
    #[getter]
    fn species(&self) -> &str {
        self.inner.species().symbol().name()
    }

    #[getter]
    fn complex_indices(&self) -> (usize, usize) {
        let [lower, higher] = self.inner.complex_indices();
        (lower, higher)
    }

    #[getter]
    fn complexes(&self) -> (&str, &str) {
        let [lower, higher] = &self.labels;
        (lower, higher)
    }

    fn _repr_html_(&self) -> String {
        let (lower, higher) = self.complexes();
        html::card(
            "Shinar–Feinberg candidate",
            "Structural hypotheses only",
            &[
                ("Species", self.species().to_owned()),
                ("Nonterminal complexes", format!("{lower}, {higher}")),
            ],
        )
    }
}

/// A rate-dependent concentration invariant valid on the nonzero guard.
#[pyclass(frozen, module = "symrs.crnt")]
struct AcrInvariant(native::AcrInvariant);

#[pymethods]
impl AcrInvariant {
    #[getter]
    fn species(&self) -> &str {
        self.0.species().symbol().name()
    }

    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .value()
                .to_expr()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn guard(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.guard().to_expr()))
    }

    /// Evaluate the exact rate formula, returning None when the guard vanishes.
    fn evaluate(
        &self,
        py: Python<'_>,
        rates: BTreeMap<String, Scalar>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let value = py.detach(|| {
            let rates = rational_point(rates)?.into_iter().collect();
            self.0.evaluate(&rates).map_err(symrs_error)
        })?;
        value.as_ref().map(|value| fraction(py, value)).transpose()
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| invariant_latex(&self.0))
    }
}

/// Exact positive mass-action equilibrium and its rate assignment.
#[pyclass(frozen, module = "symrs.crnt")]
struct PositiveSteadyState(native::PositiveSteadyState);

#[pymethods]
impl PositiveSteadyState {
    #[getter]
    fn point(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<PyAny>>> {
        fraction_map(py, self.0.point())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let sorted: BTreeMap<_, _> = self.0.point().iter().collect();
            let rows = sorted
                .into_iter()
                .map(|(name, value)| vec![name.name().to_owned(), value.to_string()])
                .collect::<Vec<_>>();
            let card = html::card("Positive steady state", "Exact rational witness", &[]);
            format!("{card}{}", html::table(&["Coordinate", "Value"], &rows))
        })
    }
}

/// A Shinar–Feinberg structural invariant and verified nonvacuity witness.
#[pyclass(frozen, module = "symrs.crnt")]
struct ShinarFeinbergCertificate {
    inner: native::ShinarFeinbergCertificate,
    labels: [String; 2],
}

#[pymethods]
impl ShinarFeinbergCertificate {
    #[getter]
    fn candidate(&self) -> ShinarFeinbergCandidate {
        ShinarFeinbergCandidate {
            inner: self.inner.candidate().clone(),
            labels: self.labels.clone(),
        }
    }

    #[getter]
    fn invariant(&self) -> AcrInvariant {
        AcrInvariant(self.inner.invariant().clone())
    }

    #[getter]
    fn witness(&self) -> PositiveSteadyState {
        PositiveSteadyState(self.inner.witness().clone())
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            Ok(html::card(
                "Shinar–Feinberg certificate",
                "Verified positive steady state",
                &[("Invariant", invariant_latex(self.inner.invariant())?)],
            ))
        })
    }
}

/// Outcome of an exact saturated-ideal ACR analysis.
#[pyclass(frozen, module = "symrs.crnt")]
struct AlgebraicAcrResult {
    status: &'static str,
    invariant: Option<native::AcrInvariant>,
    witness: Option<native::PositiveSteadyState>,
}

#[pymethods]
impl AlgebraicAcrResult {
    #[getter]
    fn status(&self) -> &'static str {
        self.status
    }

    #[getter]
    fn invariant(&self) -> Option<AcrInvariant> {
        self.invariant.clone().map(AcrInvariant)
    }

    #[getter]
    fn witness(&self) -> Option<PositiveSteadyState> {
        self.witness.clone().map(PositiveSteadyState)
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let mut rows = vec![("Status", self.status.to_owned())];
            if let Some(invariant) = &self.invariant {
                rows.push(("Invariant", invariant_latex(invariant)?));
            }
            Ok(html::card(
                "Algebraic ACR",
                "Saturated steady-state ideal",
                &rows,
            ))
        })
    }
}

impl TryFrom<native::AlgebraicAcrOutcome> for AlgebraicAcrResult {
    type Error = PyErr;

    fn try_from(outcome: native::AlgebraicAcrOutcome) -> PyResult<Self> {
        use native::AlgebraicAcrOutcome::*;
        let (status, invariant, witness) = match outcome {
            EmptyTorus => ("empty_torus", None, None),
            NoLinearInvariant => ("no_linear_invariant", None, None),
            Conditional(invariant) => ("conditional", Some(invariant), None),
            ExceptionalWitness { invariant, witness } => {
                ("exceptional_witness", Some(invariant), Some(witness))
            }
            Certified(certificate) => (
                "certified",
                Some(certificate.invariant().clone()),
                Some(certificate.witness().clone()),
            ),
            _ => {
                return Err(PyNotImplementedError::new_err(
                    "unrecognized algebraic ACR outcome",
                ));
            }
        };
        Ok(Self {
            status,
            invariant,
            witness,
        })
    }
}

fn candidate_labels(
    network: &network::ReactionNetwork,
    candidate: &native::ShinarFeinbergCandidate,
) -> [String; 2] {
    candidate.complex_indices().map(|index| {
        complex_label(
            network,
            network.complex(index).expect("index from ACR candidate"),
        )
    })
}

fn invariant_latex(invariant: &native::AcrInvariant) -> PyResult<String> {
    let value = invariant.value().to_expr().map_err(symrs_error)?;
    Ok(inline_math(&format!(
        r"{} = {},\quad {} \ne 0",
        symbol_latex(invariant.species().symbol().name()),
        latex(&value),
        latex(&invariant.guard().to_expr()),
    )))
}
