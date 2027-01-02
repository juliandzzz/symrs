//! Exact AMO many-body equations and dense tensor contraction kernels.

mod contraction;
mod sequant;

use std::fmt::Write;
use std::sync::Arc;

use num_traits::{One, Signed, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_amo_optics::amo::manybody::{
    self as native, DerivationLimits, Orbital, Reference, TensorEquation as NativeEquation,
    TensorFactor, TensorInput, TensorTerm,
};

use self::contraction::{ContractionPlan, ContractionTree, limits};
use crate::coerce::{fraction, rational};
use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    sequant::register(module)?;
    module.add_class::<TensorEquation>()?;
    module.add_class::<CcsdEquations>()?;
    module.add_class::<EomCcsdBlocks>()?;
    module.add_class::<CcsdIntermediates>()?;
    module.add_class::<ContractionPlan>()?;
    module.add_class::<ContractionTree>()?;
    module.add_function(wrap_pyfunction!(mp2_inverse_gap, module)?)?;
    module.add_function(wrap_pyfunction!(mp2_correlation_energy, module)?)?;
    module.add_function(wrap_pyfunction!(derive_ccsd, module)?)?;
    module.add_function(wrap_pyfunction!(derive_eom_ccsd, module)?)?;
    module.add_function(wrap_pyfunction!(ccsd_intermediates, module)?)
}

/// Return one exact diagonal MP2 inverse gap in particle-first slot order.
#[pyfunction]
fn mp2_inverse_gap(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    i: &Bound<'_, PyAny>,
    j: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let [a, b, i, j] = [rational(a)?, rational(b)?, rational(i)?, rational(j)?];
    let gap = native::mp2_inverse_gap([&a, &b, &i, &j]).map_err(symrs_error)?;
    fraction(py, &gap)
}

/// Derive the canonical-orbital MP2 correlation energy as an exact scalar equation.
#[pyfunction]
#[pyo3(signature = (reference="spin_orbital"))]
fn mp2_correlation_energy(py: Python<'_>, reference: &str) -> PyResult<TensorEquation> {
    let reference = parse_reference(reference)?;
    py.detach(|| native::mp2_correlation_energy(reference, DerivationLimits::default()))
        .map(TensorEquation::from)
        .map_err(symrs_error)
}

/// Derive the CCSD correlation energy and projected singles and doubles residuals.
#[pyfunction]
#[pyo3(signature = (reference="spin_orbital"))]
fn derive_ccsd(py: Python<'_>, reference: &str) -> PyResult<CcsdEquations> {
    let reference = parse_reference(reference)?;
    let equations = py
        .detach(|| native::derive_ccsd(reference, DerivationLimits::default()))
        .map_err(symrs_error)?;
    Ok(CcsdEquations {
        energy: equations.energy.into(),
        singles: equations.singles.into(),
        doubles: equations.doubles.into(),
    })
}

/// Derive normal-ordered EOM-EE-CCSD tensor blocks, not determinant matrix elements.
#[pyfunction]
#[pyo3(signature = (reference="spin_orbital"))]
fn derive_eom_ccsd(py: Python<'_>, reference: &str) -> PyResult<EomCcsdBlocks> {
    let reference = parse_reference(reference)?;
    let blocks = py
        .detach(|| native::derive_eom_ccsd(reference, DerivationLimits::default()))
        .map_err(symrs_error)?;
    Ok(EomCcsdBlocks {
        oo: blocks.oo.into(),
        vv: blocks.vv.into(),
        ov: blocks.ov.into(),
        ovov: blocks.ovov.into(),
        ovov_parallel: blocks.ovov_parallel.map(TensorEquation::from),
    })
}

/// Return the exact spin-orbital CCSD intermediates.
#[pyfunction]
fn ccsd_intermediates() -> CcsdIntermediates {
    let intermediates = native::ccsd_intermediates();
    CcsdIntermediates {
        tau: intermediates.tau.into(),
        f_ae: intermediates.f_ae.into(),
        f_mi: intermediates.f_mi.into(),
        w_mnij: intermediates.w_mnij.into(),
    }
}

/// Exact Einstein contractions. Axis IDs start with output axes, then term-local summed axes.
#[pyclass(frozen, module = "symrs.amo_optics.manybody")]
#[derive(Clone)]
struct TensorEquation(Arc<NativeEquation>);

#[pymethods]
impl TensorEquation {
    #[new]
    fn new(output_spaces: Vec<String>, terms: Vec<InputTerm<'_>>) -> PyResult<Self> {
        Ok(NativeEquation {
            output_spaces: parse_spaces(output_spaces)?,
            terms: terms.into_iter().map(parse_term).collect::<PyResult<_>>()?,
        }
        .into())
    }

    #[getter]
    fn output_spaces(&self) -> Vec<&'static str> {
        self.0
            .output_spaces
            .iter()
            .copied()
            .map(space_name)
            .collect()
    }

    /// Each term is (Fraction, dummy spaces, [(tensor name, axis IDs), ...]).
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<OutputTerm>> {
        self.0
            .terms
            .iter()
            .map(|term| output_term(py, term))
            .collect()
    }

    /// Return the exact nondominated contraction schedules, grouped by term.
    #[pyo3(signature = (*, max_factors=None, max_axes=None, max_candidates=None))]
    fn plan_contractions(
        &self,
        py: Python<'_>,
        max_factors: Option<usize>,
        max_axes: Option<usize>,
        max_candidates: Option<usize>,
    ) -> PyResult<Vec<Vec<ContractionPlan>>> {
        py.detach(|| {
            ContractionPlan::for_equation(&self.0, limits(max_factors, max_axes, max_candidates))
        })
        .map_err(symrs_error)
    }

    /// Generate a C99 binary64 kernel with caller-owned row-major buffers and scratch.
    #[pyo3(signature = (name, *, max_factors=None, max_axes=None, max_candidates=None))]
    fn generate_c99_kernel(
        &self,
        py: Python<'_>,
        name: &str,
        max_factors: Option<usize>,
        max_axes: Option<usize>,
        max_candidates: Option<usize>,
    ) -> PyResult<String> {
        py.detach(|| {
            native::generate_c99_kernel(
                &self.0,
                name,
                limits(max_factors, max_axes, max_candidates),
            )
        })
        .map_err(symrs_error)
    }

    /// Generate a safe Rust binary64 kernel with caller-owned row-major slices and scratch.
    #[pyo3(signature = (name, *, max_factors=None, max_axes=None, max_candidates=None))]
    fn generate_rust_kernel(
        &self,
        py: Python<'_>,
        name: &str,
        max_factors: Option<usize>,
        max_axes: Option<usize>,
        max_candidates: Option<usize>,
    ) -> PyResult<String> {
        py.detach(|| {
            native::generate_rust_kernel(
                &self.0,
                name,
                limits(max_factors, max_axes, max_candidates),
            )
        })
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| equation_latex(&self.0))
    }

    fn __repr__(&self) -> String {
        format!(
            "TensorEquation(rank={}, terms={})",
            self.0.output_spaces.len(),
            self.0.terms.len()
        )
    }
}

impl From<NativeEquation> for TensorEquation {
    fn from(equation: NativeEquation) -> Self {
        Self(Arc::new(equation))
    }
}

/// Exact CCSD correlation energy and projected residuals; no amplitudes are solved here.
#[pyclass(frozen, get_all, module = "symrs.amo_optics.manybody")]
struct CcsdEquations {
    energy: TensorEquation,
    singles: TensorEquation,
    doubles: TensorEquation,
}

#[pymethods]
impl CcsdEquations {
    fn _repr_html_(&self) -> String {
        equation_card(
            "CCSD equations",
            "Exact correlation energy and projected residuals",
            &[
                ("Energy", &self.energy),
                ("Singles", &self.singles),
                ("Doubles", &self.doubles),
            ],
        )
    }
}

/// Normal-ordered one- and two-body components of the EOM-EE-CCSD similarity transform.
#[pyclass(frozen, get_all, module = "symrs.amo_optics.manybody")]
struct EomCcsdBlocks {
    oo: TensorEquation,
    vv: TensorEquation,
    ov: TensorEquation,
    ovov: TensorEquation,
    /// Parallel-spin two-body component for a restricted reference.
    ovov_parallel: Option<TensorEquation>,
}

#[pymethods]
impl EomCcsdBlocks {
    fn _repr_html_(&self) -> String {
        let mut blocks = vec![
            ("oo", &self.oo),
            ("vv", &self.vv),
            ("ov", &self.ov),
            ("ovov", &self.ovov),
        ];
        if let Some(parallel) = &self.ovov_parallel {
            blocks.push(("ovov (parallel spin)", parallel));
        }
        equation_card(
            "EOM-EE-CCSD blocks",
            "Exact normal-ordered similarity-transform components",
            &blocks,
        )
    }
}

/// Spin-orbital tau and effective Fock/interaction CCSD intermediates.
#[pyclass(frozen, get_all, module = "symrs.amo_optics.manybody")]
struct CcsdIntermediates {
    tau: TensorEquation,
    f_ae: TensorEquation,
    f_mi: TensorEquation,
    w_mnij: TensorEquation,
}

#[pymethods]
impl CcsdIntermediates {
    fn _repr_html_(&self) -> String {
        equation_card(
            "CCSD intermediates",
            "Exact spin-orbital tensor equations",
            &[
                ("τ", &self.tau),
                ("Fae", &self.f_ae),
                ("Fmi", &self.f_mi),
                ("Wmnij", &self.w_mnij),
            ],
        )
    }
}

fn parse_reference(reference: &str) -> PyResult<Reference> {
    match reference {
        "spin_orbital" => Ok(Reference::SpinOrbital),
        "restricted_closed_shell" => Ok(Reference::RestrictedClosedShell),
        _ => Err(PyValueError::new_err(
            "reference must be 'spin_orbital' or 'restricted_closed_shell'",
        )),
    }
}

type InputTerm<'py> = (Bound<'py, PyAny>, Vec<String>, Vec<(String, Vec<usize>)>);
type OutputTerm = (
    Py<PyAny>,
    Vec<&'static str>,
    Vec<(&'static str, Vec<usize>)>,
);

fn parse_term((coefficient, dummy_spaces, factors): InputTerm<'_>) -> PyResult<TensorTerm> {
    Ok(TensorTerm {
        coefficient: rational(&coefficient)?,
        dummy_spaces: parse_spaces(dummy_spaces)?,
        factors: factors
            .into_iter()
            .map(|(name, axes)| {
                let tensor = TENSORS
                    .iter()
                    .copied()
                    .find(|&tensor| tensor_name(tensor) == name)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("unknown many-body tensor name: {name:?}"))
                    })?;
                Ok(TensorFactor { tensor, axes })
            })
            .collect::<PyResult<_>>()?,
    })
}

fn output_term(py: Python<'_>, term: &TensorTerm) -> PyResult<OutputTerm> {
    Ok((
        fraction(py, &term.coefficient)?,
        term.dummy_spaces.iter().copied().map(space_name).collect(),
        term.factors
            .iter()
            .map(|factor| (tensor_name(factor.tensor), factor.axes.clone()))
            .collect(),
    ))
}

fn parse_spaces(names: Vec<String>) -> PyResult<Vec<Orbital>> {
    names
        .into_iter()
        .map(|name| match name.as_str() {
            "occupied" => Ok(Orbital::Occupied),
            "virtual" => Ok(Orbital::Virtual),
            _ => Err(PyValueError::new_err(format!(
                "unknown orbital space: {name:?}"
            ))),
        })
        .collect()
}

const fn space_name(space: Orbital) -> &'static str {
    match space {
        Orbital::Occupied => "occupied",
        Orbital::Virtual => "virtual",
    }
}

const TENSORS: [TensorInput; 8] = [
    TensorInput::Fock,
    TensorInput::SpinInteraction,
    TensorInput::SpatialInteraction,
    TensorInput::Singles,
    TensorInput::SpinDoubles,
    TensorInput::SpatialDoubles,
    TensorInput::Kronecker,
    TensorInput::InverseGap,
];

const fn tensor_name(tensor: TensorInput) -> &'static str {
    match tensor {
        TensorInput::Fock => "fock",
        TensorInput::SpinInteraction => "spin_interaction",
        TensorInput::SpatialInteraction => "spatial_interaction",
        TensorInput::Singles => "singles",
        TensorInput::SpinDoubles => "spin_doubles",
        TensorInput::SpatialDoubles => "spatial_doubles",
        TensorInput::Kronecker => "kronecker",
        TensorInput::InverseGap => "inverse_gap",
    }
}

fn equation_card(title: &str, subtitle: &str, equations: &[(&str, &TensorEquation)]) -> String {
    let rows = equations
        .iter()
        .map(|&(label, equation)| {
            let shape = equation.output_spaces().join(" × ");
            let shape = if shape.is_empty() { "scalar" } else { &shape };
            (label, format!("{shape} · {} terms", equation.0.terms.len()))
        })
        .collect::<Vec<_>>();
    card(title, subtitle, &rows)
}

fn equation_latex(equation: &NativeEquation) -> String {
    let mut body = format!(
        "{} = ",
        indexed_tensor("R", 0..equation.output_spaces.len())
    );
    let mut first = true;
    for term in equation
        .terms
        .iter()
        .filter(|term| !term.coefficient.is_zero())
    {
        if term.coefficient.is_negative() {
            body.push_str(if first { "-" } else { " - " });
        } else if !first {
            body.push_str(" + ");
        }
        first = false;
        let coefficient = term.coefficient.abs();
        if !coefficient.is_one() || term.factors.is_empty() {
            body.push_str(&rational_latex(&coefficient));
        }
        for (offset, &space) in term.dummy_spaces.iter().enumerate() {
            let axis = equation.output_spaces.len() + offset;
            let space = space_name(space);
            write!(body, r"\sum_{{x_{{{axis}}}\in\mathrm{{{space}}}}}").unwrap();
        }
        for factor in &term.factors {
            body.push_str(&indexed_tensor(
                tensor_symbol(factor.tensor),
                factor.axes.iter().copied(),
            ));
        }
    }
    if first {
        body.push('0');
    }
    inline_math(&body)
}

fn indexed_tensor(symbol: &str, axes: impl IntoIterator<Item = usize>) -> String {
    let axes = axes
        .into_iter()
        .map(|axis| format!("x_{{{axis}}}"))
        .collect::<Vec<_>>()
        .join(",");
    if axes.is_empty() {
        symbol.into()
    } else {
        format!("{symbol}_{{{axes}}}")
    }
}

const fn tensor_symbol(tensor: TensorInput) -> &'static str {
    match tensor {
        TensorInput::Fock => "f",
        TensorInput::SpinInteraction => "v",
        TensorInput::SpatialInteraction => "g",
        TensorInput::Singles => "t^{(1)}",
        TensorInput::SpinDoubles | TensorInput::SpatialDoubles => "t^{(2)}",
        TensorInput::Kronecker => r"\delta",
        TensorInput::InverseGap => r"\Delta^{-1}",
    }
}
