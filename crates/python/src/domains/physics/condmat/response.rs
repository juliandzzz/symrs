//! Symbolic Kubo and nonlinear optical kernels and exact BdG symmetry checks.

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_condmat::lattice::bdg::{BdgPair as RustBdgPair, NambuEntry};
use symrs_condmat::response::{self, optics};

use super::{ComplexInput, ExactRows};
use crate::coerce::{Scalar, Variable, fraction};
use crate::core::PyExpr;
use crate::core::assumptions::{bridge_complex_heads, canonical_complex_heads, kernel_assumptions};
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<OpticalTransition>()?;
    module.add_class::<BdgPair>()?;
    module.add_function(wrap_pyfunction!(tknn_conductivity, module)?)?;
    module.add_function(wrap_pyfunction!(kubo_curvature, module)?)?;
    module.add_function(wrap_pyfunction!(berry_dipole_density, module)?)?;
    module.add_function(wrap_pyfunction!(resonant_integrand, module)?)
}

/// A nondegenerate optical transition in one polarization and response direction.
#[pyclass(frozen, module = "symrs.condmat.response")]
struct OpticalTransition(optics::OpticalTransition);

#[pymethods]
impl OpticalTransition {
    /// Build from the dipole, its gradient, and the band-connection difference.
    #[staticmethod]
    fn from_local_data(
        dipole: (Scalar, Scalar),
        gradient: (Scalar, Scalar),
        connection_difference: Scalar,
    ) -> Self {
        Self(optics::OpticalTransition::from_local_data(
            complex_expr(dipole),
            complex_expr(gradient),
            connection_difference.0,
        ))
    }

    /// Build from smoothly varying, orthonormal eigenstate columns.
    #[staticmethod]
    fn from_eigenstates(
        py: Python<'_>,
        final_state: Vec<(Scalar, Scalar)>,
        initial_state: Vec<(Scalar, Scalar)>,
        response: Variable,
        polarization: Variable,
    ) -> PyResult<Self> {
        let final_state: Vec<_> = final_state.into_iter().map(complex_expr).collect();
        let initial_state: Vec<_> = initial_state.into_iter().map(complex_expr).collect();
        py.detach(|| {
            optics::OpticalTransition::from_eigenstates(
                &final_state,
                &initial_state,
                &response.0,
                &polarization.0,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Intensity-weighted shift kernel, regular at a dipole zero.
    fn shift_weight(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.shift_weight()))
    }

    /// Gauge-invariant shift vector, defined away from dipole zeros.
    fn shift_vector(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.shift_vector())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn mixed_shift(&self, py: Python<'_>, other: PyRef<'_, Self>) -> PyResult<PyExpr> {
        let other = &other.0;
        py.detach(|| self.0.mixed_shift(other))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Return the linear and circular injection kernels, in that order.
    fn injection_kernel(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Self>,
        velocity_difference: Scalar,
    ) -> (PyExpr, PyExpr) {
        let other = &other.0;
        let [linear, circular] =
            py.detach(|| self.0.injection_kernel(other, &velocity_difference.0));
        (PyExpr::from_expr(linear), PyExpr::from_expr(circular))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\left|r^b_{{mn}}\right|^2 R^{{ab}}_{{mn}} = {}",
            latex(&self.0.shift_weight())
        ))
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.response.OpticalTransition>"
    }
}

/// Nambu matrices at opposite momenta validated for canonical particle-hole symmetry.
#[pyclass(eq, frozen, module = "symrs.condmat.response")]
#[derive(PartialEq)]
struct BdgPair(RustBdgPair<NambuEntry>);

#[pymethods]
impl BdgPair {
    /// Construct both Nambu matrices from exact normal and pairing blocks, which may be symbolic.
    #[staticmethod]
    fn from_blocks(
        py: Python<'_>,
        normal_k: Vec<Vec<ComplexInput>>,
        normal_minus_k: Vec<Vec<ComplexInput>>,
        pairing_k: Vec<Vec<ComplexInput>>,
    ) -> PyResult<Self> {
        let normal_k = nambu_input(normal_k)?;
        let normal_minus_k = nambu_input(normal_minus_k)?;
        let pairing_k = nambu_input(pairing_k)?;
        py.detach(|| RustBdgPair::from_blocks(&normal_k, &normal_minus_k, &pairing_k))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Validate two supplied Nambu matrices by exact conjugation and equality.
    #[staticmethod]
    fn from_nambu(
        py: Python<'_>,
        at_k: Vec<Vec<ComplexInput>>,
        at_minus_k: Vec<Vec<ComplexInput>>,
    ) -> PyResult<Self> {
        let at_k = nambu_input(at_k)?;
        let at_minus_k = nambu_input(at_minus_k)?;
        py.detach(|| RustBdgPair::from_nambu(at_k, at_minus_k))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the two Nambu matrices as (real, imaginary) pairs of Fractions or Exprs.
    #[getter]
    fn matrices(&self, py: Python<'_>) -> PyResult<(ExactRows, ExactRows)> {
        let (at_k, at_minus_k) = self.0.matrices();
        Ok((nambu_rows(py, at_k)?, nambu_rows(py, at_minus_k)?))
    }

    fn _repr_latex_(&self) -> String {
        let (at_k, at_minus_k) = self.0.matrices();
        inline_math(&format!(
            r"\begin{{aligned}}H(k) &= {}\\ H(-k) &= {}\end{{aligned}}",
            bmatrix(
                at_k.iter()
                    .map(|row| row.iter().map(|entry| latex(&entry.to_expr())))
            ),
            bmatrix(
                at_minus_k
                    .iter()
                    .map(|row| row.iter().map(|entry| latex(&entry.to_expr())))
            ),
        ))
    }

    fn __repr__(&self) -> String {
        format!("BdgPair(orbitals={})", self.0.matrices().0.len() / 2)
    }
}

fn nambu_input(rows: Vec<Vec<ComplexInput>>) -> PyResult<Vec<Vec<NambuEntry>>> {
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|entry| {
                    let value = entry.into_expr();
                    let assumptions = kernel_assumptions(None, [&value])?;
                    let normalized = canonical_complex_heads(&value)?;
                    Ok(NambuEntry::from_expression(&normalized, Some(&assumptions)))
                })
                .collect()
        })
        .collect()
}

fn nambu_rows(py: Python<'_>, rows: &[Vec<NambuEntry>]) -> PyResult<ExactRows> {
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    let [real, imaginary] = entry.parts();
                    Ok((nambu_component(py, real)?, nambu_component(py, imaginary)?))
                })
                .collect()
        })
        .collect()
}

fn nambu_component(py: Python<'_>, value: &Expr) -> PyResult<Py<PyAny>> {
    if value.domain_conditions().is_empty()
        && let Some(number) = value.as_rational()
    {
        fraction(py, number)
    } else {
        PyExpr::from_expr(bridge_complex_heads(value)?).into_py_any(py)
    }
}

/// Quantized Hall conductivity C e²/h.
#[pyfunction]
fn tknn_conductivity(chern: i64, electron_charge: Scalar, planck: Scalar) -> PyResult<PyExpr> {
    response::tknn_conductivity(chern, &electron_charge.0, &planck.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Interband contribution to Berry curvature, with connection A = i⟨u|du⟩.
#[pyfunction]
fn kubo_curvature(
    dh_a: (Scalar, Scalar),
    dh_b: (Scalar, Scalar),
    energy_gap: Scalar,
) -> PyResult<PyExpr> {
    response::kubo_curvature(&complex_expr(dh_a), &complex_expr(dh_b), &energy_gap.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Fermi-sea Berry dipole density f ∂ₐΩ.
#[pyfunction]
fn berry_dipole_density(
    py: Python<'_>,
    curvature: Scalar,
    occupation: Scalar,
    coordinate: Variable,
) -> PyResult<PyExpr> {
    py.detach(|| response::berry_dipole_density(&curvature.0, &occupation.0, &coordinate.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Weight a shift or injection kernel by occupations and a resonance delta.
#[pyfunction]
fn resonant_integrand(
    kernel: Scalar,
    occupation_difference: Scalar,
    transition_energy: Scalar,
    photon_energy: Scalar,
) -> PyExpr {
    PyExpr::from_expr(optics::resonant_integrand(
        &kernel.0,
        &occupation_difference.0,
        &transition_energy.0,
        &photon_energy.0,
    ))
}

fn complex_expr((real, imaginary): (Scalar, Scalar)) -> [Expr; 2] {
    [real.0, imaginary.0]
}
