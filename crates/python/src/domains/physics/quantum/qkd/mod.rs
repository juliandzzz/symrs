//! Exact quantum channels, key-rate models, and NPA moment matrices.

use num_traits::{One, Signed};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_quantum::qkd::{channels as ch, npa, protocols as p};

use crate::coerce::{Rows, Scalar, matrix, matrix_rows, scalars};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex};
use crate::support::symrs_error;

mod sdp;

type ComplexRows = (Vec<Vec<Scalar>>, Vec<Vec<Scalar>>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DensityMatrix>()?;
    module.add_class::<KrausMap>()?;
    module.add_class::<NpaMatrix>()?;
    module.add_function(wrap_pyfunction!(bb84_key_rate, module)?)?;
    module.add_function(wrap_pyfunction!(six_state_key_rate, module)?)?;
    module.add_function(wrap_pyfunction!(decoy_state_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(e91_key_rate, module)?)?;
    module.add_function(wrap_pyfunction!(cv_qkd_holevo, module)?)?;
    module.add_function(wrap_pyfunction!(verify_tsirelson_sos, module)?)?;
    sdp::register(module)?;
    Ok(())
}

/// A normalized density state with exact real and imaginary components.
#[pyclass(frozen, module = "symrs.quantum")]
struct DensityMatrix(ch::DensityMatrix);

#[pymethods]
impl DensityMatrix {
    /// Forms the projector of an exactly normalized ket, including real sine and cosine amplitudes.
    #[staticmethod]
    #[pyo3(signature = (real, imaginary=None))]
    fn from_pure(
        py: Python<'_>,
        real: Vec<Scalar>,
        imaginary: Option<Vec<Scalar>>,
    ) -> PyResult<Self> {
        let real = scalars(real);
        let imag = imaginary.map_or_else(|| vec![Expr::integer(0); real.len()], scalars);
        if real.len() != imag.len() {
            return Err(PyValueError::new_err(
                "amplitude arrays must have the same length",
            ));
        }
        let amplitudes: Vec<_> = real.into_iter().zip(imag).collect();
        py.detach(|| {
            let ket = ch::PureState::new(&amplitudes).map_err(symrs_error)?;
            ch::DensityMatrix::from_pure(&ket)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn werner(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::DensityMatrix::werner(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let n = self.0.dimension();
        let rows = (0..n)
            .map(|row| {
                (0..n)
                    .map(|col| {
                        let (real, imag) = self.0.entry(row, col).map_err(symrs_error)?;
                        Ok(density_entry_latex(&real, &imag))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(inline_math(&format!(r"\rho = {}", bmatrix(rows))))
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn entry(&self, row: usize, column: usize) -> PyResult<(PyExpr, PyExpr)> {
        let (real, imag) = self.0.entry(row, column).map_err(symrs_error)?;
        Ok((PyExpr::from_expr(real), PyExpr::from_expr(imag)))
    }

    fn partial_trace(
        &self,
        py: Python<'_>,
        dimensions: Vec<usize>,
        traced: Vec<usize>,
    ) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .partial_trace(&dimensions, &traced)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Apply a certified trace-preserving channel and return the resulting state.
    fn apply_channel(&self, py: Python<'_>, channel: &KrausMap) -> PyResult<Self> {
        py.detach(|| self.0.apply_channel(&channel.0).map(Self))
            .map_err(symrs_error)
    }

    fn purity(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.purity().map(PyExpr::from_expr).map_err(symrs_error))
    }
}

fn density_entry_latex(real: &Expr, imag: &Expr) -> String {
    if imag.is_zero() {
        return latex(real);
    }
    let mut entry = if real.is_zero() {
        String::new()
    } else {
        latex(real)
    };
    if let Some(value) = imag.as_rational() {
        let negative = value.is_negative();
        entry.push_str(match (entry.is_empty(), negative) {
            (true, true) => "-",
            (true, false) => "",
            (false, true) => " - ",
            (false, false) => " + ",
        });
        let magnitude = value.abs();
        if !magnitude.is_one() {
            entry.push_str(&rational_latex(&magnitude));
            entry.push_str(r"\,");
        }
        entry.push_str(r"\mathrm{i}");
    } else {
        if !entry.is_empty() {
            entry.push_str(" + ");
        }
        entry.push_str(&format!(r"\mathrm{{i}}\,\left({}\right)", latex(imag)));
    }
    entry
}

/// A completely positive map represented by Kraus operators.
#[pyclass(frozen, module = "symrs.quantum")]
struct KrausMap(ch::KrausMap);

#[pymethods]
impl KrausMap {
    #[new]
    fn new(py: Python<'_>, operators: Vec<ComplexRows>) -> PyResult<Self> {
        py.detach(|| {
            let operators = operators
                .into_iter()
                .map(|(real, imag)| Ok((matrix(real)?, matrix(imag)?)))
                .collect::<PyResult<_>>()?;
            ch::KrausMap::new(operators).map(Self).map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn depolarizing(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::KrausMap::depolarizing(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn dephasing(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::KrausMap::dephasing(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn amplitude_damping(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::KrausMap::amplitude_damping(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn bit_flip(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::KrausMap::bit_flip(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn phase_flip(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| {
            ch::KrausMap::phase_flip(&ch::Probability::new(p.0).map_err(symrs_error)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Returns True, False, or None when trace preservation is undecidable.
    fn is_trace_preserving(&self) -> Option<bool> {
        match self.0.trace_preservation() {
            ch::TracePreservation::Preserving => Some(true),
            ch::TracePreservation::NotPreserving => Some(false),
            ch::TracePreservation::Undecidable => None,
        }
    }

    fn apply(&self, py: Python<'_>, state: &DensityMatrix) -> PyResult<DensityMatrix> {
        py.detach(|| {
            self.0
                .apply(&state.0)
                .map(DensityMatrix)
                .map_err(symrs_error)
        })
    }
}

/// Symbolic NPA moment matrix in the ±1 observable basis.
#[pyclass(frozen, module = "symrs.quantum")]
struct NpaMatrix(npa::NpaMatrix);

#[pymethods]
impl NpaMatrix {
    #[new]
    #[pyo3(signature = (level="1+AB", alice_settings=2, bob_settings=2))]
    fn new(
        py: Python<'_>,
        level: &str,
        alice_settings: usize,
        bob_settings: usize,
    ) -> PyResult<Self> {
        let level = npa_level(level)?;
        py.detach(|| {
            npa::NpaMatrix::new(level, alice_settings, bob_settings)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Construct the CHSH moment matrix (two settings per party).
    #[staticmethod]
    #[pyo3(signature = (level="1+AB"))]
    fn for_chsh(py: Python<'_>, level: &str) -> PyResult<Self> {
        let level = npa_level(level)?;
        py.detach(|| npa::NpaMatrix::for_chsh(level).map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[pyo3(signature = (prefix="m"))]
    fn symbolic_matrix(&self, py: Python<'_>, prefix: &str) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.symbolic_matrix(prefix).map_err(symrs_error)?))
    }
}

fn npa_level(level: &str) -> PyResult<npa::NpaLevel> {
    match level {
        "1" => Ok(npa::NpaLevel::One),
        "1+AB" => Ok(npa::NpaLevel::OnePlusAb),
        "2" => Ok(npa::NpaLevel::Two),
        _ => Err(PyValueError::new_err("NPA level must be 1, 1+AB, or 2")),
    }
}

#[pyfunction]
fn bb84_key_rate(py: Python<'_>, qber: Scalar) -> PyResult<PyExpr> {
    py.detach(|| {
        p::bb84_key_fraction(&qber.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn six_state_key_rate(py: Python<'_>, qber: Scalar) -> PyResult<PyExpr> {
    py.detach(|| {
        p::six_state_key_fraction(&qber.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn e91_key_rate(py: Python<'_>, qber: Scalar, chsh_score: Scalar) -> PyResult<PyExpr> {
    py.detach(|| {
        p::e91_key_fraction(&qber.0, &chsh_score.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn decoy_state_bounds(
    py: Python<'_>,
    signal: (Scalar, Scalar, Scalar),
    weak: (Scalar, Scalar, Scalar),
    vacuum_yield: Scalar,
    sifting_factor: Scalar,
    error_correction: Scalar,
) -> PyResult<(PyExpr, PyExpr, PyExpr, PyExpr)> {
    let pulse = |(intensity, gain, qber): (Scalar, Scalar, Scalar)| {
        p::DecoyPulse::new(intensity.0, gain.0, qber.0).map_err(symrs_error)
    };
    py.detach(|| {
        let result = p::VacuumWeakDecoy::new(
            &pulse(signal)?,
            &pulse(weak)?,
            &vacuum_yield.0,
            &sifting_factor.0,
            &error_correction.0,
        )
        .map_err(symrs_error)?;
        Ok((
            result.single_photon_yield_lower().clone(),
            result.signal_single_photon_gain_lower().clone(),
            result.single_photon_error_upper().clone(),
            result.key_rate().clone(),
        ))
        .map(|(a, b, c, d)| {
            (
                PyExpr::from_expr(a),
                PyExpr::from_expr(b),
                PyExpr::from_expr(c),
                PyExpr::from_expr(d),
            )
        })
    })
}

/// Returns Bob’s ideal-homodyne Holevo information in bits for a standard-form covariance.
/// Certified vacuum symplectic eigenvalues contribute zero entropy.
#[pyfunction]
#[pyo3(signature = (a, b, c_q, c_p, quadrature="q"))]
fn cv_qkd_holevo(
    py: Python<'_>,
    a: Scalar,
    b: Scalar,
    c_q: Scalar,
    c_p: Scalar,
    quadrature: &str,
) -> PyResult<PyExpr> {
    let quadrature = match quadrature {
        "q" => p::HomodyneQuadrature::Position,
        "p" => p::HomodyneQuadrature::Momentum,
        _ => return Err(PyValueError::new_err("quadrature must be q or p")),
    };
    py.detach(|| {
        use crate::core::assumptions::{kernel_assumptions, preserve_source_conditions};

        let assumptions = kernel_assumptions(None, [&a.0, &b.0, &c_q.0, &c_p.0])?;
        let covariance =
            p::TwoModeCovariance::with_assumptions(&a.0, &b.0, &c_q.0, &c_p.0, &assumptions)
                .map_err(symrs_error)?;
        let holevo = covariance.bob_homodyne_holevo(quadrature);
        Ok(PyExpr::from_expr(preserve_source_conditions(
            &holevo,
            holevo.clone(),
        )))
    })
}

#[pyfunction]
fn verify_tsirelson_sos(py: Python<'_>) -> bool {
    py.detach(npa::verify_tsirelson_sos)
}
