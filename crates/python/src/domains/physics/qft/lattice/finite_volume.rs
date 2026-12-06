//! Equal-mass finite-volume zeta functions and exact threshold relations.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::finite_volume::{self, LuscherZetaEstimate};

use crate::coerce::expr;
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLuscherZetaEstimate>()?;
    module.add_function(wrap_pyfunction!(luscher_zeta, module)?)?;
    module.add_function(wrap_pyfunction!(luscher_kcot_delta, module)?)?;
    module.add_function(wrap_pyfunction!(luscher_threshold_energy_shift, module)?)?;
    module.add_function(wrap_pyfunction!(chpt_pion_scattering_length, module)?)?;
    Ok(())
}

/// Normalized Lüscher zeta estimate and its non-certified error indicator.
#[pyclass(frozen, eq, name = "LuscherZetaEstimate", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyLuscherZetaEstimate(LuscherZetaEstimate);

#[pymethods]
impl PyLuscherZetaEstimate {
    /// Estimated zeta value (float), with the requested zero-mode convention.
    #[getter]
    fn value(&self) -> f64 {
        self.0.value
    }

    /// Absolute tail, quadrature and roundoff indicator (float), not an enclosure.
    #[getter]
    fn absolute_error_estimate(&self) -> f64 {
        self.0.absolute_error_estimate
    }

    /// Inclusive max-norm integer cutoff (int) for the reindexed direct mesh.
    #[getter]
    fn direct_cutoff(&self) -> i32 {
        self.0.direct_cutoff
    }

    /// Inclusive max-norm integer cutoff (int) for the reciprocal mesh.
    #[getter]
    fn reciprocal_cutoff(&self) -> i32 {
        self.0.reciprocal_cutoff
    }

    fn __repr__(&self) -> String {
        format!(
            "LuscherZetaEstimate(value={:?}, absolute_error_estimate={:.3e}, direct_cutoff={}, reciprocal_cutoff={})",
            self.value(),
            self.absolute_error_estimate(),
            self.direct_cutoff(),
            self.reciprocal_cutoff(),
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "Lüscher zeta",
            "Normalized Poisson-resummed estimate (not a certified enclosure)",
            &[
                ("Value", self.value().to_string()),
                (
                    "Absolute error indicator",
                    format!("{:.3e}", self.absolute_error_estimate()),
                ),
                ("Direct integer cutoff", self.direct_cutoff().to_string()),
                (
                    "Reciprocal integer cutoff",
                    self.reciprocal_cutoff().to_string(),
                ),
            ],
        )
    }
}

/// Return a LuscherZetaEstimate for the normalized Z_lm(1; q_squared).
///
/// In a periodic equal-mass cubic box, P = 2*pi*momentum/L and the
/// direct mesh is gamma_hat^(-1)(n - momentum/2), with gamma_hat scaling
/// only the parallel component. Specify q_squared in [-16, 8] and gamma
/// in [1, 2] (exactly 1 at rest). Gamma is supplied independently of q_squared.
/// For l=0, m=0 use Y_00=1/sqrt(4*pi). For l=2 the unit-normalized real
/// harmonics m=-2,-1,0,1,2 have positive solid-harmonic factors multiplying
/// xy, yz, 2z^2-x^2-y^2, xz, and x^2-y^2, respectively.
/// The axial l=4, m=0 harmonic has Y_40=3*P_4(cos(theta))/sqrt(4*pi).
///
/// Free shells raise ValueError, even where an angular residue can cancel.
/// With subtract_zero_mode=True (rest S-wave only), remove the Laurent pole
/// -1/(sqrt(4*pi)*q_squared) and use its finite part at zero. abs_tol >= 1e-14
/// budgets lattice truncation and quadrature, not floating-point conditioning.
/// The cutoffs use Gaussian tail majorants; integration uses adaptive quadrature.
/// The returned absolute error indicator is not rigorous.
#[pyfunction]
#[pyo3(signature = (q_squared, *, momentum=(0, 0, 0), gamma=1.0, l=0, m=0, subtract_zero_mode=false, abs_tol=1e-10),
    text_signature = "(q_squared, *, momentum=(0, 0, 0), gamma=1.0, l=0, m=0, subtract_zero_mode=False, abs_tol=1e-10)")]
#[allow(clippy::too_many_arguments)] // The Python API names each independent input.
fn luscher_zeta(
    py: Python<'_>,
    q_squared: f64,
    momentum: (i32, i32, i32),
    gamma: f64,
    l: i32,
    m: i32,
    subtract_zero_mode: bool,
    abs_tol: f64,
) -> PyResult<PyLuscherZetaEstimate> {
    let (dx, dy, dz) = momentum;
    py.detach(|| {
        finite_volume::luscher_zeta(
            q_squared,
            [dx, dy, dz],
            gamma,
            l,
            m,
            subtract_zero_mode,
            abs_tol,
        )
    })
    .map(PyLuscherZetaEstimate)
    .map_err(symrs_error)
}

/// Return the exact Expr 2*zeta/(sqrt(pi)*gamma*box_length) for k*cot(delta_0).
///
/// Use the unsubtracted Z_00(1; (k*L/(2*pi))^2) and exact inputs. This
/// assumes a single elastic equal-mass channel, neglects higher partial
/// waves and exponentially small finite-volume effects, and requires
/// box_length > 0 and gamma >= 1.
#[pyfunction]
#[pyo3(signature = (zeta, box_length, gamma=Expr::integer(1)), text_signature = "(zeta, box_length, gamma=1)")]
fn luscher_kcot_delta(
    #[pyo3(from_py_with = expr)] zeta: Expr,
    #[pyo3(from_py_with = expr)] box_length: Expr,
    #[pyo3(from_py_with = expr)] gamma: Expr,
) -> PyResult<PyExpr> {
    finite_volume::luscher_kcot_delta(zeta, box_length, gamma)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Return an exact Expr for the rest-frame threshold energy shift through L^-5.
///
/// Uses k*cot(delta_0) = +1/a + O(k^2) and Delta E = E - 2*mass; the leading
/// term is -4*pi*a/(mass*L^3). This is a fixed-a, large-L expansion of the
/// lowest equal-mass elastic S-wave scattering level, not a bound state.
/// It omits relativistic/effective-range terms starting at L^-6 and
/// exponential range effects. Mass and box length must be positive.
/// The leading term is multiplied by 1 + I*a/(pi*L) + (I^2-J)*(a/(pi*L))^2.
///
/// None leaves exact formal symbols luscher_shape_i and luscher_shape_j:
/// I = lim_{Lambda->infinity}(sum_{0<|n|<Lambda} |n|^-2 - 4*pi*Lambda)
/// (approximately -8.913632918) and J = sum_{n!=0} |n|^-4 (approximately
/// 16.532315960), over integer cubic vectors. Pass exact replacements
/// explicitly; the defaults do not embed rounded coefficients.
#[pyfunction]
#[pyo3(signature = (scattering_length, mass, box_length, *, shape_i=None, shape_j=None))]
fn luscher_threshold_energy_shift(
    #[pyo3(from_py_with = expr)] scattering_length: Expr,
    #[pyo3(from_py_with = expr)] mass: Expr,
    #[pyo3(from_py_with = expr)] box_length: Expr,
    shape_i: Option<&Bound<'_, PyAny>>,
    shape_j: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    finite_volume::luscher_threshold_energy_shift(
        scattering_length,
        mass,
        box_length,
        shape_i.map(expr).transpose()?,
        shape_j.map(expr).transpose()?,
    )
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Return the exact LO SU(2) ChPT S-wave pion scattering length as an Expr.
///
/// This is the physical length in natural units, not M_pi*a. In the
/// F_pi approximately 92 MeV convention: 7*M_pi/(32*pi*F_pi^2) at I=0
/// and -M_pi/(16*pi*F_pi^2) at I=2. Assume positive mass and decay
/// constant, isospin symmetry, no electromagnetic corrections, and
/// k*cot(delta_0) = +1/a + O(k^2). I=1 has no S-wave result here.
#[pyfunction]
fn chpt_pion_scattering_length(
    isospin: i32,
    #[pyo3(from_py_with = expr)] pion_mass: Expr,
    #[pyo3(from_py_with = expr)] pion_decay_constant: Expr,
) -> PyResult<PyExpr> {
    finite_volume::chpt_pion_scattering_length(isospin, pion_mass, pion_decay_constant)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
