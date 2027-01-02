//! Post-Newtonian conservative dynamics, post-Minkowskian scattering, and
//! Cartesian symmetric trace-free gravitational-wave radiation.

mod radiation;

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_gravity::pn_eft::dynamics::{
    EobPotentials, PointMassScattering, QuadrupolarTidalScattering, ScatteringKinematics,
    TwoPnTerms,
};
use symrs_gravity::pn_eft::{dynamics, harmonic};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

/// Registers the post-Newtonian EFT operators on the gravity submodule.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTwoPnTerms>()?;
    module.add_class::<PyEobPotentials>()?;
    module.add_class::<PyPointMassScattering>()?;
    module.add_class::<PyQuadrupolarTidalScattering>()?;
    module.add_class::<PyScatteringKinematics>()?;
    module.add_function(wrap_pyfunction!(binding_energy_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(adm_position_shift, module)?)?;
    module.add_function(wrap_pyfunction!(adm_hamiltonian_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(circular_binding_energy_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(periastron_advance_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(circular_periastron_advance_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(eob_potentials_2pn, module)?)?;
    module.add_function(wrap_pyfunction!(eob_real_energy_per_m, module)?)?;
    module.add_function(wrap_pyfunction!(eob_binding_energy_per_mu, module)?)?;
    radiation::register(module)?;
    module.add(
        "__doc__",
        "Post-Newtonian conservative dynamics, post-Minkowskian scattering, and Cartesian STF radiation.",
    )?;
    Ok(())
}

/// Contributions through relative 2PN order.
#[pyclass(frozen, eq, name = "TwoPnTerms", module = "symrs.gravity.pn_eft")]
#[derive(PartialEq, Eq)]
struct PyTwoPnTerms(TwoPnTerms);

#[pymethods]
impl PyTwoPnTerms {
    #[getter]
    fn newtonian(&self) -> PyExpr {
        PyExpr::from_expr(self.0.newtonian.clone())
    }

    #[getter]
    fn one_pn(&self) -> PyExpr {
        PyExpr::from_expr(self.0.one_pn.clone())
    }

    #[getter]
    fn two_pn(&self) -> PyExpr {
        PyExpr::from_expr(self.0.two_pn.clone())
    }

    /// Sum all terms through 2PN order.
    fn through_2pn(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.through_2pn()))
    }

    fn __repr__(&self) -> String {
        format!(
            "TwoPnTerms(newtonian={}, one_pn={}, two_pn={})",
            self.0.newtonian, self.0.one_pn, self.0.two_pn
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\text{{Newtonian}}&={}\\\text{{1PN}}&={}\\\text{{2PN}}&={}\end{{aligned}}"#,
            latex(&self.0.newtonian),
            latex(&self.0.one_pn),
            latex(&self.0.two_pn)
        ))
    }
}

/// Effective metric potentials in the areal-radius gauge.
#[pyclass(frozen, eq, name = "EobPotentials", module = "symrs.gravity.pn_eft")]
#[derive(PartialEq, Eq)]
struct PyEobPotentials(EobPotentials);

#[pymethods]
impl PyEobPotentials {
    /// Temporal potential `A = -g_tt`.
    #[getter]
    fn a(&self) -> PyExpr {
        PyExpr::from_expr(self.0.a().clone())
    }

    /// Product `A g_RR` in the effective metric.
    #[getter]
    fn d(&self) -> PyExpr {
        PyExpr::from_expr(self.0.d().clone())
    }

    /// Effective total energy per reduced mass at fixed momentum squares.
    fn effective_hamiltonian(
        &self,
        py: Python<'_>,
        radial_momentum_sq: Scalar,
        tangential_momentum_sq: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .effective_hamiltonian(&radial_momentum_sq.0, &tangential_momentum_sq.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!("EobPotentials(a={}, d={})", self.0.a(), self.0.d())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}A&={}\\D&={}\end{{aligned}}"#,
            latex(self.0.a()),
            latex(self.0.d())
        ))
    }
}

/// Point-mass contributions to the full deflection angle.
#[pyclass(
    frozen,
    eq,
    name = "PointMassScattering",
    module = "symrs.gravity.pn_eft"
)]
#[derive(PartialEq, Eq)]
struct PyPointMassScattering(PointMassScattering);

#[pymethods]
impl PyPointMassScattering {
    /// `O(G)` contribution at fixed physical impact parameter and energy.
    #[getter]
    fn one_pm(&self) -> PyExpr {
        PyExpr::from_expr(self.0.one_pm.clone())
    }

    /// `O(G^2)` contribution at fixed physical impact parameter and energy.
    #[getter]
    fn two_pm(&self) -> PyExpr {
        PyExpr::from_expr(self.0.two_pm.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "PointMassScattering(one_pm={}, two_pm={})",
            self.0.one_pm, self.0.two_pm
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\chi_{{\mathrm{{1PM}}}}&={}\\\chi_{{\mathrm{{2PM}}}}&={}\end{{aligned}}"#,
            latex(&self.0.one_pm),
            latex(&self.0.two_pm)
        ))
    }
}

/// Leading conservative quadrupolar tidal corrections to the full angle.
#[pyclass(
    frozen,
    eq,
    name = "QuadrupolarTidalScattering",
    module = "symrs.gravity.pn_eft"
)]
#[derive(PartialEq, Eq)]
struct PyQuadrupolarTidalScattering(QuadrupolarTidalScattering);

#[pymethods]
impl PyQuadrupolarTidalScattering {
    /// Response to the electric quadrupole operator.
    #[getter]
    fn electric(&self) -> PyExpr {
        PyExpr::from_expr(self.0.electric.clone())
    }

    /// Response to the magnetic quadrupole operator.
    #[getter]
    fn magnetic(&self) -> PyExpr {
        PyExpr::from_expr(self.0.magnetic.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "QuadrupolarTidalScattering(electric={}, magnetic={})",
            self.0.electric, self.0.magnetic
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\chi_{{\mathrm{{electric}}}}&={}\\\chi_{{\mathrm{{magnetic}}}}&={}\end{{aligned}}"#,
            latex(&self.0.electric),
            latex(&self.0.magnetic)
        ))
    }
}

/// Invariants of unbound massive two-body scattering.
#[pyclass(
    frozen,
    eq,
    name = "ScatteringKinematics",
    module = "symrs.gravity.pn_eft"
)]
#[derive(PartialEq, Eq)]
struct PyScatteringKinematics(ScatteringKinematics);

#[pymethods]
impl PyScatteringKinematics {
    /// Builds kinematics at fixed `gamma > 1` and `0 <= nu <= 1/4`.
    #[new]
    fn new(gamma: Scalar, nu: Scalar) -> PyResult<Self> {
        ScatteringKinematics::new(&gamma.0, &nu.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Exact asymptotic c.m. momentum divided by the reduced mass.
    fn cm_momentum_per_mu(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.cm_momentum_per_mu())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Converts positive `b/(GM)` to `j = |J|/(G M mu)`.
    fn angular_momentum(&self, py: Python<'_>, b_over_gm: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.angular_momentum(&b_over_gm.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Converts positive `j` to the physical `b/(GM)`.
    fn impact_parameter_over_gm(&self, py: Python<'_>, j: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.impact_parameter_over_gm(&j.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Conservative point-mass scattering through 2PM at fixed `j`.
    fn point_mass_at_j(&self, py: Python<'_>, j: Scalar) -> PyResult<PyPointMassScattering> {
        py.detach(|| self.0.point_mass_at_j(&j.0))
            .map(PyPointMassScattering)
            .map_err(symrs_error)
    }

    /// Conservative point-mass scattering through 2PM at fixed `b/(GM)`.
    fn point_mass_at_b(
        &self,
        py: Python<'_>,
        b_over_gm: Scalar,
    ) -> PyResult<PyPointMassScattering> {
        py.detach(|| self.0.point_mass_at_b(&b_over_gm.0))
            .map(PyPointMassScattering)
            .map_err(symrs_error)
    }

    /// Post-Schwarzschild 2PM effective mass-shell deformation `u^2 q_2`.
    fn eob_mass_shell_correction_2pm(&self, py: Python<'_>, u: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.eob_mass_shell_correction_2pm(&u.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Full `O(G^2)` EOB scattering angle at `j`, including the mass-shell term.
    fn eob_point_mass_2pm_at_j(&self, py: Python<'_>, j: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.eob_point_mass_2pm_at_j(&j.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Leading adiabatic quadrupolar tide at physical `b/(GM)`.
    fn quadrupolar_tides_at_b(
        &self,
        py: Python<'_>,
        b_over_gm: Scalar,
        weighted_electric: Scalar,
        weighted_magnetic: Scalar,
    ) -> PyResult<PyQuadrupolarTidalScattering> {
        py.detach(|| {
            self.0
                .quadrupolar_tides_at_b(&b_over_gm.0, &weighted_electric.0, &weighted_magnetic.0)
        })
        .map(PyQuadrupolarTidalScattering)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        "ScatteringKinematics()".to_owned()
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let momentum = self.0.cm_momentum_per_mu().map_err(symrs_error)?;
        Ok(inline_math(&format!(
            r#"p_{{\mathrm{{cm}},\infty}}/\mu={}"#,
            latex(&momentum)
        )))
    }
}

/// Center-of-mass binding energy per reduced mass in harmonic variables.
#[pyfunction]
fn binding_energy_2pn(
    py: Python<'_>,
    nu: Scalar,
    u: Scalar,
    v_sq: Scalar,
    radial_sq: Scalar,
) -> PyResult<PyTwoPnTerms> {
    py.detach(|| harmonic::binding_energy_2pn(&nu.0, &u.0, &v_sq.0, &radial_sq.0))
        .map(PyTwoPnTerms)
        .map_err(symrs_error)
}

/// Relative-position contact displacement `(X_ADM - x_harm)/(GM)` through 2PN.
#[pyfunction]
fn adm_position_shift(
    py: Python<'_>,
    nu: Scalar,
    u: Scalar,
    n: [Scalar; 3],
    v: [Scalar; 3],
) -> PyResult<Vec<PyExpr>> {
    let n = n.map(|value| value.0);
    let v = v.map(|value| value.0);
    py.detach(|| harmonic::adm_position_shift(&nu.0, &u.0, &n, &v))
        .map(|shift| shift.into_iter().map(PyExpr::from_expr).collect())
        .map_err(symrs_error)
}

/// ADM center-of-mass binding Hamiltonian `(H - M)/mu` through 2PN.
#[pyfunction]
fn adm_hamiltonian_2pn(
    py: Python<'_>,
    nu: Scalar,
    u: Scalar,
    p_sq: Scalar,
    p_r_sq: Scalar,
) -> PyResult<PyTwoPnTerms> {
    py.detach(|| dynamics::adm_hamiltonian_2pn(&nu.0, &u.0, &p_sq.0, &p_r_sq.0))
        .map(PyTwoPnTerms)
        .map_err(symrs_error)
}

/// Circular binding energy through 2PN in `x = (GM Omega_phi)^(2/3)`.
#[pyfunction]
fn circular_binding_energy_2pn(py: Python<'_>, nu: Scalar, x: Scalar) -> PyResult<PyTwoPnTerms> {
    py.detach(|| dynamics::circular_binding_energy_2pn(&nu.0, &x.0))
        .map(PyTwoPnTerms)
        .map_err(symrs_error)
}

/// Bound-orbit periastron factor `K = Omega_phi/Omega_r` through 2PN.
#[pyfunction]
fn periastron_advance_2pn(
    py: Python<'_>,
    nu: Scalar,
    binding_energy: Scalar,
    j: Scalar,
) -> PyResult<PyTwoPnTerms> {
    py.detach(|| dynamics::periastron_advance_2pn(&nu.0, &binding_energy.0, &j.0))
        .map(PyTwoPnTerms)
        .map_err(symrs_error)
}

/// Circular limit of the periastron factor through 2PN.
#[pyfunction]
fn circular_periastron_advance_2pn(
    py: Python<'_>,
    nu: Scalar,
    x: Scalar,
) -> PyResult<PyTwoPnTerms> {
    py.detach(|| dynamics::circular_periastron_advance_2pn(&nu.0, &x.0))
        .map(PyTwoPnTerms)
        .map_err(symrs_error)
}

/// 2PN EOB potentials for `u = GM/R_EOB` in the areal-radius gauge.
#[pyfunction]
fn eob_potentials_2pn(py: Python<'_>, nu: Scalar, u: Scalar) -> PyEobPotentials {
    PyEobPotentials(py.detach(|| dynamics::eob_potentials_2pn(&nu.0, &u.0)))
}

/// Buonanno-Damour real/effective energy map `H_real/M = sqrt(1 + 2 nu (h_eff - 1))`.
#[pyfunction]
fn eob_real_energy_per_m(py: Python<'_>, nu: Scalar, h_eff: Scalar) -> PyResult<PyExpr> {
    py.detach(|| dynamics::eob_real_energy_per_m(&nu.0, &h_eff.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Real EOB binding energy `(H_real - M)/mu`, continuous at `nu = 0`.
#[pyfunction]
fn eob_binding_energy_per_mu(py: Python<'_>, nu: Scalar, h_eff: Scalar) -> PyResult<PyExpr> {
    py.detach(|| dynamics::eob_binding_energy_per_mu(&nu.0, &h_eff.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
