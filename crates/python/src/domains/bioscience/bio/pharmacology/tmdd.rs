//! Target-mediated disposition, repeated dosing, and forward sensitivities.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_bio::pharmacology::tmdd::{
    BindingReduction, MichaelisMentenLimit, ReducedTmdd, TmddRates, WagnerTmdd,
    repeated::{RepeatedRegimen, RepeatedRoute, SteadyStatePk},
    sensitivity::ForwardSensitivity,
};
use symrs_sparse_ad::kernel::KernelLanguage;

use crate::coerce::{Scalar, Variable, variables};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTmddRates>()?;
    module.add_class::<PyBindingReduction>()?;
    module.add_class::<PyReducedTmdd>()?;
    module.add_class::<PyWagnerTmdd>()?;
    module.add_class::<PyMichaelisMentenLimit>()?;
    module.add_class::<PyRepeatedRegimen>()?;
    module.add_class::<PyRepeatedRoute>()?;
    module.add_class::<PySteadyStatePk>()?;
    module.add_class::<PyForwardSensitivity>()
}

/// Rate constants for the full three-state, one-to-one binding model.
#[pyclass(frozen, name = "TmddRates", module = "symrs.bio.pharmacology")]
struct PyTmddRates(TmddRates);

#[pymethods]
impl PyTmddRates {
    #[new]
    fn new(
        linear_elimination: Scalar,
        association: Scalar,
        dissociation: Scalar,
        receptor_synthesis: Scalar,
        receptor_degradation: Scalar,
        complex_internalization: Scalar,
    ) -> Self {
        Self(TmddRates {
            linear_elimination: linear_elimination.0,
            association: association.0,
            dissociation: dissociation.0,
            receptor_synthesis: receptor_synthesis.0,
            receptor_degradation: receptor_degradation.0,
            complex_internalization: complex_internalization.0,
        })
    }

    /// Full concentration RHS in free drug, free receptor, complex order.
    fn rhs(&self, py: Python<'_>, states: [Scalar; 3], input: Scalar) -> (PyExpr, PyExpr, PyExpr) {
        py.detach(|| triple(self.0.rhs(&states.map(|x| x.0), &input.0)))
    }

    /// Reconstruct the physical root and obtain the total-concentration balances.
    fn reduced_totals(
        &self,
        py: Python<'_>,
        closure: PyBindingReduction,
        totals: [Scalar; 2],
        input: Scalar,
    ) -> PyResult<PyReducedTmdd> {
        py.detach(|| {
            self.0
                .reduced_totals(closure.into(), &totals.map(|x| x.0), &input.0)
        })
        .map(PyReducedTmdd)
        .map_err(symrs_error)
    }

    /// Obtain the free-drug and total-receptor balances with binding inertia retained.
    fn reduced_wagner(
        &self,
        py: Python<'_>,
        closure: PyBindingReduction,
        free_drug: Scalar,
        total_receptor: Scalar,
        input: Scalar,
    ) -> PyResult<PyWagnerTmdd> {
        py.detach(|| {
            self.0
                .reduced_wagner(closure.into(), &free_drug.0, &total_receptor.0, &input.0)
        })
        .map(PyWagnerTmdd)
        .map_err(symrs_error)
    }

    /// Obtain the negligible-inertia limit for a fixed total receptor concentration.
    fn michaelis_menten_limit(
        &self,
        py: Python<'_>,
        closure: PyBindingReduction,
        free_drug: Scalar,
        fixed_total_receptor: Scalar,
        input: Scalar,
    ) -> PyResult<PyMichaelisMentenLimit> {
        py.detach(|| {
            self.0.michaelis_menten_limit(
                closure.into(),
                &free_drug.0,
                &fixed_total_receptor.0,
                &input.0,
            )
        })
        .map(PyMichaelisMentenLimit)
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let [dc, dr, dp] = self.0.rhs(
                &[Expr::symbol("C"), Expr::symbol("R"), Expr::symbol("P")],
                &Expr::symbol("u"),
            );
            named_latex([(r"\dot{C}", &dc), (r"\dot{R}", &dr), (r"\dot{P}", &dp)])
        })
    }
}

/// Leading-order closure for the bound complex.
#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "BindingReduction",
    module = "symrs.bio.pharmacology"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyBindingReduction {
    QuasiEquilibrium,
    QuasiSteadyState,
}

impl From<PyBindingReduction> for BindingReduction {
    fn from(value: PyBindingReduction) -> Self {
        match value {
            PyBindingReduction::QuasiEquilibrium => Self::QuasiEquilibrium,
            PyBindingReduction::QuasiSteadyState => Self::QuasiSteadyState,
        }
    }
}

/// Reconstruction and dynamics in total concentration coordinates.
#[pyclass(frozen, name = "ReducedTmdd", module = "symrs.bio.pharmacology")]
struct PyReducedTmdd(ReducedTmdd);

#[pymethods]
impl PyReducedTmdd {
    #[getter]
    fn concentrations(&self) -> (PyExpr, PyExpr, PyExpr) {
        triple(self.0.concentrations.clone())
    }

    #[getter]
    fn total_rhs(&self) -> (PyExpr, PyExpr) {
        let [drug, receptor] = self.0.total_rhs.clone().map(PyExpr::from_expr);
        (drug, receptor)
    }

    fn _repr_latex_(&self) -> String {
        let [c, r, p] = &self.0.concentrations;
        let [dt, ds] = &self.0.total_rhs;
        named_latex([
            ("C", c),
            ("R", r),
            ("P", p),
            (r"\dot{T}", dt),
            (r"\dot{S}", ds),
        ])
    }
}

/// Binding reduction in free-drug and total-receptor coordinates.
#[pyclass(frozen, name = "WagnerTmdd", module = "symrs.bio.pharmacology")]
struct PyWagnerTmdd(WagnerTmdd);

#[pymethods]
impl PyWagnerTmdd {
    #[getter]
    fn complex(&self) -> PyExpr {
        PyExpr::from_expr(self.0.complex.clone())
    }

    #[getter]
    fn free_drug_rhs(&self) -> PyExpr {
        PyExpr::from_expr(self.0.free_drug_rhs.clone())
    }

    #[getter]
    fn total_receptor_rhs(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total_receptor_rhs.clone())
    }

    fn _repr_latex_(&self) -> String {
        named_latex([
            ("P", &self.0.complex),
            (r"\dot{C}", &self.0.free_drug_rhs),
            (r"\dot{S}", &self.0.total_receptor_rhs),
        ])
    }
}

/// Constant receptor-pool approximation and relative inertia error bound.
#[pyclass(
    frozen,
    name = "MichaelisMentenLimit",
    module = "symrs.bio.pharmacology"
)]
struct PyMichaelisMentenLimit(MichaelisMentenLimit);

#[pymethods]
impl PyMichaelisMentenLimit {
    #[getter]
    fn affinity(&self) -> PyExpr {
        PyExpr::from_expr(self.0.affinity.clone())
    }

    #[getter]
    fn maximum_elimination(&self) -> PyExpr {
        PyExpr::from_expr(self.0.maximum_elimination.clone())
    }

    #[getter]
    fn free_drug_rhs(&self) -> PyExpr {
        PyExpr::from_expr(self.0.free_drug_rhs.clone())
    }

    #[getter]
    fn relative_inertia_bound(&self) -> PyExpr {
        PyExpr::from_expr(self.0.relative_inertia_bound.clone())
    }

    fn _repr_latex_(&self) -> String {
        named_latex([
            (r"\dot{C}", &self.0.free_drug_rhs),
            ("K", &self.0.affinity),
            (r"V_{\max}", &self.0.maximum_elimination),
        ])
    }
}

/// A linear one-compartment regimen with one dose per interval.
#[pyclass(frozen, name = "RepeatedRegimen", module = "symrs.bio.pharmacology")]
struct PyRepeatedRegimen(RepeatedRegimen);

#[pymethods]
impl PyRepeatedRegimen {
    #[new]
    fn new(dose: Scalar, interval: Scalar, volume: Scalar, elimination_rate: Scalar) -> Self {
        Self(RepeatedRegimen {
            dose: dose.0,
            interval: interval.0,
            volume: volume.0,
            elimination_rate: elimination_rate.0,
        })
    }

    /// Obtain extrema, exposure, and accumulation at periodic steady state.
    fn steady_state(&self, py: Python<'_>, route: &PyRepeatedRoute) -> PyResult<PySteadyStatePk> {
        py.detach(|| self.0.steady_state(&route.0))
            .map(PySteadyStatePk)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        named_latex([
            ("D", &self.0.dose),
            (r"\tau", &self.0.interval),
            ("V", &self.0.volume),
            ("k", &self.0.elimination_rate),
        ])
    }
}

/// Symbolic route and route-specific parameters for repeated-dose steady state.
#[pyclass(frozen, name = "RepeatedRoute", module = "symrs.bio.pharmacology")]
struct PyRepeatedRoute(RepeatedRoute);

#[pymethods]
impl PyRepeatedRoute {
    /// Instantaneous intravenous bolus at the beginning of each interval.
    #[staticmethod]
    fn iv_bolus() -> Self {
        Self(RepeatedRoute::IvBolus)
    }

    /// Constant-rate intravenous infusion lasting at most one interval.
    #[staticmethod]
    fn iv_infusion(duration: Scalar) -> Self {
        Self(RepeatedRoute::IvInfusion {
            duration: duration.0,
        })
    }

    /// First-order absorption without lag. Equal absorption and elimination rates are supported.
    #[staticmethod]
    fn oral(absorption_rate: Scalar, bioavailability: Scalar) -> Self {
        Self(RepeatedRoute::Oral {
            absorption_rate: absorption_rate.0,
            bioavailability: bioavailability.0,
        })
    }

    fn _repr_latex_(&self) -> String {
        match &self.0 {
            RepeatedRoute::IvBolus => inline_math(r"\mathrm{IV\ bolus}"),
            RepeatedRoute::IvInfusion { duration } => {
                named_latex([(r"t_{\mathrm{inf}}", duration)])
            }
            RepeatedRoute::Oral {
                absorption_rate,
                bioavailability,
            } => named_latex([("k_a", absorption_rate), ("F", bioavailability)]),
        }
    }
}

/// Exact periodic steady-state metrics over one dosing interval.
#[pyclass(frozen, name = "SteadyStatePk", module = "symrs.bio.pharmacology")]
struct PySteadyStatePk(SteadyStatePk);

#[pymethods]
impl PySteadyStatePk {
    #[getter]
    fn c_max(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c_max.clone())
    }

    #[getter]
    fn c_min(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c_min.clone())
    }

    #[getter]
    fn c_avg(&self) -> PyExpr {
        PyExpr::from_expr(self.0.c_avg.clone())
    }

    #[getter]
    fn auc_tau(&self) -> PyExpr {
        PyExpr::from_expr(self.0.auc_tau.clone())
    }

    #[getter]
    fn t_max(&self) -> PyExpr {
        PyExpr::from_expr(self.0.t_max.clone())
    }

    #[getter]
    fn accumulation_ratio(&self) -> PyExpr {
        PyExpr::from_expr(self.0.accumulation_ratio.clone())
    }

    fn _repr_latex_(&self) -> String {
        named_latex([
            (r"C_{\max}", &self.0.c_max),
            (r"C_{\min}", &self.0.c_min),
            (r"C_{\mathrm{avg}}", &self.0.c_avg),
            (r"\mathrm{AUC}_{\tau}", &self.0.auc_tau),
            (r"t_{\max}", &self.0.t_max),
            ("R", &self.0.accumulation_ratio),
        ])
    }
}

/// A three-state RHS and its parameter-major forward sensitivities.
#[pyclass(frozen, name = "ForwardSensitivity", module = "symrs.bio.pharmacology")]
struct PyForwardSensitivity(ForwardSensitivity);

#[pymethods]
impl PyForwardSensitivity {
    /// Derive the variational equations using one distinct coordinate triple per parameter.
    #[staticmethod]
    fn derive(
        py: Python<'_>,
        rhs: [Scalar; 3],
        states: [Variable; 3],
        parameters: Vec<Variable>,
        sensitivities: Vec<[Variable; 3]>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let sensitivities: Vec<_> = sensitivities
                .into_iter()
                .map(|row| row.map(|x| x.0))
                .collect();
            ForwardSensitivity::derive(
                &rhs.map(|x| x.0),
                &states.map(|x| x.0),
                &variables(parameters),
                &sensitivities,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn state_rhs(&self) -> (PyExpr, PyExpr, PyExpr) {
        triple(self.0.state_rhs().clone())
    }

    #[getter]
    fn derivatives(&self, py: Python<'_>) -> Vec<(PyExpr, PyExpr, PyExpr)> {
        py.detach(|| self.0.derivatives().iter().cloned().map(triple).collect())
    }

    /// Emit scalar binary64 functions in C99 or Rust in the supplied argument order.
    #[pyo3(signature = (variables, prefix, *, language = "c99"))]
    fn emit_kernel(
        &self,
        py: Python<'_>,
        variables: Vec<Variable>,
        prefix: &str,
        language: &str,
    ) -> PyResult<String> {
        let language = match language {
            "c99" => KernelLanguage::C99,
            "rust" => KernelLanguage::Rust,
            _ => return Err(PyValueError::new_err("language must be 'c99' or 'rust'")),
        };
        py.detach(|| {
            self.0
                .emit_kernel(&crate::coerce::variables(variables), prefix, language)
        })
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&bmatrix(
                std::iter::once(self.0.state_rhs())
                    .chain(self.0.derivatives())
                    .map(|row| row.iter().map(latex)),
            ))
        })
    }
}

fn triple(row: [Expr; 3]) -> (PyExpr, PyExpr, PyExpr) {
    let [a, b, c] = row.map(PyExpr::from_expr);
    (a, b, c)
}

fn named_latex<const N: usize>(entries: [(&str, &Expr); N]) -> String {
    let rows = entries.map(|(name, value)| format!("{name} &= {}", latex(value)));
    inline_math(&format!(
        r"\begin{{aligned}}{}\end{{aligned}}",
        rows.join(r" \\ ")
    ))
}
