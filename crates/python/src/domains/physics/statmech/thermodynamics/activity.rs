//! Excess Gibbs activity models and Gibbs–Duhem identity checks.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_statmech::thermodynamics::activity;

use crate::coerce::{Scalar, Variable, scalars, variables, wrap_exprs};
use crate::core::{
    PyExpr,
    latex::{bmatrix, inline_math, latex},
};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ActivityModel>()?;
    module.add_function(wrap_pyfunction!(ln_activity_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(verify_gibbs_duhem, module)?)
}

/// Dimensionless excess Gibbs model at fixed temperature and pressure.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct ActivityModel(activity::ActivityModel);

#[pymethods]
impl ActivityModel {
    /// Ideal solution, with zero excess Gibbs energy.
    #[staticmethod]
    fn ideal() -> Self {
        Self(activity::ActivityModel::Ideal)
    }

    /// Symmetric binary Margules model.
    #[staticmethod]
    fn margules_two_suffix(a: Scalar) -> Self {
        Self(activity::ActivityModel::MargulesTwoSuffix { a: a.0 })
    }

    /// Asymmetric binary Margules model.
    #[staticmethod]
    fn margules_three_suffix(a12: Scalar, a21: Scalar) -> Self {
        Self(activity::ActivityModel::MargulesThreeSuffix {
            a12: a12.0,
            a21: a21.0,
        })
    }

    /// Binary van Laar model.
    #[staticmethod]
    fn van_laar(a12: Scalar, a21: Scalar) -> Self {
        Self(activity::ActivityModel::VanLaar {
            a12: a12.0,
            a21: a21.0,
        })
    }

    /// Wilson model with row-weighted interaction sums.
    #[staticmethod]
    fn wilson(lambda_: Vec<Vec<Scalar>>) -> Self {
        Self(activity::ActivityModel::Wilson {
            lambda: parameter_rows(lambda_),
        })
    }

    /// NRTL model with column-weighted interaction sums.
    #[staticmethod]
    fn nrtl(tau: Vec<Vec<Scalar>>, alpha: Vec<Vec<Scalar>>) -> Self {
        Self(activity::ActivityModel::Nrtl {
            tau: parameter_rows(tau),
            alpha: parameter_rows(alpha),
        })
    }

    /// UNIQUAC model with size r, surface q, interactions tau, and coordination z.
    #[staticmethod]
    fn uniquac(r: Vec<Scalar>, q: Vec<Scalar>, tau: Vec<Vec<Scalar>>, z: Scalar) -> Self {
        Self(activity::ActivityModel::Uniquac {
            r: scalars(r),
            q: scalars(q),
            tau: parameter_rows(tau),
            z: z.0,
        })
    }

    /// Construct g^E/(RT), excluding the ideal mixing term.
    fn excess_gibbs_over_rt(&self, py: Python<'_>, composition: Vec<Scalar>) -> PyResult<PyExpr> {
        let composition = scalars(composition);
        py.detach(|| self.0.excess_gibbs_over_rt(&composition))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&model_latex(&self.0)))
    }
}

/// Derive log activity coefficients using all distinct ambient mole-fraction symbols.
#[pyfunction]
fn ln_activity_coefficients(
    py: Python<'_>,
    excess_gibbs_over_rt: Scalar,
    mole_fractions: Vec<Variable>,
) -> PyResult<Vec<PyExpr>> {
    let mole_fractions = variables(mole_fractions);
    py.detach(|| activity::ln_activity_coefficients(&excess_gibbs_over_rt.0, &mole_fractions))
        .map(wrap_exprs)
        .map_err(symrs_error)
}

/// Verify the Gibbs–Duhem identity along every simplex tangent.
#[pyfunction]
fn verify_gibbs_duhem(
    py: Python<'_>,
    ln_gamma: Vec<Scalar>,
    mole_fractions: Vec<Variable>,
) -> PyResult<bool> {
    let ln_gamma = scalars(ln_gamma);
    let mole_fractions = variables(mole_fractions);
    py.detach(|| activity::verify_gibbs_duhem(&ln_gamma, &mole_fractions))
        .map_err(symrs_error)
}

fn parameter_rows(rows: Vec<Vec<Scalar>>) -> Vec<Vec<Expr>> {
    rows.into_iter().map(scalars).collect()
}

fn model_latex(model: &activity::ActivityModel) -> String {
    use activity::ActivityModel::*;
    let matrix_latex = |rows: &[Vec<Expr>]| bmatrix(rows.iter().map(|row| row.iter().map(latex)));
    let vector_latex = |values: &[Expr]| bmatrix([values.iter().map(latex)]);
    let (name, parameters) = match model {
        Ideal => return "g^E/(RT)=0".into(),
        MargulesTwoSuffix { a } => ("Margules, two suffixes", format!("a={}", latex(a))),
        MargulesThreeSuffix { a12, a21 } => (
            "Margules, three suffixes",
            format!(r"a_{{12}}={},\quad a_{{21}}={}", latex(a12), latex(a21)),
        ),
        VanLaar { a12, a21 } => (
            "van Laar",
            format!(r"a_{{12}}={},\quad a_{{21}}={}", latex(a12), latex(a21)),
        ),
        Wilson { lambda } => ("Wilson", format!(r"\Lambda={}", matrix_latex(lambda))),
        Nrtl { tau, alpha } => (
            "NRTL",
            format!(
                r"\tau={},\quad\alpha={}",
                matrix_latex(tau),
                matrix_latex(alpha)
            ),
        ),
        Uniquac { r, q, tau, z } => (
            "UNIQUAC",
            format!(
                r"r={},\quad q={},\quad\tau={},\quad z={}",
                vector_latex(r),
                vector_latex(q),
                matrix_latex(tau),
                latex(z)
            ),
        ),
        _ => return r"\text{Activity model}".into(),
    };
    format!(r"\text{{{name}}}\quad {parameters}")
}
