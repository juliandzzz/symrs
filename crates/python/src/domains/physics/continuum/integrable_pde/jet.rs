//! Evolution jets and scalar differential Lax operators.

use pyo3::prelude::*;
use symrs_continuum::integrable_pde as p;

use super::{with_derivation, with_derivations};
use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEvolutionJet>()?;
    module.add_class::<PyDifferentialOperator>()?;
    module.add_class::<PyKdvLaxPair>()?;
    module.add_class::<PyBoussinesqLaxPair>()?;
    module.add_function(wrap_pyfunction!(kdv_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(boussinesq_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_residual, module)?)?;
    module.add_function(wrap_pyfunction!(mkdv_residual, module)?)?;
    module.add_function(wrap_pyfunction!(miura_transform, module)?)?;
    module.add_function(wrap_pyfunction!(miura_defect, module)?)?;
    Ok(())
}

/// A family of independent spatial jet symbols `prefix[0]`, `prefix[1]`, ... .
#[pyclass(
    frozen,
    eq,
    name = "EvolutionJet",
    module = "symrs.continuum.integrable_pde"
)]
#[derive(Clone, PartialEq)]
pub(super) struct PyEvolutionJet(p::EvolutionJet);

#[pymethods]
impl PyEvolutionJet {
    #[new]
    fn new(prefix: String) -> Self {
        Self(p::EvolutionJet::new(prefix))
    }

    /// The jet symbol of the requested spatial order.
    fn at(&self, order: usize) -> PyExpr {
        PyExpr::from_expr(self.0.at(order))
    }

    /// Total spatial derivative of an autonomous expression.
    fn dx(&self, expression: Scalar) -> PyResult<PyExpr> {
        self.0
            .dx(&expression.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Evolutionary time derivative under `du/dt = rhs`.
    fn dt(&self, expression: Scalar, rhs: Scalar) -> PyResult<PyExpr> {
        self.0
            .dt(&expression.0, &rhs.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Evolutionary time derivative with a caller-supplied total spatial derivative.
    fn dt_with(&self, expression: Scalar, rhs: Scalar, dx: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        with_derivation(dx, |derivation| {
            self.0.dt_with(&expression.0, &rhs.0, derivation)
        })
        .map(PyExpr::from_expr)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\text{{Evolution jet}}\quad\left({}, {}, {}, \ldots\right)",
            latex(&self.0.at(0)),
            latex(&self.0.at(1)),
            latex(&self.0.at(2))
        ))
    }
}

impl PyEvolutionJet {
    pub(super) fn native(&self) -> &p::EvolutionJet {
        &self.0
    }
}

/// A scalar differential operator in left-normal form `sum a_k D_x^k`.
#[pyclass(
    frozen,
    eq,
    name = "DifferentialOperator",
    module = "symrs.continuum.integrable_pde"
)]
#[derive(Clone, PartialEq)]
struct PyDifferentialOperator(p::DifferentialOperator);

#[pymethods]
impl PyDifferentialOperator {
    /// Constructs the operator from coefficients in ascending derivative order.
    #[new]
    fn new(coefficients: Vec<Scalar>) -> Self {
        Self(p::DifferentialOperator::new(
            coefficients
                .into_iter()
                .map(|value| value.0)
                .collect::<Vec<_>>(),
        ))
    }

    #[getter]
    fn coefficients(&self) -> Vec<PyExpr> {
        self.0
            .coefficients()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Tests whether every coefficient is certified zero on its domain.
    fn is_zero(&self) -> PyResult<bool> {
        self.0.is_zero().map_err(symrs_error)
    }

    /// Ordered composition `self o right` using the exact Leibniz rule.
    fn compose(&self, right: &PyDifferentialOperator, dx: &Bound<'_, PyAny>) -> PyResult<Self> {
        with_derivation(dx, |derivation| self.0.compose(&right.0, derivation)).map(Self)
    }

    /// Commutator `[self, right]` in the same coefficient algebra.
    fn commutator(&self, right: &PyDifferentialOperator, dx: &Bound<'_, PyAny>) -> PyResult<Self> {
        with_derivation(dx, |derivation| self.0.commutator(&right.0, derivation)).map(Self)
    }

    /// Builds `L_t - [A, L]` with ordinary coordinate derivatives of coefficients.
    fn lax_residual(
        &self,
        evolution: &PyDifferentialOperator,
        x: Variable,
        t: Variable,
    ) -> PyResult<Self> {
        self.0
            .lax_residual(&evolution.0, &x.0, &t.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Builds `L_t - [A, L]` for caller-supplied spatial and time derivations.
    fn lax_residual_with(
        &self,
        evolution: &PyDifferentialOperator,
        dx: &Bound<'_, PyAny>,
        dt: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        with_derivations(dx, dt, |spatial, temporal| {
            self.0.lax_residual_with(&evolution.0, spatial, temporal)
        })
        .map(Self)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&operator_latex(&self.0))
    }
}

/// KdV Lax operators for `u_t + 6 u u_x + u_xxx = 0`.
#[pyclass(frozen, name = "KdvLaxPair", module = "symrs.continuum.integrable_pde")]
struct PyKdvLaxPair(p::KdvLaxPair);

#[pymethods]
impl PyKdvLaxPair {
    /// The spectral and evolution operators `(L, A)`.
    fn operators(&self) -> (PyDifferentialOperator, PyDifferentialOperator) {
        let (spectral, evolution) = self.0.operators();
        (
            PyDifferentialOperator(spectral.clone()),
            PyDifferentialOperator(evolution.clone()),
        )
    }

    /// Computes `L_t - [A, L]` with the supplied formal time derivative of `u`.
    fn residual(&self, u_t: Scalar) -> PyResult<PyDifferentialOperator> {
        self.0
            .residual(&u_t.0)
            .map(PyDifferentialOperator)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let (spectral, evolution) = self.0.operators();
        inline_math(&format!(
            r"\begin{{aligned}}L &= {}\\ A &= {}\end{{aligned}}",
            operator_latex(spectral),
            operator_latex(evolution)
        ))
    }

    fn __repr__(&self) -> String {
        let (spectral, evolution) = self.0.operators();
        format!(
            "KdvLaxPair(spectral_order={}, evolution_order={})",
            spectral.coefficients().len().saturating_sub(1),
            evolution.coefficients().len().saturating_sub(1)
        )
    }
}

/// Boussinesq Lax operators for `L = D_x^3 + u D_x + w`.
#[pyclass(
    frozen,
    name = "BoussinesqLaxPair",
    module = "symrs.continuum.integrable_pde"
)]
struct PyBoussinesqLaxPair(p::BoussinesqLaxPair);

#[pymethods]
impl PyBoussinesqLaxPair {
    /// The spectral and evolution operators `(L, A)`.
    fn operators(&self) -> (PyDifferentialOperator, PyDifferentialOperator) {
        let (spectral, evolution) = self.0.operators();
        (
            PyDifferentialOperator(spectral.clone()),
            PyDifferentialOperator(evolution.clone()),
        )
    }

    /// Computes `L_t - [A, L]` with two independent jet families.
    fn residual(&self, u_t: Scalar, w_t: Scalar) -> PyResult<PyDifferentialOperator> {
        self.0
            .residual(&u_t.0, &w_t.0)
            .map(PyDifferentialOperator)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let (spectral, evolution) = self.0.operators();
        inline_math(&format!(
            r"\begin{{aligned}}L &= {}\\ A &= {}\end{{aligned}}",
            operator_latex(spectral),
            operator_latex(evolution)
        ))
    }

    fn __repr__(&self) -> String {
        let (spectral, evolution) = self.0.operators();
        format!(
            "BoussinesqLaxPair(spectral_order={}, evolution_order={})",
            spectral.coefficients().len().saturating_sub(1),
            evolution.coefficients().len().saturating_sub(1)
        )
    }
}

fn operator_latex(operator: &p::DifferentialOperator) -> String {
    if operator.is_zero().unwrap_or(false) {
        return "0".into();
    }
    operator
        .coefficients()
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, c)| !c.is_zero())
        .map(|(order, c)| {
            let coefficient = latex(c);
            match order {
                0 => format!(r"\left({coefficient}\right)"),
                1 => format!(r"\left({coefficient}\right)\partial_x"),
                n => format!(r"\left({coefficient}\right)\partial_x^{{{n}}}"),
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// Constructs `L = D_x^2 + u`, `A = -4D_x^3 - 6u D_x - 3u_x`.
#[pyfunction]
fn kdv_lax_pair(u: &PyEvolutionJet) -> PyKdvLaxPair {
    PyKdvLaxPair(p::kdv_lax_pair(&u.0))
}

/// Constructs `L = D_x^3 + u D_x + w`, `A = D_x^2 + 2u/3`.
#[pyfunction]
fn boussinesq_lax_pair(u: &PyEvolutionJet, w: &PyEvolutionJet) -> PyResult<PyBoussinesqLaxPair> {
    p::boussinesq_lax_pair(&u.0, &w.0)
        .map(PyBoussinesqLaxPair)
        .map_err(symrs_error)
}

#[pyfunction]
fn kdv_residual(u: &PyEvolutionJet, u_t: Scalar) -> PyExpr {
    PyExpr::from_expr(p::kdv_residual(&u.0, &u_t.0))
}

#[pyfunction]
fn mkdv_residual(v: &PyEvolutionJet, v_t: Scalar) -> PyExpr {
    PyExpr::from_expr(p::mkdv_residual(&v.0, &v_t.0))
}

/// The Miura map `u = -v^2 - v_x` for the defocusing mKdV sign convention.
#[pyfunction]
fn miura_transform(v: &PyEvolutionJet) -> PyExpr {
    PyExpr::from_expr(p::miura_transform(&v.0))
}

/// Builds the off-shell identity `KdV[u] + (D_x + 2v) mKdV[v]` after the Miura substitution.
#[pyfunction]
fn miura_defect(v: &PyEvolutionJet, v_t: Scalar) -> PyResult<PyExpr> {
    p::miura_defect(&v.0, &v_t.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
