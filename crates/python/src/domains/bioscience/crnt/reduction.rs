//! Exact quasi-steady-state reduction in explicitly scaled coordinates.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::CadLimits;
use symrs::{Expr, RationalFunction, RealAlgebraic, Symbol};
use symrs_crnt::{network::Species, reduction as native};

use super::{ReactionNetwork, fraction_map, rational_point};
use crate::coerce::{Scalar, Variable, scalars};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex, symbol_latex},
};
use crate::display::html;
use crate::math::real_geometry::PyRealFormula;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FastSlowSystem>()?;
    module.add_class::<ReducedSystem>()?;
    module.add_class::<ScaledConservationLaw>()
}

#[pymethods]
impl ReactionNetwork {
    /// Apply a formal epsilon to the derivatives of the named species.
    fn fast_slow_system(
        &self,
        py: Python<'_>,
        fast_species: Vec<String>,
    ) -> PyResult<FastSlowSystem> {
        FastSlowSystem::from_network(py, self, fast_species)
    }
}

/// An explicitly scaled rational slow–fast vector field.
#[pyclass(frozen, module = "symrs.crnt")]
struct FastSlowSystem(native::FastSlowSystem);

#[pymethods]
impl FastSlowSystem {
    #[new]
    #[pyo3(signature = (slow, fast, positive=Vec::new()))]
    fn new(
        py: Python<'_>,
        slow: Vec<(Variable, Scalar)>,
        fast: Vec<(Variable, Scalar)>,
        positive: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::FastSlowSystem::new(chart(slow), chart(fast), scalars(positive))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Apply coordinate scaling to the mass-action RHS, without inferring physical timescales.
    #[staticmethod]
    fn from_network(
        py: Python<'_>,
        network: &ReactionNetwork,
        fast_species: Vec<String>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let fast: Vec<_> = fast_species
                .iter()
                .map(|name| Species::new(name))
                .collect::<Result<_, _>>()
                .map_err(symrs_error)?;
            native::FastSlowSystem::from_network(network.as_native(), &fast)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn slow_equations(&self) -> Vec<(String, PyExpr)> {
        chart_equations(self.0.slow_equations())
    }

    #[getter]
    fn fast_equations(&self) -> Vec<(String, PyExpr)> {
        chart_equations(self.0.fast_equations())
    }

    #[getter]
    fn parameters(&self) -> Vec<String> {
        self.0
            .parameters()
            .iter()
            .map(|name| name.name().to_owned())
            .collect()
    }

    /// Solve the fast equations for a regular rational critical graph.
    fn reduce(&self, py: Python<'_>) -> PyResult<ReducedSystem> {
        py.detach(|| {
            self.0
                .reduce(SymbolicMatrixLimits::default())
                .map(ReducedSystem)
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let equations = self
                .0
                .slow_equations()
                .iter()
                .map(|(key, rhs)| equation_latex(key, r"\dot", rhs))
                .chain(
                    self.0
                        .fast_equations()
                        .iter()
                        .map(|(key, rhs)| equation_latex(key, r"\varepsilon \dot", rhs)),
                );
            aligned(equations)
        })
    }
}

/// The exact regular critical graph and reduced slow vector field.
#[pyclass(frozen, module = "symrs.crnt")]
struct ReducedSystem(native::ReducedSystem);

#[pymethods]
impl ReducedSystem {
    #[getter]
    fn fast_graph(&self, py: Python<'_>) -> PyResult<BTreeMap<String, PyExpr>> {
        py.detach(|| rational_expressions(self.0.fast_graph()))
    }

    #[getter]
    fn slow_odes(&self, py: Python<'_>) -> PyResult<BTreeMap<String, PyExpr>> {
        py.detach(|| rational_expressions(self.0.slow_odes()))
    }

    #[getter]
    fn coordinates(&self) -> Vec<String> {
        self.0
            .coordinates()
            .iter()
            .map(|name| name.name().to_owned())
            .collect()
    }

    #[getter]
    fn domain(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.domain().clone().into())
    }

    #[getter]
    fn conservation_laws(&self) -> Vec<ScaledConservationLaw> {
        self.0
            .conservation_laws()
            .iter()
            .cloned()
            .map(ScaledConservationLaw)
            .collect()
    }

    /// Return the subset of the admissible graph with a Hurwitz fast Jacobian.
    fn fast_hurwitz_locus(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.fast_hurwitz_locus().into())
    }

    /// Test fast linear attraction at a complete admissible rational point.
    fn fast_hurwitz_at(&self, py: Python<'_>, point: BTreeMap<String, Scalar>) -> PyResult<bool> {
        py.detach(|| {
            let point = rational_point(point)?
                .into_iter()
                .map(|(name, value)| {
                    RealAlgebraic::from_rational(value)
                        .map(|value| (name, value))
                        .map_err(symrs_error)
                })
                .collect::<PyResult<BTreeMap<_, _>>>()?;
            self.0
                .fast_hurwitz_at(&point, CadLimits::default())
                .map_err(symrs_error)
        })
    }

    /// Classify pointwise fast Hurwitz stability on the admissible part of a region.
    fn fast_hurwitz_on(&self, py: Python<'_>, region: &PyRealFormula) -> PyResult<&'static str> {
        py.detach(|| {
            self.0
                .fast_hurwitz_on(&region.scoped(), CadLimits::default())
                .map(|result| match result {
                    native::FastStabilityCoverage::EmptyDomain => "empty_domain",
                    native::FastStabilityCoverage::HurwitzEverywhere => "hurwitz_everywhere",
                    native::FastStabilityCoverage::NotHurwitzEverywhere => "not_hurwitz_everywhere",
                })
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let equations = self
                .0
                .fast_graph()
                .iter()
                .map(|(key, rhs)| (key, "", rhs))
                .chain(
                    self.0
                        .slow_odes()
                        .iter()
                        .map(|(key, rhs)| (key, r"\dot", rhs)),
                )
                .map(|(key, prefix, rhs)| {
                    rhs.to_expr()
                        .map(|rhs| equation_latex(key, prefix, &rhs))
                        .map_err(symrs_error)
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(aligned(equations))
        })
    }
}

/// Exact linear conservation law with epsilon multiplying its fast part.
#[pyclass(frozen, module = "symrs.crnt")]
struct ScaledConservationLaw(native::ScaledConservationLaw);

#[pymethods]
impl ScaledConservationLaw {
    #[getter]
    fn slow_weights(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<PyAny>>> {
        fraction_map(py, self.0.slow_weights())
    }

    #[getter]
    fn fast_weights(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<PyAny>>> {
        fraction_map(py, self.0.fast_weights())
    }

    #[getter]
    fn slow_limit_form(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.slow_limit_form()))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&latex(&self.0.slow_limit_form())))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let card = html::card(
                "Scaled conservation law",
                "Fast weights multiply epsilon",
                &[("Slow limit", inline_math(&latex(&self.0.slow_limit_form())))],
            );
            let rows = self
                .0
                .slow_weights()
                .iter()
                .map(|(name, weight)| ("Slow", name, weight))
                .chain(
                    self.0
                        .fast_weights()
                        .iter()
                        .map(|(name, weight)| ("Fast", name, weight)),
                )
                .map(|(scale, name, weight)| {
                    vec![scale.to_owned(), name.name().to_owned(), weight.to_string()]
                })
                .collect::<Vec<_>>();
            format!(
                "{card}{}",
                html::table(&["Scale", "Coordinate", "Weight"], &rows)
            )
        })
    }
}

fn chart(equations: Vec<(Variable, Scalar)>) -> Vec<(Symbol, Expr)> {
    equations
        .into_iter()
        .map(|(key, rhs)| (key.0, rhs.0))
        .collect()
}

fn chart_equations(equations: &[(Symbol, Expr)]) -> Vec<(String, PyExpr)> {
    equations
        .iter()
        .map(|(key, rhs)| (key.name().to_owned(), PyExpr::from_expr(rhs.clone())))
        .collect()
}

fn rational_expressions(
    values: &BTreeMap<Symbol, RationalFunction>,
) -> PyResult<BTreeMap<String, PyExpr>> {
    values
        .iter()
        .map(|(key, rhs)| {
            let rhs = rhs.to_expr().map_err(symrs_error)?;
            Ok((key.name().to_owned(), PyExpr::from_expr(rhs)))
        })
        .collect()
}

fn equation_latex(key: &Symbol, prefix: &str, rhs: &Expr) -> String {
    format!("{prefix}{{{}}} &= {}", symbol_latex(key.name()), latex(rhs))
}

fn aligned(rows: impl IntoIterator<Item = String>) -> String {
    let equations = rows.into_iter().collect::<Vec<_>>().join(r" \\ ");
    inline_math(&format!(r"\begin{{aligned}} {equations} \end{{aligned}}"))
}
