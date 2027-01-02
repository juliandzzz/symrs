//! On-demand symmetric field jets and determining equations for point and contact symmetries.

use crate::coerce::{Scalar, Variable, scalars, symbols, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::pde::{
    DeterminingSystem, FieldJetSpace, JetGenerator, JetSystem, PdeAnalysisError,
};
use symrs::{Expr, Symbol};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFieldJetSpace>()?;
    module.add_class::<PyJetSystem>()?;
    module.add_class::<PyDeterminingSystem>()
}

/// Finite-order chart with independent axes, fields and optional constant parameters.
#[pyclass(frozen, name = "FieldJetSpace", module = "symrs.pde")]
struct PyFieldJetSpace(FieldJetSpace);

#[pymethods]
impl PyFieldJetSpace {
    #[new]
    #[pyo3(signature=(axes, fields, order, *, parameters=None))]
    fn new(
        axes: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
        order: usize,
        parameters: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        FieldJetSpace::with_parameters(
            symbols(axes)?,
            symbols(fields)?,
            order,
            parameters.map(symbols).transpose()?.unwrap_or_default(),
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn axes(&self) -> Vec<PyExpr> {
        symbol_exprs(self.0.axes())
    }
    #[getter]
    fn fields(&self) -> Vec<PyExpr> {
        symbol_exprs(self.0.fields())
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// Coordinate for a zero-based field index and one derivative count per axis.
    fn coordinate(&self, field: usize, orders: Vec<usize>) -> PyResult<PyExpr> {
        self.0
            .coordinate(field, &orders)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn total_derivative(
        &self,
        py: Python<'_>,
        expression: Scalar,
        orders: Vec<usize>,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.0.total_derivative(&expression.0, &orders))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn divergence(&self, py: Python<'_>, components: Vec<Scalar>) -> PyResult<PyExpr> {
        py.detach(|| self.0.divergence(&scalars(components)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Field jet space",
            "Symmetric mixed partials",
            &[
                ("Axes", self.0.axes().len().to_string()),
                ("Fields", self.0.fields().len().to_string()),
                ("Order", self.order().to_string()),
            ],
        )
    }
}

fn symbol_exprs(values: &[Symbol]) -> Vec<PyExpr> {
    wrap_exprs(values.iter().map(Expr::from))
}

/// Simultaneous equations (principal jet, right hand side), with no principals on the right.
#[pyclass(frozen, name = "JetSystem", module = "symrs.pde")]
struct PyJetSystem {
    chart: FieldJetSpace,
    equations: Vec<(Expr, Expr)>,
}

#[pymethods]
impl PyJetSystem {
    #[new]
    fn new(
        py: Python<'_>,
        jet: &PyFieldJetSpace,
        equations: Vec<(Scalar, Scalar)>,
    ) -> PyResult<Self> {
        let system = Self {
            chart: jet.0.clone(),
            equations: equations
                .into_iter()
                .map(|(lhs, rhs)| (lhs.0, rhs.0))
                .collect(),
        };
        py.detach(|| system.view().map(|_| ()))
            .map_err(symrs_error)?;
        Ok(system)
    }

    #[getter]
    fn residuals(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.view()
                .map(|s| wrap_exprs(s.residuals().iter().cloned()))
        })
        .map_err(symrs_error)
    }

    /// Test a point generator with components along the axes and fields respectively.
    fn invariance_residuals(
        &self,
        py: Python<'_>,
        base: Vec<Scalar>,
        vertical: Vec<Scalar>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let generator = JetGenerator::point(&self.chart, scalars(base), scalars(vertical))?;
            self.view()?.invariance_residuals(&generator)
        })
        .map(wrap_exprs)
        .map_err(symrs_error)
    }

    /// Extract equations in axis, then field order. With degree, also solve in polynomials.
    #[pyo3(signature=(unknowns,*,degree=None))]
    fn point_determining(
        &self,
        py: Python<'_>,
        unknowns: &Bound<'_, PyAny>,
        degree: Option<usize>,
    ) -> PyResult<PyDeterminingSystem> {
        let unknowns = symbols(unknowns)?;
        py.detach(|| {
            let system = self.view()?;
            PyDeterminingSystem::extract(system.point_determining(unknowns)?, degree)
        })
        .map_err(symrs_error)
    }

    /// Extract scalar contact equations, with one momentum label per axis.
    #[pyo3(signature=(h,momenta,*,degree=None))]
    fn contact_determining(
        &self,
        py: Python<'_>,
        h: Variable,
        momenta: &Bound<'_, PyAny>,
        degree: Option<usize>,
    ) -> PyResult<PyDeterminingSystem> {
        let momenta = symbols(momenta)?;
        py.detach(|| {
            let system = self.view()?;
            PyDeterminingSystem::extract(system.contact_determining(h.0, momenta)?, degree)
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Jet system",
            "Solved principal derivatives",
            &[("Equations", self.equations.len().to_string())],
        )
    }
}

impl PyJetSystem {
    // The Rust view borrows its chart; keep Python ownership independent of that borrow.
    fn view(&self) -> Result<JetSystem<'_>, PdeAnalysisError> {
        JetSystem::new(&self.chart, &self.equations)
    }
}

/// Linear determining equations and optionally a checked polynomial symmetry basis.
#[pyclass(frozen, name = "DeterminingSystem", module = "symrs.pde")]
struct PyDeterminingSystem {
    functions: FieldJetSpace,
    equations: Vec<Expr>,
    basis: Option<Vec<Generator>>,
}

type Generator<T = Expr> = (Vec<T>, Vec<T>);

impl PyDeterminingSystem {
    fn extract(
        system: DeterminingSystem<'_>,
        degree: Option<usize>,
    ) -> Result<Self, PdeAnalysisError> {
        let basis = degree
            .map(|n| system.polynomial_basis(n))
            .transpose()?
            .map(|generators| {
                generators
                    .into_iter()
                    .map(|g| (g.base().to_vec(), g.vertical().to_vec()))
                    .collect()
            });
        Ok(Self {
            functions: system.functions().clone(),
            equations: system.equations().to_vec(),
            basis,
        })
    }
}

#[pymethods]
impl PyDeterminingSystem {
    #[getter]
    fn functions(&self) -> PyFieldJetSpace {
        PyFieldJetSpace(self.functions.clone())
    }
    #[getter]
    fn equations(&self) -> Vec<PyExpr> {
        wrap_exprs(self.equations.iter().cloned())
    }
    /// Pairs of horizontal and vertical components, or None when degree was omitted.
    #[getter]
    fn basis(&self) -> Option<Vec<Generator<PyExpr>>> {
        self.basis.as_ref().map(|basis| {
            basis
                .iter()
                .map(|(base, vertical)| {
                    (
                        wrap_exprs(base.iter().cloned()),
                        wrap_exprs(vertical.iter().cloned()),
                    )
                })
                .collect()
        })
    }

    fn _repr_html_(&self) -> String {
        card(
            "Determining system",
            "Linear equations for infinitesimal symmetries",
            &[
                ("Equations", self.equations.len().to_string()),
                ("Unknowns", self.functions.fields().len().to_string()),
            ],
        )
    }
}
