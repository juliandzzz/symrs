//! Exact higher-order Euler–Lagrange and endpoint variations.
use crate::coerce::{Rows, Scalar, Variable, scalars, variables, wrap_exprs};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::diffeq::variational::{JetSpace, VariationalProblem};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyVariationalJet>()?;
    module.add_class::<PyVariationalProblem>()?;
    Ok(())
}

#[pyclass(frozen, name = "VariationalJet", module = "symrs.solvers")]
struct PyVariationalJet(JetSpace);

#[pymethods]
impl PyVariationalJet {
    #[new]
    #[pyo3(signature = (axes, fields, parameters=Vec::new()))]
    fn new(
        axes: Vec<Variable>,
        fields: Vec<Variable>,
        parameters: Vec<Variable>,
    ) -> PyResult<Self> {
        JetSpace::new(variables(axes), variables(fields), variables(parameters))
            .map(Self)
            .map_err(symrs_error)
    }
    fn coordinate(&self, field: Variable, orders: Vec<usize>) -> PyResult<PyExpr> {
        self.0
            .coordinate(&field.0, &orders)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Variational jet",
            "Coordinates for symmetric partial derivatives",
            &[
                ("Axes", self.0.axes().len().to_string()),
                ("Fields", self.0.fields().len().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, name = "VariationalProblem", module = "symrs.solvers")]
struct PyVariationalProblem {
    jet: JetSpace,
    order: usize,
    density: Expr,
}

#[pymethods]
impl PyVariationalProblem {
    #[new]
    fn new(jet: &PyVariationalJet, order: usize, density: Scalar) -> PyResult<Self> {
        VariationalProblem::new(&jet.0, order, density.0.clone()).map_err(symrs_error)?;
        Ok(Self {
            jet: jet.0.clone(),
            order,
            density: density.0,
        })
    }
    fn euler_lagrange(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.problem()?
                .euler_lagrange()
                .map(wrap_exprs)
                .map_err(symrs_error)
        })
    }
    fn endpoint_terms(&self, py: Python<'_>) -> PyResult<(Rows, PyExpr)> {
        py.detach(|| {
            let endpoint = self.problem()?.endpoint_terms().map_err(symrs_error)?;
            Ok((
                endpoint
                    .momenta()
                    .iter()
                    .map(|row| wrap_exprs(row.iter().cloned()))
                    .collect(),
                PyExpr::from_expr(endpoint.time_coefficient().clone()),
            ))
        })
    }
    fn jacobi(&self, py: Python<'_>, direction: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.problem()?
                .jacobi(&scalars(direction))
                .map(wrap_exprs)
                .map_err(symrs_error)
        })
    }
    fn isoperimetric_euler_lagrange(
        &self,
        py: Python<'_>,
        constraints: Vec<(Variable, Scalar)>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let constraints: Vec<_> = constraints
                .into_iter()
                .map(|(multiplier, constraint)| (multiplier.0, constraint.0))
                .collect();
            self.problem()?
                .isoperimetric_augmentation(&constraints)
                .and_then(|v| v.euler_lagrange())
                .map(wrap_exprs)
                .map_err(symrs_error)
        })
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\mathcal{{S}}=\int {}", latex(&self.density)))
    }
}

impl PyVariationalProblem {
    fn problem(&self) -> PyResult<VariationalProblem<'_>> {
        VariationalProblem::new(&self.jet, self.order, self.density.clone()).map_err(symrs_error)
    }
}
