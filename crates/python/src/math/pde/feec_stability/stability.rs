//! Exact Runge–Kutta certificates and finite-difference stability.

use crate::coerce::{
    Scalar, expr_rational, expr_rational_rows, expr_rationals, fraction, fractions, wrap_exprs,
};
use crate::core::{PyExpr, latex::inline_math};
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigInt;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::discretize::stability::{
    ButcherTableau, LinearUpdate, RootedTree, StabilityFunction, StandardDifferenceScheme,
    VonNeumannAmplification, von_neumann_amplification,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyButcherTableau>()?;
    module.add_class::<PyStabilityFunction>()?;
    module.add_class::<PyRootedTree>()?;
    module.add_class::<PyLinearUpdate>()?;
    module.add_class::<PyVonNeumannAmplification>()?;
    module.add_function(wrap_pyfunction!(cfl_interval, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "ButcherTableau", module = "symrs.pde")]
struct PyButcherTableau(ButcherTableau);

#[pymethods]
impl PyButcherTableau {
    #[new]
    fn new(a: Vec<Vec<Scalar>>, b: Vec<Scalar>, c: Vec<Scalar>) -> PyResult<Self> {
        let a = expr_rational_rows(a)?;
        ButcherTableau::new(a, expr_rationals(b)?, expr_rationals(c)?)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn euler() -> Self {
        Self(ButcherTableau::euler())
    }
    #[staticmethod]
    fn midpoint() -> Self {
        Self(ButcherTableau::midpoint())
    }
    #[staticmethod]
    fn heun() -> Self {
        Self(ButcherTableau::heun())
    }
    #[staticmethod]
    fn rk4() -> Self {
        Self(ButcherTableau::rk4())
    }
    #[staticmethod]
    fn implicit_midpoint() -> Self {
        Self(ButcherTableau::implicit_midpoint())
    }
    #[staticmethod]
    fn radau_iia() -> Self {
        Self(ButcherTableau::radau_iia())
    }
    #[staticmethod]
    fn gauss_legendre_two_stage() -> Self {
        Self(ButcherTableau::gauss_legendre_two_stage())
    }
    #[getter]
    fn a(&self) -> Vec<Vec<PyExpr>> {
        self.0.a().into_iter().map(wrap_exprs).collect()
    }
    #[getter]
    fn b(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.b())
    }
    #[getter]
    fn c(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.c())
    }
    fn stability_function(&self, py: Python<'_>) -> PyResult<PyStabilityFunction> {
        py.detach(|| self.0.stability_function())
            .map(PyStabilityFunction)
            .map_err(symrs_error)
    }
    fn is_algebraically_stable(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_algebraically_stable())
            .map_err(symrs_error)
    }
    fn elementary_weight(&self, py: Python<'_>, tree: &PyRootedTree) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.elementary_weight(&tree.0)))
    }
    fn verifies_order(&self, py: Python<'_>, order: usize) -> PyResult<bool> {
        check_tree_bound(order)?;
        Ok(py.detach(|| self.0.verifies_order(order)))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Butcher tableau",
            "Runge–Kutta method",
            &[("Stages", self.0.b().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "StabilityFunction", module = "symrs.pde")]
struct PyStabilityFunction(StabilityFunction);

#[pymethods]
impl PyStabilityFunction {
    #[getter]
    fn numerator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.numerator().coefficients())
    }
    #[getter]
    fn denominator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.denominator().coefficients())
    }
    fn e_polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.e_polynomial().coefficients())
    }
    fn is_a_stable(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_a_stable()).map_err(symrs_error)
    }
    fn is_l_stable(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_l_stable()).map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::table(
            &["Power", "Numerator", "Denominator"],
            &(0..self
                .0
                .numerator()
                .coefficients()
                .len()
                .max(self.0.denominator().coefficients().len()))
                .map(|i| {
                    vec![
                        i.to_string(),
                        self.0.numerator().coefficient(i).to_string(),
                        self.0.denominator().coefficient(i).to_string(),
                    ]
                })
                .collect::<Vec<_>>(),
        )
    }
}

#[pyclass(frozen, name = "RootedTree", module = "symrs.pde")]
struct PyRootedTree(RootedTree);

#[pymethods]
impl PyRootedTree {
    #[new]
    #[pyo3(signature = (branches=Vec::new()))]
    fn new(branches: Vec<PyRef<'_, Self>>) -> Self {
        Self(RootedTree::new(branches.into_iter().map(|t| t.0.clone())))
    }
    #[staticmethod]
    fn through_order(py: Python<'_>, order: usize) -> PyResult<Vec<Self>> {
        check_tree_bound(order)?;
        Ok(py
            .detach(|| RootedTree::through_order(order))
            .into_iter()
            .map(Self)
            .collect())
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    #[getter]
    fn density(&self) -> BigInt {
        self.0.density()
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"|t|={}\quad \gamma(t)={}",
            self.0.order(),
            self.0.density()
        ))
    }
}

#[pyclass(frozen, name = "LinearUpdate", module = "symrs.pde")]
struct PyLinearUpdate(LinearUpdate);

#[pymethods]
impl PyLinearUpdate {
    #[new]
    fn new(left: Vec<(i32, Scalar)>, right: Vec<(i32, Scalar)>) -> PyResult<Self> {
        let convert = |terms: Vec<(i32, Scalar)>| {
            terms
                .into_iter()
                .map(|(i, v)| Ok((i, expr_rational(&v.0)?)))
                .collect::<PyResult<Vec<_>>>()
        };
        LinearUpdate::new(convert(left)?, convert(right)?)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn standard(name: &str, parameter: Scalar) -> PyResult<Self> {
        Ok(Self(scheme(name)?.update(&expr_rational(&parameter.0)?)))
    }
    fn amplification(&self, py: Python<'_>) -> PyVonNeumannAmplification {
        PyVonNeumannAmplification(py.detach(|| von_neumann_amplification(&self.0)))
    }
    fn modified_equation(&self, py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
        fractions(
            py,
            py.detach(|| self.0.modified_equation(order))
                .map_err(symrs_error)?
                .coefficients(),
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(r"A(E)u^{n+1}=B(E)u^n")
    }
}

#[pyclass(frozen, name = "VonNeumannAmplification", module = "symrs.pde")]
struct PyVonNeumannAmplification(VonNeumannAmplification);

#[pymethods]
impl PyVonNeumannAmplification {
    fn components(&self, theta: Scalar) -> PyResult<(PyExpr, PyExpr)> {
        self.0
            .components(&theta.0)
            .map(|(a, b)| (PyExpr::from_expr(a), PyExpr::from_expr(b)))
            .map_err(symrs_error)
    }
    fn is_stable(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_stable()).map_err(symrs_error)
    }
    fn stability_gap(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.stability_gap().coefficients())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Fourier amplification",
            "Nonnegative gap certifies stability when the denominator has no poles",
            &[(
                "Gap coefficients",
                format!("{:?}", self.0.stability_gap().coefficients()),
            )],
        )
    }
}

#[pyfunction]
fn cfl_interval(py: Python<'_>, name: &str) -> PyResult<(Py<PyAny>, Option<Py<PyAny>>)> {
    let (a, b) = scheme(name)?.cfl_interval();
    Ok((
        fraction(py, &a)?,
        b.as_ref().map(|v| fraction(py, v)).transpose()?,
    ))
}

fn scheme(name: &str) -> PyResult<StandardDifferenceScheme> {
    use StandardDifferenceScheme::{
        CrankNicolsonHeat, FtcsHeat, LaxFriedrichs, LaxWendroff, Upwind,
    };
    match name {
        "ftcs_heat" => Ok(FtcsHeat),
        "crank_nicolson_heat" => Ok(CrankNicolsonHeat),
        "lax_friedrichs" => Ok(LaxFriedrichs),
        "lax_wendroff" => Ok(LaxWendroff),
        "upwind" => Ok(Upwind),
        _ => Err(PyValueError::new_err("unknown standard difference scheme")),
    }
}
fn check_tree_bound(order: usize) -> PyResult<()> {
    if order > 10 {
        return Err(PyValueError::new_err(
            "rooted tree enumeration is limited to order 10",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use symrs::{DomainCondition, Expr};

    #[test]
    fn stability_requires_unconditional_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let one = Expr::integer(1);
            let guarded = one.with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
            let err = PyLinearUpdate::standard("upwind", Scalar(guarded))
                .err()
                .unwrap();
            assert!(err.is_instance_of::<PyValueError>(py));
            let update = PyLinearUpdate::standard("upwind", Scalar(one)).unwrap();
            assert!(update.amplification(py).is_stable(py).unwrap());
        });
    }
}
