//! Exact standard-form LP chambers and symbolic basis certificates.

use std::sync::Arc;

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use symrs::math::solving::linear_program::LinearProgramLimits;
use symrs::math::solving::parametric_lp::{
    self, ParametricBasisCertificate, ParametricLp, ParametricLpChamber, ParametricLpDomain,
    ParametricLpLimits, ParametricLpOutcome, ParametricLpSolution,
};
use symrs::{RationalFunction, RealAlgebraic};

use crate::coerce::{self, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::math::real_geometry::{PyRealAlgebraic, PyRealFormula};
use crate::support::{PyErrorMapping, symrs_error};

pub(in crate::math) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyParametricLpLimits>()?;
    module.add_class::<PyParametricLpSolution>()?;
    module.add_class::<PyParametricLpChamber>()?;
    module.add_class::<PyParametricBasisCertificate>()?;
    module.add_function(wrap_pyfunction!(solve_parametric_lp, module)?)?;
    module.add_function(wrap_pyfunction!(certify_parametric_basis, module)?)
}

/// Solve max objective·x subject to matrix·x = rhs and x >= 0 over one real parameter.
///
/// Finite bounds are exact rationals. Closed endpoints appear as point chambers;
/// input poles are excluded even when an endpoint is closed.
#[pyfunction]
#[pyo3(signature = (matrix, rhs, objective, parameter, *, lower=None, upper=None, lower_closed=false, upper_closed=false, limits=None))]
#[allow(clippy::too_many_arguments)] // The Python API names each interval bound and its inclusion flag.
fn solve_parametric_lp(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    objective: &Bound<'_, PyAny>,
    parameter: Variable,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
    lower_closed: bool,
    upper_closed: bool,
    limits: Option<&PyParametricLpLimits>,
) -> PyResult<PyParametricLpSolution> {
    let limits = PyParametricLpLimits::native(limits);
    let domain = ParametricLpDomain {
        lower: lower.map(coerce::rational).transpose()?,
        upper: upper.map(coerce::rational).transpose()?,
        lower_closed,
        upper_closed,
    };
    let problem = read_problem(py, matrix, rhs, objective, limits, Some(limits.lp_limits))?;
    py.detach(|| {
        parametric_lp::solve_parametric_lp(&problem, &parameter.0, domain, limits)
            .map(PyParametricLpSolution::from)
    })
    .map_err(PyErrorMapping::into_py_err)
}

/// Derive conditions for a zero-based column basis to certify an optimum.
/// Supply one column per independent row, as returned by `solve_linear_program`.
/// All original equations are checked and dual multipliers retain the input row order.
/// Supply a real formula to decide whether those conditions hold throughout its domain.
#[pyfunction]
#[pyo3(signature = (matrix, rhs, objective, basis, *, domain=None, limits=None))]
fn certify_parametric_basis(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    objective: &Bound<'_, PyAny>,
    basis: &Bound<'_, PyAny>,
    domain: Option<&PyRealFormula>,
    limits: Option<&PyParametricLpLimits>,
) -> PyResult<PyParametricBasisCertificate> {
    let limits = PyParametricLpLimits::native(limits);
    let basis = bounded_items(
        basis,
        limits.max_variables.min(limits.max_constraints),
        "basis",
        |i| i.extract::<usize>(),
    )?;
    let problem = read_problem(py, matrix, rhs, objective, limits, None)?;
    let domain = domain.map(PyRealFormula::scoped);
    py.detach(|| {
        parametric_lp::certify_parametric_basis(&problem, &basis, domain.as_deref(), limits)
    })
    .map(PyParametricBasisCertificate)
    .map_err(PyErrorMapping::into_py_err)
}

/// Input and chamber limits, with separate per-solve simplex limits prefixed by `lp_`.
#[pyclass(frozen, name = "ParametricLpLimits", module = "symrs")]
#[derive(Clone, Copy, Debug, Default)]
struct PyParametricLpLimits(ParametricLpLimits);

crate::support::py_limits! {
    PyParametricLpLimits(ParametricLpLimits);
    fields {
        max_chambers: usize,
        max_variables: usize,
        max_constraints: usize,
        max_polynomial_degree: usize,
        max_coefficient_bits: u64,
        lp_max_variables: usize => lp_limits.max_variables,
        lp_max_constraints: usize => lp_limits.max_constraints,
        lp_max_pivots: usize => lp_limits.max_pivots,
        lp_max_tableau_cells: usize => lp_limits.max_tableau_cells,
        lp_max_coefficient_bits: u64 => lp_limits.max_coefficient_bits,
    }
    html("ParametricLpLimits", "Symbolic and simplex budgets") |limits| {
        "Chambers" => limits.max_chambers,
        "Variables" => limits.max_variables,
        "Constraints" => limits.max_constraints,
        "Polynomial degree" => limits.max_polynomial_degree,
        "Coefficient bits" => limits.max_coefficient_bits,
        "Simplex variables" => limits.lp_limits.max_variables,
        "Simplex constraints" => limits.lp_limits.max_constraints,
        "Simplex pivots" => limits.lp_limits.max_pivots,
        "Tableau cells" => limits.lp_limits.max_tableau_cells,
        "Simplex coefficient bits" => limits.lp_limits.max_coefficient_bits,
    }
}

#[pymethods]
impl PyParametricLpLimits {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"m\le {},\quad n\le {},\quad N_{{\rm chambers}}\le {},\quad N_{{\rm pivots}}\le {}",
            self.max_constraints(),
            self.max_variables(),
            self.max_chambers(),
            self.lp_max_pivots()
        ))
    }
}

/// Ordered open intervals and singleton points, excluding the listed input poles.
#[pyclass(frozen, name = "ParametricLpSolution", module = "symrs")]
struct PyParametricLpSolution {
    #[pyo3(get)]
    parameter: PyExpr,
    #[pyo3(get)]
    chambers: Vec<PyParametricLpChamber>,
    poles: Vec<RealAlgebraic>,
}

impl From<ParametricLpSolution> for PyParametricLpSolution {
    fn from(solution: ParametricLpSolution) -> Self {
        Self {
            parameter: PyExpr::from_expr(solution.parameter.into()),
            chambers: solution
                .chambers
                .into_iter()
                .map(|cell| PyParametricLpChamber(Arc::new(cell)))
                .collect(),
            poles: solution.poles,
        }
    }
}

#[pymethods]
impl PyParametricLpSolution {
    #[getter]
    fn poles(&self) -> Vec<PyRealAlgebraic> {
        self.poles
            .iter()
            .cloned()
            .map(PyRealAlgebraic::from)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "ParametricLpSolution",
            "Exact chamber decomposition",
            &[
                ("Parameter", self.parameter.inner.to_string()),
                ("Chambers", self.chambers.len().to_string()),
                ("Excluded poles", self.poles.len().to_string()),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\operatorname{{LP}}({}):\quad {}\text{{ chambers}},\quad {}\text{{ poles}}",
            latex(&self.parameter.inner),
            self.chambers.len(),
            self.poles.len()
        ))
    }
}

/// One open interval or singleton. Vector witnesses are empty outside the applicable status.
#[pyclass(frozen, name = "ParametricLpChamber", module = "symrs")]
#[derive(Clone)]
struct PyParametricLpChamber(Arc<ParametricLpChamber>);

#[pymethods]
impl PyParametricLpChamber {
    /// Exact left endpoint; None denotes negative infinity.
    #[getter]
    fn lower(&self) -> Option<PyRealAlgebraic> {
        self.0.lower.clone().map(PyRealAlgebraic::from)
    }

    /// Exact right endpoint; None denotes positive infinity.
    #[getter]
    fn upper(&self) -> Option<PyRealAlgebraic> {
        self.0.upper.clone().map(PyRealAlgebraic::from)
    }

    #[getter]
    fn is_point(&self) -> bool {
        self.0.is_point
    }

    /// One of "optimal", "infeasible", and "unbounded".
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0.outcome {
            ParametricLpOutcome::Optimal(_) => "optimal",
            ParametricLpOutcome::Infeasible { .. } => "infeasible",
            ParametricLpOutcome::Unbounded { .. } => "unbounded",
        }
    }

    /// Full sign conditions and basis data, or None unless optimal.
    #[getter]
    fn certificate(&self) -> Option<PyParametricBasisCertificate> {
        self.optimal().cloned().map(PyParametricBasisCertificate)
    }

    #[getter]
    fn basis(&self) -> Vec<usize> {
        self.optimal()
            .map_or_else(Vec::new, |cert| cert.basis.clone())
    }

    #[getter]
    fn rows(&self) -> Vec<usize> {
        self.optimal()
            .map_or_else(Vec::new, |cert| cert.rows.clone())
    }

    #[getter]
    fn primal(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, self.optimal().map_or(&[], |cert| &cert.primal))
    }

    #[getter]
    fn dual(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, self.optimal().map_or(&[], |cert| &cert.dual))
    }

    #[getter]
    fn reduced_costs(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, self.optimal().map_or(&[], |cert| &cert.reduced_costs))
    }

    #[getter]
    fn objective(&self) -> PyResult<Option<PyExpr>> {
        self.optimal()
            .map(|cert| expression(&cert.objective))
            .transpose()
    }

    #[getter]
    fn determinant(&self) -> PyResult<Option<PyExpr>> {
        self.optimal()
            .map(|cert| expression(&cert.determinant))
            .transpose()
    }

    /// Farkas multipliers on an infeasible chamber.
    #[getter]
    fn multipliers(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        match &self.0.outcome {
            ParametricLpOutcome::Infeasible { multipliers } => expressions(py, multipliers),
            _ => Ok(Vec::new()),
        }
    }

    /// Feasible base point of an unbounded ray.
    #[getter]
    fn feasible_point(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        match &self.0.outcome {
            ParametricLpOutcome::Unbounded { feasible_point, .. } => {
                expressions(py, feasible_point)
            }
            _ => Ok(Vec::new()),
        }
    }

    /// Nonnegative feasible direction with strictly positive objective gain.
    #[getter]
    fn improving_ray(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        match &self.0.outcome {
            ParametricLpOutcome::Unbounded { improving_ray, .. } => expressions(py, improving_ray),
            _ => Ok(Vec::new()),
        }
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![
            ("Cell", self.kind().to_owned()),
            (
                "Lower",
                self.0
                    .lower
                    .as_ref()
                    .map_or_else(|| "−∞".to_owned(), ToString::to_string),
            ),
            (
                "Upper",
                self.0
                    .upper
                    .as_ref()
                    .map_or_else(|| "∞".to_owned(), ToString::to_string),
            ),
        ];
        if let Some(cert) = self.optimal() {
            rows.push(("Objective", cert.objective.to_string()));
        }
        html::card("ParametricLpChamber", self.status(), &rows)
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let mut body = format!(r"\text{{{}: {}}}", self.kind(), self.status());
        if let Some(value) = self.objective()? {
            body.push_str(r"\quad z^* = ");
            body.push_str(&latex(&value.inner));
        }
        Ok(inline_math(&body))
    }
}

impl PyParametricLpChamber {
    fn optimal(&self) -> Option<&ParametricBasisCertificate> {
        match &self.0.outcome {
            ParametricLpOutcome::Optimal(cert) => Some(cert),
            _ => None,
        }
    }

    fn kind(&self) -> &'static str {
        if self.is_point() {
            "Point"
        } else {
            "Open interval"
        }
    }
}

/// Rational-function witnesses and exact sign conditions for a fixed LP basis.
#[pyclass(frozen, name = "ParametricBasisCertificate", module = "symrs")]
struct PyParametricBasisCertificate(ParametricBasisCertificate);

#[pymethods]
impl PyParametricBasisCertificate {
    /// Zero-based basic variable indices.
    #[getter]
    fn basis(&self) -> Vec<usize> {
        self.0.basis.clone()
    }

    /// Zero-based independent constraint rows.
    #[getter]
    fn rows(&self) -> Vec<usize> {
        self.0.rows.clone()
    }

    #[getter]
    fn primal(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, &self.0.primal)
    }

    #[getter]
    fn dual(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, &self.0.dual)
    }

    #[getter]
    fn reduced_costs(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        expressions(py, &self.0.reduced_costs)
    }

    #[getter]
    fn objective(&self) -> PyResult<PyExpr> {
        expression(&self.0.objective)
    }

    #[getter]
    fn determinant(&self) -> PyResult<PyExpr> {
        expression(&self.0.determinant)
    }

    /// Each (n, d, op) requires d != 0 and n/d op 0.
    #[getter]
    fn conditions(&self, py: Python<'_>) -> Vec<(PyExpr, PyExpr, String)> {
        py.detach(|| {
            self.0
                .conditions
                .iter()
                .map(|(value, op)| {
                    (
                        PyExpr::from_expr(value.numerator().to_expr()),
                        PyExpr::from_expr(value.denominator().to_expr()),
                        op.to_string(),
                    )
                })
                .collect()
        })
    }

    /// Whether the basis is valid on the domain; without one, None unless an equation contradicts it.
    #[getter]
    fn certified(&self) -> Option<bool> {
        self.0.certified
    }

    fn _repr_html_(&self) -> String {
        let status = match self.certified() {
            Some(true) => "Valid throughout the domain",
            Some(false) => "Not valid throughout the domain",
            None => "Conditional",
        };
        html::card(
            "ParametricBasisCertificate",
            status,
            &[
                ("Basis", format!("{:?}", self.0.basis)),
                ("Rows", format!("{:?}", self.0.rows)),
                ("Determinant", self.0.determinant.to_string()),
                ("Objective", self.0.objective.to_string()),
                ("Conditions", self.0.conditions.len().to_string()),
            ],
        )
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        Ok(inline_math(&format!(
            r"\det B = {},\quad z_B = {}",
            latex(&self.determinant()?.inner),
            latex(&self.objective()?.inner)
        )))
    }
}

fn read_problem(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    objective: &Bound<'_, PyAny>,
    limits: ParametricLpLimits,
    simplex: Option<LinearProgramLimits>,
) -> PyResult<ParametricLp> {
    let objective = bounded_items(
        objective,
        limits.max_variables,
        "objective",
        PyExpr::coerce_expr,
    )?;
    let rhs = bounded_items(rhs, limits.max_constraints, "rhs", PyExpr::coerce_expr)?;
    // Stand-alone basis certification does not allocate a simplex tableau.
    if let Some(simplex) = simplex {
        simplex
            .check_dimensions(objective.len(), rhs.len())
            .map_err(|error| parametric_lp::ParametricLpError::from(error).into_py_err())?;
    }
    let matrix = bounded_items(matrix, limits.max_constraints, "matrix", |row| {
        bounded_items(row, limits.max_variables, "matrix row", PyExpr::coerce_expr)
    })?;
    py.detach(|| ParametricLp::from_expressions(&matrix, &rhs, &objective))
        .map_err(PyErrorMapping::into_py_err)
}

fn bounded_items<T>(
    input: &Bound<'_, PyAny>,
    limit: usize,
    name: &str,
    convert: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let mut values = Vec::new();
    for item in coerce::items(input)? {
        symrs::check_cancelled().map_err(symrs_error)?;
        let item = item?;
        if values.len() == limit {
            return Err(PyOverflowError::new_err(format!(
                "{name} exceeds the dimension limit of {limit}"
            )));
        }
        values.push(convert(&item)?);
    }
    Ok(values)
}

fn expressions(py: Python<'_>, values: &[RationalFunction]) -> PyResult<Vec<PyExpr>> {
    py.detach(|| values.iter().map(expression).collect())
}

fn expression(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyList;

    #[test]
    fn python_limits_preserve_keyword_only_nested_budgets() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let class = py.get_type::<PyParametricLpLimits>();
            let error = class.call1((2,)).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("max_variables", 0)?;
            kwargs.set_item("lp_max_variables", 77)?;
            kwargs.set_item("lp_max_pivots", py.None())?;
            let limits = class.call((), Some(&kwargs))?;
            assert_eq!(limits.getattr("max_variables")?.extract::<usize>()?, 0);
            assert_eq!(limits.getattr("lp_max_variables")?.extract::<usize>()?, 77);
            assert_eq!(
                limits.getattr("lp_max_pivots")?.extract::<usize>()?,
                LinearProgramLimits::default().max_pivots
            );
            let html = limits.call_method0("_repr_html_")?.extract::<String>()?;
            assert!(html.contains("Simplex variables") && html.contains("77"));
            Ok(())
        })
    }

    #[test]
    fn chamber_bounds_expose_the_callers_parameter_to_python() {
        Python::initialize();
        Python::attach(|py| {
            for name in ["D", "h"] {
                let parameter = symrs::Symbol::new(name);
                let row = PyList::new(py, [1, 1]).unwrap();
                let matrix = PyList::new(py, [&row]).unwrap();
                let rhs = PyList::new(py, [1]).unwrap();
                let objective = PyList::new(
                    py,
                    [
                        PyExpr::from_expr(symrs::parse_expr(&format!("{name}^2-2")).unwrap()),
                        PyExpr::from_expr(symrs::Expr::integer(0)),
                    ],
                )
                .unwrap();
                let solution = solve_parametric_lp(
                    py,
                    &matrix,
                    &rhs,
                    &objective,
                    Variable(parameter.clone()),
                    Some(&rhs.get_item(0).unwrap()),
                    None,
                    true,
                    false,
                    None,
                )
                .unwrap();
                assert_eq!(solution.chambers.len(), 4);
                for bound in [solution.chambers[1].lower(), solution.chambers[1].upper()] {
                    let root = Py::new(py, bound.unwrap()).unwrap();
                    let polynomial = root.bind(py).getattr("defining_polynomial").unwrap();
                    let expression = polynomial.extract::<PyRef<'_, PyExpr>>().unwrap();
                    let poly = symrs::Polynomial::from_expr(&expression.inner).unwrap();
                    assert_eq!(poly.variables(), std::slice::from_ref(&parameter));
                }
            }
        });
    }

    #[test]
    fn simplex_budget_is_checked_before_reading_the_parametric_matrix() {
        Python::initialize();
        Python::attach(|py| {
            let vector = PyList::new(py, [1]).unwrap();
            let matrix = PyList::new(py, [&vector]).unwrap();
            let limits = ParametricLpLimits::default()
                .with_lp_limits(LinearProgramLimits::default().with_max_tableau_cells(0));
            let result = read_problem(
                py,
                py.None().bind(py),
                &vector,
                &vector,
                limits,
                Some(limits.lp_limits),
            );
            let Err(error) = result else {
                panic!("expected a tableau limit")
            };
            assert!(error.is_instance_of::<PyOverflowError>(py));
            assert!(read_problem(py, &matrix, &vector, &vector, limits, None).is_ok());
        });
    }
}
