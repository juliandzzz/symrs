//! Certified Kovacic classification of second-order homogeneous linear ODEs.

use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::diffeq::{
    KovacicCase, KovacicOutcome, KovacicSolution, solve_kovacic as classify,
};

use crate::coerce::{Scalar, Variable, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::solvers::format_condition;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyKovacicResult>()?;
    module.add_class::<PyKovacicSolution>()?;
    module.add_function(wrap_pyfunction!(solve_kovacic, module)?)
}

/// The exact classification of a homogeneous linear ODE with rational coefficients.
#[pyclass(frozen, name = "KovacicResult", module = "symrs.ode")]
struct PyKovacicResult {
    solution: Option<Py<PyKovacicSolution>>,
}

#[pymethods]
impl PyKovacicResult {
    fn _repr_html_(&self, py: Python<'_>) -> String {
        let Some(solution) = &self.solution else {
            return html::card("Kovacic classification", "Non-Liouvillian", &[]);
        };
        let solution = solution.borrow(py);
        let mut rows = vec![("Case", solution.case().to_string())];
        if let Some(power) = solution.symmetric_power() {
            rows.push(("Symmetric power", power.to_string()));
        }
        html::card("Kovacic classification", "Liouvillian", &rows)
    }

    /// Whether a Liouvillian solution exists.
    #[getter]
    fn is_liouvillian(&self) -> bool {
        self.solution.is_some()
    }

    /// The certified witness, or None after all Liouvillian cases are excluded.
    #[getter]
    fn solution(&self, py: Python<'_>) -> Option<Py<PyKovacicSolution>> {
        self.solution
            .as_ref()
            .map(|solution| solution.clone_ref(py))
    }
}

/// A local solution by quadrature, represented by a certified Riccati polynomial.
#[pyclass(frozen, name = "KovacicSolution", module = "symrs.ode")]
struct PyKovacicSolution(Box<KovacicSolution>);

#[pymethods]
impl PyKovacicSolution {
    fn _repr_latex_(&self, py: Python<'_>) -> String {
        let (coefficients, gauge) = py.detach(|| {
            (
                self.0.riccati_polynomial(),
                self.0.gauge_logarithmic_derivative(),
            )
        });
        let coefficients = coefficients
            .iter()
            .map(latex)
            .collect::<Vec<_>>()
            .join(", ");
        let gauge = latex(&gauge);
        inline_math(&format!(
            r"\text{{Riccati coefficients (ascending): }}\left({coefficients}\right)\quad \text{{Gauge log derivative: }}{gauge}"
        ))
    }

    /// The first applicable Kovacic case: rational (1), quadratic (2), or finite group (3).
    #[getter]
    fn case(&self) -> u8 {
        match self.0.case() {
            KovacicCase::RationalRiccati => 1,
            KovacicCase::QuadraticRiccati => 2,
            KovacicCase::FiniteGroup { .. } => 3,
        }
    }

    /// The finite-group symmetric power (4, 6, or 12), or None for cases 1 and 2.
    #[getter]
    fn symmetric_power(&self) -> Option<usize> {
        match self.0.case() {
            KovacicCase::FiniteGroup { symmetric_power } => Some(symmetric_power),
            KovacicCase::RationalRiccati | KovacicCase::QuadraticRiccati => None,
        }
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.0.variable().name()))
    }

    /// Monic square-free polynomial coefficients in ascending powers of the Riccati root w.
    fn riccati_polynomial(&self, py: Python<'_>) -> Vec<PyExpr> {
        wrap_exprs(py.detach(|| self.0.riccati_polynomial()))
    }

    /// The logarithmic derivative g = -a/2 of the gauge factor, so y = exp(integral(w + g)).
    #[getter]
    fn gauge_logarithmic_derivative(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gauge_logarithmic_derivative())
    }

    #[getter]
    fn domain_conditions(&self) -> Vec<String> {
        self.0
            .domain_conditions()
            .iter()
            .map(format_condition)
            .collect()
    }

    /// Recheck the Riccati certificate exactly.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(symrs_error)
    }
}

/// Classify y'' + a*y' + b*y = 0 for a,b rational in x.
/// Invalid coefficients or computations that do not establish a classification raise ValueError.
#[pyfunction]
fn solve_kovacic(py: Python<'_>, a: Scalar, b: Scalar, x: Variable) -> PyResult<PyKovacicResult> {
    let outcome = py
        .detach(|| classify(&a.0, &b.0, &x.0))
        .map_err(symrs_error)?;
    let solution = match outcome {
        KovacicOutcome::Liouvillian(solution) => Some(Py::new(py, PyKovacicSolution(solution))?),
        KovacicOutcome::NonLiouvillian => None,
    };
    Ok(PyKovacicResult { solution })
}
