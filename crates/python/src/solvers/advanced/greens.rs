//! Verified boundary Green kernels and spacetime fundamental solutions.
use crate::coerce::{Scalar, Variable};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::Assumptions;
use symrs::math::diffeq::greens::{
    self, BoundaryCondition, FundamentalSolution, GreenKernel, GreenLimits, PdeOperator,
    SpacetimeCoordinates, SturmLiouvilleProblem,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGreenKernel>()?;
    module.add_class::<PyFundamentalSolution>()?;
    module.add_function(wrap_pyfunction!(sturm_liouville_green, module)?)?;
    module.add_function(wrap_pyfunction!(laplace_fundamental_solution, module)?)?;
    module.add_function(wrap_pyfunction!(heat_fundamental_solution, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "GreenKernel", module = "symrs.solvers")]
struct PyGreenKernel(GreenKernel);

#[pymethods]
impl PyGreenKernel {
    #[getter]
    fn x_le_source(&self) -> PyExpr {
        PyExpr::from_expr(self.0.x_le_source.clone())
    }
    #[getter]
    fn x_ge_source(&self) -> PyExpr {
        PyExpr::from_expr(self.0.x_ge_source.clone())
    }
    #[getter]
    fn normalization(&self) -> PyExpr {
        PyExpr::from_expr(self.0.normalization.clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"G(x,s)=\begin{{cases}}{} & x\le s \\ {} & x\ge s\end{{cases}}",
            latex(&self.0.x_le_source),
            latex(&self.0.x_ge_source)
        ))
    }
}

#[pyfunction]
#[pyo3(signature = (coordinate, source, interval, p, q, basis, *, neumann=(false,false)))]
#[expect(
    clippy::too_many_arguments,
    reason = "Python signature lists the Sturm–Liouville problem data"
)]
fn sturm_liouville_green(
    py: Python<'_>,
    coordinate: Variable,
    source: Variable,
    interval: [Scalar; 2],
    p: Scalar,
    q: Scalar,
    basis: [Scalar; 2],
    neumann: (bool, bool),
) -> PyResult<PyGreenKernel> {
    let boundary = [neumann.0, neumann.1].map(|is_neumann| {
        if is_neumann {
            BoundaryCondition::Neumann
        } else {
            BoundaryCondition::Dirichlet
        }
    });
    let problem = SturmLiouvilleProblem {
        coordinate: coordinate.0,
        interval: interval.map(|v| v.0),
        p: p.0,
        q: q.0,
        boundary,
        basis: basis.map(|v| v.0),
    };
    py.detach(|| {
        greens::sturm_liouville_green(
            &problem,
            &source.0,
            &Assumptions::new(),
            GreenLimits::default(),
        )
    })
    .map(PyGreenKernel)
    .map_err(symrs_error)
}

#[pyclass(frozen, name = "FundamentalSolution", module = "symrs.solvers")]
struct PyFundamentalSolution(FundamentalSolution);

#[pymethods]
impl PyFundamentalSolution {
    #[getter]
    fn dimension(&self) -> u32 {
        self.0.dimension()
    }
    #[getter]
    fn regular_part(&self) -> Option<(String, PyExpr)> {
        self.0
            .regular_part()
            .map(|(region, value)| (format!("{region:?}"), PyExpr::from_expr(value.clone())))
    }
    #[getter]
    fn shell(&self) -> Option<PyExpr> {
        self.0.shell().cloned().map(PyExpr::from_expr)
    }
    #[getter]
    fn support(&self) -> String {
        format!("{:?}", self.0.support())
    }
    fn classical_residual(&self, py: Python<'_>) -> PyResult<Option<PyExpr>> {
        py.detach(|| self.0.classical_residual(GreenLimits::default()))
            .map(|v| v.map(PyExpr::from_expr))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Fundamental solution",
            "Distributional Green function",
            &[
                ("Dimension", self.0.dimension().to_string()),
                ("Support", self.support()),
            ],
        )
    }
}

#[pyfunction]
fn laplace_fundamental_solution(
    py: Python<'_>,
    dimension: u32,
    radius: Variable,
) -> PyResult<PyFundamentalSolution> {
    py.detach(|| {
        greens::fundamental_solution(
            PdeOperator::Laplace,
            dimension,
            SpacetimeCoordinates::Radial(radius.0),
            &Assumptions::new(),
            GreenLimits::default(),
        )
    })
    .map(PyFundamentalSolution)
    .map_err(symrs_error)
}
#[pyfunction]
fn heat_fundamental_solution(
    py: Python<'_>,
    dimension: u32,
    radius: Variable,
    time: Variable,
    diffusivity: Scalar,
) -> PyResult<PyFundamentalSolution> {
    py.detach(|| {
        greens::fundamental_solution(
            PdeOperator::Heat {
                diffusivity: diffusivity.0,
            },
            dimension,
            SpacetimeCoordinates::RadialTime {
                radius: radius.0,
                time: time.0,
            },
            &Assumptions::new(),
            GreenLimits::default(),
        )
    })
    .map(PyFundamentalSolution)
    .map_err(symrs_error)
}
