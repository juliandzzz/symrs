//! Exact Fredholm and Volterra integral equation solvers.
use crate::coerce::{Scalar, Variable, expr_rational, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::diffeq::integral_eq::{
    self, FredholmKernel, FredholmSolution, NeumannLimits, VolterraConvolution, VolterraKind,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFredholmKernel>()?;
    module.add_class::<PyFredholmSolution>()?;
    module.add_class::<PyVolterraConvolution>()?;
    module.add_function(wrap_pyfunction!(volterra_neumann_resolvent, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "FredholmKernel", module = "symrs.solvers")]
struct PyFredholmKernel(FredholmKernel);

#[pymethods]
impl PyFredholmKernel {
    #[new]
    fn new(
        py: Python<'_>,
        x: Variable,
        t: Variable,
        bounds: (Scalar, Scalar),
        factors: Vec<(Scalar, Scalar)>,
    ) -> PyResult<Self> {
        let (a, b) = bounds;
        let bounds = (expr_rational(&a.0)?, expr_rational(&b.0)?);
        py.detach(|| {
            FredholmKernel::new(
                x.0,
                t.0,
                bounds,
                factors.into_iter().map(|(a, b)| (a.0, b.0)).collect(),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    fn solve(
        &self,
        py: Python<'_>,
        forcing: Scalar,
        coupling: Scalar,
    ) -> PyResult<PyFredholmSolution> {
        py.detach(|| self.0.solve(&forcing.0, &coupling.0))
            .map(PyFredholmSolution)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card("Fredholm kernel", "Exact degenerate kernel", &[])
    }
}

#[pyclass(frozen, name = "FredholmSolution", module = "symrs.solvers")]
struct PyFredholmSolution(FredholmSolution);

#[pymethods]
impl PyFredholmSolution {
    #[getter]
    fn is_unique(&self) -> bool {
        matches!(self.0, FredholmSolution::Unique(_))
    }
    #[getter]
    fn particular(&self) -> PyExpr {
        PyExpr::from_expr(match &self.0 {
            FredholmSolution::Unique(v) => v.clone(),
            FredholmSolution::Singular { particular, .. } => particular.clone(),
        })
    }
    #[getter]
    fn homogeneous_basis(&self) -> Vec<PyExpr> {
        match &self.0 {
            FredholmSolution::Unique(_) => Vec::new(),
            FredholmSolution::Singular {
                homogeneous_basis, ..
            } => wrap_exprs(homogeneous_basis.iter().cloned()),
        }
    }
    #[getter]
    fn compatibility(&self) -> Vec<PyExpr> {
        match &self.0 {
            FredholmSolution::Unique(_) => Vec::new(),
            FredholmSolution::Singular { compatibility, .. } => {
                wrap_exprs(compatibility.iter().cloned())
            }
        }
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Fredholm solution",
            "Particular solution and compatibility conditions",
            &[("Unique", self.is_unique().to_string())],
        )
    }
}

#[pyclass(frozen, name = "VolterraConvolution", module = "symrs.solvers")]
struct PyVolterraConvolution(VolterraConvolution);

#[pymethods]
impl PyVolterraConvolution {
    #[new]
    fn new(py: Python<'_>, time: Variable, frequency: Variable, kernel: Scalar) -> PyResult<Self> {
        py.detach(|| VolterraConvolution::new(time.0, frequency.0, &kernel.0))
            .map(Self)
            .map_err(symrs_error)
    }
    #[pyo3(signature = (forcing, coupling=None))]
    fn solve_laplace(
        &self,
        py: Python<'_>,
        forcing: Scalar,
        coupling: Option<Scalar>,
    ) -> PyResult<PyExpr> {
        let kind = match coupling {
            None => VolterraKind::First,
            Some(coupling) => VolterraKind::Second {
                coupling: expr_rational(&coupling.0)?,
            },
        };
        py.detach(|| self.0.solve_laplace(&forcing.0, &kind))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Volterra convolution",
            "Exact one-sided Laplace transform",
            &[],
        )
    }
}

#[pyfunction]
fn volterra_neumann_resolvent(
    py: Python<'_>,
    kernel: Scalar,
    x: Variable,
    t: Variable,
    coupling: Scalar,
    terms: usize,
) -> PyResult<PyExpr> {
    py.detach(|| {
        integral_eq::volterra_neumann_resolvent(
            &kernel.0,
            &x.0,
            &t.0,
            &coupling.0,
            terms,
            NeumannLimits::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}
