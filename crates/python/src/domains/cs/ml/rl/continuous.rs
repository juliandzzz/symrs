//! Stochastic HJB residuals and certified discounted entropy LQR.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::SymbolicExprMatrix;
use symrs_ml::rl::continuous::{
    ContinuousRlError, EntropyLqr, EntropyLqrSolution, FiniteActionHjb, HjbAction, HjbResidual,
};

use crate::coerce::{
    Rows, Scalar, Variable, expressions, guarded_matrix_rows, matrix, rational, scalars, variables,
};
use crate::core::PyExpr;
use crate::math::sde::parse_convention;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHjbAction>()?;
    module.add_class::<PyFiniteActionHjb>()?;
    module.add_class::<PyHjbResidual>()?;
    module.add_class::<PyEntropyLqr>()?;
    module.add_class::<PyEntropyLqrSolution>()
}

#[pyclass(frozen, name = "HjbAction", module = "symrs.ml.rl")]
struct PyHjbAction(HjbAction);

#[pymethods]
impl PyHjbAction {
    #[new]
    #[pyo3(signature = (drift, diffusion, reward, *, convention="ito"))]
    fn new(
        py: Python<'_>,
        drift: Vec<Scalar>,
        diffusion: Vec<Vec<Scalar>>,
        reward: Scalar,
        convention: &str,
    ) -> PyResult<Self> {
        let convention = parse_convention(convention)?;
        py.detach(|| {
            Ok(Self(HjbAction::new(
                convention,
                scalars(drift),
                matrix(diffusion)?,
                reward.0,
            )))
        })
    }
}

#[pyclass(frozen, name = "FiniteActionHjb", module = "symrs.ml.rl")]
struct PyFiniteActionHjb(FiniteActionHjb);

#[pymethods]
impl PyFiniteActionHjb {
    #[new]
    fn new(
        py: Python<'_>,
        states: Vec<Variable>,
        time: Variable,
        discount: &Bound<'_, PyAny>,
        actions: Vec<Py<PyHjbAction>>,
    ) -> PyResult<Self> {
        let discount = rational(discount)?;
        py.detach(|| {
            let actions = actions
                .iter()
                .map(|action| action.get().0.clone())
                .collect();
            FiniteActionHjb::new(&variables(states), time.0, discount, actions)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    fn residual(&self, py: Python<'_>, value: Scalar) -> PyResult<PyHjbResidual> {
        py.detach(|| self.0.residual(&value.0))
            .map(PyHjbResidual)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "HjbResidual", module = "symrs.ml.rl")]
struct PyHjbResidual(HjbResidual);

#[pymethods]
impl PyHjbResidual {
    fn action_candidates(&self) -> Vec<PyExpr> {
        expressions(self.0.action_candidates().iter().cloned())
    }

    fn hard(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.hard()))
    }

    fn soft(&self, py: Python<'_>, temperature: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let temperature = rational(temperature)?;
        py.detach(|| self.0.soft(temperature))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// Owns the Python LQR inputs because the native problem borrows the matrices.
#[pyclass(frozen, name = "EntropyLqr", module = "symrs.ml.rl")]
struct PyEntropyLqr {
    a: SymbolicExprMatrix,
    b: SymbolicExprMatrix,
    q: SymbolicExprMatrix,
    r: SymbolicExprMatrix,
    noise: SymbolicExprMatrix,
    discount: BigRational,
    temperature: BigRational,
}

impl PyEntropyLqr {
    fn native(&self) -> Result<EntropyLqr<'_>, ContinuousRlError> {
        EntropyLqr::new(
            &self.a,
            &self.b,
            &self.q,
            &self.r,
            &self.noise,
            self.discount.clone(),
            self.temperature.clone(),
        )
    }
}

type MatrixInput = Vec<Vec<Scalar>>;

#[pymethods]
impl PyEntropyLqr {
    /// Prepares the CARE problem using the state and control weights `(Q, R)`.
    #[new]
    #[pyo3(signature = (a, b, weights, noise, *, discount, temperature))]
    fn new(
        py: Python<'_>,
        a: MatrixInput,
        b: MatrixInput,
        weights: (MatrixInput, MatrixInput),
        noise: MatrixInput,
        discount: &Bound<'_, PyAny>,
        temperature: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (discount, temperature) = (rational(discount)?, rational(temperature)?);
        let (q, r) = weights;
        py.detach(|| {
            let problem = Self {
                a: matrix(a)?,
                b: matrix(b)?,
                q: matrix(q)?,
                r: matrix(r)?,
                noise: matrix(noise)?,
                discount,
                temperature,
            };
            problem.native().map_err(symrs_error)?;
            Ok(problem)
        })
    }

    fn solve(&self, py: Python<'_>) -> PyResult<PyEntropyLqrSolution> {
        py.detach(|| self.native()?.solve())
            .map(PyEntropyLqrSolution)
            .map_err(symrs_error)
    }

    fn certify_candidate(&self, py: Python<'_>, p: MatrixInput) -> PyResult<PyEntropyLqrSolution> {
        py.detach(|| {
            let p = matrix(p)?;
            self.native()
                .and_then(|problem| problem.certify_candidate(&p))
                .map(PyEntropyLqrSolution)
                .map_err(symrs_error)
        })
    }
}

#[pyclass(frozen, name = "EntropyLqrSolution", module = "symrs.ml.rl")]
struct PyEntropyLqrSolution(EntropyLqrSolution);

#[pymethods]
impl PyEntropyLqrSolution {
    fn riccati_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.riccati_matrix()))
    }

    fn mean(&self, py: Python<'_>, state: MatrixInput) -> PyResult<Rows> {
        py.detach(|| {
            let mean = self.0.mean(&matrix(state)?).map_err(symrs_error)?;
            guarded_matrix_rows(&mean)
        })
    }

    fn control_covariance(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.control_covariance()))
    }

    fn value_offset(&self) -> PyExpr {
        PyExpr::from_expr(self.0.value_offset().clone())
    }
}
