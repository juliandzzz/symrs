//! Linear and nonlinear control, exact H∞ certificates, and Hopf coefficients.

use pyo3::prelude::*;
use symrs::math::EliminationLimits;
use symrs::real_geometry::CadLimits;
use symrs_control::{hinf, hopf, nonlinear, riccati, routh, state_space};

use crate::coerce::{
    Rows, Scalar, Variable, expressions, guarded_matrix_rows, matrix, matrix_rows, scalars,
    variables,
};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, matrix_latex};
use crate::display::html;
use crate::math::real_geometry::PyRealFormula;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<StateSpace>()?;
    module.add_class::<RouthTable>()?;
    module.add_function(wrap_pyfunction!(solve_lyapunov, module)?)?;
    module.add_function(wrap_pyfunction!(solve_lqr, module)?)?;
    module.add_class::<FeedbackLinearization>()?;
    module.add_class::<HinfSolution>()?;
    module.add_class::<HinfHamiltonian>()?;
    module.add_class::<HinfFamily>()?;
    module.add_class::<HopfDerivatives>()?;
    module.add_class::<HopfResult>()?;
    module.add_function(wrap_pyfunction!(lie_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(feedback_linearize, module)?)?;
    module.add_function(wrap_pyfunction!(hinf_hamiltonian, module)?)?;
    module.add_function(wrap_pyfunction!(solve_hinf, module)?)?;
    module.add_function(wrap_pyfunction!(solve_bounded_real, module)?)?;
    module.add_function(wrap_pyfunction!(hinf_family, module)?)?;
    Ok(())
}

/// Linear time-invariant realization (A, B, C, D).
#[pyclass(frozen, module = "symrs.mechanics")]
pub(crate) struct StateSpace(state_space::StateSpace);

impl StateSpace {
    pub(crate) fn from_native(system: state_space::StateSpace) -> Self {
        Self(system)
    }
}

#[pymethods]
impl StateSpace {
    #[new]
    fn new(
        py: Python<'_>,
        a: Vec<Vec<Scalar>>,
        b: Vec<Vec<Scalar>>,
        c: Vec<Vec<Scalar>>,
        d: Vec<Vec<Scalar>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            state_space::StateSpace::new(matrix(a)?, matrix(b)?, matrix(c)?, matrix(d)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self) -> String {
        let [a, b, c, d] = self.0.matrices().map(matrix_latex);
        inline_math(&format!(
            r"\begin{{aligned}} \dot{{x}} &= Ax + Bu \\ y &= Cx + Du \\ A &= {a} \\ B &= {b} \\ C &= {c} \\ D &= {d} \end{{aligned}}"
        ))
    }

    #[getter]
    fn dimensions(&self) -> (usize, usize, usize) {
        self.0.dimensions()
    }

    fn transfer_matrix(&self, py: Python<'_>, variable: Variable) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.transfer_matrix(&variable.0).map_err(symrs_error)?))
    }

    /// Exact real Bode magnitude |H(iω)| of every transfer entry.
    /// `omega` is a real scalar; its declared domain guards are retained.
    fn magnitude_response(
        &self,
        py: Python<'_>,
        variable: Variable,
        omega: &Bound<'_, PyAny>,
    ) -> PyResult<Rows> {
        let omega = crate::coerce::expr(omega)?;
        py.detach(move || {
            let matrix = self
                .0
                .magnitude_response(&variable.0, &omega)
                .map_err(symrs_error)?;
            guarded_matrix_rows(&matrix)
        })
    }

    fn charpoly(&self, py: Python<'_>, variable: Variable) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .characteristic_polynomial(&variable.0)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Build the Routh table of the characteristic polynomial.
    fn routh(&self, py: Python<'_>) -> PyResult<RouthTable> {
        py.detach(|| self.0.routh())
            .map(RouthTable)
            .map_err(symrs_error)
    }

    fn controllability_rank(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.controllability_rank().map_err(symrs_error))
    }

    fn observability_rank(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.observability_rank().map_err(symrs_error))
    }

    fn ackermann_gain(&self, py: Python<'_>, desired: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .ackermann_gain(&scalars(desired))
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Solve the continuous-time Lyapunov equation AᵀP + PA = −Q.
    fn solve_lyapunov(&self, py: Python<'_>, q: Vec<Vec<Scalar>>) -> PyResult<Rows> {
        py.detach(|| {
            let solution = self.0.solve_lyapunov(&matrix(q)?).map_err(symrs_error)?;
            matrix_rows(&solution)
        })
    }

    /// Return the stabilizing Riccati solution and feedback gain (P, K).
    fn solve_lqr(
        &self,
        py: Python<'_>,
        q: Vec<Vec<Scalar>>,
        r: Vec<Vec<Scalar>>,
    ) -> PyResult<(Rows, Rows)> {
        py.detach(|| {
            let solution = self
                .0
                .solve_lqr(&matrix(q)?, &matrix(r)?)
                .map_err(symrs_error)?;
            lqr_rows(&solution)
        })
    }
}

/// Routh array for polynomial coefficients in descending degree order.
#[pyclass(frozen, module = "symrs.mechanics")]
pub(crate) struct RouthTable(routh::RouthTable);

impl From<routh::RouthTable> for RouthTable {
    fn from(value: routh::RouthTable) -> Self {
        Self(value)
    }
}

#[pymethods]
impl RouthTable {
    #[new]
    fn new(py: Python<'_>, coefficients: Vec<Scalar>) -> PyResult<Self> {
        py.detach(|| {
            routh::RouthTable::new(&scalars(coefficients))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self) -> String {
        let degree = self.0.rows().len() - 1;
        let rows: Vec<_> = self
            .0
            .rows()
            .enumerate()
            .map(|(index, row)| {
                let power = match degree - index {
                    0 => inline_math("1"),
                    1 => inline_math("s"),
                    n => inline_math(&format!("s^{{{n}}}")),
                };
                std::iter::once(power)
                    .chain(row.iter().map(|entry| inline_math(&latex(entry))))
                    .collect::<Vec<_>>()
            })
            .collect();
        let columns: Vec<_> = (1..rows[0].len())
            .map(|column| format!("Column {column}"))
            .collect();
        let headers: Vec<_> = std::iter::once("Power")
            .chain(columns.iter().map(String::as_str))
            .collect();
        format!(
            "<section><strong>Routh table</strong>{}</section>",
            html::table(&headers, &rows)
        )
    }

    #[getter]
    fn rows(&self) -> Rows {
        self.0
            .rows()
            .map(|row| expressions(row.iter().cloned()))
            .collect()
    }

    /// First-column symbolic expressions whose positive signs are required.
    fn stability_inequalities(&self) -> Vec<PyExpr> {
        expressions(self.0.stability_inequalities().cloned())
    }

    /// Exact real formula for strict stability, including the coefficient
    /// domain (denominators and declared symbol assumptions).
    fn stability_region(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| self.0.stability_region())
            .map(PyRealFormula::from)
            .map_err(symrs_error)
    }

    /// Test whether all roots are strictly in the left half-plane. A table
    /// with free parameters is tested uniformly over its whole coefficient
    /// domain, including declared symbol assumptions.
    fn is_hurwitz(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_hurwitz().map_err(symrs_error))
    }

    /// Count roots strictly in the right half-plane, with multiplicity.
    /// Coefficients must not have unspecialized parameters.
    fn rhp_root_count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.rhp_root_count().map_err(symrs_error))
    }
}

#[pyfunction]
fn solve_lyapunov(py: Python<'_>, a: Vec<Vec<Scalar>>, q: Vec<Vec<Scalar>>) -> PyResult<Rows> {
    py.detach(|| {
        matrix_rows(&riccati::solve_lyapunov(&matrix(a)?, &matrix(q)?).map_err(symrs_error)?)
    })
}

/// Returns (stabilizing Riccati solution, feedback gain).
#[pyfunction]
fn solve_lqr(
    py: Python<'_>,
    a: Vec<Vec<Scalar>>,
    b: Vec<Vec<Scalar>>,
    q: Vec<Vec<Scalar>>,
    r: Vec<Vec<Scalar>>,
) -> PyResult<(Rows, Rows)> {
    py.detach(|| {
        let result = riccati::solve_lqr(&matrix(a)?, &matrix(b)?, &matrix(q)?, &matrix(r)?)
            .map_err(symrs_error)?;
        lqr_rows(&result)
    })
}

fn lqr_rows(solution: &riccati::LqrSolution) -> PyResult<(Rows, Rows)> {
    Ok((
        guarded_matrix_rows(solution.riccati_matrix())?,
        guarded_matrix_rows(solution.feedback_gain())?,
    ))
}

/// Certified local state feedback on the domain of the decoupling coefficient.
#[pyclass(frozen, module = "symrs.control")]
struct FeedbackLinearization(nonlinear::FeedbackLinearization);

#[pymethods]
impl FeedbackLinearization {
    #[getter]
    fn relative_degree(&self) -> usize {
        self.0.relative_degree()
    }

    /// The output and its drift Lie derivatives, through the relative degree.
    #[getter]
    fn drift_lie_derivatives(&self) -> Vec<PyExpr> {
        expressions(self.0.drift_lie_derivatives().iter().cloned())
    }

    #[getter]
    fn decoupling_coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.decoupling_coefficient().clone())
    }

    #[getter]
    fn control_law(&self) -> PyExpr {
        PyExpr::from_expr(self.0.control_law().clone())
    }

    /// Compute the symbolic residual of the commanded output derivative.
    fn closed_loop_residual(&self, py: Python<'_>, feedback: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.closed_loop_residual(&feedback.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// Compute the exact directional derivative of an output along a vector field.
#[pyfunction]
fn lie_derivative(
    py: Python<'_>,
    output: Scalar,
    vector: Vec<Scalar>,
    states: Vec<Variable>,
) -> PyResult<PyExpr> {
    py.detach(|| nonlinear::lie_derivative(&output.0, &scalars(vector), &variables(states)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Certify local linearizing feedback for x′ = f(x) + g(x)u, y = h(x).
#[pyfunction]
fn feedback_linearize(
    py: Python<'_>,
    states: Vec<Variable>,
    drift: Vec<Scalar>,
    input: Vec<Scalar>,
    output: Scalar,
    command: Variable,
) -> PyResult<FeedbackLinearization> {
    py.detach(|| {
        nonlinear::feedback_linearize(
            &variables(states),
            &scalars(drift),
            &scalars(input),
            &output.0,
            &command.0,
        )
    })
    .map(FeedbackLinearization)
    .map_err(symrs_error)
}

/// Exact Riccati matrix and gain for the feedback law u = −Kx.
#[pyclass(frozen, module = "symrs.control")]
struct HinfSolution(hinf::HinfSolution);

#[pymethods]
impl HinfSolution {
    #[getter]
    fn riccati_matrix(&self) -> PyResult<Rows> {
        matrix_rows(self.0.riccati_matrix())
    }

    #[getter]
    fn feedback_gain(&self) -> PyResult<Rows> {
        matrix_rows(self.0.feedback_gain())
    }
}

/// An exact normalized H∞ game Hamiltonian.
#[pyclass(frozen, module = "symrs.control")]
struct HinfHamiltonian(hinf::HinfHamiltonian);

#[pymethods]
impl HinfHamiltonian {
    #[getter]
    fn matrix(&self) -> PyResult<Rows> {
        matrix_rows(self.0.matrix())
    }

    /// Test for imaginary-axis eigenvalues, including zero.
    fn has_imaginary_axis_eigenvalue(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.has_imaginary_axis_eigenvalue())
    }
}

/// A conditional H∞ solution with a certifiable parameter region.
#[pyclass(frozen, module = "symrs.control")]
struct HinfFamily(hinf::HinfFamily);

#[pymethods]
impl HinfFamily {
    /// Return the exact formulas, valid only on the certified attenuation region.
    fn candidate(&self, py: Python<'_>) -> PyResult<HinfSolution> {
        py.detach(|| self.0.candidate())
            .map(HinfSolution)
            .map_err(symrs_error)
    }

    /// Eliminate the auxiliary algebraic variable and return a real formula.
    /// A larger Sylvester dimension limit can help with symbolic problems.
    #[pyo3(signature = (*, max_sylvester_dimension=None))]
    fn attenuation_region(
        &self,
        py: Python<'_>,
        max_sylvester_dimension: Option<usize>,
    ) -> PyResult<PyRealFormula> {
        let mut limits = CadLimits::default();
        if let Some(max_sylvester_dimension) = max_sylvester_dimension {
            limits = limits.with_elimination_limits(EliminationLimits {
                max_sylvester_dimension,
                ..EliminationLimits::default()
            });
        }
        py.detach(|| self.0.attenuation_region(limits))
            .map(PyRealFormula::from)
            .map_err(symrs_error)
    }
}

/// Construct the exact game Hamiltonian, even at the attenuation boundary.
/// Use one empty row per state in b_control for a fixed (uncontrolled) realization.
#[pyfunction]
fn hinf_hamiltonian(
    py: Python<'_>,
    a: Vec<Vec<Scalar>>,
    b_control: Vec<Vec<Scalar>>,
    b_disturbance: Vec<Vec<Scalar>>,
    q: Vec<Vec<Scalar>>,
    gamma: Scalar,
) -> PyResult<HinfHamiltonian> {
    py.detach(|| {
        hinf::hinf_hamiltonian(
            &matrix(a)?,
            &matrix(b_control)?,
            &matrix(b_disturbance)?,
            &matrix(q)?,
            &gamma.0,
        )
        .map(HinfHamiltonian)
        .map_err(symrs_error)
    })
}

/// Certify exact stabilizing H∞ feedback with strict attenuation below gamma.
/// Inputs must specialize to rationals; the plant must have one or two states.
#[pyfunction]
fn solve_hinf(
    py: Python<'_>,
    a: Vec<Vec<Scalar>>,
    b_control: Vec<Vec<Scalar>>,
    b_disturbance: Vec<Vec<Scalar>>,
    q: Vec<Vec<Scalar>>,
    gamma: Scalar,
) -> PyResult<HinfSolution> {
    py.detach(|| {
        hinf::solve_hinf(
            &matrix(a)?,
            &matrix(b_control)?,
            &matrix(b_disturbance)?,
            &matrix(q)?,
            &gamma.0,
        )
        .map(HinfSolution)
        .map_err(symrs_error)
    })
}

/// Certify strict bounded-real attenuation of a fixed realization.
/// Return its exact positive semidefinite Riccati matrix.
#[pyfunction]
fn solve_bounded_real(
    py: Python<'_>,
    a: Vec<Vec<Scalar>>,
    b_disturbance: Vec<Vec<Scalar>>,
    q: Vec<Vec<Scalar>>,
    gamma: Scalar,
) -> PyResult<Rows> {
    py.detach(|| {
        let p =
            hinf::solve_bounded_real(&matrix(a)?, &matrix(b_disturbance)?, &matrix(q)?, &gamma.0)
                .map_err(symrs_error)?;
        matrix_rows(&p)
    })
}

/// Construct a conditional H∞ solution with rational parameter dependence.
/// Use one empty row per state in b_control for a fixed (uncontrolled) realization.
#[pyfunction]
fn hinf_family(
    py: Python<'_>,
    a: Vec<Vec<Scalar>>,
    b_control: Vec<Vec<Scalar>>,
    b_disturbance: Vec<Vec<Scalar>>,
    q: Vec<Vec<Scalar>>,
    gamma: Scalar,
) -> PyResult<HinfFamily> {
    py.detach(|| {
        hinf::hinf_family(
            &matrix(a)?,
            &matrix(b_control)?,
            &matrix(b_disturbance)?,
            &matrix(q)?,
            &gamma.0,
        )
        .map(HinfFamily)
        .map_err(symrs_error)
    })
}

/// Exact first, second, and third derivatives at a rational equilibrium.
#[pyclass(frozen, module = "symrs.control")]
struct HopfDerivatives(hopf::HopfDerivatives);

#[pymethods]
impl HopfDerivatives {
    #[new]
    fn new(
        py: Python<'_>,
        states: Vec<Variable>,
        vector_field: Vec<Scalar>,
        equilibrium: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            hopf::HopfDerivatives::new(
                &variables(states),
                &scalars(vector_field),
                &scalars(equilibrium),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    fn jacobian(&self) -> PyResult<Rows> {
        matrix_rows(self.0.jacobian())
    }

    /// Contract the second derivative with two real directions.
    fn bilinear(&self, py: Python<'_>, u: Vec<Scalar>, v: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.bilinear(&scalars(u), &scalars(v)))
            .map(expressions)
            .map_err(symrs_error)
    }

    /// Contract the third derivative with three real directions.
    fn trilinear(
        &self,
        py: Python<'_>,
        u: Vec<Scalar>,
        v: Vec<Scalar>,
        w: Vec<Scalar>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.trilinear(&scalars(u), &scalars(v), &scalars(w)))
            .map(expressions)
            .map_err(symrs_error)
    }

    /// Compute the exact coefficient; each mode entry is a (real, imaginary) pair.
    fn first_lyapunov_coefficient(
        &self,
        py: Python<'_>,
        omega: Scalar,
        mode: Vec<[Scalar; 2]>,
    ) -> PyResult<HopfResult> {
        py.detach(|| {
            let mode: Vec<_> = mode
                .into_iter()
                .map(|[real, imag]| [real.0, imag.0])
                .collect();
            self.0.first_lyapunov_coefficient(&omega.0, &mode)
        })
        .map(HopfResult)
        .map_err(symrs_error)
    }
}

/// Exact first Lyapunov coefficient and classification by its sign.
#[pyclass(frozen, module = "symrs.control")]
pub(crate) struct HopfResult(hopf::HopfResult);

impl From<symrs_control::hopf::HopfResult> for HopfResult {
    fn from(value: symrs_control::hopf::HopfResult) -> Self {
        Self(value)
    }
}

#[pymethods]
impl HopfResult {
    fn _repr_html_(&self) -> String {
        html::card(
            "Hopf result",
            "Exact first Lyapunov coefficient",
            &[
                (
                    "First Lyapunov coefficient",
                    inline_math(&latex(self.0.coefficient())),
                ),
                ("Criticality", self.criticality().into()),
            ],
        )
    }

    #[getter]
    fn coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.coefficient().clone())
    }

    #[getter]
    fn criticality(&self) -> &'static str {
        match self.0.criticality() {
            hopf::HopfCriticality::Supercritical => "supercritical",
            hopf::HopfCriticality::Subcritical => "subcritical",
            hopf::HopfCriticality::Degenerate => "degenerate",
        }
    }
}
