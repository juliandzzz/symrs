//! Exact periods of the pure SU(2) curve and instanton sums for pure SU(N).

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs::{Expr, RationalFunction};
use symrs_qft::seiberg_witten::{self as sw, NekrasovWeight, Su2Curve, Su2Periods};

use super::fractions;
use crate::coerce::{expr, fraction, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySu2Curve>()?;
    module.add_class::<PySu2Periods>()?;
    module.add_class::<PyNekrasovWeight>()?;
    module.add_function(wrap_pyfunction!(su2_periods, module)?)?;
    module.add_function(wrap_pyfunction!(su2_mirror_map, module)?)?;
    module.add_function(wrap_pyfunction!(su2_prepotential, module)?)?;
    module.add_function(wrap_pyfunction!(nekrasov_fixed_points, module)?)?;
    module.add_function(wrap_pyfunction!(nekrasov_partition_function, module)?)?;
    module.add_function(wrap_pyfunction!(nekrasov_sw_limit, module)?)?;
    Ok(())
}

/// The curve y² = (x − u)(x² − Λ⁴), including degenerate fibers.
#[pyclass(frozen, eq, name = "Su2Curve", module = "symrs.qft.seiberg_witten")]
#[derive(PartialEq)]
struct PySu2Curve(Su2Curve);

#[pymethods]
impl PySu2Curve {
    #[new]
    fn new(u: &Bound<'_, PyAny>, lambda_squared: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Su2Curve::new(rational(u)?, rational(lambda_squared)?)))
    }

    /// The finite branch points [u, Λ², −Λ²].
    #[getter]
    fn branch_points(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.branch_points())
    }

    /// Coefficients of the right-hand cubic in increasing degree.
    #[getter]
    fn rhs_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.rhs_coefficients())
    }

    /// Evaluate the right-hand cubic at an exact scalar or symbolic expression.
    fn rhs(&self, x: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let x = expr(x)?;
        let rhs = Expr::mul(
            self.0
                .branch_points()
                .map(|root| Expr::add([x.clone(), Expr::from_normalized_rational(-root)])),
        );
        Ok(PyExpr::from_expr(rhs))
    }

    #[getter]
    fn discriminant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.discriminant())
    }

    fn __repr__(&self) -> String {
        let [u, lambda_squared, _] = self.0.branch_points();
        format!("Su2Curve(u={u}, lambda_squared={lambda_squared})")
    }

    fn _repr_latex_(&self) -> String {
        let [u, lambda_squared, _] = self.0.branch_points();
        inline_math(&format!(
            r#"\begin{{aligned}}y^2&=(x-u)(x^2-\Lambda^4)\\u&={}\\\Lambda^2&={}\\\operatorname{{disc}}&={}\end{{aligned}}"#,
            rational_latex(&u),
            rational_latex(&lambda_squared),
            rational_latex(&self.0.discriminant())
        ))
    }
}

/// Electric and regular dual Frobenius coefficients at z = Λ⁴/u² = 0.
#[pyclass(frozen, eq, name = "Su2Periods", module = "symrs.qft.seiberg_witten")]
#[derive(PartialEq)]
struct PySu2Periods(Su2Periods);

#[pymethods]
impl PySu2Periods {
    #[getter]
    fn electric(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.electric())
    }

    #[getter]
    fn dual_regular(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.dual_regular())
    }

    fn __repr__(&self) -> String {
        format!("Su2Periods(order={})", self.0.electric().len() - 1)
    }

    fn _repr_html_(&self) -> String {
        let electric = self.0.electric();
        let dual = self.0.dual_regular();
        let rows: Vec<_> = electric
            .iter()
            .zip(dual)
            .enumerate()
            .take(8)
            .map(|(degree, (a, b))| {
                vec![
                    degree.to_string(),
                    inline_math(&rational_latex(a)),
                    inline_math(&rational_latex(b)),
                ]
            })
            .collect();
        let summary = card(
            "SU(2) Seiberg–Witten periods",
            "Weak-coupling series in z = Λ⁴/u²",
            &[("Maximum degree", (electric.len() - 1).to_string())],
        );
        summary
            + &details(
                &format!("Coefficient rows ({} of {})", rows.len(), electric.len()),
                &table(&["Degree", "Electric A(z)", "Regular dual B(z)"], &rows),
            )
    }
}

/// An affine Euler factor a_i − a_j + b₁ ε₁ + b₂ ε₂.
#[pyclass(
    frozen,
    eq,
    name = "NekrasovWeight",
    module = "symrs.qft.seiberg_witten"
)]
#[derive(PartialEq)]
struct PyNekrasovWeight(NekrasovWeight);

#[pymethods]
impl PyNekrasovWeight {
    #[getter]
    fn coulomb_indices(&self) -> (usize, usize) {
        self.0.coulomb_indices()
    }

    #[getter]
    fn omega_coefficients(&self) -> (BigInt, BigInt) {
        let (first, second) = self.0.omega_coefficients();
        (first.clone(), second.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "NekrasovWeight(coulomb_indices={:?}, omega_coefficients={:?})",
            self.coulomb_indices(),
            self.0.omega_coefficients()
        )
    }

    fn _repr_latex_(&self) -> String {
        let (i, j) = self.0.coulomb_indices();
        let (first, second) = self.0.omega_coefficients();
        let mut terms = Vec::new();
        if i != j {
            terms.push(format!("a_{{{i}}}-a_{{{j}}}"));
        }
        for (coefficient, index) in [(first, 1), (second, 2)] {
            if !coefficient.is_zero() {
                terms.push(format!(r#"\left({coefficient}\right)\epsilon_{index}"#));
            }
        }
        inline_math(&if terms.is_empty() {
            "0".to_owned()
        } else {
            terms.join("+")
        })
    }
}

/// Solve the SU(2) Picard–Fuchs equation through the given degree.
#[pyfunction]
fn su2_periods(py: Python<'_>, order: usize) -> PySu2Periods {
    PySu2Periods(py.detach(|| sw::su2_periods(order)))
}

/// Coefficients of u/a² in q/a⁴ with q = Λ⁴/4.
#[pyfunction]
fn su2_mirror_map(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let coefficients = py.detach(|| sw::su2_mirror_map(order));
    fractions(py, &coefficients)
}

/// Instanton coefficients of F/a² in q/a⁴ in the −ε₁ε₂ log Z convention.
#[pyfunction]
fn su2_prepotential(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let coefficients = py.detach(|| sw::su2_prepotential(order));
    fractions(py, &coefficients)
}

/// Denominator factors of each term in the charge-k Young-diagram sum.
#[pyfunction]
fn nekrasov_fixed_points(
    py: Python<'_>,
    colors: usize,
    instanton: usize,
) -> PyResult<Vec<Vec<PyNekrasovWeight>>> {
    let points = py
        .detach(|| {
            let mut points = Vec::new();
            sw::nekrasov_fixed_points(colors, instanton, |weights| points.push(weights.to_vec()))?;
            Ok::<_, sw::NekrasovError>(points)
        })
        .map_err(symrs_error)?;
    Ok(points
        .into_iter()
        .map(|weights| weights.into_iter().map(PyNekrasovWeight).collect())
        .collect())
}

/// Coefficients [1, Z₁, …] at trace-zero Coulomb eigenvalues and nonresonant Omega parameters.
///
/// Rational inputs return `fractions.Fraction` coefficients. If any Coulomb
/// eigenvalue or Omega parameter is symbolic, the exact fixed-point sum runs
/// in the rational-function field and returns `Expr` coefficients carrying
/// the input non-declaration conditions.
#[pyfunction]
fn nekrasov_partition_function(
    py: Python<'_>,
    coulomb: Vec<Bound<'_, PyAny>>,
    epsilon1: &Bound<'_, PyAny>,
    epsilon2: &Bound<'_, PyAny>,
    order: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let coulomb = coulomb
        .iter()
        .map(|value| expr(value))
        .collect::<PyResult<Vec<_>>>()?;
    let epsilon1 = expr(epsilon1)?;
    let epsilon2 = expr(epsilon2)?;
    let constants = coulomb
        .iter()
        .map(rational_constant)
        .collect::<Option<Vec<_>>>()
        .zip(rational_constant(&epsilon1))
        .zip(rational_constant(&epsilon2));
    if let Some(((coulomb, epsilon1), epsilon2)) = constants {
        let coefficients = py
            .detach(|| sw::nekrasov_partition_function(&coulomb, &epsilon1, &epsilon2, order))
            .map_err(symrs_error)?;
        return fractions(py, &coefficients);
    }
    let conditions = coulomb
        .iter()
        .chain([&epsilon1, &epsilon2])
        .flat_map(|value| value.domain_conditions().iter().cloned())
        .collect::<Vec<_>>();
    let coulomb = coulomb
        .iter()
        .map(RationalFunction::from_expr_algebraic)
        .collect::<Result<Vec<_>, _>>()
        .map_err(symrs_error)?;
    let epsilon1 = RationalFunction::from_expr_algebraic(&epsilon1).map_err(symrs_error)?;
    let epsilon2 = RationalFunction::from_expr_algebraic(&epsilon2).map_err(symrs_error)?;
    let coefficients = py
        .detach(move || {
            sw::nekrasov_partition_function_rational(&coulomb, &epsilon1, &epsilon2, order)
        })
        .map_err(symrs_error)?;
    coefficients
        .iter()
        .map(|coefficient| {
            let expression = coefficient.value().to_expr().map_err(symrs_error)?;
            let expression = expression
                .with_conditions(conditions.iter().chain(coefficient.conditions()).cloned());
            Ok(Py::new(py, PyExpr::from_expr(expression))?.into_any())
        })
        .collect()
}

/// Coefficients of the connected Seiberg–Witten limit through at most order three.
#[pyfunction]
fn nekrasov_sw_limit(
    py: Python<'_>,
    coulomb: Vec<Bound<'_, PyAny>>,
    order: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let coulomb = rational_values(&coulomb)?;
    let coefficients = py
        .detach(|| sw::nekrasov_sw_limit(&coulomb, order))
        .map_err(symrs_error)?;
    fractions(py, &coefficients)
}

fn rational_values(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<BigRational>> {
    values.iter().map(rational).collect()
}

fn rational_constant(expression: &Expr) -> Option<BigRational> {
    expression
        .as_rational()
        .filter(|_| expression.domain_conditions().is_empty())
        .cloned()
}
