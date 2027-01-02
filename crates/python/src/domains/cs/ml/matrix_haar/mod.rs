//! Exact Haar and Gaussian matrix identities exposed as scalar expressions.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_ml::matrix_calc::haar;

use crate::coerce::{Scalar, matrix, scalars};
use crate::core::PyExpr;
use crate::support::symrs_error;

type MatrixEntry = (usize, usize);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(orthogonal_frame_moment, m)?)?;
    m.add_function(wrap_pyfunction!(unitary_frame_moment, m)?)?;
    m.add_function(wrap_pyfunction!(haar_projector_sandwich_coefficient, m)?)?;
    m.add_function(wrap_pyfunction!(
        haar_symmetric_projector_sandwich_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        haar_symmetric_projector_cross_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        haar_symmetric_skew_sylvester_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        haar_hermitian_projector_sandwich_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        haar_hermitian_projector_cross_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        haar_hermitian_skew_sylvester_eigenvalues,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(haar_skew_sylvester_coefficient, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_stein_integrand, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_quarter_circle_efficiency, m)?)
}

/// Exact Haar O(N) entry moment (zero-based row/column indices).
///
/// A fixed integer dimension uses the low-rank-aware exact rule. Symbolic
/// dimensions are positive integers and support through four factors.
#[pyfunction]
fn orthogonal_frame_moment(
    py: Python<'_>,
    dimension: Scalar,
    entries: Vec<MatrixEntry>,
) -> PyResult<PyExpr> {
    py.detach(|| haar::orthogonal_frame_moment(&dimension.0, &entries))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Exact Haar U(N) moment of entries times conjugated entries.
///
/// Unbalanced products vanish. Indices are zero-based; symbolic dimensions
/// must be positive integers and support two factors of each orientation.
#[pyfunction]
fn unitary_frame_moment(
    py: Python<'_>,
    dimension: Scalar,
    entries: Vec<MatrixEntry>,
    conjugates: Vec<MatrixEntry>,
) -> PyResult<PyExpr> {
    py.detach(|| haar::unitary_frame_moment(&dimension.0, &entries, &conjugates))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Scalar multiplying G in E[(I − UUᵀ) G (I − VVᵀ) | G].
///
/// The two frames of the given rank are conditionally independent Haar frames given G.
/// Dimensions and rank must be integers; undecided bounds are retained.
#[pyfunction]
fn haar_projector_sandwich_coefficient(
    py: Python<'_>,
    rows: Scalar,
    cols: Scalar,
    rank: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| haar::haar_projector_sandwich_coefficient(&rows.0, &cols.0, &rank.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Eigenvalues `(λ_tr, λ_sym0, λ_skew)` of `E[(I − UUᵀ) G (I − UUᵀ) | G]`
/// on `ℝ I_m ⊕ Sym₀(m) ⊕ Skew(m)` for a coupled real Haar frame `U ∈ O(m, r)`.
#[pyfunction]
fn haar_symmetric_projector_sandwich_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    rank: Scalar,
) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
    py.detach(|| haar::haar_symmetric_projector_sandwich_eigenvalues(&dimension.0, &rank.0))
        .map(wrap_eigenvalues)
        .map_err(symrs_error)
}

/// Eigenvalues `(0, λ_sym0, λ_skew)` of `E[P G W + W G P | G, λ]`, where
/// `P = I − UUᵀ` and `W = ∑ᵢ uᵢ uᵢᵀ / λᵢ` over the supplied singular values.
#[pyfunction]
fn haar_symmetric_projector_cross_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    rank: Scalar,
    singular_values: Vec<Scalar>,
) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
    let singular_values = scalars(singular_values);
    py.detach(|| {
        haar::haar_symmetric_projector_cross_eigenvalues(&dimension.0, &rank.0, &singular_values)
    })
    .map(wrap_eigenvalues)
    .map_err(symrs_error)
}

/// Eigenvalues `(0, 0, λ_skew)` of `E[U Ω Uᵀ | G, λ]` on `ℝ I_m ⊕ Sym₀(m) ⊕ Skew(m)`
/// for a coupled real Haar frame `U ∈ O(m, r)`.
#[pyfunction]
fn haar_symmetric_skew_sylvester_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    singular_values: Vec<Scalar>,
) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
    let singular_values = scalars(singular_values);
    py.detach(|| haar::haar_symmetric_skew_sylvester_eigenvalues(&dimension.0, &singular_values))
        .map(wrap_eigenvalues)
        .map_err(symrs_error)
}

/// Eigenvalues `(λ_tr, λ_sl)` of `E[(I − UU†) G (I − UU†) | G]`
/// on `ℂ I_m ⊕ 𝔰𝔩_m(ℂ)` for a coupled unitary Haar frame `U ∈ U(m, r)`.
#[pyfunction]
fn haar_hermitian_projector_sandwich_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    rank: Scalar,
) -> PyResult<(PyExpr, PyExpr)> {
    py.detach(|| haar::haar_hermitian_projector_sandwich_eigenvalues(&dimension.0, &rank.0))
        .map(wrap_hermitian_eigenvalues)
        .map_err(symrs_error)
}

/// Eigenvalues `(0, λ_sl)` of `E[P G W + W G P | G, λ]`, where
/// `P = I − UU†` and `W = ∑ᵢ uᵢ uᵢ† / λᵢ` over the supplied singular values.
#[pyfunction]
fn haar_hermitian_projector_cross_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    rank: Scalar,
    singular_values: Vec<Scalar>,
) -> PyResult<(PyExpr, PyExpr)> {
    let singular_values = scalars(singular_values);
    py.detach(|| {
        haar::haar_hermitian_projector_cross_eigenvalues(&dimension.0, &rank.0, &singular_values)
    })
    .map(wrap_hermitian_eigenvalues)
    .map_err(symrs_error)
}

/// Eigenvalues `(0, λ_sl)` of `E[U Ω U† | G, λ]` on skew-Hermitian matrices
/// `i ℝ I_m ⊕ 𝔰𝔲(m)` for a coupled unitary Haar frame `U ∈ U(m, r)`.
#[pyfunction]
fn haar_hermitian_skew_sylvester_eigenvalues(
    py: Python<'_>,
    dimension: Scalar,
    singular_values: Vec<Scalar>,
) -> PyResult<(PyExpr, PyExpr)> {
    let singular_values = scalars(singular_values);
    py.detach(|| haar::haar_hermitian_skew_sylvester_eigenvalues(&dimension.0, &singular_values))
        .map(wrap_hermitian_eigenvalues)
        .map_err(symrs_error)
}

/// Scalar multiplying G in the conditional expectation of U Ω Vᵀ.
///
/// Given G and all singular values λ, U and V are independent real Haar
/// frames when `symmetric=False`, or coupled (`V = U`, requiring `rows == cols`)
/// when `symmetric=True` (returning the eigenvalue on `Skew(m)`).
#[pyfunction]
#[pyo3(signature = (rows, cols, singular_values, *, symmetric = false))]
fn haar_skew_sylvester_coefficient(
    py: Python<'_>,
    rows: Scalar,
    cols: Scalar,
    singular_values: Vec<Scalar>,
    symmetric: bool,
) -> PyResult<PyExpr> {
    let singular_values = scalars(singular_values);
    if symmetric {
        if !(&rows.0 - &cols.0).is_zero() {
            return Err(PyValueError::new_err(
                "symmetric Haar skew-Sylvester requires rows == cols",
            ));
        }
        let dimension = rows
            .0
            .with_conditions(cols.0.domain_conditions().iter().cloned());
        return py
            .detach(|| {
                haar::haar_symmetric_skew_sylvester_eigenvalues(&dimension, &singular_values)
            })
            .map(|(_, _, skew)| PyExpr::from_expr(skew))
            .map_err(symrs_error);
    }
    py.detach(|| haar::haar_skew_sylvester_coefficient(&rows.0, &cols.0, &singular_values))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Compute variance × div(field), the Stein integrand under expectation.
///
/// For independent centered Gaussian coordinates ξ of common variance v,
/// E[⟨ξ, Φ(ξ)⟩] = E[v div Φ(ξ)]. This computes the new integrand, not a
/// pointwise identity or a Gaussian integral. Coordinates must be distinct
/// symbols in a matrix of the same shape as the field.
#[pyfunction]
fn gaussian_stein_integrand(
    py: Python<'_>,
    coordinates: Vec<Vec<Scalar>>,
    field: Vec<Vec<Scalar>>,
    variance: Scalar,
) -> PyResult<PyExpr> {
    let coordinates = matrix(coordinates)?;
    let field = matrix(field)?;
    py.detach(|| haar::gaussian_stein_integrand(&coordinates, &field, &variance.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Exact E[s²] / E[s]² for the square Gaussian quarter-circle limit.
#[pyfunction]
fn gaussian_quarter_circle_efficiency() -> PyExpr {
    PyExpr::from_expr(haar::gaussian_quarter_circle_efficiency())
}

fn wrap_eigenvalues((trace, sym0, skew): (Expr, Expr, Expr)) -> (PyExpr, PyExpr, PyExpr) {
    (
        PyExpr::from_expr(trace),
        PyExpr::from_expr(sym0),
        PyExpr::from_expr(skew),
    )
}

fn wrap_hermitian_eigenvalues((trace, sl): (Expr, Expr)) -> (PyExpr, PyExpr) {
    (PyExpr::from_expr(trace), PyExpr::from_expr(sl))
}
