//! Exact partial-derivative matrices, Jacobian and binary Waring certificates, and
//! Brent-equation verification for matrix multiplication.

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Symbol;
use symrs_algebra::{Polynomial, RationalFunctionMatrix};
use symrs_tcs::algebraic_complexity as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{fraction, items, polynomial as coerce_polynomial, rational};
use crate::display::html;

use super::{PyTcsLimits, limits_or_default, tcs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<JacobianRankCertificate>()?;
    module.add_class::<PartialDerivativeMatrix>()?;
    module.add_class::<BinaryWaringCertificate>()?;
    module.add_class::<MatrixMultiplicationShape>()?;
    module.add_class::<FactorTriple>()?;
    module.add_class::<BrentResidual>()?;
    module.add_function(wrap_pyfunction!(symbolic_jacobian_rank, module)?)?;
    module.add_function(wrap_pyfunction!(partial_derivative_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(shifted_partial_derivative_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(binary_catalecticant, module)?)?;
    module.add_function(wrap_pyfunction!(binary_waring_rank, module)?)?;
    module.add_function(wrap_pyfunction!(verify_brent, module)?)?;
    module.add_function(wrap_pyfunction!(strassen_2x2, module)?)?;
    module.add_function(wrap_pyfunction!(strassen_4x4, module)?)
}

const COEFFICIENT_PREVIEW: usize = 8;
const EXPONENT_PREVIEW: usize = 6;

/// A full-rank Jacobian minor of maximal size.
///
/// Parameters
/// ----------
/// polynomial_indices : sequence of int
///     Indices into the polynomial list, in minor row order.
/// variables : sequence of Expr or str
///     Symbols with respect to which the minor columns are differentiated.
#[pyclass(frozen, from_py_object, module = "symrs.tcs.algebraic_complexity")]
#[derive(Clone)]
struct JacobianRankCertificate(native::JacobianRankCertificate);

#[pymethods]
impl JacobianRankCertificate {
    #[new]
    #[pyo3(signature = (polynomial_indices, variables))]
    fn new(polynomial_indices: Vec<usize>, variables: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::JacobianRankCertificate {
            polynomial_indices,
            variables: crate::coerce::symbols(variables)?,
        }))
    }

    /// Indices into the polynomial list, in minor row order.
    #[getter]
    fn polynomial_indices(&self) -> Vec<usize> {
        self.0.polynomial_indices.clone()
    }

    /// Symbols of the minor columns.
    #[getter]
    fn variables(&self) -> Vec<String> {
        symbol_names(self.0.variables.as_slice())
    }

    /// Claimed transcendence degree of the input polynomials over Q.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    /// Check the indicated minor and that the full Jacobian has no larger rank.
    #[pyo3(signature = (polynomials, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        polynomials: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let polynomials = read_polynomials(polynomials)?;
        py.detach(|| {
            self.0
                .verify(&polynomials, limits_or_default(limits))
                .map_err(tcs_error)
        })
    }
    /// Render the claimed rank and a bounded minor index preview.
    fn _repr_html_(&self) -> String {
        let indices = &self.0.polynomial_indices;
        let variables = &self.0.variables;
        let mut out = html::card(
            "JacobianRankCertificate",
            "Claimed full-rank Jacobian minor",
            &[
                ("Claimed rank", self.0.rank().to_string()),
                ("Polynomial rows", indices.len().to_string()),
                ("Variables", variables.len().to_string()),
            ],
        );
        if !indices.is_empty() {
            let shown = indices.len().min(COEFFICIENT_PREVIEW);
            let rows = indices
                .iter()
                .take(shown)
                .map(|index| vec![index.to_string()])
                .collect::<Vec<_>>();
            let summary = if shown == indices.len() {
                format!("Polynomial row indices ({shown})")
            } else {
                format!("First {shown} of {} polynomial row indices", indices.len())
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Polynomial index"], &rows),
            ));
        }
        if !variables.is_empty() {
            let names = symbol_names(variables);
            let shown = names.len().min(COEFFICIENT_PREVIEW);
            let rows = names
                .iter()
                .take(shown)
                .map(|name| vec![name.clone()])
                .collect::<Vec<_>>();
            let summary = if shown == names.len() {
                format!("Variables ({shown})")
            } else {
                format!("First {shown} of {} variables", names.len())
            };
            out.push_str(&html::details(&summary, &html::table(&["Variable"], &rows)));
        }
        out
    }
}

/// The Nisan–Wigderson matrix of ordinary or monomial-shifted partial derivatives.
#[pyclass(frozen, module = "symrs.tcs.algebraic_complexity")]
struct PartialDerivativeMatrix(native::PartialDerivativeMatrix);

#[pymethods]
impl PartialDerivativeMatrix {
    /// Variable order shared by all exponent vectors.
    #[getter]
    fn variables(&self) -> Vec<String> {
        symbol_names(self.0.variables())
    }

    /// Derivative multi-indices, in lexicographic order.
    #[getter]
    fn derivatives(&self) -> Vec<Vec<u32>> {
        exponent_vectors(self.0.derivatives())
    }

    /// Shift monomials, in lexicographic order.
    #[getter]
    fn shifts(&self) -> Vec<Vec<u32>> {
        exponent_vectors(self.0.shifts())
    }

    /// Column monomials, in lexicographic order.
    #[getter]
    fn monomials(&self) -> Vec<Vec<u32>> {
        exponent_vectors(self.0.monomials())
    }

    /// Exact coefficient matrix with rational entries.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        rational_matrix(py, self.0.coefficients())
    }

    /// Shape of the coefficient matrix as ``(rows, columns)``.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.coefficients().shape()
    }

    /// Dimension over Q of the span of the shifted partials.
    #[pyo3(signature = (*, limits=None))]
    fn rank(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<usize> {
        py.detach(|| self.0.rank(limits_or_default(limits)).map_err(tcs_error))
    }
    /// Render the dimensions and bounded exponent-vector previews.
    fn _repr_html_(&self) -> String {
        let (rows, columns) = self.0.coefficients().shape();
        let variables = symbol_names(self.0.variables());
        let derivatives = self.0.derivatives();
        let shifts = self.0.shifts();
        let monomials = self.0.monomials();
        let mut out = html::card(
            "PartialDerivativeMatrix",
            "Nisan–Wigderson shifted partial derivatives",
            &[
                ("Shape", format!("{rows} × {columns}")),
                ("Variables", variables.len().to_string()),
                ("Derivative indices", derivatives.len().to_string()),
                ("Shift monomials", shifts.len().to_string()),
                ("Column monomials", monomials.len().to_string()),
            ],
        );
        if !variables.is_empty() {
            let shown = variables.len().min(COEFFICIENT_PREVIEW);
            let rows = variables
                .iter()
                .take(shown)
                .map(|variable| vec![variable.clone()])
                .collect::<Vec<_>>();
            let summary = if shown == variables.len() {
                format!("Variable order ({shown})")
            } else {
                format!("First {shown} of {} variables", variables.len())
            };
            out.push_str(&html::details(&summary, &html::table(&["Variable"], &rows)));
        }
        if !derivatives.is_empty() {
            let rows = derivatives
                .iter()
                .take(EXPONENT_PREVIEW)
                .map(|powers| vec![exponent_text(powers.as_ref())])
                .collect::<Vec<_>>();
            let summary = if derivatives.len() <= EXPONENT_PREVIEW {
                format!("Derivative multi-indices ({})", derivatives.len())
            } else {
                format!(
                    "First {EXPONENT_PREVIEW} of {} derivative multi-indices",
                    derivatives.len()
                )
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Exponent vector α"], &rows),
            ));
        }
        if !shifts.is_empty() {
            let rows = shifts
                .iter()
                .take(EXPONENT_PREVIEW)
                .map(|powers| vec![exponent_text(powers.as_ref())])
                .collect::<Vec<_>>();
            let summary = if shifts.len() <= EXPONENT_PREVIEW {
                format!("Shift monomial exponents ({})", shifts.len())
            } else {
                format!(
                    "First {EXPONENT_PREVIEW} of {} shift monomial exponents",
                    shifts.len()
                )
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Exponent vector β"], &rows),
            ));
        }
        out
    }
}

/// A squarefree apolar form witnessing the Waring rank over the algebraic closure of Q.
///
/// Parameters
/// ----------
/// apolar_form : sequence of int or Fraction
///     Coefficients of ``U^(r-j) V^j`` in ascending ``j``, including trailing zeros.
#[pyclass(frozen, from_py_object, module = "symrs.tcs.algebraic_complexity")]
#[derive(Clone)]
struct BinaryWaringCertificate(native::BinaryWaringCertificate);

#[pymethods]
impl BinaryWaringCertificate {
    #[new]
    fn new(apolar_form: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::BinaryWaringCertificate {
            apolar_form: rationals(apolar_form)?,
        }))
    }

    /// Coefficients of ``U^(r-j) V^j`` in ascending ``j``.
    #[getter]
    fn apolar_form(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.apolar_form)
    }

    /// Claimed minimal number of powers of linear forms over the algebraic closure of Q.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    /// Verify squarefreeness, annihilation, and minimality for the given binary form.
    #[pyo3(signature = (coefficients, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        coefficients: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let coefficients = rationals(coefficients)?;
        py.detach(|| {
            self.0
                .verify(&coefficients, limits_or_default(limits))
                .map_err(tcs_error)
        })
    }
    /// Render the claimed rank and a bounded apolar-form preview.
    fn _repr_html_(&self) -> String {
        let form = &self.0.apolar_form;
        let shown = form.len().min(COEFFICIENT_PREVIEW);
        let rows = form
            .iter()
            .take(shown)
            .enumerate()
            .map(|(index, coefficient)| vec![index.to_string(), coefficient.to_string()])
            .collect::<Vec<_>>();
        let summary = if shown == form.len() {
            format!("Apolar coefficients ({shown})")
        } else {
            format!("First {shown} of {} apolar coefficients", form.len())
        };
        let mut out = html::card(
            "BinaryWaringCertificate",
            "Claimed squarefree apolar form for the binary Waring rank",
            &[
                ("Claimed rank", self.0.rank().to_string()),
                ("Form length", form.len().to_string()),
            ],
        );
        out.push_str(&html::details(
            &summary,
            &html::table(&["Index j", "Coefficient of U^(r-j) V^j"], &rows),
        ));
        out
    }
}

/// Dimensions of an ``(rows x inner)`` by ``(inner x cols)`` matrix product.
#[pyclass(frozen, from_py_object, module = "symrs.tcs.algebraic_complexity")]
#[derive(Clone, Copy)]
struct MatrixMultiplicationShape(native::MatrixMultiplicationShape);

#[pymethods]
impl MatrixMultiplicationShape {
    #[new]
    fn new(rows: usize, inner: usize, cols: usize) -> Self {
        Self(native::MatrixMultiplicationShape { rows, inner, cols })
    }

    /// Rows of the left factor and output.
    #[getter]
    fn rows(&self) -> usize {
        self.0.rows
    }

    /// Columns of the left factor and rows of the right factor.
    #[getter]
    fn inner(&self) -> usize {
        self.0.inner
    }

    /// Columns of the right factor and output.
    #[getter]
    fn cols(&self) -> usize {
        self.0.cols
    }
    /// Render the three dimensions of the bilinear product.
    fn _repr_html_(&self) -> String {
        html::card(
            "MatrixMultiplicationShape",
            "Bilinear matrix-product dimensions",
            &[
                ("Rows", self.0.rows.to_string()),
                ("Inner dimension", self.0.inner.to_string()),
                ("Columns", self.0.cols.to_string()),
                ("Output shape", format!("{} × {}", self.0.rows, self.0.cols)),
            ],
        )
    }
}

/// One term of a bilinear algorithm: ``left(A) * right(B) * output``.
///
/// Parameters
/// ----------
/// left, right, output : sequence of int or Fraction
///     Row-major coefficients of the three factors.
#[pyclass(frozen, from_py_object, module = "symrs.tcs.algebraic_complexity")]
#[derive(Clone)]
struct FactorTriple(native::FactorTriple);

#[pymethods]
impl FactorTriple {
    #[new]
    fn new(
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        output: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(native::FactorTriple::new(
            rationals(left)?,
            rationals(right)?,
            rationals(output)?,
        )))
    }

    /// Row-major coefficients of the left factor.
    #[getter]
    fn left(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.factors()[0])
    }

    /// Row-major coefficients of the right factor.
    #[getter]
    fn right(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.factors()[1])
    }

    /// Row-major coefficients of the output factor.
    #[getter]
    fn output(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.factors()[2])
    }
    /// Render factor sizes and bounded coefficient previews.
    fn _repr_html_(&self) -> String {
        let factors = self.0.factors();
        let names = ["Left", "Right", "Output"];
        let rows = names
            .iter()
            .zip(factors)
            .map(|(name, values)| vec![(*name).to_owned(), coefficient_list(values)])
            .collect::<Vec<_>>();
        let mut out = html::card(
            "FactorTriple",
            "One term of a bilinear matrix-multiplication algorithm",
            &[
                ("Left coefficients", factors[0].len().to_string()),
                ("Right coefficients", factors[1].len().to_string()),
                ("Output coefficients", factors[2].len().to_string()),
            ],
        );
        out.push_str(&html::details(
            &format!("Factor coefficients (up to {COEFFICIENT_PREVIEW} entries per factor)"),
            &html::table(&["Factor", "Coefficients"], &rows),
        ));
        out
    }
}

/// A nonzero difference between a submitted coefficient and its Brent-equation target.
#[pyclass(frozen, module = "symrs.tcs.algebraic_complexity")]
struct BrentResidual(native::BrentResidual);

#[pymethods]
impl BrentResidual {
    /// Zero-based ``[row, column]`` of the left input entry.
    #[getter]
    fn left(&self) -> (usize, usize) {
        (self.0.left[0], self.0.left[1])
    }

    /// Zero-based ``[row, column]`` of the right input entry.
    #[getter]
    fn right(&self) -> (usize, usize) {
        (self.0.right[0], self.0.right[1])
    }

    /// Zero-based ``[row, column]`` of the output entry.
    #[getter]
    fn output(&self) -> (usize, usize) {
        (self.0.output[0], self.0.output[1])
    }

    /// Submitted coefficient minus the target.
    #[getter]
    fn difference(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.difference)
    }
    /// Render the nonzero residual entry and its exact difference.
    fn _repr_html_(&self) -> String {
        html::card(
            "BrentResidual",
            "Nonzero Brent-equation residual",
            &[
                (
                    "Output entry",
                    format!("({}, {})", self.0.output[0], self.0.output[1]),
                ),
                (
                    "Left entry",
                    format!("({}, {})", self.0.left[0], self.0.left[1]),
                ),
                (
                    "Right entry",
                    format!("({}, {})", self.0.right[0], self.0.right[1]),
                ),
                ("Difference", self.0.difference.to_string()),
            ],
        )
    }
}

/// Compute the exact Jacobian rank over Q(x) and return a full-rank minor certificate.
#[pyfunction]
#[pyo3(signature = (polynomials, *, limits=None))]
fn symbolic_jacobian_rank(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<JacobianRankCertificate> {
    let polynomials = read_polynomials(polynomials)?;
    py.detach(|| {
        native::symbolic_jacobian_rank(&polynomials, limits_or_default(limits))
            .map(JacobianRankCertificate)
            .map_err(tcs_error)
    })
}

/// Build the Nisan–Wigderson matrix of all order-``order`` ordinary partial derivatives.
#[pyfunction]
#[pyo3(signature = (polynomial, order, *, limits=None))]
fn partial_derivative_matrix(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    order: u32,
    limits: Option<&PyTcsLimits>,
) -> PyResult<PartialDerivativeMatrix> {
    let polynomial = read_polynomial(polynomial)?;
    py.detach(|| {
        native::partial_derivative_matrix(&polynomial, order, limits_or_default(limits))
            .map(PartialDerivativeMatrix)
            .map_err(tcs_error)
    })
}

/// Build the monomial-shifted partial-derivative matrix of the requested order and shift.
#[pyfunction]
#[pyo3(signature = (polynomial, order, shift_degree, *, limits=None))]
fn shifted_partial_derivative_matrix(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    order: u32,
    shift_degree: u32,
    limits: Option<&PyTcsLimits>,
) -> PyResult<PartialDerivativeMatrix> {
    let polynomial = read_polynomial(polynomial)?;
    py.detach(|| {
        native::shifted_partial_derivative_matrix(
            &polynomial,
            order,
            shift_degree,
            limits_or_default(limits),
        )
        .map(PartialDerivativeMatrix)
        .map_err(tcs_error)
    })
}

/// Return the order-``order`` binary catalecticant with binomial normalization.
#[pyfunction]
#[pyo3(signature = (coefficients, order, *, limits=None))]
fn binary_catalecticant(
    py: Python<'_>,
    coefficients: &Bound<'_, PyAny>,
    order: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    let coefficients = rationals(coefficients)?;
    py.detach(|| {
        native::binary_catalecticant(&coefficients, order, limits_or_default(limits))
            .map_err(tcs_error)
    })
    .and_then(|matrix| rational_matrix(py, &matrix))
}

/// Compute the exact Waring rank of a rational binary form over the algebraic closure of Q.
#[pyfunction]
#[pyo3(signature = (coefficients, *, limits=None))]
fn binary_waring_rank(
    py: Python<'_>,
    coefficients: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<BinaryWaringCertificate> {
    let coefficients = rationals(coefficients)?;
    py.detach(|| {
        native::binary_waring_rank(&coefficients, limits_or_default(limits))
            .map(BinaryWaringCertificate)
            .map_err(tcs_error)
    })
}

/// Check every coefficient of a candidate matrix multiplication algorithm.
#[pyfunction]
#[pyo3(signature = (shape, terms, *, limits=None))]
fn verify_brent(
    py: Python<'_>,
    shape: MatrixMultiplicationShape,
    terms: Vec<FactorTriple>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<Vec<BrentResidual>> {
    let terms = terms.into_iter().map(|term| term.0).collect::<Vec<_>>();
    py.detach(|| {
        native::verify_brent(shape.0, &terms, &limits_or_default(limits))
            .map(|residuals| residuals.into_iter().map(BrentResidual).collect())
            .map_err(tcs_error)
    })
}

/// Strassen's seven terms for a 2 x 2 matrix product.
#[pyfunction]
fn strassen_2x2() -> Vec<FactorTriple> {
    native::strassen_2x2()
        .into_iter()
        .map(FactorTriple)
        .collect()
}

/// The 49 terms for a 4 x 4 product obtained by two levels of Strassen composition.
#[pyfunction]
fn strassen_4x4(py: Python<'_>) -> Vec<FactorTriple> {
    py.detach(native::strassen_4x4)
        .into_iter()
        .map(FactorTriple)
        .collect()
}

fn symbol_names(symbols: &[Symbol]) -> Vec<String> {
    symbols
        .iter()
        .map(|symbol| symbol.name().to_owned())
        .collect()
}

fn exponent_vectors(vectors: &[Box<[u32]>]) -> Vec<Vec<u32>> {
    vectors.iter().map(|powers| powers.to_vec()).collect()
}

fn read_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        return Ok(polynomial.borrow().inner.clone());
    }
    coerce_polynomial(value)
}

fn read_polynomials(values: &Bound<'_, PyAny>) -> PyResult<Vec<Polynomial>> {
    items(values)?
        .map(|value| read_polynomial(&value?))
        .collect()
}

fn rationals(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    items(values)?.map(|value| rational(&value?)).collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn rational_matrix(
    py: Python<'_>,
    matrix: &RationalFunctionMatrix,
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    matrix
        .iter_rows()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    let value = entry
                        .as_rational()
                        .ok_or_else(|| PyValueError::new_err("expected a rational matrix entry"))?;
                    fraction(py, &value)
                })
                .collect()
        })
        .collect()
}

fn exponent_text(powers: &[u32]) -> String {
    let entries = powers.iter().map(u32::to_string).collect::<Vec<_>>();
    format!("({})", entries.join(", "))
}

fn coefficient_list(values: &[BigRational]) -> String {
    let mut text = values
        .iter()
        .take(COEFFICIENT_PREVIEW)
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() > COEFFICIENT_PREVIEW {
        text.push_str(", …");
    }
    text
}
