//! Exact polynomial certificates obtained from Gram-matrix searches.

use std::borrow::Cow;

use pyo3::types::{PySequence, PyString};
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::real_geometry::{CadLimits, sos::SosCertificate as ExactGram};
use symrs::{Polynomial, SymbolicExprMatrix};
use symrs_verify::sos::rounding::{self, GramRoundingLimits};
use symrs_verify::sos::{
    self, LyapunovCertificate as NativeLyapunov, PutinarCertificate as NativePutinar,
    SosCertificate as NativeSos, SosOptions as NativeOptions, SosSparsity,
};

use crate::algebra::PyPolynomial;
use crate::algebra::matrix::PyMatrix;
use crate::coerce;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::{symrs_error, type_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SosOptions>()?;
    module.add_class::<SosCertificate>()?;
    module.add_class::<PutinarCertificate>()?;
    module.add_class::<LyapunovCertificate>()?;
    module.add_function(wrap_pyfunction!(decompose_sos, module)?)?;
    module.add_function(wrap_pyfunction!(tssos_blocks, module)?)?;
    module.add_function(wrap_pyfunction!(round_gram, module)?)?;
    module.add_function(wrap_pyfunction!(putinar_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(synthesize_lyapunov, module)?)?;
    Ok(())
}

enum SosTarget<'a> {
    Scalar(Polynomial),
    Matrix(Cow<'a, SymbolicExprMatrix>),
}

fn parse_target<'a>(value: &'a Bound<'_, PyAny>) -> PyResult<SosTarget<'a>> {
    let py = value.py();
    if let Ok(matrix) = value.cast::<PyMatrix>() {
        return Ok(SosTarget::Matrix(Cow::Borrowed(matrix.get().symbolic())));
    }
    if let Ok(poly) = value.cast::<PyPolynomial>() {
        let poly = poly.get();
        return Ok(SosTarget::Scalar(
            py.detach(|| poly.as_polynomial().clone()),
        ));
    }
    if !matrix_sequence(value) {
        let expression = coerce::expr(value)?;
        return py
            .detach(|| sos::matrix::real_polynomial(&expression))
            .map(SosTarget::Scalar)
            .map_err(symrs_error);
    }

    let mut rows = Vec::new();
    for row in coerce::items(value)? {
        let row = row?;
        if !matrix_sequence(&row) {
            return Err(type_error(&row, "a row of polynomial matrix entries"));
        }
        let mut entries = Vec::new();
        for entry in coerce::items(&row)? {
            let entry = entry?;
            let expr = if let Ok(poly) = entry.cast::<PyPolynomial>() {
                let poly = poly.get();
                py.detach(|| poly.as_polynomial().to_expr())
            } else {
                coerce::expr(&entry)?
            };
            entries.push(expr);
        }
        rows.push(entries);
    }
    py.detach(|| SymbolicExprMatrix::from_rows(rows))
        .map(|matrix| SosTarget::Matrix(Cow::Owned(matrix)))
        .map_err(symrs_error)
}

// Strings are scalar input and iterating an Expr yields its AST children.
fn matrix_sequence(value: &Bound<'_, PyAny>) -> bool {
    !value.is_instance_of::<PyString>()
        && !value.is_instance_of::<PyExpr>()
        && value.cast::<PySequence>().is_ok()
}

pub(super) fn sos_target(
    value: &Bound<'_, PyAny>,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
) -> PyResult<Polynomial> {
    match parse_target(value)? {
        SosTarget::Scalar(poly) => Ok(poly),
        SosTarget::Matrix(matrix) => value
            .py()
            .detach(|| sos::matrix::quadratic_form(&matrix, inequalities, equalities))
            .map_err(symrs_error),
    }
}

fn real_polynomials(values: &Bound<'_, PyAny>) -> PyResult<Vec<Polynomial>> {
    let expressions = coerce::exprs(values)?;
    values
        .py()
        .detach(|| {
            expressions
                .iter()
                .map(sos::matrix::real_polynomial)
                .collect::<sos::Result<_>>()
        })
        .map_err(symrs_error)
}

pub(super) fn putinar_inputs(
    polynomial: &Bound<'_, PyAny>,
    inequalities: &Bound<'_, PyAny>,
    equalities: &Bound<'_, PyAny>,
) -> PyResult<(Polynomial, Vec<Polynomial>, Vec<Polynomial>)> {
    let inequalities = real_polynomials(inequalities)?;
    let equalities = real_polynomials(equalities)?;
    let polynomial = sos_target(polynomial, &inequalities, &equalities)?;
    Ok((polynomial, inequalities, equalities))
}

/// Search for an exact SOS of a real polynomial or a symmetric/Hermitian matrix.
/// For a matrix the certificate proves the quadratic form on fresh vector coordinates.
#[pyfunction(signature = (target, *, options=None))]
fn decompose_sos(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    options: Option<&SosOptions>,
) -> PyResult<Option<SosCertificate>> {
    let options = SosOptions::resolve(options);
    let target = parse_target(target)?;
    py.detach(|| match target {
        SosTarget::Scalar(poly) => sos::decompose_sos(&poly, options),
        SosTarget::Matrix(matrix) => sos::matrix::decompose_matrix_sos(&matrix, options),
    })
    .map(|certificate| certificate.map(SosCertificate))
    .map_err(symrs_error)
}

/// Inspect monomial cliques in the Newton-reduced SOS relaxation.
#[pyfunction(signature = (polynomial, *, options=None))]
fn tssos_blocks(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    options: Option<&SosOptions>,
) -> PyResult<Vec<Vec<PyExpr>>> {
    let polynomial = sos_target(polynomial, &[], &[])?;
    let options = SosOptions::resolve(options);
    py.detach(|| {
        let blocks = sos::tssos_blocks(&polynomial, options).map_err(symrs_error)?;
        Ok(blocks
            .iter()
            .map(|block| coerce::wrap_exprs(block.iter().map(Polynomial::to_expr)))
            .collect())
    })
}

#[derive(FromPyObject)]
enum GramBasisInput {
    Exponents(Vec<Vec<u32>>),
    Indexed(Vec<(usize, Vec<u32>)>),
}

/// Recover an exact SOS from a numerical Gram candidate in a supplied monomial basis.
///
/// Basis rows are exponent vectors in variables order (or `(component, exponents)` pairs
/// for matrix targets). Matrix targets also accept natural base variables without
/// internal auxiliary coordinates. None is inconclusive.
#[pyfunction(signature = (polynomial, variables, basis, approximate, *, max_dimension=None, max_precision_bits=None))]
fn round_gram(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    basis: GramBasisInput,
    approximate: Vec<Vec<f64>>,
    max_dimension: Option<usize>,
    max_precision_bits: Option<u32>,
) -> PyResult<Option<SosCertificate>> {
    let variables = coerce::symbols(variables)?;
    let mut limits = GramRoundingLimits::default();
    if let Some(value) = max_dimension {
        limits = limits.with_max_dimension(value);
    }
    if let Some(value) = max_precision_bits {
        limits = limits.with_max_precision_bits(value);
    }
    let target = parse_target(polynomial)?;
    let result = match (target, basis) {
        (SosTarget::Matrix(matrix), basis) => {
            let basis_ref = match &basis {
                GramBasisInput::Exponents(exps) => rounding::MatrixGramBasis::Exponents(exps),
                GramBasisInput::Indexed(pairs) => rounding::MatrixGramBasis::Indexed(pairs),
            };
            py.detach(|| {
                rounding::round_matrix_gram(&matrix, &variables, basis_ref, &approximate, limits)
            })
        }
        (SosTarget::Scalar(poly), GramBasisInput::Exponents(basis)) => {
            py.detach(|| rounding::round_gram(&poly, &variables, &basis, &approximate, limits))
        }
        (SosTarget::Scalar(_), GramBasisInput::Indexed(_)) => {
            return Err(PyValueError::new_err(
                "indexed (component, exponents) basis is only valid for matrix targets",
            ));
        }
    };
    result
        .map(|certificate| certificate.map(SosCertificate))
        .map_err(symrs_error)
}

/// Certify nonnegativity where inequality polynomials are nonnegative and
/// equality polynomials vanish. None is inconclusive.
/// For matrix targets, max_degree counts both auxiliary vector factors.
#[pyfunction(signature = (polynomial, inequalities, equalities, max_degree, *, options=None))]
fn putinar_certificate(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    inequalities: &Bound<'_, PyAny>,
    equalities: &Bound<'_, PyAny>,
    max_degree: u32,
    options: Option<&SosOptions>,
) -> PyResult<Option<PutinarCertificate>> {
    let options = SosOptions::resolve(options);
    let inequalities = real_polynomials(inequalities)?;
    let equalities = real_polynomials(equalities)?;
    let target = parse_target(polynomial)?;
    py.detach(|| match target {
        SosTarget::Matrix(matrix) => sos::putinar_matrix_certificate(
            &matrix,
            &inequalities,
            &equalities,
            max_degree,
            options,
        ),
        SosTarget::Scalar(poly) => {
            sos::putinar_certificate(&poly, &inequalities, &equalities, max_degree, options)
        }
    })
    .map(|cert| cert.map(PutinarCertificate))
    .map_err(symrs_error)
}

/// Search for V with V(0) = 0, V >= epsilon * ||x||², and grad(V) * f <= 0.
/// Supply one dynamic per variable in the same order. None is inconclusive.
#[pyfunction(signature = (variables, dynamics, degree_bound, epsilon, *, options=None))]
fn synthesize_lyapunov(
    py: Python<'_>,
    variables: &Bound<'_, PyAny>,
    dynamics: &Bound<'_, PyAny>,
    degree_bound: u32,
    epsilon: &Bound<'_, PyAny>,
    options: Option<&SosOptions>,
) -> PyResult<Option<LyapunovCertificate>> {
    let variables = coerce::symbols(variables)?;
    let dynamics = real_polynomials(dynamics)?;
    let epsilon = coerce::rational(epsilon)?;
    let options = SosOptions::resolve(options);
    py.detach(|| sos::synthesize_lyapunov(&variables, &dynamics, degree_bound, &epsilon, options))
        .map(|certificate| certificate.map(LyapunovCertificate))
        .map_err(symrs_error)
}

#[derive(FromPyObject)]
enum Tssos {
    Enabled(bool),
    Mode(String),
}

/// Resource and rational reconstruction bounds for SOS certificate searches.
/// `tssos` selects auto, chordal (True), components, or dense (False).
/// `preordering` adds square-free products of the input inequalities.
/// `max_steps` bounds each exact search attempt independently.
#[pyclass(frozen, module = "symrs.verify")]
struct SosOptions(NativeOptions);

#[pymethods]
impl SosOptions {
    #[new]
    #[pyo3(signature = (*, max_columns=None, max_iterations=None, max_denominator=None, max_steps=None, tssos=None, preordering=false))]
    fn new(
        max_columns: Option<usize>,
        max_iterations: Option<usize>,
        max_denominator: Option<u32>,
        max_steps: Option<usize>,
        tssos: Option<Tssos>,
        preordering: bool,
    ) -> PyResult<Self> {
        let sparsity = match tssos {
            None => SosSparsity::Auto,
            Some(Tssos::Enabled(true)) => SosSparsity::Chordal,
            Some(Tssos::Enabled(false)) => SosSparsity::Dense,
            Some(Tssos::Mode(mode)) => match mode.as_str() {
                "auto" => SosSparsity::Auto,
                "chordal" => SosSparsity::Chordal,
                "components" => SosSparsity::Components,
                "dense" => SosSparsity::Dense,
                _ => {
                    return Err(PyValueError::new_err(
                        "tssos must be auto, chordal, components, dense or a bool",
                    ));
                }
            },
        };
        let mut options = NativeOptions::new(
            max_columns.unwrap_or(usize::MAX),
            max_iterations.unwrap_or(usize::MAX),
            max_denominator.unwrap_or(u32::MAX),
        )
        .with_sparsity(sparsity)
        .with_preordering(preordering);
        if let Some(steps) = max_steps {
            options = options.with_max_steps(steps);
        }
        Ok(Self(options))
    }
}

impl SosOptions {
    fn resolve(options: Option<&Self>) -> NativeOptions {
        options.map_or_else(NativeOptions::default, |options| options.0)
    }
}

/// Identity expressing a polynomial as a sum of positively weighted squares.
#[pyclass(frozen, module = "symrs.verify")]
pub(super) struct SosCertificate(pub(super) NativeSos);

#[pymethods]
impl SosCertificate {
    /// Factor an exact rational Gram matrix, returning None if it is not PSD.
    /// Monomials are exponent vectors in the supplied variable order.
    #[staticmethod]
    fn from_gram(
        py: Python<'_>,
        variables: &Bound<'_, PyAny>,
        monomials: Vec<Vec<u32>>,
        gram: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Self>> {
        let variables = coerce::symbols(variables)?;
        let gram = gram
            .try_iter()?
            .map(|row| coerce::rational_items(row?.try_iter()?))
            .collect::<PyResult<Vec<_>>>()?;
        let limits = CadLimits::default();
        py.detach(move || ExactGram::from_gram(variables, monomials, gram, limits)?.factor(limits))
            .map(|proof| proof.map(Self))
            .map_err(symrs_error)
    }

    /// Each pair gives an exact Fraction weight and the polynomial to square.
    #[getter]
    fn weighted_squares(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyExpr)>> {
        self.0
            .weighted_squares()
            .iter()
            .map(|(weight, square)| {
                Ok((
                    coerce::fraction(py, weight)?,
                    PyExpr::from_expr(square.to_expr()),
                ))
            })
            .collect()
    }

    #[getter]
    fn basis_size(&self) -> usize {
        self.0.basis_size()
    }

    fn verify(&self, py: Python<'_>, polynomial: &Bound<'_, PyAny>) -> PyResult<bool> {
        let polynomial = sos_target(polynomial, &[], &[])?;
        py.detach(|| self.0.verify(&polynomial))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| sos_html(&self.0))
    }
}

/// Bounded-degree identity with SOS inequality multipliers and polynomial equality multipliers.
#[pyclass(frozen, module = "symrs.verify")]
pub(super) struct PutinarCertificate(pub(super) NativePutinar);

#[pymethods]
impl PutinarCertificate {
    #[getter]
    fn sigma0(&self) -> SosCertificate {
        SosCertificate(self.0.sigma0().clone())
    }

    #[getter]
    fn inequality_multipliers(&self) -> Vec<SosCertificate> {
        self.0
            .inequality_multipliers()
            .iter()
            .cloned()
            .map(SosCertificate)
            .collect()
    }

    /// Nonzero preordering multipliers paired with zero-based inequality indices.
    #[getter]
    fn product_multipliers(&self) -> Vec<(Vec<usize>, SosCertificate)> {
        self.0
            .product_multipliers()
            .iter()
            .map(|(indices, sos)| (indices.clone(), SosCertificate(sos.clone())))
            .collect()
    }

    #[getter]
    fn equality_multipliers(&self) -> Vec<PyExpr> {
        coerce::wrap_exprs(
            self.0
                .equality_multipliers()
                .iter()
                .map(symrs::Polynomial::to_expr),
        )
    }

    #[getter]
    fn degree_bound(&self) -> u32 {
        self.0.degree_bound()
    }

    /// Check the exact identity against the original ordered constraints.
    fn verify(
        &self,
        py: Python<'_>,
        polynomial: &Bound<'_, PyAny>,
        inequalities: &Bound<'_, PyAny>,
        equalities: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (polynomial, inequalities, equalities) =
            putinar_inputs(polynomial, inequalities, equalities)?;
        py.detach(|| self.0.verify(&polynomial, &inequalities, &equalities))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let inequalities = self.0.inequality_multipliers();
            let equalities = self.0.equality_multipliers();
            let mut output = html::card(
                "PutinarCertificate",
                "Polynomial nonnegativity on the supplied constraint set",
                &[
                    ("Degree bound", self.0.degree_bound().to_string()),
                    ("Inequality multipliers", inequalities.len().to_string()),
                    (
                        "Product multipliers",
                        self.0.product_multipliers().len().to_string(),
                    ),
                    ("Equality multipliers", equalities.len().to_string()),
                ],
            );
            output.push_str(&html::details("Free SOS term", &sos_html(self.0.sigma0())));
            for (indices, sos) in self.0.product_multipliers().iter().take(PREVIEW_ROWS) {
                let factors: Vec<_> = indices.iter().map(|i| (i + 1).to_string()).collect();
                let label = format!("SOS multiplier for inequalities {}", factors.join(" × "));
                output.push_str(&html::details(&label, &sos_html(sos)));
            }
            for (index, sos) in inequalities.iter().take(PREVIEW_ROWS).enumerate() {
                let label = format!("SOS multiplier for inequality {}", index + 1);
                output.push_str(&html::details(&label, &sos_html(sos)));
            }
            if inequalities.len() > PREVIEW_ROWS {
                output.push_str(&format!(
                    "<p>Showing {PREVIEW_ROWS} of {} inequality multipliers.</p>",
                    inequalities.len()
                ));
            }
            if !equalities.is_empty() {
                let rows: Vec<_> = equalities
                    .iter()
                    .take(PREVIEW_ROWS)
                    .enumerate()
                    .map(|(index, poly)| {
                        vec![
                            (index + 1).to_string(),
                            inline_math(&latex(&poly.to_expr())),
                        ]
                    })
                    .collect();
                let label = format!(
                    "Equality multipliers (showing {} of {})",
                    rows.len(),
                    equalities.len()
                );
                let table = html::table(&["Equality", "Multiplier"], &rows);
                output.push_str(&html::details(&label, &table));
            }
            output
        })
    }
}

/// A polynomial Lyapunov function with exact value and non-strict decrease certificates.
#[pyclass(frozen, module = "symrs.verify")]
struct LyapunovCertificate(NativeLyapunov);

#[pymethods]
impl LyapunovCertificate {
    #[getter]
    fn function(&self) -> PyExpr {
        PyExpr::from_expr(self.0.function().to_expr())
    }

    #[getter]
    fn value_sos(&self) -> SosCertificate {
        SosCertificate(self.0.value_sos().clone())
    }

    #[getter]
    fn decrease_sos(&self) -> SosCertificate {
        SosCertificate(self.0.decrease_sos().clone())
    }

    /// Check the origin equilibrium and both exact polynomial identities.
    fn verify(
        &self,
        py: Python<'_>,
        variables: &Bound<'_, PyAny>,
        dynamics: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let variables = coerce::symbols(variables)?;
        let dynamics = real_polynomials(dynamics)?;
        let epsilon = coerce::rational(epsilon)?;
        py.detach(|| self.0.verify(&variables, &dynamics, &epsilon))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let function = inline_math(&latex(&self.0.function().to_expr()));
            let mut output = html::card(
                "LyapunovCertificate",
                "SOS certificates for the lower bound and nonpositive derivative",
                &[("Lyapunov function", function)],
            );
            output.push_str(&html::details("Value SOS", &sos_html(self.0.value_sos())));
            output.push_str(&html::details(
                "Decrease SOS",
                &sos_html(self.0.decrease_sos()),
            ));
            output
        })
    }
}

const PREVIEW_ROWS: usize = 8;

fn sos_html(sos: &NativeSos) -> String {
    let squares = sos.weighted_squares();
    let card = html::card(
        "SosCertificate",
        "Exact weighted sum of squares",
        &[
            ("Gram basis size", sos.basis_size().to_string()),
            ("Weighted squares", squares.len().to_string()),
        ],
    );
    let rows: Vec<_> = squares
        .iter()
        .take(PREVIEW_ROWS)
        .map(|(weight, polynomial)| {
            vec![
                inline_math(&rational_latex(weight)),
                inline_math(&latex(&polynomial.to_expr())),
            ]
        })
        .collect();
    let table = html::table(&["Weight", "Polynomial squared"], &rows);
    let summary = format!("Terms (showing {} of {})", rows.len(), squares.len());
    format!("{card}{}", html::details(&summary, &table))
}
