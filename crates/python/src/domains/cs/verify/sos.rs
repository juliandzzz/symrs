//! Exact polynomial certificates obtained from Gram-matrix searches.

use pyo3::prelude::*;
use symrs_verify::sos::rounding::{self, GramRoundingLimits};
use symrs_verify::sos::{
    self, LyapunovCertificate as NativeLyapunov, PutinarCertificate as NativePutinar,
    SosCertificate as NativeSos, SosOptions as NativeOptions,
};

use crate::coerce;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SosOptions>()?;
    module.add_class::<SosCertificate>()?;
    module.add_class::<PutinarCertificate>()?;
    module.add_class::<LyapunovCertificate>()?;
    module.add_function(wrap_pyfunction!(decompose_sos, module)?)?;
    module.add_function(wrap_pyfunction!(round_gram, module)?)?;
    module.add_function(wrap_pyfunction!(putinar_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(synthesize_lyapunov, module)?)?;
    Ok(())
}

/// Search for an exact rational SOS certificate. None is inconclusive.
#[pyfunction(signature = (polynomial, *, options=None))]
fn decompose_sos(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    options: Option<&SosOptions>,
) -> PyResult<Option<SosCertificate>> {
    let polynomial = coerce::polynomial(polynomial)?;
    let options = SosOptions::resolve(options);
    py.detach(|| sos::decompose_sos(&polynomial, options))
        .map(|certificate| certificate.map(SosCertificate))
        .map_err(symrs_error)
}

/// Recover an exact SOS from a numerical Gram candidate in a supplied monomial basis.
///
/// Basis rows are exponent vectors in variables order. None is inconclusive.
#[pyfunction(signature = (polynomial, variables, basis, approximate, *, max_dimension=None, max_precision_bits=None))]
fn round_gram(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    basis: Vec<Vec<u32>>,
    approximate: Vec<Vec<f64>>,
    max_dimension: Option<usize>,
    max_precision_bits: Option<u32>,
) -> PyResult<Option<SosCertificate>> {
    let polynomial = coerce::polynomial(polynomial)?;
    let variables = coerce::symbols(variables)?;
    let mut limits = GramRoundingLimits::default();
    if let Some(value) = max_dimension {
        limits = limits.with_max_dimension(value);
    }
    if let Some(value) = max_precision_bits {
        limits = limits.with_max_precision_bits(value);
    }
    py.detach(|| rounding::round_gram(&polynomial, &variables, &basis, &approximate, limits))
        .map(|certificate| certificate.map(SosCertificate))
        .map_err(symrs_error)
}

/// Certify nonnegativity where inequality polynomials are nonnegative and
/// equality polynomials vanish. None is inconclusive.
#[pyfunction(signature = (polynomial, inequalities, equalities, max_degree, *, options=None))]
fn putinar_certificate(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    inequalities: &Bound<'_, PyAny>,
    equalities: &Bound<'_, PyAny>,
    max_degree: u32,
    options: Option<&SosOptions>,
) -> PyResult<Option<PutinarCertificate>> {
    let polynomial = coerce::polynomial(polynomial)?;
    let inequalities = coerce::polynomials(inequalities)?;
    let equalities = coerce::polynomials(equalities)?;
    let options = SosOptions::resolve(options);
    py.detach(|| {
        sos::putinar_certificate(&polynomial, &inequalities, &equalities, max_degree, options)
    })
    .map(|certificate| certificate.map(PutinarCertificate))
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
    let dynamics = coerce::polynomials(dynamics)?;
    let epsilon = coerce::rational(epsilon)?;
    let options = SosOptions::resolve(options);
    py.detach(|| sos::synthesize_lyapunov(&variables, &dynamics, degree_bound, &epsilon, options))
        .map(|certificate| certificate.map(LyapunovCertificate))
        .map_err(symrs_error)
}

/// Resource and rational reconstruction bounds for SOS certificate searches.
#[pyclass(frozen, module = "symrs.verify")]
struct SosOptions(NativeOptions);

#[pymethods]
impl SosOptions {
    #[new]
    #[pyo3(signature = (*, max_columns=128, max_iterations=80, max_denominator=65_536))]
    fn new(max_columns: usize, max_iterations: usize, max_denominator: u32) -> Self {
        Self(NativeOptions::new(
            max_columns,
            max_iterations,
            max_denominator,
        ))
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
        let polynomial = coerce::polynomial(polynomial)?;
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
        let polynomial = coerce::polynomial(polynomial)?;
        let inequalities = coerce::polynomials(inequalities)?;
        let equalities = coerce::polynomials(equalities)?;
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
                    ("Equality multipliers", equalities.len().to_string()),
                ],
            );
            output.push_str(&html::details("Free SOS term", &sos_html(self.0.sigma0())));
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
        let dynamics = coerce::polynomials(dynamics)?;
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
