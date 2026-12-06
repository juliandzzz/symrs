//! Polynomial Calculus and PCR derivations with exact rational coefficients.

use pyo3::prelude::*;
use symrs::Symbol;
use symrs_tcs::proof_complexity as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{Variable, items, rational};
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::type_error;

use super::super::{PyTcsLimits, limits_or_default, tcs_error};
use super::{bounded_table, read_polynomial, read_polynomials, ring_variables, write_polynomial};

/// The non-input axioms enabled in a rational PC or PCR certificate.
#[pyclass(
    frozen,
    from_py_object,
    name = "PcMode",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct PcMode(PcModeKind);

#[derive(Clone)]
enum PcModeKind {
    Rational,
    Boolean,
    Resolution(Vec<(Symbol, Symbol)>),
}

#[pymethods]
impl PcMode {
    /// Only the listed input equations are axioms.
    #[staticmethod]
    fn rational() -> Self {
        Self(PcModeKind::Rational)
    }

    /// Add `x^2 - x = 0` for every declared variable.
    #[staticmethod]
    fn boolean() -> Self {
        Self(PcModeKind::Boolean)
    }

    /// Add Boolean axioms and `x + x_bar - 1 = 0` for each disjoint pair.
    #[staticmethod]
    fn resolution(pairs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut complements = Vec::new();
        for pair in items(pairs)? {
            let pair = pair?;
            let (left, right) = pair
                .extract::<(Variable, Variable)>()
                .map_err(|_| type_error(&pair, "a (variable, variable) pair"))?;
            complements.push((left.0, right.0));
        }
        Ok(Self(PcModeKind::Resolution(complements)))
    }

    /// One of `"rational"`, `"boolean"`, or `"resolution"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            PcModeKind::Rational => "rational",
            PcModeKind::Boolean => "boolean",
            PcModeKind::Resolution(_) => "resolution",
        }
    }

    /// Declared complement pairs in the order supplied to `resolution`.
    #[getter]
    fn pairs(&self) -> Vec<(String, String)> {
        match &self.0 {
            PcModeKind::Resolution(pairs) => pairs
                .iter()
                .map(|(left, right)| (left.name().to_owned(), right.name().to_owned()))
                .collect(),
            PcModeKind::Rational | PcModeKind::Boolean => Vec::new(),
        }
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Kind", self.kind().to_owned())];
        let details = match &self.0 {
            PcModeKind::Resolution(pairs) => {
                rows.push(("Complement pairs", pairs.len().to_string()));
                let table = bounded_table(
                    &["#", "Variable", "Complement"],
                    pairs,
                    |index, (left, right)| {
                        vec![
                            index.to_string(),
                            left.name().to_owned(),
                            right.name().to_owned(),
                        ]
                    },
                );
                html::details(&format!("Complement pairs ({})", pairs.len()), &table)
            }
            PcModeKind::Rational | PcModeKind::Boolean => String::new(),
        };
        format!(
            "{}{details}",
            html::card("PcMode", "Enabled non-input axioms", &rows),
        )
    }
}

impl PcMode {
    fn native(&self) -> native::PcMode<'_> {
        match &self.0 {
            PcModeKind::Rational => native::PcMode::Rational,
            PcModeKind::Boolean => native::PcMode::Boolean,
            PcModeKind::Resolution(pairs) => native::PcMode::Resolution(pairs),
        }
    }
}

/// A local derivation rule; proof-line and input indices are zero-based.
#[pyclass(
    frozen,
    from_py_object,
    name = "PcRule",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct PcRule(native::PcRule);

#[pymethods]
impl PcRule {
    /// Use the input equation at this index.
    #[staticmethod]
    fn input(index: usize) -> Self {
        Self(native::PcRule::Input(index))
    }

    /// Use the Boolean axiom `x^2 - x = 0` for `variable`.
    #[staticmethod]
    fn boolean(variable: Variable) -> Self {
        Self(native::PcRule::Boolean(variable.0))
    }

    /// Use the complement axiom `x + x_bar - 1 = 0` for `variable`.
    #[staticmethod]
    fn complement(variable: Variable) -> Self {
        Self(native::PcRule::Complement(variable.0))
    }

    /// Multiply an earlier line by a declared variable.
    #[staticmethod]
    fn multiply(line: usize, variable: Variable) -> Self {
        Self(native::PcRule::Multiply {
            line,
            variable: variable.0,
        })
    }

    /// Add exact rational multiples of two earlier lines.
    #[staticmethod]
    fn linear_combination(
        left: usize,
        left_scale: &Bound<'_, PyAny>,
        right: usize,
        right_scale: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(native::PcRule::LinearCombination {
            left,
            left_scale: rational(left_scale)?,
            right,
            right_scale: rational(right_scale)?,
        }))
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = match &self.0 {
            native::PcRule::Input(index) => vec![
                ("Kind", "input".to_owned()),
                ("Input index", index.to_string()),
            ],
            native::PcRule::Boolean(variable) => vec![
                ("Kind", "boolean".to_owned()),
                ("Variable", variable.name().to_owned()),
            ],
            native::PcRule::Complement(variable) => vec![
                ("Kind", "complement".to_owned()),
                ("Variable", variable.name().to_owned()),
            ],
            native::PcRule::Multiply { line, variable } => vec![
                ("Kind", "multiply".to_owned()),
                ("Line", line.to_string()),
                ("Variable", variable.name().to_owned()),
            ],
            native::PcRule::LinearCombination {
                left,
                left_scale,
                right,
                right_scale,
            } => vec![
                ("Kind", "linear_combination".to_owned()),
                ("Left line", left.to_string()),
                ("Left scale", inline_math(&rational_latex(left_scale))),
                ("Right line", right.to_string()),
                ("Right scale", inline_math(&rational_latex(right_scale))),
            ],
        };
        html::card("PcRule", "Local derivation rule", &rows)
    }

    /// Rule name in `input`, `boolean`, `complement`, `multiply`, or `linear_combination`.
    #[getter]
    fn kind(&self) -> &'static str {
        rule_kind(&self.0)
    }
}

/// A claimed polynomial equation `polynomial = 0` with its justification.
#[pyclass(
    frozen,
    from_py_object,
    name = "PcLine",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct PcLine(native::PcLine);

#[pymethods]
impl PcLine {
    #[new]
    fn new(polynomial: &Bound<'_, PyAny>, rule: &PcRule) -> PyResult<Self> {
        Ok(Self(native::PcLine {
            polynomial: read_polynomial(polynomial)?,
            rule: rule.0.clone(),
        }))
    }

    /// The claimed equation polynomial.
    #[getter]
    fn polynomial(&self) -> PyResult<PyPolynomial> {
        write_polynomial(self.0.polynomial.clone())
    }

    /// The local derivation rule.
    #[getter]
    fn rule(&self) -> PcRule {
        PcRule(self.0.rule.clone())
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            (
                "Equation",
                inline_math(&format!("{} = 0", latex(&self.0.polynomial.to_expr()))),
            ),
            ("Rule", rule_kind(&self.0.rule).to_owned()),
        ];
        html::card("PcLine", "Claimed polynomial equation", &rows)
    }
}

/// Checks a rational PC/PCR refutation from the listed input equations.
///
/// Every line must have total degree at most `max_degree` and the last must
/// equal `1`. A mismatched equation or degree bound returns `False`.
///
/// Raises
/// ------
/// ValueError
///     A malformed polynomial, invalid reference, unavailable axiom, invalid
///     complement pair, or exhausted resource budget.
#[pyfunction]
#[pyo3(signature = (variables, inputs, mode, proof, max_degree, *, limits=None))]
pub(super) fn verify_polynomial_calculus(
    py: Python<'_>,
    variables: Vec<Variable>,
    inputs: &Bound<'_, PyAny>,
    mode: &PcMode,
    proof: &Bound<'_, PyAny>,
    max_degree: u32,
    limits: Option<&PyTcsLimits>,
) -> PyResult<bool> {
    let variables = ring_variables(variables)?;
    let inputs = read_polynomials(inputs)?;
    let proof = read_proof_lines(proof)?;
    let mode = mode.native();
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::verify_polynomial_calculus(&variables, &inputs, mode, &proof, max_degree, limits)
    })
    .map_err(tcs_error)
}

/// Computes the canonical multilinear representative modulo all `x^2 - x`.
///
/// This does not substitute PCR complement variables; the ambient ring tag is retained.
#[pyfunction]
#[pyo3(signature = (polynomial, *, limits=None))]
pub(super) fn boolean_multilinear_reduce(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<PyPolynomial> {
    let polynomial = read_polynomial(polynomial)?;
    let limits = limits_or_default(limits);
    let reduced = py
        .detach(|| native::boolean_multilinear_reduce(&polynomial, limits))
        .map_err(tcs_error)?;
    write_polynomial(reduced)
}

fn rule_kind(rule: &native::PcRule) -> &'static str {
    match rule {
        native::PcRule::Input(_) => "input",
        native::PcRule::Boolean(_) => "boolean",
        native::PcRule::Complement(_) => "complement",
        native::PcRule::Multiply { .. } => "multiply",
        native::PcRule::LinearCombination { .. } => "linear_combination",
    }
}

fn read_proof_lines(proof: &Bound<'_, PyAny>) -> PyResult<Vec<native::PcLine>> {
    items(proof)?
        .map(|line| {
            let line = line?;
            line.cast::<PcLine>()
                .map(|line| line.borrow().0.clone())
                .map_err(|_| type_error(&line, "PcLine"))
        })
        .collect()
}
