//! Python bindings for exact algebraic and discrete proof certificates.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyListMethods, PyMapping, PyMappingMethods};
use symrs::{Polynomial, Symbol};
use symrs_algebra::Monomial;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{self, Variable};
use crate::core::latex;
use crate::display::html;
use crate::support::type_error;

mod calculus;
mod discrete;
mod moments;
mod nullstellensatz;
mod sos;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<calculus::PcMode>()?;
    module.add_class::<calculus::PcRule>()?;
    module.add_class::<calculus::PcLine>()?;
    module.add_class::<nullstellensatz::NullstellensatzCertificate>()?;
    module.add_class::<sos::SosConstraints>()?;
    module.add_class::<sos::WeightedSquare>()?;
    module.add_class::<sos::SosPreorderTerm>()?;
    module.add_class::<sos::PositivstellensatzCertificate>()?;
    module.add_class::<sos::LdlCertificate>()?;
    module.add_class::<moments::Pseudoexpectation>()?;
    module.add_class::<moments::PseudoexpectationCertificate>()?;
    module.add_class::<moments::MomentMatrix>()?;
    module.add_class::<discrete::ResolutionStep>()?;
    module.add_class::<discrete::ResolutionStats>()?;
    module.add_class::<discrete::CuttingPlanesInequality>()?;
    module.add_class::<discrete::CuttingPlanesStep>()?;
    module.add_class::<discrete::CuttingPlanesStats>()?;
    module.add_function(wrap_pyfunction!(
        calculus::boolean_multilinear_reduce,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        calculus::verify_polynomial_calculus,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        nullstellensatz::search_nullstellensatz,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sos::certify_psd, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete::verify_resolution_refutation,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        discrete::verify_cutting_planes_refutation,
        module
    )?)
}

/// Sorts a declared ring and rejects repeated symbols.
pub(super) fn ring_variables(values: Vec<Variable>) -> PyResult<Vec<Symbol>> {
    let mut variables = coerce::variables(values);
    variables.sort();
    if variables.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(PyValueError::new_err("variables must be distinct"));
    }
    Ok(variables)
}

/// Returns the declared ring, its canonical sorted form, and the declared-index map.
pub(super) fn declared_variables(
    values: Vec<Variable>,
) -> PyResult<(Vec<Symbol>, Vec<Symbol>, Vec<usize>)> {
    let declared = coerce::variables(values);
    let mut canonical = declared.clone();
    canonical.sort();
    if canonical.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(PyValueError::new_err("variables must be distinct"));
    }
    let order = declared
        .iter()
        .map(|variable| {
            canonical
                .binary_search(variable)
                .expect("declared variables were checked to be distinct")
        })
        .collect();
    Ok((declared, canonical, order))
}

/// Extracts a first-class polynomial or an expression accepted by the algebraic front end.
pub(super) fn read_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        return Ok(polynomial.borrow().inner.clone());
    }
    coerce::polynomial(value)
}

pub(super) fn read_polynomials(values: &Bound<'_, PyAny>) -> PyResult<Vec<Polynomial>> {
    coerce::items(values)?
        .map(|value| read_polynomial(&value?))
        .collect()
}

/// Wraps a native polynomial in the algebra namespace using its canonical ring.
pub(super) fn write_polynomial(polynomial: Polynomial) -> PyResult<PyPolynomial> {
    let ring = polynomial.variables().to_vec();
    PyPolynomial::from_polynomial(polynomial, ring)
}

pub(super) fn write_polynomials(
    polynomials: impl IntoIterator<Item = Polynomial>,
) -> PyResult<Vec<PyPolynomial>> {
    polynomials.into_iter().map(write_polynomial).collect()
}

pub(super) fn read_rationals(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    coerce::items(values)?
        .map(|value| coerce::rational(&value?))
        .collect()
}

pub(super) fn read_rational_matrix(values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    coerce::items(values)?
        .map(|row| read_rationals(&row?))
        .collect()
}

pub(super) fn write_rationals(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values
        .iter()
        .map(|value| coerce::fraction(py, value))
        .collect()
}

pub(super) fn write_rational_matrix(
    py: Python<'_>,
    values: &[Vec<BigRational>],
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    values.iter().map(|row| write_rationals(py, row)).collect()
}

/// Reads a mapping from declared monomial exponent tuples to exact rationals.
pub(super) fn read_moments(
    moments: &Bound<'_, PyMapping>,
    order: &[usize],
) -> PyResult<BTreeMap<Monomial, BigRational>> {
    let mut result = BTreeMap::new();
    for item in moments.items()?.iter() {
        let powers = item.get_item(0)?;
        let coefficient = item.get_item(1)?;
        let powers = powers
            .extract::<Vec<u32>>()
            .map_err(|_| type_error(&powers, "a tuple of nonnegative exponents"))?;
        if powers.len() != order.len() {
            return Err(PyValueError::new_err(
                "each moment needs exactly one exponent per variable",
            ));
        }
        let mut canonical = vec![0; powers.len()];
        for (declared, &power) in powers.iter().enumerate() {
            canonical[order[declared]] = power;
        }
        result.insert(
            Monomial(canonical.into_boxed_slice()),
            coerce::rational(&coefficient)?,
        );
    }
    Ok(result)
}

pub(super) fn write_monomials(monomials: &[Monomial]) -> Vec<Vec<u32>> {
    monomials
        .iter()
        .map(|monomial| monomial.0.to_vec())
        .collect()
}

const TABLE_ROW_LIMIT: usize = 12;
const MATRIX_AXIS_LIMIT: usize = 8;

/// Renders a polynomial as inline LaTeX for a notebook cell.
pub(super) fn polynomial_latex(polynomial: &Polynomial) -> String {
    latex::inline_math(&latex::latex(&polynomial.to_expr()))
}

/// Renders a table, invoking the row renderer only within the display budget.
pub(super) fn bounded_table<T>(
    headers: &[&str],
    rows: &[T],
    mut render: impl FnMut(usize, &T) -> Vec<String>,
) -> String {
    let shown = rows.len().min(TABLE_ROW_LIMIT);
    let mut rendered = rows
        .iter()
        .take(shown)
        .enumerate()
        .map(|(index, row)| render(index, row))
        .collect::<Vec<_>>();
    if shown < rows.len() {
        let mut note = vec![format!("... {} more", rows.len() - shown)];
        note.resize(headers.len(), String::new());
        rendered.push(note);
    }
    html::table(headers, &rendered)
}

/// Renders a rational matrix with both axes capped before any entry formatting.
pub(super) fn bounded_matrix_table(
    corner: &str,
    row_labels: &[String],
    column_labels: &[String],
    entries: &[Vec<BigRational>],
) -> String {
    let shown_rows = row_labels.len().min(MATRIX_AXIS_LIMIT);
    let shown_columns = column_labels.len().min(MATRIX_AXIS_LIMIT);
    let mut headers = vec![corner.to_owned()];
    headers.extend(column_labels.iter().take(shown_columns).cloned());
    if shown_columns < column_labels.len() {
        headers.push("...".to_owned());
    }
    let header_refs = headers.iter().map(String::as_str).collect::<Vec<_>>();
    let mut rows = Vec::with_capacity(shown_rows + 1);
    for (label, row_entries) in row_labels.iter().take(shown_rows).zip(entries) {
        let mut cells = vec![label.clone()];
        cells.extend(
            row_entries
                .iter()
                .take(shown_columns)
                .map(|value| latex::inline_math(&latex::rational_latex(value))),
        );
        if shown_columns < column_labels.len() {
            cells.push("...".to_owned());
        }
        rows.push(cells);
    }
    if shown_rows < row_labels.len() {
        let mut note = vec![format!("... {} more rows", row_labels.len() - shown_rows)];
        note.resize(headers.len(), String::new());
        rows.push(note);
    }
    html::table(&header_refs, &rows)
}
