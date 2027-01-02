//! Certified Galois classifications, exact splitting fields, and radical formulas.

use pyo3::prelude::*;
use symrs_algebra::UniPolynomial;
use symrs_ant::galois::radicals::{
    RadicalDefinition, RadicalFormula, cyclotomic_radicals as cyclotomic, radical_roots as radicals,
};
use symrs_ant::galois::splitting::{SplittingField, splitting_field as split};
use symrs_ant::galois::{GaloisGroup, galois_group as classify};

use crate::coerce::{StrictRational, fractions, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGaloisGroup>()?;
    module.add_class::<PySplittingField>()?;
    module.add_class::<PyRadicalFormula>()?;
    module.add_function(wrap_pyfunction!(galois_group, module)?)?;
    module.add_function(wrap_pyfunction!(splitting_field, module)?)?;
    module.add_function(wrap_pyfunction!(radical_roots, module)?)?;
    module.add_function(wrap_pyfunction!(cyclotomic_radicals, module)?)
}

/// Classifies the action on the roots of an irreducible rational polynomial.
/// Exact resolvents distinguish all 16 transitive groups of irreducible sextics.
#[pyfunction]
fn galois_group(py: Python<'_>, polynomial: Vec<StrictRational>) -> PyResult<PyGaloisGroup> {
    py.detach(|| classify(&univariate(polynomial)).map(PyGaloisGroup))
        .map_err(PyErrorMapping::into_py_err)
}

/// Adjoins all distinct roots and retains their multiplicities.
#[pyfunction]
fn splitting_field(py: Python<'_>, polynomial: Vec<StrictRational>) -> PyResult<PySplittingField> {
    py.detach(|| split(&univariate(polynomial)).map(PySplittingField))
        .map_err(PyErrorMapping::into_py_err)
}

/// Returns explicit complex roots using shared radical choices.
#[pyfunction]
fn radical_roots(py: Python<'_>, polynomial: Vec<StrictRational>) -> PyResult<PyRadicalFormula> {
    py.detach(|| radicals(&univariate(polynomial)).map(PyRadicalFormula))
        .map_err(PyErrorMapping::into_py_err)
}

/// Represents the primitive roots of unity of the given order.
#[pyfunction]
fn cyclotomic_radicals(py: Python<'_>, order: u32) -> PyResult<PyRadicalFormula> {
    py.detach(|| cyclotomic(order).map(PyRadicalFormula))
        .map_err(PyErrorMapping::into_py_err)
}

/// Result of a certified rational Galois-group classification.
#[pyclass(name = "GaloisGroup", module = "symrs.ant", frozen)]
struct PyGaloisGroup(GaloisGroup);

#[pymethods]
impl PyGaloisGroup {
    #[getter]
    fn name(&self) -> String {
        format!("{:?}", self.0)
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    #[getter]
    fn is_solvable(&self) -> bool {
        self.0.is_solvable()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Galois group",
            &self.name(),
            &[
                ("Order", self.order().to_string()),
                ("Solvable by radicals", self.is_solvable().to_string()),
            ],
        )
    }
}

/// A splitting field with roots represented in a common power basis.
#[pyclass(name = "SplittingField", module = "symrs.ant", frozen)]
struct PySplittingField(SplittingField);

type Root = (Vec<Py<PyAny>>, u32);

#[pymethods]
impl PySplittingField {
    #[getter]
    fn degree(&self) -> usize {
        self.0.field().degree()
    }

    #[getter]
    fn polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.field().minimal_polynomial())
    }

    #[getter]
    fn roots(&self, py: Python<'_>) -> PyResult<Vec<Root>> {
        self.0
            .roots()
            .iter()
            .map(|(root, multiplicity)| {
                let coefficients = fractions(py, (0..self.degree()).map(|i| root.coefficient(i)))?;
                Ok((coefficients, *multiplicity))
            })
            .collect()
    }

    fn automorphism_permutations(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.automorphism_permutations())
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Splitting field",
            "Exact power basis",
            &[
                ("Field degree", self.degree().to_string()),
                ("Distinct roots", self.0.roots().len().to_string()),
            ],
        )
    }
}

/// An ordered system of radical definitions and exact root expressions.
#[pyclass(name = "RadicalFormula", module = "symrs.ant", frozen)]
struct PyRadicalFormula(RadicalFormula);

#[pymethods]
impl PyRadicalFormula {
    #[getter]
    fn definitions(&self) -> Vec<(String, u32, Option<PyExpr>)> {
        self.0
            .definitions()
            .iter()
            .map(|definition| match definition {
                RadicalDefinition::Root {
                    symbol,
                    degree,
                    radicand,
                } => (
                    symbol.name().to_owned(),
                    *degree,
                    Some(PyExpr::from_expr(radicand.clone())),
                ),
                RadicalDefinition::PrimitiveUnity { symbol, order } => {
                    (symbol.name().to_owned(), *order, None)
                }
            })
            .collect()
    }

    #[getter]
    fn roots(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.roots().iter().cloned())
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .definitions()
            .iter()
            .map(|definition| match definition {
                RadicalDefinition::Root { symbol, degree, .. } => {
                    vec![symbol.name().into(), format!("{degree}-th root")]
                }
                RadicalDefinition::PrimitiveUnity { symbol, order } => vec![
                    symbol.name().into(),
                    format!("Primitive root of unity of order {order}"),
                ],
            })
            .collect();
        html::details(
            &format!("Radical formula ({} roots)", self.0.roots().len()),
            &html::table(&["Symbol", "Choice"], &rows),
        )
    }
}

fn univariate(polynomial: Vec<StrictRational>) -> UniPolynomial {
    UniPolynomial::from_coefficients(polynomial.into_iter().map(|v| v.0))
}
