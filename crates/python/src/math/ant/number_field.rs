//! Maximal orders, field arithmetic, and ideal and unit invariants.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_ant::number_field::class_group::{ClassGroup, class_group};
use symrs_ant::number_field::units::{UnitGroup, unit_group, unit_rank};
use symrs_ant::number_field::{NumberField, NumberFieldElement, PrimeIdealFactor};

use super::polynomial_latex;
use crate::coerce::{StrictRational, fraction, fraction_rows, fractions};
use crate::display::html;
use crate::support::{PyErrorMapping, symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNumberField>()?;
    module.add_class::<PyNumberFieldElement>()?;
    module.add_class::<PyPrimeDecomposition>()?;
    module.add_class::<PyClassGroup>()?;
    module.add_class::<PyUnitGroup>()
}

/// A rational number field with a computed maximal order.
#[pyclass(name = "NumberField", module = "symrs.ant", frozen)]
pub(super) struct PyNumberField(NumberField);

impl PyNumberField {
    pub(super) const fn field(&self) -> &NumberField {
        &self.0
    }
}

#[pymethods]
impl PyNumberField {
    #[new]
    fn new(py: Python<'_>, polynomial: Vec<StrictRational>) -> PyResult<Self> {
        py.detach(|| {
            NumberField::from_rationals(polynomial.into_iter().map(|c| c.0).collect()).map(Self)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn polynomial(&self) -> Vec<BigInt> {
        self.0.polynomial().to_vec()
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    #[getter]
    fn signature(&self) -> (usize, usize) {
        self.0.signature()
    }

    #[getter]
    fn discriminant(&self) -> BigInt {
        self.0.discriminant().clone()
    }

    #[getter]
    fn index(&self) -> BigInt {
        self.0.index().clone()
    }

    #[getter]
    fn integral_basis(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        fraction_rows(py, self.0.integral_basis())
    }

    #[getter]
    fn generator(&self) -> PyNumberFieldElement {
        PyNumberFieldElement(self.0.generator())
    }

    fn element(
        &self,
        py: Python<'_>,
        coefficients: Vec<StrictRational>,
    ) -> PyResult<PyNumberFieldElement> {
        py.detach(|| {
            self.0
                .element(coefficients.into_iter().map(|v| v.0).collect())
                .map(PyNumberFieldElement)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn integral_element(&self, coefficients: Vec<BigInt>) -> PyResult<PyNumberFieldElement> {
        self.0
            .integral_element(&coefficients)
            .map(PyNumberFieldElement)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn integral_coordinates(&self, element: &PyNumberFieldElement) -> PyResult<Vec<BigInt>> {
        self.0
            .integral_coordinates(&element.0)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn prime_decomposition(&self, py: Python<'_>, prime: u64) -> PyResult<PyPrimeDecomposition> {
        py.detach(|| {
            self.0
                .prime_decomposition(prime)
                .map(|factors| PyPrimeDecomposition { prime, factors })
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn class_group(&self, py: Python<'_>) -> PyResult<PyClassGroup> {
        py.detach(|| class_group(&self.0).map(PyClassGroup))
            .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn unit_rank(&self) -> usize {
        unit_rank(&self.0)
    }

    fn unit_group(&self, py: Python<'_>) -> PyResult<PyUnitGroup> {
        py.detach(|| unit_group(&self.0).map(PyUnitGroup))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_latex_(&self) -> String {
        let coefficients: Vec<_> = self
            .0
            .polynomial()
            .iter()
            .cloned()
            .map(BigRational::from_integer)
            .collect();
        format!(
            r"$\mathbb{{Q}}[t]/\langle {}\rangle$",
            polynomial_latex(&coefficients, "t")
        )
    }
}

/// An exact element in a number field, stored in the power basis.
#[derive(PartialEq)]
#[pyclass(name = "NumberFieldElement", module = "symrs.ant", frozen, eq)]
struct PyNumberFieldElement(NumberFieldElement);

#[pymethods]
impl PyNumberFieldElement {
    #[getter]
    fn field(&self) -> PyNumberField {
        PyNumberField(self.0.field().clone())
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients().iter())
    }

    fn norm(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let norm = py
            .detach(|| self.0.norm())
            .map_err(PyErrorMapping::into_py_err)?;
        fraction(py, &norm)
    }

    fn trace(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trace = py
            .detach(|| {
                let field = self.0.field();
                let generator = field.generator();
                let mut column = self.0.clone();
                let mut trace = BigRational::zero();
                for index in 0..field.degree() {
                    trace += &column.coefficients()[index];
                    if index + 1 < field.degree() {
                        column = column.mul(&generator)?;
                    }
                }
                Ok::<_, symrs_ant::AntError>(trace)
            })
            .map_err(PyErrorMapping::into_py_err)?;
        fraction(py, &trace)
    }

    fn __add__(&self, other: &Self) -> PyResult<Self> {
        self.0
            .add(&other.0)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        self.0
            .sub(&other.0)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0).map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.div(&other.0).map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.inverse().map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_latex_(&self) -> String {
        format!("${}$", polynomial_latex(self.0.coefficients(), "t"))
    }
}

/// Factorization of a rational prime in the maximal order.
#[pyclass(name = "PrimeDecomposition", module = "symrs.ant", frozen)]
struct PyPrimeDecomposition {
    #[pyo3(get)]
    prime: u64,
    factors: Vec<PrimeIdealFactor>,
}

#[pymethods]
impl PyPrimeDecomposition {
    #[getter]
    fn factors(&self) -> Vec<(usize, usize, BigInt)> {
        self.factors
            .iter()
            .map(|f| {
                (
                    f.ramification_index(),
                    f.residue_degree(),
                    f.ideal().norm().clone(),
                )
            })
            .collect()
    }

    #[getter]
    fn ideal_bases(&self) -> Vec<Vec<Vec<BigInt>>> {
        self.factors
            .iter()
            .map(|f| f.ideal().hnf_basis().to_vec())
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .factors()
            .into_iter()
            .map(|(e, f, norm)| vec![e.to_string(), f.to_string(), norm.to_string()])
            .collect();
        html::details(
            &format!("Prime decomposition of {}", self.prime),
            &html::table(
                &["Ramification index", "Residue degree", "Ideal norm"],
                &rows,
            ),
        )
    }
}

/// The finite ideal class group of the maximal order.
#[pyclass(name = "ClassGroup", module = "symrs.ant", frozen)]
struct PyClassGroup(ClassGroup);

#[pymethods]
impl PyClassGroup {
    #[getter]
    fn invariant_factors(&self) -> Vec<BigInt> {
        self.0.invariant_factors().to_vec()
    }

    #[getter]
    fn class_number(&self) -> BigInt {
        self.0.class_number()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Ideal class group",
            "Maximal order",
            &[
                ("Class number", self.class_number().to_string()),
                (
                    "Invariant factors",
                    format!("{:?}", self.0.invariant_factors()),
                ),
            ],
        )
    }
}

/// Roots of unity and a basis for the free part of a Dirichlet unit group.
#[pyclass(name = "UnitGroup", module = "symrs.ant", frozen)]
struct PyUnitGroup(UnitGroup);

#[pymethods]
impl PyUnitGroup {
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn torsion_order(&self) -> usize {
        self.0.torsion_order()
    }

    #[getter]
    fn torsion_generator(&self) -> PyNumberFieldElement {
        PyNumberFieldElement(self.0.torsion_generator().clone())
    }

    #[getter]
    fn fundamental_units(&self) -> Vec<PyNumberFieldElement> {
        self.0
            .fundamental_units()
            .iter()
            .cloned()
            .map(PyNumberFieldElement)
            .collect()
    }

    #[pyo3(signature = (bits = 53))]
    fn regulator(&self, py: Python<'_>, bits: u32) -> PyResult<Py<PyAny>> {
        let precision = BinaryPrecision::new(bits).map_err(symrs_error)?;
        let value = py
            .detach(|| self.0.regulator_approx(precision))
            .map_err(PyErrorMapping::into_py_err)?;
        fraction(py, &value.to_rational())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Dirichlet unit group",
            "Maximal order",
            &[
                ("Rank", self.rank().to_string()),
                ("Roots of unity", self.torsion_order().to_string()),
            ],
        )
    }
}
