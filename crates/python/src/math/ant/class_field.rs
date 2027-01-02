//! Ray class groups with Artin symbols, and certified CM class polynomials.

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ant::class_field::hilbert::{HilbertClassLimits, hilbert_class_polynomial as hilbert};
use symrs_ant::class_field::ray::{
    RayClassGroup, RayClassLimits, RayClassModulus, ray_class_group,
};
use symrs_ant::number_field::{IntegralIdeal, NumberField, PrimeIdealFactor};
use symrs_ant::{AntError, Result};

use super::number_field::PyNumberField;
use crate::display::html;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRayClassGroup>()?;
    module.add_function(wrap_pyfunction!(hilbert_class_polynomial, module)?)
}

/// Computes the exact monic class polynomial of a negative quadratic order discriminant.
/// Returns integer coefficients in ascending degree order.
#[pyfunction]
fn hilbert_class_polynomial(py: Python<'_>, discriminant: i64) -> PyResult<Vec<BigInt>> {
    py.detach(|| {
        let polynomial = hilbert(discriminant, HilbertClassLimits::default())?;
        Ok::<_, symrs_ant::AntError>(
            polynomial
                .coefficients()
                .iter()
                .map(BigRational::to_integer)
                .collect(),
        )
    })
    .map_err(PyErrorMapping::into_py_err)
}

/// A certified ray class group with its minimal conductor and arithmetic Artin map.
#[pyclass(name = "RayClassGroup", module = "symrs.ant", frozen)]
struct PyRayClassGroup(RayClassGroup);

#[pymethods]
impl PyRayClassGroup {
    #[new]
    #[pyo3(signature = (field, generators, *, real_places = Vec::new()))]
    fn new(
        py: Python<'_>,
        field: &PyNumberField,
        generators: Vec<Vec<BigInt>>,
        real_places: Vec<usize>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let finite = ideal_from_generators(field.field(), &generators)?;
            let modulus = RayClassModulus::new(finite, real_places)?;
            ray_class_group(&modulus, RayClassLimits::default()).map(Self)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    /// Input modulus as (finite ideal row HNF, real place indices).
    #[getter]
    fn modulus(&self) -> Modulus {
        modulus_data(self.0.modulus())
    }

    /// Minimal modulus as (finite ideal row HNF, real place indices).
    #[getter]
    fn conductor(&self) -> Modulus {
        modulus_data(self.0.conductor())
    }

    #[getter]
    fn invariant_factors(&self) -> Vec<BigInt> {
        self.0.invariant_factors().to_vec()
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// Artin coordinates for a nonzero ideal coprime to the conductor.
    fn artin(&self, py: Python<'_>, generators: Vec<Vec<BigInt>>) -> PyResult<Vec<BigInt>> {
        py.detach(|| {
            let ideal = ideal_from_generators(self.field(), &generators)?;
            self.0.artin(&ideal)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    /// Artin coordinates of an unramified prime ideal indexed as in prime_decomposition.
    #[pyo3(signature = (prime, factor = 0))]
    fn frobenius(&self, py: Python<'_>, prime: u64, factor: usize) -> PyResult<Vec<BigInt>> {
        py.detach(|| self.0.frobenius(&self.prime_factor(prime, factor)?))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Residue degree in the ray class field above an unramified prime ideal.
    #[pyo3(signature = (prime, factor = 0))]
    fn residue_degree(&self, py: Python<'_>, prime: u64, factor: usize) -> PyResult<BigInt> {
        py.detach(|| self.0.residue_degree(&self.prime_factor(prime, factor)?))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Whether an unramified prime ideal splits completely in the ray class field.
    #[pyo3(signature = (prime, factor = 0))]
    fn splits_completely(&self, py: Python<'_>, prime: u64, factor: usize) -> PyResult<bool> {
        py.detach(|| self.0.splits_completely(&self.prime_factor(prime, factor)?))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Ray class group",
            &format!("Base field discriminant {}", self.field().discriminant()),
            &[
                ("Order", self.order().to_string()),
                (
                    "Invariant factors",
                    format!("{:?}", self.0.invariant_factors()),
                ),
                (
                    "Finite conductor norm",
                    self.0.conductor().finite_ideal().norm().to_string(),
                ),
                (
                    "Real conductor places",
                    format!("{:?}", self.0.conductor().real_places()),
                ),
            ],
        )
    }
}

impl PyRayClassGroup {
    fn field(&self) -> &NumberField {
        self.0.modulus().finite_ideal().field()
    }

    fn prime_factor(&self, prime: u64, factor: usize) -> Result<PrimeIdealFactor> {
        self.field()
            .prime_decomposition(prime)?
            .into_iter()
            .nth(factor)
            .ok_or(AntError::InvalidInput(
                "prime ideal factor index out of range",
            ))
    }
}

fn ideal_from_generators(field: &NumberField, rows: &[Vec<BigInt>]) -> Result<IntegralIdeal> {
    let generators = rows
        .iter()
        .map(|row| field.integral_element(row))
        .collect::<Result<Vec<_>>>()?;
    field.ideal_generated_by(&generators)
}

type Modulus = (Vec<Vec<BigInt>>, Vec<usize>);

fn modulus_data(modulus: &RayClassModulus) -> Modulus {
    (
        modulus.finite_ideal().hnf_basis().to_vec(),
        modulus.real_places().to_vec(),
    )
}
