//! Finite-precision p-adic balls and certified polynomial lifts.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs_ant::AntError;
use symrs_ant::padic::{Padic, PadicField, PadicValuation};

use crate::coerce::{StrictRational, fraction};
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyQp>()?;
    module.add_class::<PyPadicNumber>()
}

/// The p-adic field associated with a prime p.
#[pyclass(name = "Qp", module = "symrs.ant", frozen)]
struct PyQp(PadicField);

#[pymethods]
impl PyQp {
    #[new]
    fn new(prime: u64) -> PyResult<Self> {
        PadicField::new(prime)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn prime(&self) -> u64 {
        self.0.prime()
    }

    #[pyo3(signature = (value, digits = 20))]
    fn __call__(
        &self,
        py: Python<'_>,
        value: StrictRational,
        digits: u32,
    ) -> PyResult<PyPadicNumber> {
        py.detach(|| {
            self.0
                .approximate_rational(&value.0, digits)
                .map(PyPadicNumber)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    #[pyo3(signature = (residue, offset = 0, digits = 20))]
    fn residue_ball(&self, residue: BigInt, offset: i64, digits: u32) -> PyResult<PyPadicNumber> {
        self.0
            .residue_ball(&residue, offset, digits)
            .map(PyPadicNumber)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn hensel_lift_root(
        &self,
        py: Python<'_>,
        polynomial: Vec<BigInt>,
        seed: BigInt,
        digits: u32,
    ) -> PyResult<PyPadicNumber> {
        py.detach(|| {
            self.0
                .hensel_lift_root(&polynomial, &seed, digits)
                .map(PyPadicNumber)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn hensel_lift_factors(
        &self,
        py: Python<'_>,
        polynomial: Vec<BigInt>,
        monic: Vec<u64>,
        complement: Vec<u64>,
        digits: u32,
    ) -> PyResult<(Vec<BigInt>, Vec<BigInt>)> {
        py.detach(|| {
            self.0
                .hensel_lift_factors(&polynomial, &monic, &complement, digits)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn newton_slopes(
        &self,
        py: Python<'_>,
        polynomial: Vec<BigInt>,
    ) -> PyResult<Vec<(usize, Py<PyAny>)>> {
        let polygon = py
            .detach(|| self.0.newton_polygon(&polynomial))
            .map_err(PyErrorMapping::into_py_err)?;
        polygon
            .segments()
            .map(|s| Ok((s.multiplicity(), fraction(py, &s.root_valuation())?)))
            .collect()
    }

    /// Lift one Newton factor. An isolated positive fractional valuation uses
    /// absolute precision `digits`; integer valuations use scaled precision.
    fn lift_newton_segment(
        &self,
        py: Python<'_>,
        polynomial: Vec<BigInt>,
        segment_index: usize,
        digits: u32,
    ) -> PyResult<Vec<PyPadicNumber>> {
        let coefficients = py
            .detach(|| {
                self.0
                    .lift_newton_segment(&polynomial, segment_index, digits)
            })
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(coefficients.into_iter().map(PyPadicNumber).collect())
    }

    #[pyo3(signature = (residue, digits = 20))]
    fn teichmuller(&self, py: Python<'_>, residue: BigInt, digits: u32) -> PyResult<PyPadicNumber> {
        py.detach(|| {
            if digits == 0 {
                return Err(AntError::InvalidInput(
                    "Teichmüller lift requires positive precision",
                ));
            }
            self.0.residue_ball(&BigInt::ZERO, 0, digits)?;
            let prime = BigInt::from(self.0.prime());
            let residue = residue.mod_floor(&prime);
            if residue.is_zero() {
                return self.0.approximate_rational(&BigInt::ZERO.into(), digits);
            }
            let exponent = prime.pow(digits - 1);
            let lifted = residue.modpow(&exponent, &(&exponent * prime));
            self.0.residue_ball(&lifted, 0, digits)
        })
        .map(PyPadicNumber)
        .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_latex_(&self) -> String {
        format!(r"$\mathbb{{Q}}_{{{}}}$", self.prime())
    }
}

/// An exact zero or an approximation x + O(p^N). Equality compares balls.
#[derive(PartialEq)]
#[pyclass(name = "PadicNumber", module = "symrs.ant", frozen, eq)]
struct PyPadicNumber(Padic);

#[pymethods]
impl PyPadicNumber {
    #[getter]
    fn prime(&self) -> u64 {
        self.0.prime()
    }

    #[getter]
    fn precision(&self) -> Option<i64> {
        self.0.precision()
    }

    #[getter]
    fn unit_residue(&self) -> Option<BigInt> {
        self.0.unit_residue().cloned()
    }

    fn valuation(&self) -> (&'static str, Option<i64>) {
        match self.0.valuation() {
            PadicValuation::Exact(value) => ("exact", Some(value)),
            PadicValuation::AtLeast(value) => ("at_least", Some(value)),
            PadicValuation::Infinity => ("infinity", None),
        }
    }

    fn truncate(&self, precision: i64) -> PyResult<Self> {
        self.0
            .truncate(precision)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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

    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        self.0
            .mul(&other.0)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __truediv__(&self, other: &Self) -> PyResult<Self> {
        self.0
            .div(&other.0)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn inverse(&self) -> PyResult<Self> {
        self.0
            .inverse()
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn pow(&self, py: Python<'_>, power: i64, digits: u32) -> PyResult<Self> {
        py.detach(|| self.0.pow(power, digits).map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn sqrt(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sqrt().map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn log(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.log().map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn exp(&self, py: Python<'_>, digits: u32) -> PyResult<Self> {
        py.detach(|| self.0.exp(digits).map(Self))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_latex_(&self) -> String {
        let p = self.prime();
        match self.0.valuation() {
            PadicValuation::Infinity => "$0$".into(),
            PadicValuation::AtLeast(n) => format!("$O({p}^{{{n}}})$"),
            PadicValuation::Exact(v) => {
                let unit = self.0.unit_residue().expect("certified unit");
                let n = self.0.precision().expect("finite ball");
                if v == 0 {
                    format!("${unit}+O({p}^{{{n}}})$")
                } else {
                    format!(r"${unit}\cdot {p}^{{{v}}}+O({p}^{{{n}}})$")
                }
            }
        }
    }
}
