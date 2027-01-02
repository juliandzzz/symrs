//! Exact SI and named dimensions, including rational roots.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use symrs::units::{BaseDimension, Dimension};

use crate::coerce::{ExprRational, fraction, fractions};
use crate::core::latex::{escape_latex_text, inline_math, rational_latex};
use crate::support::symrs_error;

/// One of the seven SI axes, in the order used by Dimension.
#[pyclass(frozen, eq, hash, name = "BaseDimension", module = "symrs.units")]
#[derive(Eq, PartialEq, Hash)]
pub(super) struct PyBaseDimension(BaseDimension);

#[pymethods]
impl PyBaseDimension {
    #[classattr]
    #[pyo3(name = "Length")]
    const LENGTH: Self = Self(BaseDimension::Length);
    #[classattr]
    #[pyo3(name = "Mass")]
    const MASS: Self = Self(BaseDimension::Mass);
    #[classattr]
    #[pyo3(name = "Time")]
    const TIME: Self = Self(BaseDimension::Time);
    #[classattr]
    #[pyo3(name = "ElectricCurrent")]
    const ELECTRIC_CURRENT: Self = Self(BaseDimension::ElectricCurrent);
    #[classattr]
    #[pyo3(name = "Temperature")]
    const TEMPERATURE: Self = Self(BaseDimension::Temperature);
    #[classattr]
    #[pyo3(name = "AmountOfSubstance")]
    const AMOUNT_OF_SUBSTANCE: Self = Self(BaseDimension::AmountOfSubstance);
    #[classattr]
    #[pyo3(name = "LuminousIntensity")]
    const LUMINOUS_INTENSITY: Self = Self(BaseDimension::LuminousIntensity);

    fn __repr__(&self) -> String {
        format!("BaseDimension.{:?}", self.0)
    }

    fn _repr_latex_(&self) -> String {
        PyDimension::base(self)._repr_latex_()
    }
}

/// A physical dimension. Multiply, divide, or raise it to an exact rational power.
#[pyclass(
    frozen,
    eq,
    hash,
    from_py_object,
    name = "Dimension",
    module = "symrs.units"
)]
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(super) struct PyDimension(pub(super) Dimension);

#[pymethods]
impl PyDimension {
    #[new]
    fn new(exponents: [ExprRational; 7]) -> Self {
        Self(Dimension::from_rational(exponents.map(|e| e.0)))
    }

    #[staticmethod]
    fn dimensionless() -> Self {
        Self(Dimension::dimensionless())
    }

    #[staticmethod]
    fn base(base: &PyBaseDimension) -> Self {
        Self(Dimension::base(base.0))
    }

    #[staticmethod]
    fn custom(name: &str) -> Self {
        Self(Dimension::custom(name))
    }

    /// SI exponents, preserving even nonintegral and arbitrary-precision powers.
    #[getter]
    fn exponents(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.rational_exponents())
    }

    #[getter]
    fn custom_exponents(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<PyAny>>> {
        fraction_map(py, &self.0.custom_exponents())
    }

    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        self.0.checked_add(other.0).map(Self).map_err(symrs_error)
    }

    fn __truediv__(&self, other: &Self) -> PyResult<Self> {
        self.0.checked_sub(other.0).map(Self).map_err(symrs_error)
    }

    fn __pow__(&self, exponent: ExprRational, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "dimensions do not support modular powers",
            ));
        }
        self.0
            .checked_pow(&exponent.0)
            .map(Self)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!("Dimension({})", self.render(false))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&self.render(true))
    }
}

impl PyDimension {
    pub(super) fn render(self, tex: bool) -> String {
        let si = ["m", "kg", "s", "A", "K", "mol", "cd"]
            .into_iter()
            .zip(self.0.rational_exponents())
            .filter(|(_, exponent)| !exponent.is_zero())
            .map(|(name, exponent)| factor(name, &exponent, tex));
        let custom = self
            .0
            .custom_exponents()
            .into_iter()
            .map(|(name, exponent)| factor(&format!("[{name}]"), &exponent, tex));
        let terms = si.chain(custom).collect::<Vec<_>>();
        if terms.is_empty() {
            return "1".to_owned();
        }
        terms.join(if tex { r"\," } else { " " })
    }
}

pub(super) fn factor(name: &str, power: &BigRational, tex: bool) -> String {
    if tex {
        let base = format!(r"\mathrm{{{}}}", escape_latex_text(name));
        if power.is_one() {
            base
        } else {
            format!("{base}^{{{}}}", rational_latex(power))
        }
    } else if power.is_one() {
        name.to_owned()
    } else {
        format!("{name}^{power}")
    }
}

pub(super) fn fraction_map(
    py: Python<'_>,
    powers: &BTreeMap<String, BigRational>,
) -> PyResult<BTreeMap<String, Py<PyAny>>> {
    powers
        .iter()
        .map(|(name, power)| Ok((name.clone(), fraction(py, power)?)))
        .collect()
}
