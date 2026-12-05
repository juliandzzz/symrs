//! Exact N=1 superspace over the Gaussian rationals.

use num_bigint::BigUint;
use num_traits::{One, Signed, Zero};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs_qft::superspace::{
    ComponentParity, ComponentPolynomial, Gaussian, Jet, LorentzIndex, SpinorIndex,
};

use crate::coerce::{fraction, rational};
use crate::core::latex::{inline_math, rational_latex, symbol_latex};
use crate::support::symrs_error;

mod compiler;
mod superfields;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyComponentParity>()?;
    module.add_class::<PyLorentzIndex>()?;
    module.add_class::<PySpinorIndex>()?;
    module.add_class::<PyJet>()?;
    module.add_class::<PyComponentPolynomial>()?;
    superfields::register(module)?;
    compiler::register(module)
}

/// Statistics of a component and all its spacetime derivatives.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "ComponentParity",
    module = "symrs.qft.superspace"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyComponentParity {
    Even,
    Odd,
}

/// A spacetime coordinate with metric signature (+, −, −, −).
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "LorentzIndex",
    module = "symrs.qft.superspace"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyLorentzIndex {
    Time,
    X,
    Y,
    Z,
}

/// A two-component spinor index, dotted or undotted according to usage.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "SpinorIndex",
    module = "symrs.qft.superspace"
)]
#[derive(Clone, Copy, PartialEq)]
enum PySpinorIndex {
    One,
    Two,
}

/// A component generator with symmetric spacetime derivative orders.
#[pyclass(frozen, eq, name = "Jet", module = "symrs.qft.superspace")]
#[derive(PartialEq)]
struct PyJet(Jet);

#[pymethods]
impl PyJet {
    #[new]
    fn new(name: String, parity: PyComponentParity) -> Self {
        Self(Jet::new(name, parity.into()))
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[getter]
    fn parity(&self) -> PyComponentParity {
        match self.0.parity() {
            ComponentParity::Even => PyComponentParity::Even,
            ComponentParity::Odd => PyComponentParity::Odd,
        }
    }

    /// Derivative counts in (time, x, y, z) order.
    #[getter]
    fn orders(&self) -> (BigUint, BigUint, BigUint, BigUint) {
        let [t, x, y, z] = self.0.orders();
        (t.clone(), x.clone(), y.clone(), z.clone())
    }

    fn has_derivatives(&self) -> bool {
        self.0.has_derivatives()
    }

    fn derivative(&self, index: PyLorentzIndex) -> Self {
        Self(self.0.derivative(index.into()))
    }

    fn __repr__(&self) -> String {
        format!(
            "Jet({:?}, parity={:?}, orders={:?})",
            self.name(),
            self.0.parity(),
            self.0.orders()
        )
    }

    fn _repr_latex_(&self) -> String {
        let parity = match self.0.parity() {
            ComponentParity::Even => "even",
            ComponentParity::Odd => "odd",
        };
        inline_math(&format!(r#"{},\quad\text{{{parity}}}"#, jet_latex(&self.0)))
    }
}

/// A sparse supercommuting component-jet polynomial.
#[pyclass(
    frozen,
    eq,
    name = "ComponentPolynomial",
    module = "symrs.qft.superspace"
)]
#[derive(PartialEq)]
struct PyComponentPolynomial(ComponentPolynomial);

#[pymethods]
impl PyComponentPolynomial {
    #[staticmethod]
    fn zero() -> Self {
        Self(ComponentPolynomial::zero())
    }

    #[staticmethod]
    fn one() -> Self {
        Self(ComponentPolynomial::one())
    }

    /// A rational or an exact Gaussian coefficient supplied as (real, imaginary).
    #[staticmethod]
    fn constant(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(ComponentPolynomial::constant(gaussian(value)?)))
    }

    #[staticmethod]
    fn jet(jet: &PyJet) -> Self {
        Self(ComponentPolynomial::jet(jet.0.clone()))
    }

    /// Terms as (((jet, exponent), …), coefficient), with exact (real, imaginary) pairs.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<ComponentTerm>> {
        self.0
            .terms()
            .map(|(monomial, coefficient)| {
                let factors = monomial
                    .factors()
                    .map(|(jet, exponent)| (PyJet(jet.clone()), exponent.clone()))
                    .collect();
                Ok((factors, gaussian_parts(py, coefficient)?))
            })
            .collect()
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn is_homogeneous(&self, parity: PyComponentParity) -> bool {
        self.0.is_homogeneous(parity.into())
    }

    fn scale(&self, py: Python<'_>, coefficient: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coefficient = gaussian(coefficient)?;
        Ok(Self(py.detach(|| self.0.scale(&coefficient))))
    }

    fn pow(&self, py: Python<'_>, exponent: usize) -> Self {
        Self(py.detach(|| self.0.pow(exponent)))
    }

    fn partial(&self, py: Python<'_>, index: PyLorentzIndex) -> Self {
        Self(py.detach(|| self.0.partial(index.into())))
    }

    fn jet_derivative(&self, py: Python<'_>, jet: &PyJet) -> Self {
        Self(py.detach(|| self.0.jet_derivative(&jet.0)))
    }

    fn __add__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 + &rhs.0))
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 - &rhs.0))
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 * &rhs.0))
    }

    fn __neg__(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| -&self.0))
    }

    fn __repr__(&self) -> String {
        format!("ComponentPolynomial(terms={})", self.0.terms().len())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&component_latex(&self.0))
    }
}

impl From<PyComponentParity> for ComponentParity {
    fn from(value: PyComponentParity) -> Self {
        match value {
            PyComponentParity::Even => Self::Even,
            PyComponentParity::Odd => Self::Odd,
        }
    }
}

impl From<PyLorentzIndex> for LorentzIndex {
    fn from(value: PyLorentzIndex) -> Self {
        match value {
            PyLorentzIndex::Time => Self::Time,
            PyLorentzIndex::X => Self::X,
            PyLorentzIndex::Y => Self::Y,
            PyLorentzIndex::Z => Self::Z,
        }
    }
}

impl From<PySpinorIndex> for SpinorIndex {
    fn from(value: PySpinorIndex) -> Self {
        match value {
            PySpinorIndex::One => Self::One,
            PySpinorIndex::Two => Self::Two,
        }
    }
}

fn gaussian(value: &Bound<'_, PyAny>) -> PyResult<Gaussian> {
    if value.is_instance_of::<PyTuple>() {
        let (real, imaginary) = value.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        Gaussian::new(rational(&real)?, rational(&imaginary)?).map_err(symrs_error)
    } else {
        Gaussian::from_rational(rational(value)?).map_err(symrs_error)
    }
}

fn gaussian_parts(py: Python<'_>, value: &Gaussian) -> PyResult<GaussianParts> {
    Ok((
        fraction(py, value.real_part())?,
        fraction(py, value.imaginary_part())?,
    ))
}

type GaussianParts = (Py<PyAny>, Py<PyAny>);
type ComponentTerm = (Vec<(PyJet, BigUint)>, GaussianParts);

fn component_latex(polynomial: &ComponentPolynomial) -> String {
    if polynomial.is_zero() {
        return "0".to_owned();
    }
    let mut terms = polynomial.terms();
    let mut body: Vec<_> = terms
        .by_ref()
        .take(12)
        .map(|(monomial, coefficient)| {
            let mut factors = monomial.factors();
            if factors.len() == 0 {
                return format!(r"\left({}\right)", gaussian_latex(coefficient));
            }
            let mut factor_strings = Vec::new();
            if !coefficient.real_part().is_one() || !coefficient.imaginary_part().is_zero() {
                factor_strings.push(format!(r"\left({}\right)", gaussian_latex(coefficient)));
            }
            factor_strings.extend(factors.by_ref().map(|(jet, exponent)| {
                let factor = jet_latex(jet);
                if exponent.is_one() {
                    factor
                } else {
                    format!(r"\left({factor}\right)^{{{exponent}}}")
                }
            }));
            factor_strings.join(r"\,")
        })
        .collect();
    if terms.len() > 0 {
        body.push(r"\cdots".to_owned());
    }
    body.join("+")
}

fn gaussian_latex(value: &Gaussian) -> String {
    let re = value.real_part();
    let im = value.imaginary_part();
    if im.is_zero() {
        rational_latex(re)
    } else if re.is_zero() {
        format!("{}i", rational_latex(im))
    } else {
        let sign = if im.is_negative() { "" } else { "+" };
        format!("{}{sign}{}i", rational_latex(re), rational_latex(im))
    }
}

fn jet_latex(jet: &Jet) -> String {
    let name = symbol_latex(jet.name());
    let derivatives = jet
        .orders()
        .iter()
        .enumerate()
        .filter(|(_, order)| !order.is_zero())
        .map(|(axis, order)| {
            if order.is_one() {
                format!(r"\partial_{axis}")
            } else {
                format!(r"\partial_{axis}^{{{order}}}")
            }
        })
        .collect::<Vec<_>>();
    if derivatives.is_empty() {
        name
    } else {
        format!(r"{}\!\left({name}\right)", derivatives.join(" "))
    }
}
