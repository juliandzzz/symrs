//! Exact spinor-bracket algebra and the symbolic Parke–Taylor formula.

use std::ops::{Add, Mul, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyModule};
use symrs_hep::spinor::{
    self, AngleBracket, BracketPolynomial, ParkeTaylorAmplitude, SquareBracket,
};

use crate::core::latex::{inline_math, rational_latex};
use crate::support::{rational_value, symrs_error, type_error};

use super::super::rational_object;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAngleBracket>()?;
    module.add_class::<PySquareBracket>()?;
    module.add_class::<PyBracketPolynomial>()?;
    module.add_class::<PyParkeTaylorAmplitude>()?;
    module.add_function(wrap_pyfunction!(parke_taylor, module)?)?;
    module.add_function(wrap_pyfunction!(mandelstam_bracket, module)?)?;
    module.add_function(wrap_pyfunction!(angle_square_chain, module)?)?;
    module.add_function(wrap_pyfunction!(square_angle_chain, module)?)?;
    Ok(())
}

/// An oriented angle bracket of two zero-based leg IDs.
#[pyclass(frozen, eq, name = "AngleBracket", module = "symrs.hep")]
#[derive(PartialEq, Eq)]
struct PyAngleBracket(AngleBracket);

/// An oriented square bracket of two zero-based leg IDs.
#[pyclass(frozen, eq, name = "SquareBracket", module = "symrs.hep")]
#[derive(PartialEq, Eq)]
struct PySquareBracket(SquareBracket);

/// An exact bracket polynomial canonicalized modulo the Schouten relations.
#[pyclass(frozen, eq, name = "BracketPolynomial", module = "symrs.hep")]
#[derive(PartialEq, Eq)]
pub(super) struct PyBracketPolynomial(BracketPolynomial);

/// A Parke–Taylor tree amplitude `i * numerator / product(denominator)`.
#[pyclass(frozen, eq, name = "ParkeTaylorAmplitude", module = "symrs.hep")]
#[derive(PartialEq, Eq)]
pub(super) struct PyParkeTaylorAmplitude(ParkeTaylorAmplitude);

type BracketTerm = (Py<PyAny>, Vec<PyAngleBracket>, Vec<PySquareBracket>);

macro_rules! oriented_bracket_methods {
    ($class:ident, $native:ident, $conjugate:ident) => {
        #[pymethods]
        impl $class {
            #[new]
            fn new(i: usize, j: usize) -> Self {
                Self($native::new(i, j))
            }

            /// The ordered pair of leg IDs.
            #[getter]
            fn legs(&self) -> (usize, usize) {
                self.0.legs()
            }

            /// Exchange chiralities and reverse the leg order.
            fn conjugate(&self) -> $conjugate {
                $conjugate(self.0.conjugate())
            }

            /// View the bracket as an exact polynomial.
            fn as_polynomial(&self) -> PyBracketPolynomial {
                PyBracketPolynomial(self.0.into())
            }

            fn __repr__(&self) -> String {
                let (i, j) = self.legs();
                format!("{}({i}, {j})", stringify!($native))
            }
        }
    };
}

oriented_bracket_methods!(PyAngleBracket, AngleBracket, PySquareBracket);
oriented_bracket_methods!(PySquareBracket, SquareBracket, PyAngleBracket);

#[pymethods]
impl PyBracketPolynomial {
    #[new]
    #[pyo3(signature = (value=None))]
    fn new(value: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match value {
            None => Ok(Self(BracketPolynomial::zero())),
            Some(value) => coerce_polynomial(value)?.map(Self).ok_or_else(|| {
                type_error(
                    value,
                    "a bracket, BracketPolynomial, int, or fractions.Fraction",
                )
            }),
        }
    }

    /// Return canonical (coefficient, angle factors, square factors) terms.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<BracketTerm>> {
        self.0
            .terms()
            .map(|(coefficient, angles, squares)| {
                Ok((
                    rational_object(py, coefficient)?,
                    angles.iter().copied().map(PyAngleBracket).collect(),
                    squares.iter().copied().map(PySquareBracket).collect(),
                ))
            })
            .collect()
    }

    /// Whether there are no nonzero terms.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn _repr_latex_(&self) -> String {
        if self.0.is_zero() {
            return inline_math("0");
        }

        let mut body = String::new();
        for (index, (coefficient, angles, squares)) in self.0.terms().enumerate() {
            body.push_str(match (index, coefficient.is_negative()) {
                (0, false) => "",
                (0, true) => "-",
                (_, false) => " + ",
                (_, true) => " - ",
            });
            let magnitude = coefficient.abs();
            if !magnitude.is_one() || (angles.is_empty() && squares.is_empty()) {
                body.push_str(&rational_latex(&magnitude));
            }
            for angle in angles {
                let (left, right) = angle.legs();
                body.push_str(&format!(r"\langle {left},{right}\rangle"));
            }
            for square in squares {
                let (left, right) = square.legs();
                body.push_str(&format!("[{left},{right}]"));
            }
        }
        inline_math(&body)
    }

    /// Eliminate mixed angle–square pairs containing the chosen momentum pivot.
    fn reduce_momentum_conservation(
        &self,
        py: Python<'_>,
        legs: Vec<usize>,
        pivot: usize,
    ) -> PyResult<Self> {
        py.detach(|| self.0.reduce_momentum_conservation(&legs, pivot))
            .map(Self)
            .map_err(symrs_error)
    }
}

macro_rules! polynomial_arithmetic {
    ($class:ident, $lift:expr) => {
        #[pymethods]
        impl $class {
            fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                polynomial_binary(py, ($lift)(self), other, Add::add, false)
            }

            fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                self.__add__(py, other)
            }

            fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                polynomial_binary(py, ($lift)(self), other, Sub::sub, false)
            }

            fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                polynomial_binary(py, ($lift)(self), other, Sub::sub, true)
            }

            fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                polynomial_binary(py, ($lift)(self), other, Mul::mul, false)
            }

            fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                self.__mul__(py, other)
            }

            fn __neg__(&self) -> PyBracketPolynomial {
                PyBracketPolynomial(-($lift)(self))
            }

            fn __pow__(
                &self,
                py: Python<'_>,
                exponent: i64,
                modulo: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<PyBracketPolynomial> {
                if modulo.is_some() {
                    return Err(PyTypeError::new_err(
                        "modular exponentiation is not supported",
                    ));
                }
                let exponent = u32::try_from(exponent).map_err(|_| {
                    PyValueError::new_err("bracket exponent must be in 0..=2**32-1")
                })?;
                Ok(PyBracketPolynomial(
                    py.detach(|| ($lift)(self).pow(exponent)),
                ))
            }
        }
    };
}

polynomial_arithmetic!(PyAngleBracket, |value: &PyAngleBracket| {
    BracketPolynomial::from(value.0)
});
polynomial_arithmetic!(PySquareBracket, |value: &PySquareBracket| {
    BracketPolynomial::from(value.0)
});
polynomial_arithmetic!(PyBracketPolynomial, |value: &PyBracketPolynomial| value
    .0
    .clone());

#[pymethods]
impl PyParkeTaylorAmplitude {
    /// The signed numerator polynomial.
    #[getter]
    fn numerator(&self) -> PyBracketPolynomial {
        PyBracketPolynomial(self.0.numerator().clone())
    }

    /// The uncanceled angle factors of the denominator.
    #[getter]
    fn denominator(&self) -> Vec<PyAngleBracket> {
        self.0
            .denominator()
            .iter()
            .copied()
            .map(PyAngleBracket)
            .collect()
    }
}

/// Construct the exact MHV amplitude for two negative-helicity legs.
#[pyfunction]
fn parke_taylor(
    py: Python<'_>,
    order: Vec<usize>,
    negative_helicities: [usize; 2],
) -> PyResult<PyParkeTaylorAmplitude> {
    py.detach(|| spinor::parke_taylor(&order, negative_helicities))
        .map(PyParkeTaylorAmplitude)
        .map_err(symrs_error)
}

/// Return the bracket polynomial for the two-leg Mandelstam invariant.
#[pyfunction]
fn mandelstam_bracket(i: usize, j: usize) -> PyBracketPolynomial {
    PyBracketPolynomial(spinor::mandelstam(i, j))
}

/// Contract an angle–square chain over the supplied momentum sum.
#[pyfunction]
fn angle_square_chain(
    py: Python<'_>,
    left: usize,
    momentum_legs: Vec<usize>,
    right: usize,
) -> PyBracketPolynomial {
    PyBracketPolynomial(py.detach(|| spinor::angle_square_chain(left, &momentum_legs, right)))
}

/// Contract a square–angle chain over the supplied momentum sum.
#[pyfunction]
fn square_angle_chain(
    py: Python<'_>,
    left: usize,
    momentum_legs: Vec<usize>,
    right: usize,
) -> PyBracketPolynomial {
    PyBracketPolynomial(py.detach(|| spinor::square_angle_chain(left, &momentum_legs, right)))
}

fn polynomial_binary(
    py: Python<'_>,
    this: BracketPolynomial,
    other: &Bound<'_, PyAny>,
    operation: fn(BracketPolynomial, BracketPolynomial) -> BracketPolynomial,
    reflected: bool,
) -> PyResult<Py<PyAny>> {
    let Some(other) = coerce_polynomial(other)? else {
        return Ok(py.NotImplemented());
    };
    let (left, right) = if reflected {
        (other, this)
    } else {
        (this, other)
    };
    let result = py.detach(|| operation(left, right));
    Ok(Py::new(py, PyBracketPolynomial(result))?.into_any())
}

fn coerce_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Option<BracketPolynomial>> {
    if let Ok(value) = value.cast::<PyBracketPolynomial>() {
        return Ok(Some(value.get().0.clone()));
    }
    if let Ok(value) = value.cast::<PyAngleBracket>() {
        return Ok(Some(value.get().0.into()));
    }
    if let Ok(value) = value.cast::<PySquareBracket>() {
        return Ok(Some(value.get().0.into()));
    }
    if value.is_instance_of::<PyInt>() {
        let value = BigRational::from_integer(value.extract::<BigInt>()?);
        return Ok(Some(BracketPolynomial::constant(value)));
    }
    Ok(rational_value(value)?.map(BracketPolynomial::constant))
}

impl PyBracketPolynomial {
    pub(super) fn as_polynomial(&self) -> &BracketPolynomial {
        &self.0
    }
}

impl PyParkeTaylorAmplitude {
    pub(super) fn as_amplitude(&self) -> &ParkeTaylorAmplitude {
        &self.0
    }
}
