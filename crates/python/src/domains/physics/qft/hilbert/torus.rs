//! Exact Laurent characters and normalized Haar projection on product tori.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::prelude::*;
use symrs_qft::hilbert::torus::{self, LaurentPolynomial, TorusError, WeylFactor};

use super::PySu3Rep;
use crate::coerce::{fraction, rational};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWeylFactor>()?;
    module.add_function(wrap_pyfunction!(u1_character, module)?)?;
    module.add_function(wrap_pyfunction!(su2_character, module)?)?;
    module.add_function(wrap_pyfunction!(su3_character, module)?)?;
    module.add_function(wrap_pyfunction!(spin4_character, module)?)?;
    module.add_function(wrap_pyfunction!(so5_character, module)?)?;
    module.add_function(wrap_pyfunction!(normalized_haar, module)?)?;
    Ok(())
}

/// A compact factor supplying the torus coordinates and Weyl measure.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "WeylFactor",
    module = "symrs.qft.hilbert"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyWeylFactor {
    U1,
    Su2,
    Su3,
    Spin4,
    So5,
}

/// U(1) character as a list of (exponent vector, coefficient) terms.
#[pyfunction]
fn u1_character(py: Python<'_>, charge: BigInt) -> PyResult<Vec<TorusTerm>> {
    character_terms(py, &torus::u1_character(charge))
}

/// SU(2) character as a list of (exponent vector, coefficient) terms.
#[pyfunction]
fn su2_character(py: Python<'_>, highest_weight: u32) -> PyResult<Vec<TorusTerm>> {
    let character = py.detach(|| torus::su2_character(highest_weight));
    character_terms(py, &character)
}

/// SU(3) character as a list of (exponent vector, coefficient) terms.
#[pyfunction]
fn su3_character(py: Python<'_>, representation: &PySu3Rep) -> PyResult<Vec<TorusTerm>> {
    let character = py.detach(|| torus::su3_character(representation.0));
    character_terms(py, &character)
}

/// Spin(4) character with the left SU(2) coordinate followed by the right.
#[pyfunction]
fn spin4_character(py: Python<'_>, left: u32, right: u32) -> PyResult<Vec<TorusTerm>> {
    let character = py.detach(|| torus::spin4_character([left, right]));
    character_terms(py, &character)
}

/// SO(5) tensor character in orthogonal weights first >= second >= 0.
/// The vector has weight (1, 0) and the Weyl tensor (2, 2).
#[pyfunction]
fn so5_character(py: Python<'_>, first: u16, second: u16) -> PyResult<Vec<TorusTerm>> {
    let character = py
        .detach(|| torus::so5_character([first, second]))
        .map_err(symrs_error)?;
    character_terms(py, &character)
}

/// Integrate Laurent terms with normalized product Haar measure.
/// Exponent vectors concatenate the individual torus coordinates in factor order.
#[pyfunction]
fn normalized_haar(
    py: Python<'_>,
    terms: Vec<TorusInput<'_>>,
    factors: Vec<PyWeylFactor>,
) -> PyResult<Py<PyAny>> {
    let factors: Vec<WeylFactor> = factors.into_iter().map(Into::into).collect();
    let terms = terms
        .into_iter()
        .map(|(exponents, coefficient)| Ok((exponents, rational(&coefficient)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let value = py
        .detach(|| integrate_terms(terms, &factors))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

fn character_terms<const N: usize>(
    py: Python<'_>,
    character: &LaurentPolynomial<N>,
) -> PyResult<Vec<TorusTerm>> {
    character
        .terms()
        .map(|(exponents, coefficient)| Ok((exponents.to_vec(), fraction(py, coefficient)?)))
        .collect()
}

fn integrate_terms(
    terms: Vec<(Vec<BigInt>, BigRational)>,
    factors: &[WeylFactor],
) -> Result<BigRational, TorusError> {
    let rank = factors.iter().map(|factor| factor.rank()).sum::<usize>();
    let mut total = BigRational::zero();
    for (exponents, mut coefficient) in terms {
        if exponents.len() != rank {
            return Err(TorusError::HaarRank {
                polynomial: exponents.len(),
                factors: rank,
            });
        }
        let mut coordinates = exponents.into_iter();
        for &factor in factors {
            let first = coordinates.next().expect("validated torus rank");
            let weight = match factor {
                WeylFactor::U1 | WeylFactor::Su2 => {
                    LaurentPolynomial::monomial([first], BigRational::one())
                        .normalized_haar(&[factor])
                }
                WeylFactor::Su3 | WeylFactor::Spin4 | WeylFactor::So5 => {
                    let second = coordinates.next().expect("validated torus rank");
                    LaurentPolynomial::monomial([first, second], BigRational::one())
                        .normalized_haar(&[factor])
                }
            }?;
            coefficient *= weight;
            if coefficient.is_zero() {
                break;
            }
        }
        total += coefficient;
    }
    Ok(total)
}

impl From<PyWeylFactor> for WeylFactor {
    fn from(value: PyWeylFactor) -> Self {
        match value {
            PyWeylFactor::U1 => Self::U1,
            PyWeylFactor::Su2 => Self::Su2,
            PyWeylFactor::Su3 => Self::Su3,
            PyWeylFactor::Spin4 => Self::Spin4,
            PyWeylFactor::So5 => Self::So5,
        }
    }
}

type TorusInput<'py> = (Vec<BigInt>, Bound<'py, PyAny>);
type TorusTerm = (Vec<BigInt>, Py<PyAny>);
