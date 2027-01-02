//! Python bindings for exact integer arithmetic, elimination, and partitions.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, ToPrimitive, Zero};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use symrs::math::elimination::{self, EliminationError};
use symrs::math::ntheory::{self, LinearDiophantineSolution};
use symrs::{ExprView, Polynomial};
use symrs_algebra::curves::projective;

use super::PyPolynomial;
use crate::coerce;
use crate::core::PyExpr;
use crate::support::symrs_error;

type Factorization = BTreeMap<BigUint, u32>;
type IntegerPair = (BigInt, BigInt);
type LinearFamily = (IntegerPair, Vec<IntegerPair>);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(is_prime, module)?)?;
    module.add_function(wrap_pyfunction!(next_prime, module)?)?;
    module.add_function(wrap_pyfunction!(prev_prime, module)?)?;
    module.add_function(wrap_pyfunction!(sieve_primes, module)?)?;
    module.add_function(wrap_pyfunction!(prime_pi, module)?)?;
    module.add_function(wrap_pyfunction!(factor_int, module)?)?;
    module.add_function(wrap_pyfunction!(factor_int_batch, module)?)?;
    module.add_function(wrap_pyfunction!(divisors, module)?)?;
    module.add_function(wrap_pyfunction!(totient, module)?)?;
    module.add_function(wrap_pyfunction!(mobius, module)?)?;
    module.add_function(wrap_pyfunction!(crt, module)?)?;
    module.add_function(wrap_pyfunction!(mod_inverse, module)?)?;
    module.add_function(wrap_pyfunction!(sqrt_mod, module)?)?;
    module.add_function(wrap_pyfunction!(primitive_root, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_log, module)?)?;
    module.add_function(wrap_pyfunction!(continued_fraction, module)?)?;
    module.add_function(wrap_pyfunction!(diophantine_linear, module)?)?;
    module.add_function(wrap_pyfunction!(diophantine_pell, module)?)?;
    module.add_function(wrap_pyfunction!(resultant, module)?)?;
    module.add_function(wrap_pyfunction!(macaulay_resultant, module)?)?;
    module.add_function(wrap_pyfunction!(discriminant, module)?)?;
    module.add_function(wrap_pyfunction!(partition_number, module)?)?;
    module.add_function(wrap_pyfunction!(integer_partitions, module)?)?;
    Ok(())
}

/// Test primality of a nonnegative integer.
///
/// Exact up to 2**64 - 1; above that, True means probable prime.
#[pyfunction]
fn is_prime(py: Python<'_>, n: BigUint) -> bool {
    py.detach(|| ntheory::is_prime(&n))
}

/// Return the least prime strictly above nonnegative n.
///
/// Candidates above 2**64 - 1 use probable-prime testing.
#[pyfunction]
fn next_prime(py: Python<'_>, n: BigUint) -> BigUint {
    py.detach(|| ntheory::next_prime(&n))
}

/// Return the greatest prime strictly below nonnegative n, or None if n <= 2.
///
/// Candidates above 2**64 - 1 use probable-prime testing.
#[pyfunction]
fn prev_prime(py: Python<'_>, n: BigUint) -> Option<BigUint> {
    py.detach(|| ntheory::prev_prime(&n))
}

/// List all primes at most limit in ascending order. The limit is a nonnegative 64-bit integer.
#[pyfunction]
fn sieve_primes(py: Python<'_>, limit: u64) -> Vec<u64> {
    py.detach(|| ntheory::sieve_primes(limit))
}

/// Count primes at most limit without storing them. The limit is a nonnegative 64-bit integer.
#[pyfunction]
fn prime_pi(py: Python<'_>, limit: u64) -> u64 {
    py.detach(|| ntheory::prime_pi(limit))
}

/// Factor nonnegative n into a dict of {prime: exponent}, ordered by prime.
///
/// One returns {}; zero returns {0: 1}. Factors above 2**64 - 1 are probable primes.
#[pyfunction]
fn factor_int(py: Python<'_>, n: BigUint) -> PyResult<Factorization> {
    py.detach(|| ntheory::try_factor_int(&n))
        .map_err(symrs_error)
}

/// Factor a sequence of nonnegative integers in input order, without holding the GIL.
#[pyfunction]
fn factor_int_batch(py: Python<'_>, values: Vec<BigUint>) -> Vec<Factorization> {
    py.detach(|| ntheory::factor_int_batch(&values))
}

/// List the positive divisors of nonnegative n in ascending order; zero returns [].
#[pyfunction]
fn divisors(py: Python<'_>, n: BigUint) -> PyResult<Vec<BigUint>> {
    py.detach(|| ntheory::try_divisors(&n)).map_err(symrs_error)
}

/// Count the invertible residue classes modulo positive n.
#[pyfunction]
fn totient(py: Python<'_>, n: BigUint) -> PyResult<BigUint> {
    require_positive(&n)?;
    Ok(py.detach(|| ntheory::totient(&n)))
}

/// Return the Möbius function of positive n as -1, 0, or 1.
#[pyfunction]
fn mobius(py: Python<'_>, n: BigUint) -> PyResult<i8> {
    require_positive(&n)?;
    Ok(py.detach(|| ntheory::mobius(&n)))
}

/// Solve (residue, modulus) congruences, including compatible non-coprime moduli.
///
/// Return (least nonnegative residue, lcm of moduli), or None for incompatible
/// congruences or a nonpositive modulus. An empty system returns (0, 1).
#[pyfunction]
fn crt(congruences: Vec<IntegerPair>) -> Option<IntegerPair> {
    ntheory::crt(&congruences)
}

/// Return the least nonnegative modular inverse, or None if no inverse exists
/// or the modulus is nonpositive.
#[pyfunction]
fn mod_inverse(value: BigInt, modulus: BigInt) -> Option<BigInt> {
    ntheory::mod_inverse(&value, &modulus)
}

/// Return a modular square root of nonnegative value, or None if none exists
/// or the modulus is zero. The returned root need not be the smallest.
#[pyfunction]
fn sqrt_mod(py: Python<'_>, value: BigUint, modulus: BigUint) -> Option<BigUint> {
    py.detach(|| ntheory::sqrt_mod(&value, &modulus))
}

/// Return the least positive primitive root of a nonnegative modulus, or None.
#[pyfunction]
fn primitive_root(py: Python<'_>, modulus: BigUint) -> Option<BigUint> {
    py.detach(|| ntheory::primitive_root(&modulus))
}

/// Find the least nonnegative k such that base**k == target modulo modulus.
///
/// Operands must be nonnegative; return None if modulus <= 1 or the
/// congruence has no solution.
#[pyfunction]
fn discrete_log(
    py: Python<'_>,
    target: BigUint,
    base: BigUint,
    modulus: BigUint,
) -> Option<BigUint> {
    py.detach(|| ntheory::discrete_log(&target, &base, &modulus))
}

/// Return the exact simple continued fraction of a rational or square root.
///
/// Irrational sqrt(d), for a nonnegative 32-bit integer d, returns [a0, period].
/// Rational inputs and exact squares return a flat list of terms.
#[pyfunction]
fn continued_fraction<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let expression = PyExpr::coerce_expr(value)?;
    let py = value.py();
    if let Some(rational) = expression.as_rational() {
        return PyList::new(py, ntheory::continued_fraction_rational(rational));
    }
    let radicand = match expression.view() {
        ExprView::Function { function, args } if function.name() == "sqrt" => {
            let [argument] = args else {
                return Err(PyTypeError::new_err("sqrt expects one exact radicand"));
            };
            argument
        }
        ExprView::RationalPow { base, exponent }
            if exponent.numer().is_one() && exponent.denom() == &BigInt::from(2) =>
        {
            base
        }
        _ => {
            return Err(PyTypeError::new_err(
                "expected an exact rational or sqrt(d)",
            ));
        }
    };
    let d = radicand
        .as_rational()
        .filter(|n| n.is_integer())
        .and_then(|n| n.numer().to_u32())
        .ok_or_else(|| PyValueError::new_err("sqrt(d) requires a nonnegative 32-bit integer d"))?;
    let (a0, period) = py.detach(|| ntheory::continued_fraction_sqrt(u64::from(d)));
    let terms = PyList::new(py, [a0])?;
    if !period.is_empty() {
        terms.append(period)?;
    }
    Ok(terms)
}

/// Solve a*x + b*y = c over the integers.
///
/// Return (origin, basis), with all solutions given by adding integer linear
/// combinations of the basis vectors to the origin. The zero equation has
/// two basis vectors; other consistent equations have one. Return None if
/// no solution exists.
#[pyfunction]
fn diophantine_linear(a: BigInt, b: BigInt, c: BigInt) -> Option<LinearFamily> {
    match ntheory::diophantine_linear(&a, &b, &c)? {
        LinearDiophantineSolution::AllPairs => Some((
            (0.into(), 0.into()),
            vec![(1.into(), 0.into()), (0.into(), 1.into())],
        )),
        LinearDiophantineSolution::Family { origin, direction } => Some((origin, vec![direction])),
    }
}

/// Return the fundamental positive solution (x, y) to x**2 - d*y**2 = 1.
///
/// The radicand d is a nonnegative 64-bit integer; perfect squares return None.
#[pyfunction]
fn diophantine_pell(py: Python<'_>, d: u64) -> Option<IntegerPair> {
    let solution = py.detach(|| ntheory::diophantine_pell(d))?;
    let (x, y) = solution.fundamental();
    Some((x.clone(), y.clone()))
}

/// Return the resultant of two exact polynomials with respect to a symbol or its name.
/// Other symbols remain polynomial parameters.
#[pyfunction]
fn resultant(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let variable = PyExpr::coerce_symbol(variable)?;
    let left = PyExpr::coerce_expr(left)?;
    let right = PyExpr::coerce_expr(right)?;
    let result = py
        .detach(|| symrs_algebra::commutative::resultant_exprs(&left, &right, &variable))
        .map_err(symrs_error)?;
    Ok(PyExpr::from_expr(result))
}

/// Return the exact Macaulay resultant of n homogeneous forms in n ordered variables.
///
/// Supply one nonzero form of positive degree per distinct symbol (or name).
/// Forms may be Polynomial objects, exact expressions or polynomial strings.
/// All symbols outside `vars` are polynomial parameters over the rationals;
/// homogeneity is tested in `vars` alone. Domain restrictions are rejected.
/// The resultant vanishes exactly for a common projective root over the
/// algebraic closure, including roots at infinity.
#[pyfunction]
fn macaulay_resultant(
    py: Python<'_>,
    polys: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let variables = coerce::symbols(vars)?;
    let mut forms = Vec::new();
    for item in coerce::items(polys)? {
        let item = item?;
        let form = if let Ok(poly) = item.cast::<PyPolynomial>() {
            let poly = poly.get();
            py.detach(|| poly.as_polynomial().to_expr())
        } else {
            coerce::expr(&item)?
        };
        forms.push(form);
    }
    py.detach(|| projective::parametric_macaulay_resultant_exprs(&forms, &variables))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Return the discriminant of an exact polynomial with respect to a symbol or its name.
/// Other symbols remain polynomial parameters.
#[pyfunction]
fn discriminant(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let variable = PyExpr::coerce_symbol(variable)?;
    let value = PyExpr::coerce_expr(value)?;
    let result = py
        .detach(|| -> Result<_, EliminationError> {
            let value = Polynomial::from_expr(&value)?;
            Ok(elimination::discriminant(&value, &variable)?.to_expr())
        })
        .map_err(symrs_error)?;
    Ok(PyExpr::from_expr(result))
}

/// Count the partitions of nonnegative n, optionally bounding n.
#[pyfunction]
#[pyo3(signature = (n, *, max_n=None))]
fn partition_number(py: Python<'_>, n: usize, max_n: Option<usize>) -> PyResult<BigUint> {
    let limits = partition_limits(max_n, None);
    py.detach(|| symrs::math::partition_number_with_limits(n, &limits))
        .map_err(symrs_error)
}

/// List the partitions of nonnegative n in descending lexicographic order.
///
/// Zero has the single empty partition. Both limits are optional and inclusive.
#[pyfunction]
#[pyo3(signature = (n, *, max_n=None, max_partitions=None))]
fn integer_partitions(
    py: Python<'_>,
    n: usize,
    max_n: Option<usize>,
    max_partitions: Option<usize>,
) -> PyResult<Vec<Vec<usize>>> {
    let limits = partition_limits(max_n, max_partitions);
    py.detach(|| symrs::math::integer_partitions_with_limits(n, &limits))
        .map_err(symrs_error)
}

fn partition_limits(
    max_n: Option<usize>,
    max_partitions: Option<usize>,
) -> symrs::math::CombinatoricsLimits {
    let mut limits = symrs::math::CombinatoricsLimits::default();
    if let Some(n) = max_n {
        limits = limits.with_max_partition_degree(n);
    }
    if let Some(count) = max_partitions {
        limits = limits.with_max_enumerated_partitions(count);
    }
    limits
}

fn require_positive(n: &BigUint) -> PyResult<()> {
    if n.is_zero() {
        return Err(symrs_error("n must be positive"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Expr;

    #[test]
    fn divisors_rejects_oversized_results() {
        Python::initialize();
        Python::attach(|py| {
            let primorial: BigUint = ntheory::sieve_primes(97)
                .into_iter()
                .map(BigUint::from)
                .product();
            let err = divisors(py, &primorial * &primorial).unwrap_err();
            assert!(err.is_instance_of::<PyValueError>(py));
            assert!(divisors(py, BigUint::zero()).unwrap().is_empty());
        });
    }

    #[test]
    fn continued_fraction_returns_periodic_and_rational_lists() {
        Python::initialize();
        Python::attach(|py| {
            let sqrt = |d| Py::new(py, PyExpr::from_expr(symrs::sqrt(Expr::integer(d)))).unwrap();
            let value = sqrt(2);
            let terms = continued_fraction(value.bind(py).as_any()).unwrap();
            assert_eq!(terms.get_item(0).unwrap().extract::<u32>().unwrap(), 1);
            assert_eq!(
                terms.get_item(1).unwrap().extract::<Vec<u32>>().unwrap(),
                [2]
            );
            let value = sqrt(23);
            let terms = continued_fraction(value.bind(py).as_any()).unwrap();
            assert_eq!(terms.get_item(0).unwrap().extract::<u32>().unwrap(), 4);
            assert_eq!(
                terms.get_item(1).unwrap().extract::<Vec<u32>>().unwrap(),
                [1, 3, 1, 8]
            );
            let exact = sqrt(9);
            let terms = continued_fraction(exact.bind(py).as_any()).unwrap();
            assert_eq!(terms.extract::<Vec<u32>>().unwrap(), [3]);
            let integer = (-2i32).into_pyobject(py).unwrap();
            let terms = continued_fraction(integer.as_any()).unwrap();
            assert_eq!(terms.extract::<Vec<i32>>().unwrap(), [-2]);
            let negative = sqrt(-1);
            assert!(continued_fraction(negative.bind(py).as_any()).is_err());
        });
    }
}
