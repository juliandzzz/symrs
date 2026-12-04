//! Python bindings for exact integer arithmetic, elimination, and partitions.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_traits::Zero;
use pyo3::prelude::*;
use symrs::Polynomial;
use symrs::math::elimination::{self, EliminationError};
use symrs_algebra::ntheory::{self, LinearDiophantineSolution};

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
    module.add_function(wrap_pyfunction!(discriminant, module)?)?;
    module.add_function(wrap_pyfunction!(partition_number, module)?)?;
    module.add_function(wrap_pyfunction!(integer_partitions, module)?)?;
    Ok(())
}

/// Test primality of a nonnegative integer.
///
/// Exact up to 2**64 - 1; above that, True means probable prime.
#[pyfunction]
fn is_prime(n: BigUint) -> bool {
    ntheory::is_prime(&n)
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
fn factor_int(py: Python<'_>, n: BigUint) -> Factorization {
    py.detach(|| ntheory::factor_int(&n))
}

/// Factor a sequence of nonnegative integers in input order, without holding the GIL.
#[pyfunction]
fn factor_int_batch(py: Python<'_>, values: Vec<BigUint>) -> Vec<Factorization> {
    py.detach(|| ntheory::factor_int_batch(&values))
}

/// List the positive divisors of nonnegative n in ascending order; zero returns [].
#[pyfunction]
fn divisors(py: Python<'_>, n: BigUint) -> Vec<BigUint> {
    py.detach(|| ntheory::divisors(&n))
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
/// Operands must be nonnegative; return None if modulus <= 1, either operand
/// is not a unit, or target is outside the subgroup generated by base.
#[pyfunction]
fn discrete_log(
    py: Python<'_>,
    target: BigUint,
    base: BigUint,
    modulus: BigUint,
) -> Option<BigUint> {
    py.detach(|| ntheory::discrete_log(&target, &base, &modulus))
}

/// Return the finite simple continued fraction of an integer or fractions.Fraction.
#[pyfunction]
fn continued_fraction(value: &Bound<'_, PyAny>) -> PyResult<Vec<BigInt>> {
    let value = PyExpr::coerce_rational(value)?;
    Ok(ntheory::continued_fraction_rational(&value))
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
        .detach(|| -> Result<_, EliminationError> {
            let left = Polynomial::from_expr(&left)?;
            let right = Polynomial::from_expr(&right)?;
            Ok(elimination::resultant(&left, &right, &variable)?.to_expr())
        })
        .map_err(symrs_error)?;
    Ok(PyExpr::from_expr(result))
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

/// Count the unrestricted partitions of nonnegative n; n must be at most 10,000.
#[pyfunction]
fn partition_number(py: Python<'_>, n: usize) -> PyResult<BigUint> {
    py.detach(|| symrs::partition_number(n))
        .map_err(symrs_error)
}

/// List the partitions of nonnegative n in descending lexicographic order.
///
/// Zero has the single empty partition. At most 100,000 partitions may be returned.
#[pyfunction]
fn integer_partitions(py: Python<'_>, n: usize) -> PyResult<Vec<Vec<usize>>> {
    py.detach(|| symrs::integer_partitions(n))
        .map_err(symrs_error)
}

fn require_positive(n: &BigUint) -> PyResult<()> {
    if n.is_zero() {
        return Err(symrs_error("n must be positive"));
    }
    Ok(())
}
