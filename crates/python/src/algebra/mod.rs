//! Symbolic algebra, matrix operations, and vector calculus.

pub(crate) mod expand;
pub(crate) mod extension;
pub(crate) mod factor;
pub(crate) mod matrix;
mod ntheory;
pub(crate) mod poly;
pub(crate) mod rational_ops;
mod structures;
mod vector_calculus;

use pyo3::prelude::*;
use pyo3::types::PyModule;

pub(crate) use poly::PyPolynomial;
pub(crate) use poly::PyRationalPolynomial;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPolynomial>()?;
    module.add_class::<PyRationalPolynomial>()?;
    module.add_function(wrap_pyfunction!(
        poly::batch_parse_rational_polynomial,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(poly::polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(poly::groebner, module)?)?;
    module.add_function(wrap_pyfunction!(factor::_factor_mod_prime, module)?)?;
    module.add_function(wrap_pyfunction!(
        rational_ops::_apart_over_extension,
        module
    )?)?;
    matrix::register(module)?;
    extension::register(module)?;
    ntheory::register(module)?;
    vector_calculus::register(module)?;
    structures::register(module)
}
