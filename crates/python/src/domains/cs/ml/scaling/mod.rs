//! Exact neural-network width limits and Transformer execution costs.

use pyo3::prelude::*;

mod exponents;
mod flash_attention;
mod kernels;
mod roofline;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    exponents::register(module)?;
    flash_attention::register(module)?;
    kernels::register(module)?;
    roofline::register(module)
}
