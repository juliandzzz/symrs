//! Numeric evaluation: compiled programs, instruction evaluators, and VEGAS integration.

mod ball;
pub(crate) mod compiled;
pub(crate) mod eval_engine;
mod ndarray;
mod radii_poly;
mod sparse_ad;
pub(crate) mod vegas;

use pyo3::prelude::*;
use pyo3::types::PyModule;

pub(crate) use ball::{PyComplexBall, PyRealBall};
pub(crate) use sparse_ad::{NlpProblem, StageProgram, parameter_values};

/// Registers every numeric-evaluation binding on the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<compiled::PyCompiledExpr>()?;
    module.add_class::<eval_engine::bindings::PyEvaluator>()?;
    module.add_class::<eval_engine::bindings::PyInstruction>()?;
    module.add_class::<eval_engine::bindings::PyInstructionProgram>()?;
    module.add_class::<eval_engine::bindings::PySubEvaluator>()?;
    module.add_function(wrap_pyfunction!(
        eval_engine::python_values::register_numeric_callback,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        eval_engine::bindings::_native_eval_parallel,
        module
    )?)?;
    ball::register(module)?;
    radii_poly::register(module)?;
    crate::coerce::register_submodule(module, "_sparse_ad", sparse_ad::register)?;
    vegas::register(module)
}
