//! Numeric evaluation: compiled programs, instruction evaluators, and VEGAS integration.

pub(crate) mod compiled;
pub(crate) mod eval_engine;
mod ndarray;
pub(crate) mod vegas;

use pyo3::prelude::*;
use pyo3::types::PyModule;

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
    vegas::register(module)
}
