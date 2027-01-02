//! Python-facing evaluator, instruction IR and native compilation.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use num_complex::Complex64;
use num_rational::BigRational;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyComplex, PyList, PyModule};
use symrs::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use symrs::{Expr, Symbol};

use super::python_values::{PythonCallbacks, registered_callback_names};
use crate::coerce::{evaluator_outputs, symbols};
use crate::core::expr::PyFunctionDefinition;
use crate::core::float::{PyComplexFloat, PyFloat, precision_for_digits};
use crate::display::html;
use crate::numerics::ndarray::{self, ArrayScalar, NumericArray};
use crate::support::symrs_error;
use symrs::math::numeric::eval_engine::{
    codegen::{self, DomainCheckPolicy, NativeMode},
    execute::{self, CustomCalls, EvaluationScalar, Evaluator},
    high_prec::{self, HighPrecScalar},
    ir::{FunctionDef, LoweringContext, Op, Program, RealFunction, SubEvaluator},
    jet::{self, JetAlgebra},
    native,
};

/// One instruction of a lowered evaluation program.
#[pyclass(frozen, name = "Instruction", module = "symrs")]
pub struct PyInstruction {
    opcode: String,
    operands: Vec<u32>,
    destination: u32,
    value: Option<f64>,
}

impl PyInstruction {
    fn from_op(op: &Op, destination: u32, program: &Program) -> Self {
        let mut value = None;
        let opcode = match op {
            Op::Constant(index) => {
                value = usize::try_from(*index)
                    .ok()
                    .and_then(|index| program.constants().get(index).copied());
                "constant".to_owned()
            }
            Op::Add(..) => "add".to_owned(),
            Op::Mul(..) => "multiply".to_owned(),
            Op::Min(..) => "Min".to_owned(),
            Op::Max(..) => "Max".to_owned(),
            Op::Pow(_, exponent) => format!("power:{exponent}"),
            Op::PowConst(_, index, _) => {
                value = usize::try_from(*index)
                    .ok()
                    .and_then(|index| program.constants().get(index).copied());
                "power".to_owned()
            }
            Op::Power(..) => "power".to_owned(),
            Op::Func(function, _) => function.name().to_owned(),
            Op::RealFunc(RealFunction::BesselJ(order), _) => format!("BesselJ:{order}"),
            Op::RealFunc(RealFunction::Heaviside, _) => "Heaviside".to_owned(),
            Op::If(..) => "if".to_owned(),
            Op::Call(index, _) => program
                .sub_evaluators()
                .get(usize::try_from(*index).unwrap_or(usize::MAX))
                .map(|sub| format!("call:{}", sub.function))
                .unwrap_or_else(|| "call".to_owned()),
            Op::Custom(index, _) => format!("custom:{index}"),
            Op::ImaginaryUnit => "imaginary_unit".to_owned(),
        };
        Self {
            opcode,
            operands: op.operands().collect(),
            destination,
            value,
        }
    }
}

#[pymethods]
impl PyInstruction {
    /// Instruction opcode, for example 'add', 'sin' or 'call:f'.
    #[getter]
    fn opcode(&self) -> &str {
        &self.opcode
    }

    /// Operand register indices.
    #[getter]
    fn operands(&self) -> Vec<u32> {
        self.operands.clone()
    }

    /// Destination register index.
    #[getter]
    fn destination(&self) -> u32 {
        self.destination
    }

    /// Literal payload for constant and constant-power instructions.
    #[getter]
    fn value(&self) -> Option<f64> {
        self.value
    }

    fn __repr__(&self) -> String {
        format!(
            "Instruction({} -> r{}, operands={:?})",
            self.opcode, self.destination, self.operands
        )
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Destination", format!("r{}", self.destination))];
        if !self.operands.is_empty() {
            let operands = self
                .operands
                .iter()
                .map(|operand| format!("r{operand}"))
                .collect::<Vec<_>>()
                .join(", ");
            rows.push(("Operands", operands));
        }
        if let Some(value) = self.value {
            rows.push(("Literal", value.to_string()));
        }
        html::card("Evaluator instruction", &self.opcode, &rows)
    }
}

/// An immutable, inspectable evaluation program.
#[pyclass(frozen, name = "InstructionProgram", module = "symrs")]
pub struct PyInstructionProgram {
    evaluator: PyEvaluator,
}

#[pymethods]
impl PyInstructionProgram {
    #[getter]
    fn input_count(&self) -> usize {
        self.evaluator.input_count()
    }

    #[getter]
    fn output_count(&self) -> usize {
        self.evaluator.output_count()
    }

    #[getter]
    fn temporary_count(&self) -> usize {
        self.evaluator.temporary_count()
    }

    #[getter]
    fn constants(&self) -> Vec<f64> {
        self.evaluator.constants()
    }

    #[getter]
    fn instructions(&self) -> Vec<PyInstruction> {
        self.evaluator.instruction_entries()
    }

    #[getter]
    fn outputs(&self) -> Vec<u32> {
        self.evaluator.outputs()
    }

    #[getter]
    fn variables(&self) -> Vec<String> {
        self.evaluator.variables()
    }

    #[getter]
    fn sub_evaluators(&self) -> Vec<PySubEvaluator> {
        self.evaluator.sub_evaluators()
    }

    fn __repr__(&self) -> String {
        format!(
            "InstructionProgram(inputs={}, outputs={}, temporaries={})",
            self.evaluator.inner.program().input_count(),
            self.evaluator.inner.program().output_count(),
            self.evaluator.inner.program().temporary_count()
        )
    }

    fn _repr_html_(&self) -> String {
        program_html(
            "Instruction program",
            "Lowered evaluation instructions",
            self.evaluator.inner.program(),
            self.input_count(),
            self.output_count(),
        )
    }
}

/// A stored sub-function with its own evaluation program.
#[pyclass(frozen, name = "SubEvaluator", module = "symrs")]
pub struct PySubEvaluator {
    sub: SubEvaluator,
    custom_names: Arc<[String]>,
}

#[pymethods]
impl PySubEvaluator {
    /// Declared sub-function name.
    #[getter]
    fn function(&self) -> String {
        self.sub.function.clone()
    }

    /// Free-form tags attached to the definition.
    #[getter]
    fn tags(&self) -> Vec<String> {
        self.sub.tags.clone()
    }

    /// A runnable evaluator for this sub-function body.
    #[getter]
    fn evaluator(&self, py: Python<'_>) -> PyResult<Py<PyEvaluator>> {
        let inner = py.detach(|| Arc::new(Evaluator::new(self.sub.program.clone())));
        Py::new(
            py,
            PyEvaluator {
                inner,
                custom_names: self.custom_names.clone(),
                jets: None,
            },
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SubEvaluator({}, inputs={})",
            self.sub.function,
            self.sub.program.input_count()
        )
    }

    fn _repr_html_(&self) -> String {
        let program = &self.sub.program;
        program_html(
            "Sub-evaluator",
            &self.sub.function,
            program,
            program.input_count(),
            program.output_count(),
        )
    }
}

/// A compiled multi-output evaluator with shared common subexpressions.
#[derive(Clone)]
#[pyclass(frozen, name = "Evaluator", module = "symrs")]
pub struct PyEvaluator {
    inner: Arc<Evaluator>,
    custom_names: Arc<[String]>,
    jets: Option<Arc<JetAlgebra>>,
}

impl PyEvaluator {
    pub(crate) fn build(
        expressions: Vec<Expr>,
        variables: Vec<Symbol>,
        functions: &[FunctionDef],
    ) -> PyResult<Self> {
        crate::coerce::ensure_distinct_variables(&variables)?;
        let custom_names = registered_callback_names();
        let context = LoweringContext {
            variables: &variables,
            functions,
            custom_names: &custom_names,
        };
        let program = context.lower(&expressions).map_err(symrs_error)?;
        Ok(Self {
            inner: Arc::new(Evaluator::new(program)),
            custom_names: custom_names.into(),
            jets: None,
        })
    }

    fn evaluate_points<'py, T>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        variant: &'static str,
    ) -> PyResult<Py<PyAny>>
    where
        T: ArrayScalar
            + EvaluationScalar
            + Send
            + Sync
            + IntoPyObject<'py>
            + for<'a> FromPyObject<'a, 'py>,
        for<'a> PythonCallbacks<'a>: CustomCalls<T>,
    {
        let (count, output) = if let Some(numpy) = ndarray::loaded_numpy(py)?
            && let Some(array) = NumericArray::<T>::read(points, &numpy, 1..=2)?
        {
            let (count, width) = match *array.shape() {
                [0] => (0, 0),
                [width] => (1, width),
                [count, width] => (count, width),
                _ => unreachable!("numeric arrays have rank one or two"),
            };
            if count != 0 && width != self.input_count() {
                return Err(PyValueError::new_err(execute::input_count_error(
                    self.input_count(),
                    width,
                )));
            }
            let bytes = array.as_bytes();
            if let Some(batch) = self.inner.packed(T::KIND == Complex64::KIND, count) {
                return packed_output::<T>(&numpy, self.output_count(), count, |output| {
                    batch.run(bytes, output)
                });
            }
            let stride = width
                .checked_mul(T::SIZE)
                .ok_or_else(|| PyValueError::new_err("evaluator input is too large"))?;
            let mut calls = PythonCallbacks {
                names: &self.custom_names,
                variant,
            };
            let output = py
                .detach(|| {
                    self.inner.evaluate_with(
                        count,
                        |index, inputs: &mut [T]| {
                            let start = index * stride;
                            let row = &bytes[start..start + stride];
                            for (input, value) in inputs.iter_mut().zip(row.chunks_exact(T::SIZE)) {
                                *input = T::read(value);
                            }
                            Ok(())
                        },
                        &mut calls,
                    )
                })
                .map_err(symrs_error)?;
            (count, output)
        } else {
            let rows = read_points::<T>(points)?;
            let count = rows.len();
            let mut calls = PythonCallbacks {
                names: &self.custom_names,
                variant,
            };
            let output = py
                .detach(|| {
                    self.inner
                        .evaluate_rows(count, |index| rows[index].as_slice(), &mut calls)
                })
                .map_err(symrs_error)?;
            (count, output)
        };
        flat_output(py, &output, count, self.output_count())
    }
}

#[pymethods]
impl PyEvaluator {
    /// Compiles one expression or ordered outputs sharing common subexpressions.
    #[new]
    #[pyo3(signature = (expressions, variables, functions = None))]
    pub(crate) fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = evaluator_outputs)] expressions: Vec<Expr>,
        #[pyo3(from_py_with = symbols)] variables: Vec<Symbol>,
        #[pyo3(from_py_with = PyFunctionDefinition::coerce_list)] functions: Option<
            Vec<FunctionDef>,
        >,
    ) -> PyResult<Self> {
        let functions = functions.as_deref().unwrap_or_default();
        py.detach(|| Self::build(expressions, variables, functions))
    }

    /// Declared variable order supplied to the compiler.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.inner
            .program()
            .variables()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of scalar inputs per point (multi-index expanded when dualized).
    #[getter]
    fn input_count(&self) -> usize {
        self.inner.program().input_count() * self.jets.as_ref().map_or(1, |jets| jets.width())
    }

    /// Number of scalar outputs per point.
    #[getter]
    fn output_count(&self) -> usize {
        self.inner.program().output_count() * self.jets.as_ref().map_or(1, |jets| jets.width())
    }

    /// Number of instructions in the compiled evaluation program.
    #[getter]
    fn instruction_count(&self) -> usize {
        self.inner.program().temporary_count()
    }

    /// Number of derived registers.
    #[getter]
    fn temporary_count(&self) -> usize {
        self.inner.program().temporary_count()
    }

    /// Instruction list in program order.
    #[getter(instructions)]
    fn instruction_entries(&self) -> Vec<PyInstruction> {
        let program = self.inner.program();
        program
            .instructions()
            .map(|(destination, op)| PyInstruction::from_op(op, destination, program))
            .collect()
    }

    /// Region output registers.
    #[getter]
    fn outputs(&self) -> Vec<u32> {
        self.inner.program().outputs().to_vec()
    }

    /// Constant pool used by the program.
    #[getter]
    fn constants(&self) -> Vec<f64> {
        self.inner.program().constants().to_vec()
    }

    /// Lowered sub-functions retained by the program.
    #[getter]
    fn sub_evaluators(&self) -> Vec<PySubEvaluator> {
        self.inner
            .program()
            .sub_evaluators()
            .iter()
            .map(|sub| PySubEvaluator {
                sub: sub.clone(),
                custom_names: self.custom_names.clone(),
            })
            .collect()
    }

    /// Evaluate an (N, input_count) batch, returning an (N, output_count) array.
    /// Use mode="complex" for binary64 complex points and outputs.
    #[pyo3(signature = (points, *, mode = "real"))]
    fn evaluate(
        &self,
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        match native_mode(mode)? {
            NativeMode::Real => {
                if let Some(jets) = &self.jets {
                    let rows = read_points(points)?;
                    let flattened = py
                        .detach(|| jet::evaluate_rows(jets, self.inner.program(), &rows))
                        .map_err(symrs_error)?;
                    flat_output(py, &flattened, rows.len(), self.output_count())
                } else {
                    self.evaluate_points::<f64>(py, points, "float")
                }
            }
            NativeMode::Complex => {
                if self.jets.is_some() {
                    return Err(PyValueError::new_err(
                        "complex evaluation is not supported for dualized programs",
                    ));
                }
                self.evaluate_points::<Complex64>(py, points, "complex")
            }
        }
    }

    /// Evaluate binary64 complex points, as in `evaluate(points, mode="complex")`.
    #[pyo3(signature = (points))]
    fn evaluate_complex(&self, py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.evaluate(py, points, "complex")
    }

    /// Evaluates one point (real or complex) for all outputs at caller-selected precision.
    fn evaluate_with_prec(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        decimal_digits: u32,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let precision = precision_for_digits(decimal_digits)?;
        let parsed = values
            .try_iter()?
            .map(|value| coerce_high_prec_scalar(&value?, precision))
            .collect::<PyResult<Vec<_>>>()?;
        if parsed.len() != self.inner.program().input_count() {
            return Err(PyValueError::new_err(format!(
                "evaluator expects {} values but received {}",
                self.inner.program().input_count(),
                parsed.len()
            )));
        }
        let program = self.inner.program();
        let outputs = py
            .detach(|| high_prec::evaluate_program(program, &parsed, precision))
            .map_err(symrs_error)?;
        outputs
            .into_iter()
            .map(|scalar| match scalar {
                HighPrecScalar::Real(real) => Py::new(
                    py,
                    PyFloat::with_digits(real.to_rational(), Some(decimal_digits)),
                )
                .map(Py::into_any),
                HighPrecScalar::Complex(complex) => Py::new(
                    py,
                    PyComplexFloat::with_digits(
                        complex.real().to_rational(),
                        complex.imaginary().to_rational(),
                        Some(decimal_digits),
                    ),
                )
                .map(Py::into_any),
            })
            .collect()
    }

    /// Alias for evaluate_with_prec with 16 decimal digits.
    #[pyo3(signature = (values, decimal_digits = 16))]
    fn __call__(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        decimal_digits: u32,
    ) -> PyResult<Vec<Py<PyAny>>> {
        self.evaluate_with_prec(py, values, decimal_digits)
    }

    /// Returns the inspectable instruction program.
    fn get_instructions(&self) -> PyInstructionProgram {
        PyInstructionProgram {
            evaluator: self.clone(),
        }
    }

    /// Reconstructs a runnable evaluator from an inspected program.
    #[staticmethod]
    fn from_instructions(program: &PyInstructionProgram) -> Self {
        program.evaluator.clone()
    }

    /// Return a new evaluator without source-domain checks, including in sub-functions.
    fn without_domain_checks(&self) -> Self {
        Self {
            inner: Arc::new(self.inner.without_domain_checks()),
            ..self.clone()
        }
    }

    /// Transforms the evaluator to truncated multivariate jet arithmetic.
    fn dualize(&self, py: Python<'_>, multi_indices: Vec<Vec<u32>>) -> PyResult<Self> {
        if self.jets.is_some() {
            return Err(PyValueError::new_err("evaluator is already dualized"));
        }
        let jets = py
            .detach(|| JetAlgebra::new(&multi_indices))
            .map_err(symrs_error)?;
        self.input_count()
            .max(self.output_count())
            .checked_mul(jets.width())
            .ok_or_else(|| PyValueError::new_err("jet width overflow"))?;
        Ok(Self {
            jets: Some(Arc::new(jets)),
            ..self.clone()
        })
    }

    /// Emits C99, builds a shared library and loads it again.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (function_name, c_path, so_path, mode = "real", opt_level = 3, domain_checks = "strict"))]
    fn compile(
        &self,
        py: Python<'_>,
        function_name: &str,
        c_path: PathBuf,
        so_path: PathBuf,
        mode: &str,
        opt_level: u8,
        domain_checks: &str,
    ) -> PyResult<Py<PyAny>> {
        if self.jets.is_some() {
            return Err(PyValueError::new_err(
                "native compilation does not support jet evaluators",
            ));
        }
        let mode = native_mode(mode)?;
        let policy = domain_check_policy(domain_checks)?;
        if opt_level > 3 {
            return Err(PyValueError::new_err("opt_level must be between 0 and 3"));
        }
        py.detach(|| -> PyResult<()> {
            let source =
                codegen::emit_with_policy(self.inner.program(), function_name, mode, policy)
                    .map_err(symrs_error)?;
            std::fs::write(&c_path, source).map_err(|error| {
                PyOSError::new_err(format!("cannot write {}: {error}", c_path.display()))
            })?;
            native::compile_shared_object(&c_path, &so_path, opt_level).map_err(PyOSError::new_err)
        })?;
        load_native(py, &so_path, function_name)
    }

    /// Compiles to a temporary shared library and loads it.
    #[pyo3(signature = (opt_level = 3, mode = "real", function_name = "symrs_native", domain_checks = "strict"))]
    fn native_compile(
        &self,
        py: Python<'_>,
        opt_level: u8,
        mode: &str,
        function_name: &str,
        domain_checks: &str,
    ) -> PyResult<Py<PyAny>> {
        let temporary = PyModule::import(py, "tempfile")?
            .getattr("TemporaryDirectory")?
            .call0()?;
        let directory = temporary.getattr("name")?.extract::<PathBuf>()?;
        let evaluator = self.compile(
            py,
            function_name,
            directory.join("kernel.c"),
            directory.join("kernel.so"),
            mode,
            opt_level,
            domain_checks,
        )?;
        evaluator
            .bind(py)
            .setattr("_temporary_directory", temporary)?;
        Ok(evaluator)
    }

    fn __repr__(&self) -> String {
        format!(
            "Evaluator(inputs={}, outputs={}, temporaries={})",
            self.input_count(),
            self.output_count(),
            self.inner.program().temporary_count()
        )
    }

    fn _repr_html_(&self) -> String {
        let subtitle = if self.jets.is_some() {
            "Jet evaluation"
        } else {
            "Compiled multi-output evaluation"
        };
        program_html(
            "Evaluator",
            subtitle,
            self.inner.program(),
            self.input_count(),
            self.output_count(),
        )
    }
}
fn program_html(
    title: &str,
    subtitle: &str,
    program: &Program,
    inputs: usize,
    outputs: usize,
) -> String {
    html::card(
        title,
        subtitle,
        &[
            ("Inputs per point", inputs.to_string()),
            ("Outputs per point", outputs.to_string()),
            ("Instructions", program.temporary_count().to_string()),
            ("Constants", program.constants().len().to_string()),
            ("Sub-evaluators", program.sub_evaluators().len().to_string()),
        ],
    )
}

fn coerce_high_prec_scalar(
    value: &Bound<'_, PyAny>,
    precision: BinaryPrecision,
) -> PyResult<HighPrecScalar> {
    if let Ok(complex) = value.cast::<PyComplexFloat>() {
        let (re, im) = complex.borrow().parts();
        let real = HighPrecisionReal::from_rational(&re, precision).map_err(symrs_error)?;
        let imag = HighPrecisionReal::from_rational(&im, precision).map_err(symrs_error)?;
        return HighPrecisionComplex::new(real, imag)
            .map(HighPrecScalar::Complex)
            .map_err(symrs_error);
    }
    if let Ok(complex) = value.cast::<PyComplex>() {
        let re = BigRational::from_float(complex.real())
            .ok_or_else(|| PyValueError::new_err("complex value must be finite"))?;
        let im = BigRational::from_float(complex.imag())
            .ok_or_else(|| PyValueError::new_err("complex value must be finite"))?;
        let real = HighPrecisionReal::from_rational(&re, precision).map_err(symrs_error)?;
        let imag = HighPrecisionReal::from_rational(&im, precision).map_err(symrs_error)?;
        return HighPrecisionComplex::new(real, imag)
            .map(HighPrecScalar::Complex)
            .map_err(symrs_error);
    }
    let rational = PyFloat::coerce(value)?;
    HighPrecisionReal::from_rational(&rational, precision)
        .map(HighPrecScalar::Real)
        .map_err(symrs_error)
}

fn read_points<'py, T: for<'a> FromPyObject<'a, 'py>>(
    points: &Bound<'py, PyAny>,
) -> PyResult<Vec<Vec<T>>> {
    if let Ok(rows) = points.extract::<Vec<Vec<T>>>() {
        return Ok(rows);
    }
    if let Ok(row) = points.extract::<Vec<T>>() {
        return Ok(vec![row]);
    }
    let converted = points.call_method0("tolist")?;
    if let Ok(rows) = converted.extract::<Vec<Vec<T>>>() {
        return Ok(rows);
    }
    let row = converted.extract::<Vec<T>>()?;
    Ok(vec![row])
}

fn packed_output<T: ArrayScalar>(
    numpy: &Bound<'_, PyModule>,
    width: usize,
    count: usize,
    run: impl FnOnce(&mut [u8]) -> Result<(), String> + Send,
) -> PyResult<Py<PyAny>> {
    let py = numpy.py();
    let bytes = count
        .checked_mul(width)
        .and_then(|values| values.checked_mul(T::SIZE))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("evaluator output is too large"))?;
    // The limited ABI has no PyBuffer before 3.11. NumericArray owns an immutable
    // snapshot; this fresh writable buffer is private until all workers return.
    let output =
        PyByteArray::new_with(py, bytes, |out| py.detach(|| run(out)).map_err(symrs_error))?;
    Ok(numpy
        .getattr("frombuffer")?
        .call1((output, T::DTYPE))?
        .call_method1("reshape", (count, width))?
        .unbind())
}

fn flat_output<'py, T: ArrayScalar + IntoPyObject<'py>>(
    py: Python<'py>,
    values: &[T],
    count: usize,
    width: usize,
) -> PyResult<Py<PyAny>> {
    if let Ok(numpy) = PyModule::import(py, "numpy") {
        return ndarray::output(&numpy, values, count, width);
    }
    let list = PyList::empty(py);
    for index in 0..count {
        let row = &values[index * width..(index + 1) * width];
        list.append(PyList::new(py, row.iter().copied())?)?;
    }
    Ok(list.into_any().unbind())
}

fn domain_check_policy(value: &str) -> PyResult<DomainCheckPolicy> {
    match value {
        "strict" => Ok(DomainCheckPolicy::Strict),
        "runtime" => Ok(DomainCheckPolicy::Runtime),
        "unchecked" => Ok(DomainCheckPolicy::Unchecked),
        other => Err(PyValueError::new_err(format!(
            "domain_checks must be 'strict', 'runtime' or 'unchecked', got {other:?}"
        ))),
    }
}

fn native_mode(mode: &str) -> PyResult<NativeMode> {
    match mode {
        "real" => Ok(NativeMode::Real),
        "complex" => Ok(NativeMode::Complex),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'real' or 'complex', got {other:?}"
        ))),
    }
}

fn load_native(py: Python<'_>, so_path: &Path, function_name: &str) -> PyResult<Py<PyAny>> {
    let module = PyModule::import(py, "symrs._native")?;
    let class = module.getattr("NativeEvaluator")?;
    let instance = class.call1((so_path.to_string_lossy().into_owned(), function_name))?;
    Ok(instance.unbind())
}

// ctypes calls the generated C entry point with the GIL released. Give that
// entry point the address of a typed C scheduler, not a Python callback or a
// Python-accessible function accepting arbitrary integer addresses.
#[pyfunction]
pub(crate) fn _native_eval_parallel() -> usize {
    native::dispatch as *const () as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_horner_keeps_coefficients_beyond_binary64_precision() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let x = Expr::symbol("x");
            let y = Expr::symbol("y");
            let q = Expr::rational((1_i64 << 53) + 1, 1_i64 << 53).unwrap();
            let x4 = Expr::pow(x.clone(), 4).unwrap();
            let polynomial = Expr::add([
                Expr::mul([q, Expr::pow(x.clone(), 7).unwrap(), y.clone()]),
                Expr::mul([Expr::integer(2), x4.clone(), y.clone()]),
                Expr::mul([Expr::integer(3), x4]),
                Expr::mul([x.clone(), y]),
                x,
                Expr::integer(5),
            ]);
            let evaluator = PyEvaluator::build(
                vec![polynomial],
                vec![Symbol::new("x"), Symbol::new("y")],
                &[],
            )?;
            let program = evaluator.inner.program();
            // Both exponent gaps use the same x^3; x^4 and x^7 are never formed.
            let powers = program
                .instructions()
                .filter_map(|(_, op)| match *op {
                    Op::Pow(_, n) => Some(n),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(powers, [3]);
            let point = [2.0_f64, -0.5];
            let scalar = execute::evaluate(program, &point, &mut execute::NoCustomCalls).unwrap();
            assert_eq!(scalar, [-26.0]);
            let values = pyo3::types::PyTuple::new(py, point)?;
            let high = evaluator.evaluate_with_prec(py, &values, 60)?;
            let exact = BigRational::from_integer((-26).into())
                - BigRational::new(1.into(), (1_i64 << 47).into());
            assert_eq!(high[0].bind(py).cast::<PyFloat>()?.borrow().value, exact);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn transposed_and_reversed_binary64_views_return_writable_rows() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let numpy = match PyModule::import(py, "numpy") {
                Ok(module) => module,
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyModuleNotFoundError>(py) => {
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            let x = Expr::symbol("x");
            let y = Expr::symbol("y");
            let evaluator = PyEvaluator::build(
                vec![Expr::add([x.clone(), y.clone()]), Expr::mul([x, y])],
                vec![Symbol::new("x"), Symbol::new("y")],
                &[],
            )?;
            let transposed = numpy
                .getattr("arange")?
                .call1((34,))?
                .call_method1("astype", ("float64",))?
                .call_method1("reshape", (2, 17))?
                .getattr("T")?;
            let points = numpy.getattr("flip")?.call1((transposed, 0))?;
            let output = evaluator.evaluate(py, &points, "real")?;
            let result = output.bind(py);
            let rows = result.call_method0("tolist")?.extract::<Vec<Vec<f64>>>()?;
            assert_eq!(rows.len(), 17);
            for (row, i) in rows.iter().zip((0..17).rev()) {
                let x = f64::from(i);
                assert_eq!(row.as_slice(), [x + x + 17.0, x * (x + 17.0)]);
            }
            result.set_item((0, 0), 42.0)?;
            assert_eq!(points.get_item((0, 0))?.extract::<f64>()?, 16.0);

            let complex = points.call_method1("astype", ("complex128",))?;
            complex.set_item((0, 0), Complex64::new(1.0, -2.0))?;
            let output = evaluator.evaluate_complex(py, &complex)?;
            let result = output.bind(py);
            let dtype = result
                .getattr("dtype")?
                .getattr("name")?
                .extract::<String>()?;
            assert_eq!(dtype, "complex128");
            assert_eq!(
                result.getattr("shape")?.extract::<(usize, usize)>()?,
                (17, 2)
            );
            assert_eq!(
                result.get_item((0, 0))?.extract::<Complex64>()?,
                Complex64::new(34.0, -2.0)
            );
            assert_eq!(
                result.get_item((0, 1))?.extract::<Complex64>()?,
                Complex64::new(33.0, -66.0)
            );
            result.set_item((0, 0), 42.0)?;
            assert_eq!(
                complex.get_item((0, 0))?.extract::<Complex64>()?,
                Complex64::new(1.0, -2.0)
            );
            Ok(())
        })
        .unwrap();
    }
}
