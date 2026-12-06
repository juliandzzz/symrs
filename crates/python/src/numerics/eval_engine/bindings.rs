//! Python-facing evaluator, instruction IR and native compilation.

use std::path::{Path, PathBuf};
use std::process::Command;

use num_complex::Complex64;
use num_rational::BigRational;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyList, PyModule};
use rayon::prelude::*;
use symrs::{BinaryPrecision, Expr, HighPrecisionComplex, HighPrecisionReal, Symbol};

use super::codegen::{self, NativeMode};
use super::execute::{self, CustomCalls, EvaluationScalar, LinearProgram, NoCustomCalls};
use super::high_prec::{self, HighPrecScalar};
use super::ir::{FunctionDef, LoweringContext, Op, Program, SubEvaluator};
use super::jet::{self, JetAlgebra};
use super::python_values::{PythonCallbacks, registered_callback_names};
use crate::core::float::{PyComplexFloat, PyFloat, precision_for_digits};
use crate::display::html;
use crate::numerics::ndarray::{self, ArrayScalar, NumericArray};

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
                    .and_then(|index| program.constants.get(index).copied());
                "constant".to_owned()
            }
            Op::Add(..) => "add".to_owned(),
            Op::Mul(..) => "multiply".to_owned(),
            Op::Pow(_, exponent) => format!("power:{exponent}"),
            Op::PowConst(_, index, _) => {
                value = usize::try_from(*index)
                    .ok()
                    .and_then(|index| program.constants.get(index).copied());
                "power".to_owned()
            }
            Op::Power(..) => "power".to_owned(),
            Op::Func(function, _) => function.name().to_owned(),
            Op::RealFunc(super::ir::RealFunction::BesselJ(order), _) => format!("BesselJ:{order}"),
            Op::RealFunc(super::ir::RealFunction::Heaviside, _) => "Heaviside".to_owned(),
            Op::If(..) => "if".to_owned(),
            Op::Call(index, _) => program
                .sub_evaluators
                .get(usize::try_from(*index).unwrap_or(usize::MAX))
                .map(|sub| format!("call:{}", sub.function))
                .unwrap_or_else(|| "call".to_owned()),
            Op::Custom(index, _) => format!("custom:{index}"),
            Op::ImaginaryUnit => "imaginary_unit".to_owned(),
        };
        Self {
            opcode,
            operands: op.operands(),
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
    pub(crate) program: Program,
    pub(crate) variables: Vec<Symbol>,
    pub(crate) expressions: Vec<Expr>,
    pub(crate) custom_names: Vec<String>,
    dual_indices: Option<Vec<Vec<u32>>>,
}

#[pymethods]
impl PyInstructionProgram {
    /// Number of input registers.
    #[getter]
    fn input_count(&self) -> usize {
        self.program.input_count * self.dual_indices.as_ref().map_or(1, Vec::len)
    }

    /// Number of output registers.
    #[getter]
    fn output_count(&self) -> usize {
        self.program.output_count * self.dual_indices.as_ref().map_or(1, Vec::len)
    }

    /// Number of derived registers.
    #[getter]
    fn temporary_count(&self) -> usize {
        self.program.temporary_count()
    }

    /// Constant pool values.
    #[getter]
    fn constants(&self) -> Vec<f64> {
        self.program.constants.clone()
    }

    /// Instruction list in program order.
    #[getter]
    fn instructions(&self) -> Vec<PyInstruction> {
        self.program
            .instructions
            .iter()
            .enumerate()
            .map(|(index, instruction)| {
                PyInstruction::from_op(
                    &instruction.op,
                    u32::try_from(self.program.input_count + index).unwrap_or(u32::MAX),
                    &self.program,
                )
            })
            .collect()
    }

    /// Region output registers.
    #[getter]
    fn outputs(&self) -> Vec<u32> {
        self.program.outputs.clone()
    }

    /// Declared variable names.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.variables
            .iter()
            .map(|variable| variable.name().to_owned())
            .collect()
    }

    /// Lowered sub-functions.
    #[getter]
    fn sub_evaluators(&self) -> Vec<PySubEvaluator> {
        self.program
            .sub_evaluators
            .iter()
            .map(|sub| PySubEvaluator {
                sub: sub.clone(),
                custom_names: self.custom_names.clone(),
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "InstructionProgram(inputs={}, outputs={}, temporaries={})",
            self.program.input_count,
            self.program.output_count,
            self.program.temporary_count()
        )
    }

    fn _repr_html_(&self) -> String {
        program_html(
            "Instruction program",
            "Lowered evaluation instructions",
            &self.program,
            self.input_count(),
            self.output_count(),
        )
    }
}

/// A stored sub-function with its own evaluation program.
#[pyclass(frozen, name = "SubEvaluator", module = "symrs")]
pub struct PySubEvaluator {
    sub: SubEvaluator,
    custom_names: Vec<String>,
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
        Py::new(
            py,
            PyEvaluator::new(
                self.sub.program.clone(),
                self.sub.parameters.clone(),
                Vec::new(),
                self.custom_names.clone(),
                None,
            ),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SubEvaluator({}, inputs={})",
            self.sub.function, self.sub.program.input_count
        )
    }

    fn _repr_html_(&self) -> String {
        let program = &self.sub.program;
        program_html(
            "Sub-evaluator",
            &self.sub.function,
            program,
            program.input_count,
            program.output_count,
        )
    }
}

/// A compiled multi-output evaluator with shared common subexpressions.
#[pyclass(frozen, name = "Evaluator", module = "symrs")]
pub struct PyEvaluator {
    program: Program,
    variables: Vec<Symbol>,
    expressions: Vec<Expr>,
    custom_names: Vec<String>,
    dual_indices: Option<Vec<Vec<u32>>>,
    uses_python_callbacks: bool,
    linear: Option<LinearProgram>,
}

impl PyEvaluator {
    fn new(
        program: Program,
        variables: Vec<Symbol>,
        expressions: Vec<Expr>,
        custom_names: Vec<String>,
        dual_indices: Option<Vec<Vec<u32>>>,
    ) -> Self {
        Self {
            uses_python_callbacks: program.uses_python_callbacks(),
            linear: dual_indices
                .is_none()
                .then(|| LinearProgram::new(&program))
                .flatten(),
            program,
            variables,
            expressions,
            custom_names,
            dual_indices,
        }
    }

    pub(crate) fn build(
        expressions: Vec<Expr>,
        variables: Vec<Symbol>,
        functions: &[FunctionDef],
    ) -> PyResult<Self> {
        let custom_names = registered_callback_names();
        let context = LoweringContext {
            variables: &variables,
            functions,
            custom_names: &custom_names,
        };
        let program = context.lower(&expressions).map_err(PyValueError::new_err)?;
        program.validate().map_err(PyValueError::new_err)?;
        Ok(Self::new(
            program,
            variables,
            expressions,
            custom_names,
            None,
        ))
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
        let array = match ndarray::loaded_numpy(py)? {
            Some(numpy) => NumericArray::<T>::read(points, &numpy, 1..=2)?,
            None => None,
        };
        let (count, output) = if let Some(array) = array {
            let (count, width) = match *array.shape() {
                [0] => (0, 0),
                [width] => (1, width),
                [count, width] => (count, width),
                _ => unreachable!("numeric arrays have rank one or two"),
            };
            let output = if let Some(linear) = &self.linear {
                if count != 0 && width != self.program.input_count {
                    return Err(PyValueError::new_err(execute::input_count_error(
                        self.program.input_count,
                        width,
                    )));
                }
                let bytes = array.as_bytes();
                let stride = width * T::SIZE;
                py.detach(|| {
                    linear.evaluate(&self.program, count, |index, inputs| {
                        let start = index * stride;
                        let row = &bytes[start..start + stride];
                        for (input, value) in inputs.iter_mut().zip(row.chunks_exact(T::SIZE)) {
                            *input = T::read(value);
                        }
                        Ok(())
                    })
                })
                .map_err(PyValueError::new_err)?
            } else {
                let values = array.to_vec();
                self.evaluate_rows(
                    py,
                    count,
                    |index| &values[index * width..(index + 1) * width],
                    variant,
                )?
            };
            (count, output)
        } else {
            let rows = read_points::<T>(points)?;
            let count = rows.len();
            (
                count,
                self.evaluate_rows(py, count, |index| rows[index].as_slice(), variant)?,
            )
        };
        flat_output(py, &output, count, self.output_count())
    }

    fn evaluate_rows<'row, T>(
        &self,
        py: Python<'_>,
        count: usize,
        row_at: impl Fn(usize) -> &'row [T] + Sync,
        variant: &'static str,
    ) -> PyResult<Vec<T>>
    where
        T: EvaluationScalar + Send + Sync + 'row,
        for<'py> PythonCallbacks<'py>: CustomCalls<T>,
    {
        if let Some(linear) = &self.linear {
            return py
                .detach(|| {
                    linear.evaluate(&self.program, count, |index, inputs| {
                        let row = row_at(index);
                        if row.len() != inputs.len() {
                            return Err(execute::input_count_error(inputs.len(), row.len()));
                        }
                        inputs.copy_from_slice(row);
                        Ok(())
                    })
                })
                .map_err(PyValueError::new_err);
        }

        let rows = if self.uses_python_callbacks {
            let mut calls = PythonCallbacks {
                py,
                names: &self.custom_names,
                variant,
            };
            (0..count)
                .map(|index| execute::evaluate(&self.program, row_at(index), &mut calls))
                .collect::<Result<Vec<_>, _>>()
        } else {
            py.detach(|| {
                execute::map_batch(count, |index| {
                    execute::evaluate(&self.program, row_at(index), &mut NoCustomCalls)
                })
            })
        };
        Ok(rows
            .map_err(PyValueError::new_err)?
            .into_iter()
            .flatten()
            .collect())
    }

    fn evaluate_jets(
        &self,
        rows: &[Vec<f64>],
        indices: &[Vec<u32>],
    ) -> Result<Vec<Vec<f64>>, String> {
        let algebra = JetAlgebra::new(indices)?;
        execute::map_batch(rows.len(), |index| {
            let jets = algebra.pack(&rows[index], self.variables.len())?;
            let outputs = jet::evaluate(&self.program, &algebra, &jets, &mut NoCustomCalls)?;
            let mut flattened = Vec::with_capacity(outputs.len() * indices.len());
            for output in &outputs {
                flattened.extend_from_slice(&output[..indices.len()]);
            }
            Ok(flattened)
        })
    }
}

#[pymethods]
impl PyEvaluator {
    /// Declared variable order supplied to the compiler.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.variables
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of scalar inputs per point (multi-index expanded when dualized).
    #[getter]
    fn input_count(&self) -> usize {
        match &self.dual_indices {
            Some(indices) => self.variables.len() * indices.len(),
            None => self.program.input_count,
        }
    }

    /// Number of scalar outputs per point.
    #[getter]
    fn output_count(&self) -> usize {
        match &self.dual_indices {
            Some(indices) => self.program.output_count * indices.len(),
            None => self.program.output_count,
        }
    }

    /// Number of instructions in the compiled evaluation program.
    #[getter]
    fn instruction_count(&self) -> usize {
        self.program.temporary_count()
    }

    /// Number of derived registers.
    #[getter]
    fn temporary_count(&self) -> usize {
        self.program.temporary_count()
    }

    /// Instruction list in program order.
    #[getter(instructions)]
    fn instruction_entries(&self) -> Vec<PyInstruction> {
        self.program
            .instructions
            .iter()
            .enumerate()
            .map(|(index, instruction)| {
                PyInstruction::from_op(
                    &instruction.op,
                    u32::try_from(self.program.input_count + index).unwrap_or(u32::MAX),
                    &self.program,
                )
            })
            .collect()
    }

    /// Region output registers.
    #[getter]
    fn outputs(&self) -> Vec<u32> {
        self.program.outputs.clone()
    }

    /// Constant pool used by the program.
    #[getter]
    fn constants(&self) -> Vec<f64> {
        self.program.constants.clone()
    }

    /// Lowered sub-functions retained by the program.
    #[getter]
    fn sub_evaluators(&self) -> Vec<PySubEvaluator> {
        self.program
            .sub_evaluators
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
                if let Some(indices) = &self.dual_indices {
                    let rows = read_points(points)?;
                    let results = py
                        .detach(|| self.evaluate_jets(&rows, indices))
                        .map_err(PyValueError::new_err)?;
                    let count = results.len();
                    let flattened = results.into_iter().flatten().collect::<Vec<_>>();
                    flat_output(py, &flattened, count, self.output_count())
                } else {
                    self.evaluate_points::<f64>(py, points, "float")
                }
            }
            NativeMode::Complex => {
                if self.dual_indices.is_some() {
                    return Err(PyValueError::new_err(
                        "complex evaluation is not supported for dualized programs",
                    ));
                }
                self.evaluate_points::<Complex64>(py, points, "complex")
            }
        }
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
        if parsed.len() != self.variables.len() {
            return Err(PyValueError::new_err(format!(
                "evaluator expects {} values but received {}",
                self.variables.len(),
                parsed.len()
            )));
        }
        let program = &self.program;
        let outputs = py
            .detach(|| high_prec::evaluate_program(program, &parsed, precision))
            .map_err(PyValueError::new_err)?;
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
            program: self.program.clone(),
            variables: self.variables.clone(),
            expressions: self.expressions.clone(),
            custom_names: self.custom_names.clone(),
            dual_indices: self.dual_indices.clone(),
        }
    }

    /// Reconstructs a runnable evaluator from an inspected program.
    #[staticmethod]
    fn from_instructions(program: &PyInstructionProgram) -> PyResult<Self> {
        program.program.validate().map_err(PyValueError::new_err)?;
        Ok(Self::new(
            program.program.clone(),
            program.variables.clone(),
            program.expressions.clone(),
            program.custom_names.clone(),
            program.dual_indices.clone(),
        ))
    }

    /// Transforms the evaluator to truncated multivariate jet arithmetic.
    fn dualize(&self, multi_indices: Vec<Vec<u32>>) -> PyResult<Self> {
        if self.dual_indices.is_some() {
            return Err(PyValueError::new_err("evaluator is already dualized"));
        }
        let algebra = JetAlgebra::new(&multi_indices).map_err(PyValueError::new_err)?;
        drop(algebra);
        Ok(Self {
            program: self.program.clone(),
            variables: self.variables.clone(),
            expressions: self.expressions.clone(),
            custom_names: self.custom_names.clone(),
            dual_indices: Some(multi_indices),
            uses_python_callbacks: self.uses_python_callbacks,
            linear: None,
        })
    }

    /// Emits C99, builds a shared library and loads it again.
    #[pyo3(signature = (function_name, c_path, so_path, mode = "real", opt_level = 3))]
    fn compile(
        &self,
        py: Python<'_>,
        function_name: &str,
        c_path: PathBuf,
        so_path: PathBuf,
        mode: &str,
        opt_level: u8,
    ) -> PyResult<Py<PyAny>> {
        if self.dual_indices.is_some() {
            return Err(PyValueError::new_err(
                "native compilation does not support jet evaluators",
            ));
        }
        let mode = native_mode(mode)?;
        if opt_level > 3 {
            return Err(PyValueError::new_err("opt_level must be between 0 and 3"));
        }
        let source =
            codegen::emit(&self.program, function_name, mode).map_err(PyValueError::new_err)?;
        std::fs::write(&c_path, source).map_err(|error| {
            PyOSError::new_err(format!("cannot write {}: {error}", c_path.display()))
        })?;
        compile_shared_object(&c_path, &so_path, opt_level)?;
        load_native(py, &so_path, function_name)
    }

    /// Compiles to a temporary shared library and loads it.
    #[pyo3(signature = (opt_level = 3, mode = "real", function_name = "symrs_native"))]
    fn native_compile(
        &self,
        py: Python<'_>,
        opt_level: u8,
        mode: &str,
        function_name: &str,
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
        )?;
        evaluator
            .bind(py)
            .setattr("_temporary_directory", temporary)?;
        Ok(evaluator)
    }

    /// Alias for native_compile that documents its optimizing intent.
    #[pyo3(signature = (opt_level = 3, mode = "real"))]
    fn optimize_native(&self, py: Python<'_>, opt_level: u8, mode: &str) -> PyResult<Py<PyAny>> {
        self.native_compile(py, opt_level, mode, "symrs_native")
    }

    fn __repr__(&self) -> String {
        format!(
            "Evaluator(inputs={}, outputs={}, temporaries={})",
            self.input_count(),
            self.output_count(),
            self.program.temporary_count()
        )
    }

    fn _repr_html_(&self) -> String {
        let subtitle = if self.dual_indices.is_some() {
            "Jet evaluation"
        } else {
            "Compiled multi-output evaluation"
        };
        program_html(
            "Evaluator",
            subtitle,
            &self.program,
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
            ("Instructions", program.instructions.len().to_string()),
            ("Constants", program.constants.len().to_string()),
            ("Sub-evaluators", program.sub_evaluators.len().to_string()),
        ],
    )
}

fn coerce_high_prec_scalar(
    value: &Bound<'_, PyAny>,
    precision: BinaryPrecision,
) -> PyResult<HighPrecScalar> {
    if let Ok(complex) = value.cast::<PyComplexFloat>() {
        let (re, im) = complex.borrow().parts();
        let real = HighPrecisionReal::from_rational(&re, precision)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let imag = HighPrecisionReal::from_rational(&im, precision)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        return HighPrecisionComplex::new(real, imag)
            .map(HighPrecScalar::Complex)
            .map_err(|error| PyValueError::new_err(error.to_string()));
    }
    if let Ok(complex) = value.cast::<PyComplex>() {
        let re = BigRational::from_float(complex.real())
            .ok_or_else(|| PyValueError::new_err("complex value must be finite"))?;
        let im = BigRational::from_float(complex.imag())
            .ok_or_else(|| PyValueError::new_err("complex value must be finite"))?;
        let real = HighPrecisionReal::from_rational(&re, precision)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let imag = HighPrecisionReal::from_rational(&im, precision)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        return HighPrecisionComplex::new(real, imag)
            .map(HighPrecScalar::Complex)
            .map_err(|error| PyValueError::new_err(error.to_string()));
    }
    let rational = PyFloat::coerce(value)?;
    HighPrecisionReal::from_rational(&rational, precision)
        .map(HighPrecScalar::Real)
        .map_err(|error| PyValueError::new_err(error.to_string()))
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

fn native_mode(mode: &str) -> PyResult<NativeMode> {
    match mode {
        "real" => Ok(NativeMode::Real),
        "complex" => Ok(NativeMode::Complex),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'real' or 'complex', got {other:?}"
        ))),
    }
}

fn compile_shared_object(c_path: &Path, so_path: &Path, opt_level: u8) -> PyResult<()> {
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let compile = |native| {
        let mut command = Command::new(&compiler);
        command.args(["-std=c99", "-ffp-contract=off", "-shared", "-fPIC"]);
        command.arg(format!("-O{opt_level}"));
        if native {
            command.arg("-march=native");
        }
        command
            .arg("-o")
            .arg(so_path)
            .arg(c_path)
            .arg("-lm")
            .output()
            .map_err(|error| {
                PyOSError::new_err(format!(
                    "failed to invoke the C compiler {compiler}: {error}"
                ))
            })
    };
    let native = opt_level >= 2;
    let mut output = compile(native)?;
    if native && !output.status.success() {
        output = compile(false)?;
    }
    if !output.status.success() {
        return Err(PyOSError::new_err(format!(
            "C compilation failed with status {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(())
}

fn load_native(py: Python<'_>, so_path: &Path, function_name: &str) -> PyResult<Py<PyAny>> {
    let module = PyModule::import(py, "symrs._native")?;
    let class = module.getattr("NativeEvaluator")?;
    let instance = class.call1((so_path.to_string_lossy().into_owned(), function_name))?;
    Ok(instance.unbind())
}

#[pyfunction]
pub(crate) fn _native_eval_parallel(
    py: Python<'_>,
    count: usize,
    run_chunk: Py<PyAny>,
) -> PyResult<()> {
    const MIN_PARALLEL_POINTS: usize = 4096;
    if count < MIN_PARALLEL_POINTS {
        return run_chunk.bind(py).call1((0, count)).map(|_| ());
    }
    py.detach(|| {
        let points_per_chunk = count.div_ceil(rayon::current_num_threads().min(8));
        (0..count.div_ceil(points_per_chunk))
            .into_par_iter()
            .try_for_each(|index| {
                let start = index * points_per_chunk;
                let chunk_size = points_per_chunk.min(count - start);
                Python::attach(|py| run_chunk.bind(py).call1((start, chunk_size)).map(|_| ()))
            })
    })
}
