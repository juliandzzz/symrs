//! Adapter between the Python compiled wrapper and the kernel evaluation optimizer.
//!
//! The kernel owns lowering, Horner factoring, CSE, power decomposition and
//! binary64 execution. This module only converts Python-facing argument shapes
//! into positional slices and keeps a fallback path to the exact evaluator.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyFloat, PyList, PyListMethods, PyString, PyTuple};
use symrs::{CompiledEvaluator, Expr, OptimizedEvaluationError, OptimizedProgram, Symbol};

use super::ndarray::{NumericArray, loaded_numpy};
use crate::core::latex::{inline_math, symbol_latex};
use crate::display::html;
use crate::support::{default_precision, exact_bindings, symrs_error};

const INLINE_POINT_VALUES: usize = 16;

/// A compiled evaluator produced by [`PyExpr::compile`].
#[pyclass(frozen, name = "CompiledExpr", module = "symrs")]
pub struct PyCompiledExpr {
    backend: CompiledBackend,
    variables: Vec<Symbol>,
}

enum CompiledBackend {
    Fast(FastEvaluator),
    Exact(CompiledEvaluator),
}

impl PyCompiledExpr {
    pub(crate) fn compile(expression: &Expr, variables: Vec<Symbol>) -> PyResult<Self> {
        let backend = match FastEvaluator::compile(expression, &variables) {
            Some(fast) => CompiledBackend::Fast(fast),
            None => {
                CompiledBackend::Exact(CompiledEvaluator::compile(expression).map_err(symrs_error)?)
            }
        };
        Ok(Self { backend, variables })
    }

    fn evaluate(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.evaluate_dict(environment),
            CompiledBackend::Exact(exact) => {
                let precision = default_precision();
                let bindings = exact_bindings(environment, precision)?;
                let value = exact
                    .evaluate_real(&bindings, precision)
                    .map_err(symrs_error)?;
                evaluated_f64(&value)
            }
        }
    }

    fn exact_point(&self, exact: &CompiledEvaluator, values: &[f64]) -> PyResult<f64> {
        if values.len() != self.variables.len() {
            return Err(PyValueError::new_err(format!(
                "compiled expression expects {} values but received {}",
                self.variables.len(),
                values.len()
            )));
        }
        let precision = default_precision();
        let mut bindings = BTreeMap::new();
        for (symbol, value) in self.variables.iter().zip(values) {
            bindings.insert(
                symbol.clone(),
                symrs::HighPrecisionReal::from_f64(*value, precision).map_err(symrs_error)?,
            );
        }
        let value = exact
            .evaluate_real(&bindings, precision)
            .map_err(symrs_error)?;
        evaluated_f64(&value)
    }

    fn evaluate_positional(&self, values: &[f64]) -> PyResult<f64> {
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.eval_point(values).map_err(symrs_error),
            CompiledBackend::Exact(exact) => self.exact_point(exact, values),
        }
    }

    fn evaluate_columns(&self, columns: &[Vec<f64>]) -> PyResult<Vec<f64>> {
        let columns = columns.iter().map(Vec::as_slice).collect::<Vec<_>>();
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.eval_batch_columns(&columns).map_err(symrs_error),
            CompiledBackend::Exact(exact) => self.evaluate_exact_columns(exact, &columns),
        }
    }

    fn evaluate_exact_columns(
        &self,
        exact: &CompiledEvaluator,
        columns: &[&[f64]],
    ) -> PyResult<Vec<f64>> {
        if columns.len() != self.variables.len() {
            return Err(PyValueError::new_err(format!(
                "compiled expression expects {} columns but received {}",
                self.variables.len(),
                columns.len()
            )));
        }
        if columns.is_empty() {
            return Ok(vec![self.exact_point(exact, &[])?]);
        }
        let length = columns[0].len();
        if columns.iter().any(|column| column.len() != length) {
            return Err(PyValueError::new_err(
                "batch columns must all have the same length",
            ));
        }
        let mut results = Vec::with_capacity(length);
        for index in 0..length {
            let values = columns
                .iter()
                .map(|column| column[index])
                .collect::<Vec<_>>();
            results.push(self.exact_point(exact, &values)?);
        }
        Ok(results)
    }

    fn evaluate_rows(&self, rows: &[Vec<f64>]) -> PyResult<Vec<f64>> {
        if rows.iter().any(|row| row.len() != self.variables.len()) {
            return Err(row_width_error(self.variables.len()));
        }
        match &self.backend {
            CompiledBackend::Fast(fast) => {
                if self.variables.is_empty() {
                    let value = fast.eval_point(&[]).map_err(symrs_error)?;
                    return Ok(vec![value; rows.len()]);
                }
                let stride = self.variables.len();
                let mut flat = Vec::with_capacity(rows.len() * stride);
                for row in rows {
                    flat.extend_from_slice(row);
                }
                fast.eval_batch_rows(&flat, stride).map_err(symrs_error)
            }
            CompiledBackend::Exact(exact) => rows
                .iter()
                .map(|row| self.exact_point(exact, row))
                .collect(),
        }
    }

    fn codegen_backend(&self) -> PyResult<&FastEvaluator> {
        match &self.backend {
            CompiledBackend::Fast(fast) => Ok(fast),
            CompiledBackend::Exact(_) => Err(PyValueError::new_err(
                "expression is outside the optimized code-generation subset",
            )),
        }
    }

    fn default_stream_chunk_size(&self) -> NonZeroUsize {
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.recommended_stream_chunk_size(),
            CompiledBackend::Exact(_) => OptimizedProgram::DEFAULT_STREAM_CHUNK_SIZE,
        }
    }
}

fn evaluated_f64(value: &symrs::HighPrecisionReal) -> PyResult<f64> {
    value
        .to_f64()
        .ok_or_else(|| PyValueError::new_err("numeric result is not representable as a finite f64"))
}

fn float_bindings(environment: &Bound<'_, PyDict>) -> PyResult<BTreeMap<Symbol, f64>> {
    let mut result = BTreeMap::new();
    for (key, value) in environment.iter() {
        let name: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("compiled evaluator keys must be symbol names"))?;
        result.insert(Symbol::new(name), value.extract::<f64>()?);
    }
    Ok(result)
}

fn float_sequence(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    value
        .try_iter()?
        .map(|item| item?.extract::<f64>())
        .collect()
}

fn numpy_matrix<'py>(values: &Bound<'py, PyAny>) -> PyResult<Option<NumericArray<'py, f64>>> {
    if values.is_instance_of::<PyList>() || values.is_instance_of::<PyTuple>() {
        return Ok(None);
    }
    let Some(numpy) = loaded_numpy(values.py())? else {
        return Ok(None);
    };
    NumericArray::read(values, &numpy, 2..=2)
}

fn row_width_error(arity: usize) -> PyErr {
    PyValueError::new_err(format!("each row must contain {arity} values"))
}

#[pymethods]
impl PyCompiledExpr {
    /// Declared variable order supplied to the compiler.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.variables
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of direct register instructions in the compiled program.
    #[getter]
    fn instruction_count(&self) -> usize {
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.instruction_count(),
            CompiledBackend::Exact(exact) => exact.instruction_count(),
        }
    }

    /// Live binary64 scratch slots per evaluation worker, or None for exact fallback.
    fn scratch_slots(&self) -> Option<usize> {
        match &self.backend {
            CompiledBackend::Fast(fast) => Some(fast.scratch_slots()),
            CompiledBackend::Exact(_) => None,
        }
    }

    /// Runtime L2-aware streaming chunk size in points.
    fn recommended_stream_chunk_size(&self) -> usize {
        match &self.backend {
            CompiledBackend::Fast(fast) => fast.recommended_stream_chunk_size().get(),
            CompiledBackend::Exact(_) => OptimizedProgram::DEFAULT_STREAM_CHUNK_SIZE.get(),
        }
    }

    /// L1d-adaptive point-block width (16/8/4/1) for binary64 evaluation, or None for exact fallback.
    fn recommended_point_block_width(&self) -> Option<usize> {
        match &self.backend {
            CompiledBackend::Fast(fast) => Some(fast.recommended_point_block_width()),
            CompiledBackend::Exact(_) => None,
        }
    }

    /// Whether the whole expression is delegated to the generic evaluator.
    #[getter]
    fn uses_fallback(&self) -> bool {
        matches!(self.backend, CompiledBackend::Exact(_))
    }

    /// Evaluates the compiled program in binary64.
    fn eval_f64(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        self.evaluate(environment)
    }

    /// Alias for [`PyCompiledExpr::eval_f64`].
    #[pyo3(signature = (environment))]
    fn __call__(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        self.evaluate(environment)
    }

    /// Evaluates at one positional point in declared variable order.
    fn eval_point(&self, values: &Bound<'_, PyAny>) -> PyResult<f64> {
        let mut items = values.try_iter()?;
        let mut inline = [0.0; INLINE_POINT_VALUES];
        for (index, slot) in inline.iter_mut().enumerate() {
            let Some(item) = items.next() else {
                return self.evaluate_positional(&inline[..index]);
            };
            *slot = item?.extract()?;
        }
        let Some(first_extra) = items.next() else {
            return self.evaluate_positional(&inline);
        };

        let mut values = Vec::with_capacity(self.variables.len().max(INLINE_POINT_VALUES + 1));
        values.extend_from_slice(&inline);
        values.push(first_extra?.extract()?);
        for item in items {
            values.push(item?.extract()?);
        }
        self.evaluate_positional(&values)
    }

    /// Evaluates column-major input in a single FFI crossing.
    fn eval_batch(&self, py: Python<'_>, columns: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        if let CompiledBackend::Fast(fast) = &self.backend
            && let Some(array) = numpy_matrix(columns)?
        {
            let [count, length] = *array.shape() else {
                unreachable!("NumPy matrix reader accepts only rank two");
            };
            let values = array.to_vec();
            return py.detach(|| {
                let slices = (0..count)
                    .map(|column| {
                        let start = column * length;
                        &values[start..start + length]
                    })
                    .collect::<Vec<_>>();
                fast.eval_batch_columns(&slices).map_err(symrs_error)
            });
        }
        let mut parsed = Vec::new();
        for column in columns.try_iter()? {
            parsed.push(float_sequence(&column?)?);
        }
        py.detach(|| self.evaluate_columns(&parsed))
    }

    /// Evaluates row-major input in a single FFI crossing.
    fn eval_rows(&self, py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        if let CompiledBackend::Fast(fast) = &self.backend
            && let Some(array) = numpy_matrix(rows)?
        {
            let [count, width] = *array.shape() else {
                unreachable!("NumPy matrix reader accepts only rank two");
            };
            if count == 0 {
                return Ok(Vec::new());
            }
            if width != self.variables.len() {
                return Err(row_width_error(self.variables.len()));
            }
            if width == 0 {
                return py.detach(|| {
                    let point = fast.eval_point(&[]).map_err(symrs_error)?;
                    Ok(vec![point; count])
                });
            }
            let values = array.to_vec();
            return py.detach(|| fast.eval_batch_rows(&values, width).map_err(symrs_error));
        }
        let mut parsed = Vec::new();
        for row in rows.try_iter()? {
            parsed.push(float_sequence(&row?)?);
        }
        py.detach(|| self.evaluate_rows(&parsed))
    }

    /// Evaluates an iterable of rows, returning ordered lists of at most chunk_size outputs.
    /// Each input block is buffered separately; the returned lists retain all results.
    #[pyo3(signature = (rows, *, chunk_size = None))]
    fn eval_stream_rows<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        chunk_size: Option<NonZeroUsize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let chunk_size = chunk_size.unwrap_or_else(|| self.default_stream_chunk_size());
        let arity = self.variables.len();
        let stride = arity.max(1);
        let result = PyList::empty(py);
        let mut rows = rows.try_iter()?;
        let mut flat = Vec::new();
        loop {
            flat.clear();
            for row in rows.by_ref().take(chunk_size.get()) {
                let start = flat.len();
                for value in row?.try_iter()?.take(arity + 1) {
                    flat.push(value?.extract()?);
                }
                if flat.len() - start != arity {
                    return Err(row_width_error(arity));
                }
                if arity == 0 {
                    // The flat Rust API counts zero-variable rows with a stride of one.
                    flat.push(0.0);
                }
            }
            if flat.is_empty() {
                return Ok(result);
            }
            let values = match &self.backend {
                CompiledBackend::Fast(fast) => fast.stream_rows(py, &flat, stride, chunk_size)?,
                CompiledBackend::Exact(exact) => py.detach(|| {
                    flat.chunks_exact(stride)
                        .map(|row| self.exact_point(exact, &row[..arity]))
                        .collect::<PyResult<Vec<_>>>()
                })?,
            };
            result.append(values)?;
            if flat.len() / stride < chunk_size.get() {
                return Ok(result);
            }
        }
    }

    /// Evaluates one iterable per variable, returning ordered lists of at most chunk_size outputs.
    /// Columns must have equal lengths. As in eval_batch, zero columns denote one constant point.
    /// Each input block is buffered separately; the returned lists retain all results.
    #[pyo3(signature = (columns, *, chunk_size = None))]
    fn eval_stream_columns<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'_, PyAny>,
        chunk_size: Option<NonZeroUsize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let chunk_size = chunk_size.unwrap_or_else(|| self.default_stream_chunk_size());
        let arity = self.variables.len();
        let columns = columns
            .try_iter()?
            .take(arity + 1)
            .collect::<PyResult<Vec<_>>>()?;
        if columns.len() != arity {
            return Err(PyValueError::new_err(format!(
                "compiled expression expects {arity} columns"
            )));
        }
        let mut columns = columns
            .into_iter()
            .map(|column| Ok((column.try_iter()?, Vec::new())))
            .collect::<PyResult<Vec<_>>>()?;
        let result = PyList::empty(py);
        loop {
            for (column, buffer) in &mut columns {
                buffer.clear();
                for value in column.by_ref().take(chunk_size.get()) {
                    buffer.push(value?.extract()?);
                }
            }
            let slices = columns
                .iter()
                .map(|(_, buffer)| buffer.as_slice())
                .collect::<Vec<_>>();
            let values = match &self.backend {
                CompiledBackend::Fast(fast) => fast.stream_columns(py, &slices, chunk_size)?,
                CompiledBackend::Exact(exact) => {
                    py.detach(|| self.evaluate_exact_columns(exact, &slices))?
                }
            };
            if !values.is_empty() {
                result.append(values)?;
            }
            if slices
                .first()
                .is_none_or(|column| column.len() < chunk_size.get())
            {
                return Ok(result);
            }
        }
    }

    /// Returns primitive operation counts for the compiled program.
    fn op_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        match &self.backend {
            CompiledBackend::Fast(fast) => {
                let values = fast.op_counts();
                counts.insert("muls".to_owned(), values.muls);
                counts.insert("adds".to_owned(), values.adds);
                counts.insert("calls".to_owned(), values.calls);
                counts.insert("pows".to_owned(), values.pows);
                counts.insert("instructions".to_owned(), fast.instruction_count());
            }
            CompiledBackend::Exact(exact) => {
                for key in ["muls", "adds", "calls", "pows"] {
                    counts.insert(key.to_owned(), 0);
                }
                counts.insert("instructions".to_owned(), exact.instruction_count());
            }
        }
        counts
    }

    /// Emits C99 source for the optimized program.
    fn to_c(&self, fn_name: &str) -> PyResult<String> {
        self.codegen_backend()?.to_c(fn_name).map_err(symrs_error)
    }

    /// Emits Rust source for the optimized program.
    fn to_rust(&self, fn_name: &str) -> PyResult<String> {
        self.codegen_backend()?
            .to_rust(fn_name)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Instructions", self.instruction_count().to_string())];
        if !self.variables.is_empty() {
            let variables = self
                .variables
                .iter()
                .map(|symbol| symbol_latex(symbol.name()))
                .collect::<Vec<_>>()
                .join(", ");
            rows.push(("Inputs (in order)", inline_math(&variables)));
        }
        let backend = match &self.backend {
            CompiledBackend::Fast(fast) => {
                let counts = fast.op_counts();
                rows.extend([
                    ("Scalar additions", counts.adds.to_string()),
                    ("Scalar multiplications", counts.muls.to_string()),
                    ("Function calls", counts.calls.to_string()),
                    ("Runtime powers", counts.pows.to_string()),
                    ("Scratch slots per worker", fast.scratch_slots().to_string()),
                    (
                        "Optimizer",
                        "Common subexpression elimination (CSE); Horner factoring where applicable"
                            .to_owned(),
                    ),
                ]);
                "Optimized binary64 program"
            }
            CompiledBackend::Exact(exact) => {
                rows.extend([
                    ("CSE reuses", exact.cse_reuse_count().to_string()),
                    ("Horner factoring", "Not used by this backend".to_owned()),
                    ("Optimized operation counts", "Not available".to_owned()),
                ]);
                if exact.uses_fallback() {
                    "Generic evaluator fallback"
                } else {
                    "Arbitrary-precision register program"
                }
            }
        };
        html::card("Compiled expression", backend, &rows)
    }
}

fn run_stream_chunk(
    py: Python<'_>,
    run: impl FnOnce(&mut dyn FnMut(&[f64])) -> Result<(), OptimizedEvaluationError> + Send,
) -> PyResult<Vec<f64>> {
    py.detach(move || {
        let mut values = Vec::new();
        run(&mut |chunk| values.extend_from_slice(chunk))?;
        Ok::<_, OptimizedEvaluationError>(values)
    })
    .map_err(symrs_error)
}

/// A kernel optimized program with fallible point and batch entry points.
pub(crate) struct FastEvaluator {
    program: OptimizedProgram,
    keys: Vec<Py<PyString>>,
}

impl FastEvaluator {
    pub(crate) fn compile(expression: &Expr, variables: &[Symbol]) -> Option<Self> {
        let program = symrs::optimize_for_evaluation_with_variables(expression, variables).ok()?;
        let keys = Python::attach(|py| {
            program
                .variables()
                .iter()
                .map(|symbol| PyString::intern(py, symbol.name()).unbind())
                .collect()
        });
        Some(Self { program, keys })
    }

    pub(crate) fn instruction_count(&self) -> usize {
        self.program.instruction_count()
    }

    fn scratch_slots(&self) -> usize {
        self.program.scratch_slots()
    }

    fn recommended_stream_chunk_size(&self) -> NonZeroUsize {
        self.program.recommended_stream_chunk_size()
    }

    fn recommended_point_block_width(&self) -> usize {
        self.program.recommended_point_block_width()
    }

    fn evaluate_dict(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        let mut inline = [0.0; INLINE_POINT_VALUES];
        let mut heap;
        let values = if let Some(values) = inline.get_mut(..self.keys.len()) {
            values
        } else {
            heap = vec![0.0; self.keys.len()];
            &mut heap
        };
        if !self.read_plain_bindings(environment, values)? {
            let bindings = float_bindings(environment)?;
            for (slot, symbol) in values.iter_mut().zip(self.program.variables()) {
                *slot = *bindings.get(symbol).ok_or_else(|| {
                    PyValueError::new_err(
                        "missing binding or non-real value in compiled evaluation",
                    )
                })?;
            }
        }
        Ok(self
            .eval_point(values)
            .expect("one value per program variable"))
    }

    fn read_plain_bindings(
        &self,
        environment: &Bound<'_, PyDict>,
        values: &mut [f64],
    ) -> PyResult<bool> {
        // Screen out Python equality hooks before lookup. Nontrivial input keeps
        // dictionary order for key validation and value coercion.
        if environment.len() != self.keys.len()
            || !environment.iter().all(|(key, value)| {
                key.is_exact_instance_of::<PyString>() && value.is_exact_instance_of::<PyFloat>()
            })
        {
            return Ok(false);
        }
        for (slot, key) in values.iter_mut().zip(&self.keys) {
            let Some(value) = environment.get_item(key.bind(environment.py()))? else {
                return Ok(false);
            };
            *slot = value.extract()?;
        }
        Ok(true)
    }

    pub(crate) fn eval_point(
        &self,
        values: &[f64],
    ) -> Result<f64, symrs::OptimizedEvaluationError> {
        self.program.eval_point_f64(values)
    }

    pub(crate) fn eval_batch_columns(
        &self,
        columns: &[&[f64]],
    ) -> Result<Vec<f64>, symrs::OptimizedEvaluationError> {
        self.program.eval_batch_columns_f64(columns)
    }

    pub(crate) fn eval_batch_rows(
        &self,
        rows: &[f64],
        stride: usize,
    ) -> Result<Vec<f64>, symrs::OptimizedEvaluationError> {
        self.program.eval_batch_rows_f64(rows, stride)
    }

    fn stream_rows(
        &self,
        py: Python<'_>,
        rows: &[f64],
        stride: usize,
        chunk_size: NonZeroUsize,
    ) -> PyResult<Vec<f64>> {
        run_stream_chunk(py, |emit| {
            self.program
                .eval_stream_rows_f64(rows, stride, chunk_size, emit)
        })
    }

    fn stream_columns(
        &self,
        py: Python<'_>,
        columns: &[&[f64]],
        chunk_size: NonZeroUsize,
    ) -> PyResult<Vec<f64>> {
        run_stream_chunk(py, |emit| {
            self.program
                .eval_stream_columns_f64(columns, chunk_size, emit)
        })
    }

    pub(crate) fn op_counts(&self) -> symrs::OpCounts {
        self.program.op_counts()
    }

    pub(crate) fn to_c(&self, function_name: &str) -> Result<String, symrs::CodegenError> {
        symrs::emit_optimized_c(&self.program, function_name)
    }

    pub(crate) fn to_rust(&self, function_name: &str) -> Result<String, symrs::CodegenError> {
        symrs::emit_optimized_rust(&self.program, function_name)
    }
}
