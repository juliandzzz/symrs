//! Python binding conversion, streaming and display for compiled expressions.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyFloat, PyList, PyListMethods, PyString, PyTuple};
use symrs::math::numeric::compiled::CompiledExpression;
use symrs::math::numeric::eval::binary64_work_precision;
use symrs::{Expr, Symbol};

use super::ndarray::{NumericArray, loaded_numpy};
use crate::core::latex::{inline_math, symbol_latex};
use crate::display::html;
use crate::support::{exact_bindings, symrs_error};

const INLINE_POINT_VALUES: usize = 16;

/// A compiled evaluator produced by [`PyExpr::compile`].
#[pyclass(frozen, name = "CompiledExpr", module = "symrs")]
pub struct PyCompiledExpr {
    inner: CompiledExpression,
    keys: Vec<Py<PyString>>,
}

impl PyCompiledExpr {
    pub(crate) fn compile(
        expression: &Expr,
        variables: Vec<Symbol>,
        strict_domain: bool,
    ) -> PyResult<Self> {
        crate::coerce::ensure_distinct_variables(&variables)?;
        let inner = CompiledExpression::compile(expression, variables, strict_domain)
            .map_err(symrs_error)?;
        let keys = if inner.uses_fallback() {
            Vec::new()
        } else {
            Python::attach(|py| {
                inner
                    .variables()
                    .iter()
                    .map(|symbol| PyString::intern(py, symbol.name()).unbind())
                    .collect()
            })
        };
        Ok(Self { inner, keys })
    }

    fn evaluate(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        if let Some(exact) = self.inner.exact() {
            let bindings = exact_bindings(environment, binary64_work_precision())?;
            return environment
                .py()
                .detach(|| exact.evaluate_binary64(&bindings))
                .map_err(symrs_error);
        }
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
            for (slot, symbol) in values.iter_mut().zip(self.inner.variables()) {
                *slot = *bindings.get(symbol).ok_or_else(|| {
                    PyValueError::new_err(
                        "missing binding or non-real value in compiled evaluation",
                    )
                })?;
            }
        }
        self.evaluate_positional(environment.py(), values)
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

    fn evaluate_positional(&self, py: Python<'_>, values: &[f64]) -> PyResult<f64> {
        py.detach(|| self.inner.evaluate_point(values))
            .map_err(symrs_error)
    }

    fn default_stream_chunk_size(&self, py: Python<'_>) -> NonZeroUsize {
        py.detach(|| self.inner.recommended_stream_chunk_size())
    }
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

fn visit_sequence<'py>(
    value: &Bound<'py, PyAny>,
    mut visit: impl FnMut(&Bound<'py, PyAny>) -> PyResult<()>,
) -> PyResult<()> {
    // Subclasses may override iteration. Only bypass the protocol on builtins.
    if let Ok(list) = value.cast_exact::<PyList>() {
        for item in list.iter() {
            visit(&item)?;
        }
    } else if let Ok(tuple) = value.cast_exact::<PyTuple>() {
        for item in tuple.iter_borrowed() {
            visit(&item)?;
        }
    } else {
        for item in value.try_iter()? {
            visit(&item?)?;
        }
    }
    Ok(())
}

fn append_values(value: &Bound<'_, PyAny>, flat: &mut Vec<f64>) -> PyResult<()> {
    if let Some(array) = numpy_array(value, 1)? {
        flat.extend_from_slice(&snapshot_values(&array));
        return Ok(());
    }
    visit_sequence(value, |item| {
        flat.push(item.extract()?);
        Ok(())
    })
}

fn numpy_array<'py>(
    values: &Bound<'py, PyAny>,
    rank: usize,
) -> PyResult<Option<NumericArray<'py, f64>>> {
    if values.is_instance_of::<PyList>() || values.is_instance_of::<PyTuple>() {
        return Ok(None);
    }
    let Some(numpy) = loaded_numpy(values.py())? else {
        return Ok(None);
    };
    NumericArray::read(values, &numpy, rank..=rank)
}

fn snapshot_values<'a>(array: &'a NumericArray<'_, f64>) -> Cow<'a, [f64]> {
    // SAFETY: NumericArray owns immutable native-endian binary64 bytes. All
    // f64 bit patterns are valid, and align_to checks the alignment for us.
    let (prefix, values, suffix) = unsafe { array.as_bytes().align_to::<f64>() };
    if prefix.is_empty() && suffix.is_empty() {
        Cow::Borrowed(values)
    } else {
        Cow::Owned(array.to_vec())
    }
}

fn row_width_error(arity: usize) -> PyErr {
    PyValueError::new_err(format!("each row must contain {arity} values"))
}

#[pymethods]
impl PyCompiledExpr {
    /// Declared variable order supplied to the compiler.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.inner
            .variables()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of direct register instructions in the compiled program.
    #[getter]
    fn instruction_count(&self) -> usize {
        self.inner.instruction_count()
    }

    /// Live binary64 scratch slots per evaluation worker, or None for exact fallback.
    fn scratch_slots(&self) -> Option<usize> {
        self.inner.scratch_slots()
    }

    /// Runtime L2-aware streaming chunk size in points.
    fn recommended_stream_chunk_size(&self, py: Python<'_>) -> usize {
        self.default_stream_chunk_size(py).get()
    }

    /// Cache-adaptive point-block width (16/8/4/1) for binary64 evaluation, or None for exact fallback.
    fn recommended_point_block_width(&self) -> Option<usize> {
        self.inner.recommended_point_block_width()
    }

    /// Whether the whole expression is delegated to the generic evaluator.
    #[getter]
    fn uses_fallback(&self) -> bool {
        self.inner.uses_fallback()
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
        let py = values.py();
        let mut items = values.try_iter()?;
        let mut inline = [0.0; INLINE_POINT_VALUES];
        for (index, slot) in inline.iter_mut().enumerate() {
            let Some(item) = items.next() else {
                return self.evaluate_positional(py, &inline[..index]);
            };
            *slot = item?.extract()?;
        }
        let Some(first_extra) = items.next() else {
            return self.evaluate_positional(py, &inline);
        };

        let mut values =
            Vec::with_capacity(self.inner.variables().len().max(INLINE_POINT_VALUES + 1));
        values.extend_from_slice(&inline);
        values.push(first_extra?.extract()?);
        for item in items {
            values.push(item?.extract()?);
        }
        self.evaluate_positional(py, &values)
    }

    /// Evaluates column-major input in a single FFI crossing.
    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        columns: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let output = if let Some(array) = numpy_array(columns, 2)? {
            let [count, length] = *array.shape() else {
                unreachable!("NumPy matrix reader accepts only rank two");
            };
            let values = snapshot_values(&array);
            py.detach(|| {
                let slices = (0..count)
                    .map(|column| {
                        let start = column * length;
                        &values[start..start + length]
                    })
                    .collect::<Vec<_>>();
                self.inner.evaluate_columns(&slices)
            })
            .map_err(symrs_error)?
        } else {
            let mut flat = Vec::new();
            let mut ranges = Vec::with_capacity(self.inner.variables().len());
            visit_sequence(columns, |column| {
                let start = flat.len();
                append_values(column, &mut flat)?;
                ranges.push(start..flat.len());
                Ok(())
            })?;
            py.detach(|| {
                let slices = ranges.into_iter().map(|r| &flat[r]).collect::<Vec<_>>();
                self.inner.evaluate_columns(&slices)
            })
            .map_err(symrs_error)?
        };
        PyList::new(py, output)
    }

    /// Evaluates row-major input in a single FFI crossing.
    fn eval_rows<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let arity = self.inner.variables().len();
        let output = if let Some(array) = numpy_array(rows, 2)? {
            let [count, width] = *array.shape() else {
                unreachable!("NumPy matrix reader accepts only rank two");
            };
            if count == 0 {
                return Ok(PyList::empty(py));
            }
            if width != arity {
                return Err(row_width_error(arity));
            }
            let values = snapshot_values(&array);
            py.detach(|| self.inner.evaluate_rows(&values, count))
                .map_err(symrs_error)?
        } else {
            let mut flat = Vec::new();
            let mut count = 0;
            let mut valid = true;
            visit_sequence(rows, |row| {
                let start = flat.len();
                append_values(row, &mut flat)?;
                valid &= flat.len() - start == arity;
                count += 1;
                Ok(())
            })?;
            if !valid {
                return Err(row_width_error(arity));
            }
            py.detach(|| self.inner.evaluate_rows(&flat, count))
                .map_err(symrs_error)?
        };
        PyList::new(py, output)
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
        let chunk_size = chunk_size.unwrap_or_else(|| self.default_stream_chunk_size(py));
        let arity = self.inner.variables().len();

        let result = PyList::empty(py);
        let mut rows = rows.try_iter()?;
        let mut flat = Vec::new();
        loop {
            flat.clear();
            let mut count = 0;
            for row in rows.by_ref().take(chunk_size.get()) {
                let start = flat.len();
                for value in row?.try_iter()?.take(arity + 1) {
                    flat.push(value?.extract()?);
                }
                if flat.len() - start != arity {
                    return Err(row_width_error(arity));
                }
                count += 1;
            }
            if count == 0 {
                return Ok(result);
            }
            let values = py
                .detach(|| self.inner.evaluate_rows(&flat, count))
                .map_err(symrs_error)?;
            result.append(values)?;
            if count < chunk_size.get() {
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
        let chunk_size = chunk_size.unwrap_or_else(|| self.default_stream_chunk_size(py));
        let arity = self.inner.variables().len();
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
            let values = py
                .detach(|| self.inner.evaluate_columns(&slices))
                .map_err(symrs_error)?;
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
        if let Some(values) = self.inner.op_counts() {
            counts.insert("muls".to_owned(), values.muls);
            counts.insert("adds".to_owned(), values.adds);
            counts.insert("calls".to_owned(), values.calls);
            counts.insert("pows".to_owned(), values.pows);
        } else {
            for key in ["muls", "adds", "calls", "pows"] {
                counts.insert(key.to_owned(), 0);
            }
        }
        counts.insert("instructions".to_owned(), self.instruction_count());
        counts
    }

    /// Emits C99 source for the optimized program.
    fn to_c(&self, py: Python<'_>, fn_name: &str) -> PyResult<String> {
        let program = self.inner.codegen_program().map_err(symrs_error)?;
        py.detach(|| symrs::math::emit_optimized_c(program, fn_name))
            .map_err(symrs_error)
    }

    /// Emits Rust source for the optimized program.
    fn to_rust(&self, py: Python<'_>, fn_name: &str) -> PyResult<String> {
        let program = self.inner.codegen_program().map_err(symrs_error)?;
        py.detach(|| symrs::math::emit_optimized_rust(program, fn_name))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Instructions", self.instruction_count().to_string())];
        if !self.inner.variables().is_empty() {
            let variables = self
                .inner
                .variables()
                .iter()
                .map(|symbol| symbol_latex(symbol.name()))
                .collect::<Vec<_>>()
                .join(", ");
            rows.push(("Inputs (in order)", inline_math(&variables)));
        }
        let backend = if let Some(exact) = self.inner.exact() {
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
        } else {
            let counts = self.inner.op_counts().expect("optimized backend");
            rows.extend([
                ("Scalar additions", counts.adds.to_string()),
                ("Scalar multiplications", counts.muls.to_string()),
                ("Function calls", counts.calls.to_string()),
                ("Runtime powers", counts.pows.to_string()),
                (
                    "Scratch slots per worker",
                    self.inner
                        .scratch_slots()
                        .expect("optimized backend")
                        .to_string(),
                ),
                (
                    "Optimizer",
                    "Common subexpression elimination (CSE); Horner factoring where applicable"
                        .to_owned(),
                ),
            ]);
            "Optimized binary64 program"
        };
        html::card("Compiled expression", backend, &rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_lists_tuples_and_iterators_keep_order_and_row_errors() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let expression = Expr::add([
                Expr::symbol("x"),
                Expr::mul([Expr::integer(2), Expr::symbol("y")]),
            ]);
            let compiled = PyCompiledExpr::compile(
                &expression,
                vec![Symbol::new("x"), Symbol::new("y")],
                true,
            )?;
            let rows = PyList::new(py, [(1.0, 3.0), (2.0, 4.0)])?;
            let columns = PyTuple::new(py, [vec![1.0, 2.0], vec![3.0, 4.0]])?;
            let iterator = rows.call_method0("__iter__")?;
            for result in [
                compiled.eval_rows(py, &rows)?,
                compiled.eval_rows(py, &iterator)?,
                compiled.eval_batch(py, &columns)?,
            ] {
                assert!(result.is_exact_instance_of::<PyList>());
                assert_eq!(result.extract::<Vec<f64>>()?, [7.0, 10.0]);
            }
            let ragged = PyList::new(py, [vec![1.0], vec![2.0, 3.0, 4.0]])?;
            let error = compiled.eval_rows(py, &ragged).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("each row must contain 2 values"));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn binary64_snapshot_feeds_both_layouts_without_scalar_boxing() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let numpy = match pyo3::types::PyModule::import(py, "numpy") {
                Ok(module) => module,
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyModuleNotFoundError>(py) => {
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            let expression = Expr::mul([Expr::symbol("x"), Expr::symbol("y")]);
            let compiled = PyCompiledExpr::compile(
                &expression,
                vec![Symbol::new("x"), Symbol::new("y")],
                true,
            )?;
            let columns = numpy
                .getattr("arange")?
                .call1((6,))?
                .call_method1("astype", ("float64",))?
                .call_method1("reshape", (2, 3))?;
            let rows = columns.getattr("T")?;
            let reversed = numpy.getattr("flip")?.call1((rows, 0))?;
            let values = compiled.eval_rows(py, &reversed)?;
            assert_eq!(values.extract::<Vec<f64>>()?, [10.0, 4.0, 0.0]);
            let values = compiled.eval_batch(py, &columns)?;
            assert_eq!(values.extract::<Vec<f64>>()?, [0.0, 4.0, 10.0]);
            let empty = numpy.getattr("empty")?.call1(((2, 0),))?;
            assert_eq!(compiled.eval_batch(py, &empty)?.len(), 0);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn duplicate_variables_are_rejected_for_both_backends() {
        Python::initialize();
        Python::attach(|py| {
            let x = Expr::symbol("x");
            let guarded = x.with_domain_condition(symrs::DomainCondition::NonZero(x.clone()));
            let special = Expr::apply("erf", [x.clone()]);
            for expression in [x, guarded, special] {
                let variables = vec![Symbol::new("x"), Symbol::new("x")];
                let err = PyCompiledExpr::compile(&expression, variables, true)
                    .err()
                    .unwrap();
                assert!(err.is_instance_of::<PyValueError>(py));
            }
        });
    }
}
