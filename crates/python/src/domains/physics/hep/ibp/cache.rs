//! Persistent reductions, recurrence reuse, and cache result conversion.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_hep::ibp::{IbpCacheError, IbpReductionCache, IbpRelation, SeedBounds};

use super::interop::extract_tables;
use super::{
    PyIbpReductionResult, PyIntegralFamily, PySymbolicIbpRule, integral_index, integral_indices,
    master_output, rational_function, reduction_options, relation_output, solutions_output,
    specialization_values, value_error,
};

/// A thread-safe cache of exact IBP expansions and symbolic rules.
#[pyclass(frozen, name = "IbpReductionCache", module = "symrs.hep")]
pub(in super::super) struct PyIbpReductionCache {
    pub(in super::super) inner: IbpReductionCache,
}

#[pymethods]
impl PyIbpReductionCache {
    #[new]
    fn new() -> Self {
        Self {
            inner: IbpReductionCache::new(),
        }
    }

    /// Reduces the targets, returning `solutions`, `masters`, and cache `stats`.
    /// `bounds` is (maximum positive seed power, maximum numerator insertions)
    /// for the Laporta backend used on a miss.
    #[pyo3(signature = (family, targets, *, bounds = (2, 1), modular = false, specialization = None, primes = 4))]
    fn reduce_with_cache(
        &self,
        family: &PyIntegralFamily,
        targets: &Bound<'_, PyAny>,
        bounds: (u32, u32),
        modular: bool,
        specialization: Option<&Bound<'_, PyAny>>,
        primes: usize,
    ) -> PyResult<Py<PyDict>> {
        let ids = integral_indices(&family.inner, targets)?;
        let options = reduction_options(bounds, modular, specialization, primes)?;
        let py = targets.py();
        let result = py
            .detach(|| self.inner.reduce_with_cache(&family.inner, &ids, &options))
            .map_err(cache_error)?;

        let stats = PyDict::new(py);
        stats.set_item("hits", result.stats.hits)?;
        stats.set_item("recurrence_hits", result.stats.recurrence_hits)?;
        stats.set_item("misses", result.stats.misses)?;
        stats.set_item("laporta_targets", result.stats.laporta_targets)?;

        let output = PyDict::new(py);
        output.set_item("solutions", solutions_output(py, &result.solutions)?)?;
        output.set_item("masters", master_output(py, &result.masters)?)?;
        output.set_item("stats", stats)?;
        Ok(output.unbind())
    }

    /// Looks up an exact expansion. Returns None for a miss and {} for a zero sector.
    #[pyo3(signature = (family, target, *, specialization = None))]
    fn lookup(
        &self,
        family: &PyIntegralFamily,
        target: &Bound<'_, PyAny>,
        specialization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let id = integral_index(&family.inner, target)?;
        let specialization = specialization_values(specialization)?;
        let py = target.py();
        py.detach(|| self.inner.lookup(&family.inner, &specialization, &id))
            .map(|expansion| relation_output(py, &expansion).map(Bound::unbind))
            .transpose()
    }

    /// Inserts a known exact identity, with tuple keys and exact coefficients.
    /// Checks Laporta descent, but does not certify caller-supplied coefficients.
    #[pyo3(signature = (family, target, expansion, *, specialization = None))]
    fn insert(
        &self,
        family: &PyIntegralFamily,
        target: &Bound<'_, PyAny>,
        expansion: &Bound<'_, PyDict>,
        specialization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let id = integral_index(&family.inner, target)?;
        let specialization = specialization_values(specialization)?;
        let expansion = expansion
            .iter()
            .map(|(key, value)| {
                Ok((
                    integral_index(&family.inner, &key)?,
                    rational_function(&value)?,
                ))
            })
            .collect::<PyResult<IbpRelation>>()?;
        target
            .py()
            .detach(|| {
                self.inner
                    .insert(&family.inner, &specialization, &id, expansion)
            })
            .map_err(cache_error)
    }

    /// Imports external rules atomically, without certifying the identities.
    /// Applies the supplied specialization simultaneously to the coefficients.
    #[pyo3(signature = (family, rules, *, specialization = None))]
    fn import_external_tables(
        &self,
        family: &PyIntegralFamily,
        rules: &Bound<'_, PyDict>,
        specialization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let specialization = specialization_values(specialization)?;
        let tables = extract_tables(&family.inner, rules)?;
        rules
            .py()
            .detach(|| {
                self.inner
                    .import_external_tables(&family.inner, &specialization, &tables)
            })
            .map_err(value_error)
    }

    /// Proves every supplied rule in the exact row span of the generated IBP system.
    /// Applies the supplied specialization simultaneously to the coefficients.
    #[pyo3(signature = (family, rules, *, bounds = (5, 2), specialization = None))]
    fn import_and_verify_tables(
        &self,
        family: &PyIntegralFamily,
        rules: &Bound<'_, PyDict>,
        bounds: (u32, u32),
        specialization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let specialization = specialization_values(specialization)?;
        let tables = extract_tables(&family.inner, rules)?;
        rules
            .py()
            .detach(|| {
                self.inner.import_and_verify_tables(
                    &family.inner,
                    &specialization,
                    &tables,
                    SeedBounds::new(bounds.0, bounds.1),
                )
            })
            .map_err(value_error)
    }

    /// Imports a certified solve under its original family and specialization.
    fn insert_reduction_result(
        &self,
        py: Python<'_>,
        result: &PyIbpReductionResult,
    ) -> PyResult<()> {
        py.detach(|| {
            self.inner.insert_reduction_result(
                &result.family,
                &result.specialization,
                &result.inner,
            )
        })
        .map_err(cache_error)
    }

    /// Registers a family-bound rule for use across all specializations.
    fn insert_rule(
        &self,
        py: Python<'_>,
        family: &PyIntegralFamily,
        rule: &PySymbolicIbpRule,
    ) -> PyResult<()> {
        py.detach(|| self.inner.insert_rule(&family.inner, rule.inner.clone()))
            .map_err(cache_error)
    }

    /// Writes the stored expansions and rules in deterministic order.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.inner.save(path)).map_err(cache_error)
    }

    /// Loads a trusted file written by `save`; its checksum is not authentication.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| IbpReductionCache::load(path))
            .map(|inner| Self { inner })
            .map_err(cache_error)
    }

    /// Counts stored exact expansions, not symbolic rules.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Returns whether there are no stored exact expansions.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

fn cache_error(error: IbpCacheError) -> PyErr {
    match error {
        IbpCacheError::Io(error) if error.kind() != std::io::ErrorKind::InvalidData => error.into(),
        error => value_error(error),
    }
}
