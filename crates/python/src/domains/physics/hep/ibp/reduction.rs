//! Laporta seed controls and bounded propagator-tangent identities.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_hep::ibp::{
    CacheReductionOptions, IbpSystem, IntegralFamily, IntegralId, ReconstructionOptions,
    ReductionMethod, ReductionResult, SeedBounds, SeedOptions, SyzygyIbpGenerator,
};

use super::{PyIntegralFamily, integral_index, relation_output, value_error};

/// Limits for sparse modular reconstruction and independent verification.
#[pyclass(frozen, name = "ReconstructionOptions", module = "symrs.hep")]
pub(super) struct PyReconstructionOptions(ReconstructionOptions);

#[pymethods]
impl PyReconstructionOptions {
    #[new]
    #[pyo3(signature = (max_line_degree = 128, max_samples_per_prime = 100_000, max_primes = 12, verification_probes = 4))]
    fn new(
        max_line_degree: u32,
        max_samples_per_prime: usize,
        max_primes: usize,
        verification_probes: usize,
    ) -> Self {
        Self(ReconstructionOptions {
            max_line_degree,
            max_samples_per_prime,
            max_primes,
            verification_probes,
        })
    }

    #[getter]
    fn max_line_degree(&self) -> u32 {
        self.0.max_line_degree
    }

    #[getter]
    fn max_samples_per_prime(&self) -> usize {
        self.0.max_samples_per_prime
    }

    #[getter]
    fn max_primes(&self) -> usize {
        self.0.max_primes
    }

    #[getter]
    fn verification_probes(&self) -> usize {
        self.0.verification_probes
    }
}

/// Bounds for the Laporta seed box and its candidate count before pruning.
#[pyclass(frozen, name = "SeedOptions", module = "symrs.hep")]
pub(super) struct PySeedOptions(SeedOptions);

#[pymethods]
impl PySeedOptions {
    #[new]
    #[pyo3(signature = (r_max, s_max, max_seeds = 1_000_000))]
    fn new(r_max: u32, s_max: u32, max_seeds: usize) -> Self {
        Self(SeedBounds::new(r_max, s_max).with_max_seeds(max_seeds))
    }

    #[getter]
    fn r_max(&self) -> u32 {
        self.0.bounds.positive
    }

    #[getter]
    fn s_max(&self) -> u32 {
        self.0.bounds.negative
    }

    #[getter]
    fn max_seeds(&self) -> usize {
        self.0.max_seeds
    }
}

/// Generates IBP identities that do not raise any selected propagator power.
#[pyclass(frozen, name = "SyzygyIbpGenerator", module = "symrs.hep")]
pub(super) struct PySyzygyIbpGenerator(SyzygyIbpGenerator<'static>);

#[pymethods]
impl PySyzygyIbpGenerator {
    #[new]
    fn new(
        py: Python<'_>,
        family: &PyIntegralFamily,
        protected_mask: u64,
        max_degree: u32,
    ) -> PyResult<Self> {
        py.detach(|| {
            SyzygyIbpGenerator::new_owned(family.inner.clone(), protected_mask, max_degree)
        })
        .map(Self)
        .map_err(value_error)
    }

    #[getter]
    fn vector_fields_count(&self) -> usize {
        self.0.vector_fields().len()
    }

    /// Returns sparse rows as dictionaries from integral powers to exact coefficients.
    fn identities(&self, seed: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyDict>>> {
        let id = integral_index(self.0.family(), seed)?;
        let py = seed.py();
        let identities = py.detach(|| self.0.identities(&id)).map_err(value_error)?;
        identities
            .iter()
            .map(|relation| relation_output(py, relation).map(Bound::unbind))
            .collect()
    }
}

pub(super) struct ReductionControls {
    seeds: SeedOptions,
    reconstruction: ReconstructionOptions,
    threads: Option<usize>,
    discover_symmetries: bool,
    syzygy: Option<(u64, u32)>,
}

impl ReductionControls {
    pub(super) fn new(
        bounds: SeedBounds,
        max_seeds: Option<usize>,
        reconstruction: Option<&PyReconstructionOptions>,
        threads: Option<usize>,
        discover_symmetries: bool,
        syzygy_mask: Option<u64>,
        syzygy_degree: Option<u32>,
    ) -> PyResult<Self> {
        if syzygy_mask.is_none() && syzygy_degree.is_some() {
            return Err(value_error("syzygy_degree requires syzygy_mask"));
        }
        Ok(Self {
            seeds: bounds.with_max_seeds(max_seeds.unwrap_or(SeedOptions::default().max_seeds)),
            reconstruction: reconstruction.map(|options| options.0).unwrap_or_default(),
            threads,
            discover_symmetries,
            syzygy: syzygy_mask.map(|mask| (mask, syzygy_degree.unwrap_or(1))),
        })
    }

    pub(super) fn solve(
        &self,
        family: &IntegralFamily,
        ids: &[IntegralId],
        options: &CacheReductionOptions,
    ) -> PyResult<ReductionResult> {
        let system = if let Some((mask, degree)) = self.syzygy {
            let discovered = self
                .discover_symmetries
                .then(|| family.with_discovered_symmetries());
            let family = discovered.as_ref().unwrap_or(family);
            let generator = SyzygyIbpGenerator::new(family, mask, degree).map_err(value_error)?;
            IbpSystem::generate_syzygy(&generator, ids, self.seeds)
        } else if self.discover_symmetries {
            IbpSystem::generate_with_seed_options(family, ids, self.seeds)
        } else {
            IbpSystem::generate_without_symmetry_discovery_with_seed_options(
                family, ids, self.seeds,
            )
        }
        .map_err(value_error)?;

        let specialization = &options.specialization;
        let prime_count = options.prime_count;
        match options.method {
            ReductionMethod::Direct => system.reduce_direct_specialized(ids, specialization),
            ReductionMethod::Modular => match self.threads {
                Some(threads) => system.reduce_modular_with_options_and_threads(
                    ids,
                    specialization,
                    prime_count,
                    &self.reconstruction,
                    threads,
                ),
                None => system.reduce_modular_with_options(
                    ids,
                    specialization,
                    prime_count,
                    &self.reconstruction,
                ),
            },
        }
        .map_err(value_error)
    }
}
