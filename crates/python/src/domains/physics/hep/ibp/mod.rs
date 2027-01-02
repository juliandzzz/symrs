//! Laporta integration-by-parts reduction for loop integral families.

mod cache;
mod interop;
mod reduction;

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs::Expr;
use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::ibp::{
    CacheReductionOptions, CertificationKind, Denominator, IbpGenerator, IbpRelation, IbpSystem,
    IntegralFamily, IntegralId, Propagator, ReductionMethod, ReductionResult, ScalarProduct,
    SeedBounds, SymbolicIbpRule, SymbolicIbpTemplate, SymbolicIndexPattern,
};

pub(super) use cache::PyIbpReductionCache;
use reduction::{PyReconstructionOptions, PySeedOptions, PySyzygyIbpGenerator, ReductionControls};

use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, symbol_latex};
use crate::display::html;
use crate::support::{rational_value, symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyIntegralFamily>()?;
    module.add_class::<PyPropagator>()?;
    module.add_class::<PyIbpReductionCache>()?;
    module.add_class::<PyIbpReductionResult>()?;
    module.add_class::<PySymbolicIbpTemplate>()?;
    module.add_class::<PySymbolicIbpRule>()?;
    module.add_class::<PyReconstructionOptions>()?;
    module.add_class::<PySeedOptions>()?;
    module.add_class::<PySyzygyIbpGenerator>()?;
    interop::register(module)?;
    Ok(())
}

pub(super) fn rational_function(value: &Bound<'_, PyAny>) -> PyResult<RationalFunction> {
    if let Some(exact) = rational_value(value)? {
        return Ok(RationalFunction::from_rational(exact));
    }
    if value.is_instance_of::<pyo3::types::PyFloat>() {
        let rational = BigRational::from_float(value.extract::<f64>()?)
            .ok_or_else(|| PyValueError::new_err("expected a finite number"))?;
        return Ok(RationalFunction::from_rational(rational));
    }
    let expression = PyExpr::coerce_expr(value)?;
    RationalFunction::from_expr_algebraic(&expression).map_err(symrs_error)
}

pub(crate) fn integral_id(powers: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    let mut values = Vec::new();
    for power in powers.try_iter()? {
        values.push(power?.extract::<i32>()?);
    }
    Ok(values)
}

pub(super) fn rational_vector(value: &Bound<'_, PyAny>) -> PyResult<Vec<RationalFunction>> {
    value
        .try_iter()?
        .map(|item| rational_function(&item?))
        .collect()
}

fn propagator_list(value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<Propagator>> {
    let mut result = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        let propagator = item.cast::<PyPropagator>().map_err(|_| {
            PyValueError::new_err(format!("{label} must contain Propagator objects"))
        })?;
        result.push(propagator.borrow().inner.clone());
    }
    Ok(result)
}

pub(crate) fn propagators(value: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Propagator>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    propagator_list(value, "completion")
}

pub(crate) fn reduction_output(py: Python<'_>, result: &ReductionResult) -> PyResult<Py<PyAny>> {
    Ok(solutions_output(py, &result.solutions)?.into_any().unbind())
}

/// A quadratic propagator (sum c_i l_i + sum d_j p_j)^2 - m^2.
#[pyclass(frozen, name = "Propagator", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyPropagator {
    pub(crate) inner: Propagator,
}

#[pymethods]
impl PyPropagator {
    #[new]
    #[pyo3(signature = (loop_coefficients, external_coefficients, mass_squared = None))]
    fn new(
        loop_coefficients: &Bound<'_, PyAny>,
        external_coefficients: &Bound<'_, PyAny>,
        mass_squared: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mass_squared = match mass_squared {
            Some(value) => rational_function(value)?,
            None => RationalFunction::zero(),
        };
        Ok(Self {
            inner: Propagator::new(
                rational_vector(loop_coefficients)?,
                rational_vector(external_coefficients)?,
                mass_squared,
            ),
        })
    }

    #[staticmethod]
    fn massless(
        loop_coefficients: &Bound<'_, PyAny>,
        external_coefficients: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Propagator::massless(
                rational_vector(loop_coefficients)?,
                rational_vector(external_coefficients)?,
            ),
        })
    }

    fn __repr__(&self) -> String {
        "Propagator(...)".to_owned()
    }
}

/// A family of dimensionally regularized loop integrals.
#[pyclass(frozen, name = "IntegralFamily", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyIntegralFamily {
    pub(crate) inner: IntegralFamily,
}

#[pymethods]
impl PyIntegralFamily {
    /// Builds an arbitrary L-loop integral family from explicit propagators and external Gram matrix.
    #[staticmethod]
    #[pyo3(signature = (loop_count, external_gram, propagators, completion = None, dimension = None, *, zero_sectors = None, symmetries = None))]
    fn from_propagators(
        loop_count: usize,
        external_gram: &Bound<'_, PyAny>,
        propagators: &Bound<'_, PyAny>,
        completion: Option<&Bound<'_, PyAny>>,
        dimension: Option<&Bound<'_, PyAny>>,
        zero_sectors: Option<&Bound<'_, PyAny>>,
        symmetries: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut gram = Vec::new();
        for row in external_gram.try_iter()? {
            gram.push(rational_vector(&row?)?);
        }
        let base_props = propagator_list(propagators, "propagators")?;
        let completion_props = match completion {
            Some(value) => propagator_list(value, "completion")?,
            None => Vec::new(),
        };
        let mut builder = IntegralFamily::builder(loop_count, gram);
        if let Some(dim) = dimension {
            builder = builder.dimension(PyExpr::coerce_symbol(dim)?);
        }
        for prop in base_props {
            builder = builder.base_propagator(prop);
        }
        builder = builder.complete_basis_with(completion_props);
        if let Some(sectors) = zero_sectors {
            for mask in sectors.try_iter()? {
                builder = builder.zero_sector(mask?.extract::<u64>()?);
            }
        }
        if let Some(perms) = symmetries {
            for perm in perms.try_iter()? {
                let mut permutation = Vec::new();
                for idx in perm?.try_iter()? {
                    permutation.push(idx?.extract::<usize>()?);
                }
                builder = builder.symmetry(permutation);
            }
        }
        let inner = external_gram
            .py()
            .detach(|| builder.build())
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Massive tadpole I(m^2).
    #[staticmethod]
    fn massive_tadpole(mass_squared: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massive_tadpole(rational_function(mass_squared)?)
                .map_err(symrs_error)?,
        })
    }

    /// Massless tadpole (zero in dimensional regularization).
    #[staticmethod]
    fn massless_tadpole() -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massless_tadpole().map_err(symrs_error)?,
        })
    }

    /// One-loop massless bubble with the given external invariant.
    #[staticmethod]
    fn massless_bubble(external_invariant: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massless_bubble(rational_function(external_invariant)?)
                .map_err(symrs_error)?,
        })
    }

    /// One-loop equal-mass bubble.
    #[staticmethod]
    fn equal_mass_bubble(
        mass_squared: &Bound<'_, PyAny>,
        external_invariant: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::equal_mass_bubble(
                rational_function(mass_squared)?,
                rational_function(external_invariant)?,
            )
            .map_err(symrs_error)?,
        })
    }

    /// One-loop massless triangle.
    #[staticmethod]
    fn massless_triangle(external_invariant: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massless_triangle(rational_function(external_invariant)?)
                .map_err(symrs_error)?,
        })
    }

    /// Two-loop massless sunrise.
    #[staticmethod]
    fn massless_sunrise(external_invariant: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massless_sunrise(rational_function(external_invariant)?)
                .map_err(symrs_error)?,
        })
    }

    /// One-loop massless box with Mandelstam invariants `s` and `t`.
    #[staticmethod]
    fn massless_box(s: &Bound<'_, PyAny>, t: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massless_box(rational_function(s)?, rational_function(t)?)
                .map_err(symrs_error)?,
        })
    }

    /// Two-loop kite with two massive lines and external invariant `s`.
    #[staticmethod]
    fn massive_kite(s: &Bound<'_, PyAny>, m_sq: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: IntegralFamily::massive_kite(rational_function(s)?, rational_function(m_sq)?)
                .map_err(symrs_error)?,
        })
    }
    /// Number of loop momenta.
    #[getter]
    fn loop_count(&self) -> usize {
        self.inner.loop_count()
    }

    /// Number of independent external invariants.
    #[getter]
    fn external_count(&self) -> usize {
        self.inner.external_count()
    }

    /// Number of propagator lines.
    #[getter]
    fn line_count(&self) -> usize {
        self.inner.line_count()
    }

    /// Dimensional-regularization symbol.
    #[getter]
    fn dimension(&self) -> String {
        self.inner.dimension().name().to_owned()
    }

    /// Returns `(integralfamilies_yaml, kinematics_yaml)` without writing files.
    fn to_kira_yaml(&self, py: Python<'_>, family_name: &str) -> PyResult<(String, String)> {
        let export = py
            .detach(|| self.inner.to_kira_yaml(family_name))
            .map_err(symrs_error)?;
        Ok((export.integralfamilies_yaml, export.kinematics_yaml))
    }

    /// Canonical integral id for a power list.
    fn integral(&self, powers: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
        Ok(integral_index(&self.inner, powers)?.powers().to_vec())
    }

    /// Returns discovered generators as zero-based permutations in family line order.
    fn discover_symmetries(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| {
            self.inner
                .try_discover_symmetries()
                .map(|maps| maps.iter().map(|map| map.permutation().to_vec()).collect())
        })
        .map_err(symrs_error)
    }

    /// Returns active line correspondences for isomorphic scalar sector masks.
    fn discover_sector_aliases(
        &self,
        py: Python<'_>,
        sectors: Vec<u64>,
    ) -> PyResult<Vec<symrs_hep::ibp::SectorAlias>> {
        py.detach(|| self.inner.discover_sector_aliases(&sectors))
            .map_err(symrs_error)
    }

    /// Declares a scalar DE equivalence by paired, zero-based active propagator indices.
    fn with_sector_alias(&self, source: Vec<usize>, destination: Vec<usize>) -> PyResult<Self> {
        self.inner
            .with_sector_alias(source, destination)
            .map(|inner| Self { inner })
            .map_err(symrs_error)
    }

    /// Returns a family with both declared and discovered symmetries enabled.
    fn with_discovered_symmetries(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.try_with_discovered_symmetries())
            .map(|inner| Self { inner })
            .map_err(symrs_error)
    }

    /// Reduces targets to master integrals, retaining unspecialized symbols in either backend.
    /// If `syzygy_mask` is supplied, use only propagator-tangent identities of degree at most
    /// `syzygy_degree` (1 by default). Set `threads` to limit modular workers.
    #[expect(
        clippy::too_many_arguments,
        reason = "Python API preserves positional compatibility"
    )]
    #[pyo3(signature = (targets, r_max = 3, s_max = 1, modular = true, specialization = None, primes = 3, threads = None, *, max_seeds = None, reconstruction = None, discover_symmetries = true, syzygy_mask = None, syzygy_degree = None))]
    fn reduce(
        &self,
        targets: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
        modular: bool,
        specialization: Option<&Bound<'_, PyAny>>,
        primes: usize,
        threads: Option<usize>,
        max_seeds: Option<usize>,
        reconstruction: Option<&PyReconstructionOptions>,
        discover_symmetries: bool,
        syzygy_mask: Option<u64>,
        syzygy_degree: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        let ids = integral_indices(&self.inner, targets)?;
        let options = reduction_options(
            (r_max, s_max),
            modular,
            if modular { specialization } else { None },
            primes,
        )?;
        let py = targets.py();
        let controls = ReductionControls::new(
            options.bounds,
            max_seeds,
            reconstruction,
            threads,
            discover_symmetries,
            syzygy_mask,
            syzygy_degree,
        )?;
        let result =
            crate::support::cancel::run_detach(py, || controls.solve(&self.inner, &ids, &options))?;
        reduction_output(py, &result)
    }

    /// Rank of fixed targets modulo pinches in one finite seed window.
    /// Compare at progressively larger bounds to test for rank stabilization.
    #[pyo3(signature = (targets, *, bounds = (0, 0), max_seeds = None))]
    fn top_sector_rank(
        &self,
        py: Python<'_>,
        targets: &Bound<'_, PyAny>,
        bounds: (u32, u32),
        max_seeds: Option<usize>,
    ) -> PyResult<usize> {
        let ids = integral_indices(&self.inner, targets)?;
        let options = reduction::seed_options(SeedBounds::new(bounds.0, bounds.1), max_seeds);
        py.detach(|| IbpSystem::top_sector_rank(&self.inner, &ids, options))
            .map_err(symrs_error)
    }

    /// Master integrals discovered when reducing the targets.
    #[pyo3(signature = (targets, r_max = 3, s_max = 1, *, max_seeds = None))]
    fn masters(
        &self,
        py: Python<'_>,
        targets: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
        max_seeds: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let ids = integral_indices(&self.inner, targets)?;
        let options = reduction::seed_options(SeedBounds::new(r_max, s_max), max_seeds);
        let result = py
            .detach(|| {
                IbpSystem::generate_with_seed_options(&self.inner, &ids, options)?
                    .reduce_direct(&ids)
            })
            .map_err(symrs_error)?;
        master_output(py, &result.masters)
    }

    /// Returns a solve with its verification strength. Modular probes are not an exact proof.
    /// `bounds` is (maximum positive seed power, maximum numerator insertions).
    /// Specialization applies to both the direct and modular backends.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirror the Python reduction controls"
    )]
    #[pyo3(signature = (targets, *, bounds = (3, 1), modular = true, specialization = None, primes = 3, threads = None, max_seeds = None, reconstruction = None, discover_symmetries = true, syzygy_mask = None, syzygy_degree = None))]
    fn reduce_result(
        &self,
        targets: &Bound<'_, PyAny>,
        bounds: (u32, u32),
        modular: bool,
        specialization: Option<&Bound<'_, PyAny>>,
        primes: usize,
        threads: Option<usize>,
        max_seeds: Option<usize>,
        reconstruction: Option<&PyReconstructionOptions>,
        discover_symmetries: bool,
        syzygy_mask: Option<u64>,
        syzygy_degree: Option<u32>,
    ) -> PyResult<PyIbpReductionResult> {
        let ids = integral_indices(&self.inner, targets)?;
        let options = reduction_options(bounds, modular, specialization, primes)?;
        let controls = ReductionControls::new(
            options.bounds,
            max_seeds,
            reconstruction,
            threads,
            discover_symmetries,
            syzygy_mask,
            syzygy_degree,
        )?;
        let inner = crate::support::cancel::run_detach(targets.py(), || {
            controls.solve(&self.inner, &ids, &options)
        })?;
        Ok(PyIbpReductionResult {
            family: self.inner.clone(),
            specialization: options.specialization,
            inner,
        })
    }

    /// Generates all symbolic-index identities in operator order.
    fn symbolic_templates(&self, py: Python<'_>) -> PyResult<Vec<PySymbolicIbpTemplate>> {
        let templates = py
            .detach(|| IbpGenerator::new(&self.inner)?.symbolic_templates())
            .map_err(symrs_error)?;
        Ok(templates
            .into_iter()
            .map(|inner| PySymbolicIbpTemplate { inner })
            .collect())
    }

    /// Tries to extract a descending recurrence from the specified seed offsets.
    /// `pattern` is one inclusive (lower, upper) range per family line.
    fn recurrence(
        &self,
        py: Python<'_>,
        pattern: Vec<(i32, i32)>,
        seed_offsets: Vec<Vec<i32>>,
    ) -> PyResult<Option<PySymbolicIbpRule>> {
        if pattern.iter().any(|(lower, upper)| lower > upper) {
            return Err(symrs_error("index ranges must be nonempty"));
        }
        let pattern = SymbolicIndexPattern::new(
            pattern
                .into_iter()
                .map(|(lower, upper)| lower..=upper)
                .collect(),
        );
        py.detach(|| IbpGenerator::new(&self.inner)?.recurrence(&pattern, &seed_offsets))
            .map(|rule| rule.map(|inner| PySymbolicIbpRule { inner }))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> PyResult<String> {
        let family = &self.inner;
        let mut metadata = vec![
            ("Loops", family.loop_count().to_string()),
            ("External momenta", family.external_count().to_string()),
            ("Lines", family.line_count().to_string()),
            (
                "Dimension",
                inline_math(&symbol_latex(family.dimension().name())),
            ),
        ];
        let external_count = family.external_count();
        if external_count > 0 {
            let gram = (0..external_count)
                .map(|first| {
                    (0..external_count)
                        .map(|second| {
                            family
                                .external_product(first, second)
                                .to_expr()
                                .map(|value| latex(&value))
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(symrs_error)?;
            metadata.push(("External Gram matrix", inline_math(&bmatrix(gram))));
        }
        let rows = family
            .denominators()
            .enumerate()
            .map(|(index, denominator)| {
                let kind = if family.is_scalar_product_line(index) {
                    "Numerator"
                } else {
                    "Propagator"
                };
                Ok(vec![
                    inline_math(&format!("D_{{{}}}", index + 1)),
                    kind.into(),
                    inline_math(&denominator_latex(denominator)?),
                ])
            })
            .collect::<PyResult<Vec<_>>>()?;
        let card = html::card("IntegralFamily", "Integration by parts", &metadata);
        let table = html::table(&["Line", "Kind", "Definition"], &rows);
        Ok(format!("{card}{table}"))
    }

    fn __repr__(&self) -> String {
        format!(
            "IntegralFamily(loops={}, lines={})",
            self.inner.loop_count(),
            self.inner.line_count()
        )
    }
}

fn denominator_latex(denominator: Denominator<'_>) -> PyResult<String> {
    match denominator {
        Denominator::Quadratic {
            loops,
            externals,
            mass_squared,
        } => {
            let momentum = momentum_latex(loops, externals)?;
            let mass = mass_squared.to_expr().map_err(symrs_error)?;
            if mass.is_zero() {
                Ok(momentum)
            } else if mass.as_symbol().is_some()
                || mass.as_rational().is_some_and(Signed::is_positive)
            {
                Ok(format!("{momentum} - {}", latex(&mass)))
            } else {
                Ok(format!(r"{momentum} - \left({}\right)", latex(&mass)))
            }
        }
        Denominator::ScalarProduct(ScalarProduct::LoopLoop { first, second }) => Ok(format!(
            r"\ell_{{{}}} \cdot \ell_{{{}}}",
            first + 1,
            second + 1
        )),
        Denominator::ScalarProduct(ScalarProduct::LoopExternal {
            loop_index,
            external_index,
        }) => Ok(format!(
            r"\ell_{{{}}} \cdot p_{{{}}}",
            loop_index + 1,
            external_index + 1
        )),
    }
}

fn momentum_latex(loops: &[RationalFunction], externals: &[RationalFunction]) -> PyResult<String> {
    let mut body = String::new();
    for (basis, coefficients) in [(r"\ell", loops), ("p", externals)] {
        for (index, coefficient) in coefficients.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let value = coefficient.to_expr().map_err(symrs_error)?;
            let negative = value.as_rational().is_some_and(Signed::is_negative);
            body.push_str(match (body.is_empty(), negative) {
                (true, false) => "",
                (true, true) => "-",
                (false, false) => " + ",
                (false, true) => " - ",
            });
            let magnitude = if negative { -value } else { value };
            if let Some(rational) = magnitude.as_rational() {
                if !rational.is_one() {
                    body.push_str(&latex(&magnitude));
                    body.push_str(r"\,");
                }
            } else {
                body.push_str(&format!(r"\left({}\right)\,", latex(&magnitude)));
            }
            body.push_str(&format!("{basis}_{{{}}}", index + 1));
        }
    }
    if body.is_empty() {
        Ok("0".into())
    } else {
        Ok(format!(r"\left({body}\right)^{{2}}"))
    }
}

/// Laporta output with verification strength and provenance for cache insertion.
#[pyclass(frozen, name = "IbpReductionResult", module = "symrs.hep")]
struct PyIbpReductionResult {
    family: IntegralFamily,
    specialization: BTreeMap<Symbol, RationalFunction>,
    inner: ReductionResult,
}

#[pymethods]
impl PyIbpReductionResult {
    /// Whether verification used an exact proof or independent finite-field probes.
    #[getter]
    fn certification_kind(&self) -> &'static str {
        match self.inner.stats.certification {
            CertificationKind::Exact => "exact",
            CertificationKind::ModularProbes { .. } => "modular_probes",
        }
    }

    /// True only when the reduction is certified exactly.
    #[getter]
    fn is_exact_certified(&self) -> bool {
        self.inner.stats.certification == CertificationKind::Exact
    }

    /// Number of independent verification probes, or None for an exact proof.
    #[getter]
    fn verification_probes(&self) -> Option<usize> {
        match self.inner.stats.certification {
            CertificationKind::Exact => None,
            CertificationKind::ModularProbes { probes } => Some(probes),
        }
    }

    /// Target expansions in master integrals. Check `is_exact_certified` for proof status.
    #[getter]
    fn solutions(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        Ok(solutions_output(py, &self.inner.solutions)?.unbind())
    }

    /// The ordered master integral indices used by the solve.
    #[getter]
    fn masters(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        master_output(py, &self.inner.masters)
    }
}

/// An IBP identity in symbolic indices, specified by its family and operator.
#[pyclass(frozen, name = "SymbolicIbpTemplate", module = "symrs.hep")]
struct PySymbolicIbpTemplate {
    inner: SymbolicIbpTemplate,
}

#[pymethods]
impl PySymbolicIbpTemplate {
    /// Exact index symbols in family line order.
    #[getter]
    fn index_symbols(&self) -> Vec<PyExpr> {
        self.inner
            .index_symbols()
            .iter()
            .map(|symbol| PyExpr::from_expr(Expr::symbol(symbol.name())))
            .collect()
    }

    /// Terms of the identity as {shift_tuple: exact_coefficient}.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let terms = self
            .inner
            .terms()
            .iter()
            .map(|(shift, coefficient)| (shift.as_slice(), coefficient));
        Ok(coefficients_output(py, terms)?.unbind())
    }

    /// Substitutes the seed powers, merges symmetry images, and drops scaleless sectors.
    fn specialize(&self, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
        let id = integral_index(self.inner.family(), seed)?;
        let py = seed.py();
        let relation = py
            .detach(|| self.inner.specialize(&id))
            .map_err(symrs_error)?;
        Ok(relation_output(py, &relation)?.unbind())
    }
}

/// A reusable, family-bound recurrence for concrete integral powers.
#[pyclass(frozen, name = "SymbolicIbpRule", module = "symrs.hep")]
struct PySymbolicIbpRule {
    inner: SymbolicIbpRule,
}

#[pymethods]
impl PySymbolicIbpRule {
    /// The recurrence domain as inclusive (lower, upper) pairs in family line order.
    #[getter]
    fn pattern(&self) -> Vec<(i32, i32)> {
        self.inner
            .pattern()
            .ranges()
            .iter()
            .map(|range| (*range.start(), *range.end()))
            .collect()
    }

    /// Applies this rule, or returns None if it cannot lower the target.
    fn apply(
        &self,
        family: &PyIntegralFamily,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let id = integral_index(&family.inner, target)?;
        let py = target.py();
        py.detach(|| self.inner.apply(&family.inner, &id))
            .map_err(symrs_error)?
            .map(|relation| relation_output(py, &relation).map(Bound::unbind))
            .transpose()
    }
}

fn integral_index(family: &IntegralFamily, powers: &Bound<'_, PyAny>) -> PyResult<IntegralId> {
    family.integral(&integral_id(powers)?).map_err(symrs_error)
}

fn integral_indices(
    family: &IntegralFamily,
    targets: &Bound<'_, PyAny>,
) -> PyResult<Vec<IntegralId>> {
    targets
        .try_iter()?
        .map(|target| integral_index(family, &target?))
        .collect()
}

fn specialization_values(
    specialization: Option<&Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<Symbol, RationalFunction>> {
    let Some(specialization) = specialization else {
        return Ok(BTreeMap::new());
    };
    specialization
        .cast::<PyDict>()
        .map_err(|_| symrs_error("specialization must be a dict of symbol values"))?
        .iter()
        .map(|(key, value)| {
            Ok((
                Symbol::new(key.extract::<String>()?),
                rational_function(&value)?,
            ))
        })
        .collect()
}

fn reduction_options(
    bounds: (u32, u32),
    modular: bool,
    specialization: Option<&Bound<'_, PyAny>>,
    prime_count: usize,
) -> PyResult<CacheReductionOptions> {
    Ok(CacheReductionOptions {
        bounds: SeedBounds::new(bounds.0, bounds.1),
        specialization: specialization_values(specialization)?,
        method: if modular {
            ReductionMethod::Modular
        } else {
            ReductionMethod::Direct
        },
        prime_count,
    })
}

fn solutions_output<'py>(
    py: Python<'py>,
    solutions: &BTreeMap<IntegralId, IbpRelation>,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    for (target, expansion) in solutions {
        let key = PyTuple::new(py, target.powers().iter().copied())?;
        output.set_item(key, relation_output(py, expansion)?)?;
    }
    Ok(output)
}

fn relation_output<'py>(py: Python<'py>, relation: &IbpRelation) -> PyResult<Bound<'py, PyDict>> {
    coefficients_output(
        py,
        relation
            .iter()
            .map(|(id, coefficient)| (id.powers(), coefficient)),
    )
}

fn coefficients_output<'py, 'a>(
    py: Python<'py>,
    terms: impl IntoIterator<Item = (&'a [i32], &'a RationalFunction)>,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    for (powers, coefficient) in terms {
        let key = PyTuple::new(py, powers.iter().copied())?;
        let coefficient = PyExpr::from_expr(coefficient.to_expr().map_err(symrs_error)?);
        output.set_item(key, coefficient)?;
    }
    Ok(output)
}

fn master_output(py: Python<'_>, masters: &[IntegralId]) -> PyResult<Vec<Py<PyAny>>> {
    masters
        .iter()
        .map(|id| {
            Ok(PyTuple::new(py, id.powers().iter().copied())?
                .into_any()
                .unbind())
        })
        .collect()
}
