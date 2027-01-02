//! Exact fusion rules, associators, and coherence certificates.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_condmat::topological_order::{TopologicalOrderError, fusion as native};

use super::{TopologicalOrderLimits, check_badge, expr_rows};
use crate::coerce::{Rows, Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{escape_latex_text, inline_math, latex};
use crate::display::html::{Tone, badge, card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FusionRing>()?;
    module.add_class::<FusionCategory>()?;
    module.add_class::<PentagonReport>()?;
    module.add_class::<UnitarityReport>()?;
    module.add_class::<GaugeEquivalenceResult>()?;
    module.add_function(wrap_pyfunction!(solve_pentagon, module)?)?;
    module.add_function(wrap_pyfunction!(zn_fusion_ring, module)?)?;
    module.add_function(wrap_pyfunction!(zn_category, module)?)?;
    module.add_function(wrap_pyfunction!(zn_twisted_category, module)?)?;
    module.add_function(wrap_pyfunction!(toric_code_category, module)?)?;
    module.add_function(wrap_pyfunction!(double_semion_category, module)?)?;
    module.add_function(wrap_pyfunction!(fibonacci_ring, module)?)?;
    module.add_function(wrap_pyfunction!(fibonacci_category, module)?)?;
    module.add_function(wrap_pyfunction!(ising_ring, module)?)?;
    module.add_function(wrap_pyfunction!(ising_category, module)?)?;
    module.add_function(wrap_pyfunction!(su2_k_ring, module)?)?;
    module.add_function(wrap_pyfunction!(su2_k_category, module)?)?;
    module.add_function(wrap_pyfunction!(vec_s3_category, module)?)?;
    module.add_function(wrap_pyfunction!(rep_s3_ring, module)?)?;
    module.add_function(wrap_pyfunction!(rep_s3_category, module)?)
}

/// An associative fusion ring with tensor unit at index zero.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct FusionRing(native::FusionRing);

#[pymethods]
impl FusionRing {
    /// Validate the tensor `rules[a][b][c] = N_ab^c` and the dual involution.
    #[new]
    #[pyo3(signature = (labels, duals, rules, limits=None))]
    fn new(
        py: Python<'_>,
        labels: Vec<String>,
        duals: Vec<usize>,
        rules: Vec<Vec<Vec<usize>>>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::FusionRing::with_limits(
                labels,
                duals,
                rules,
                TopologicalOrderLimits::native(limits),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.0.labels().to_vec()
    }

    #[getter]
    fn duals(&self) -> Vec<usize> {
        (0..self.0.rank()).map(|a| self.0.dual(a)).collect()
    }

    #[getter]
    fn vacuum(&self) -> usize {
        self.0.vacuum()
    }

    fn dual(&self, a: usize) -> PyResult<usize> {
        self.check_indices([a])?;
        Ok(self.0.dual(a))
    }

    fn label(&self, a: usize) -> PyResult<&str> {
        self.check_indices([a])?;
        Ok(self.0.label(a))
    }

    fn index_of(&self, label: &str) -> Option<usize> {
        self.0.index_of(label)
    }

    fn is_self_dual(&self, a: usize) -> PyResult<bool> {
        self.check_indices([a])?;
        Ok(self.0.is_self_dual(a))
    }

    fn is_commutative(&self) -> bool {
        self.0.is_commutative()
    }

    fn is_multiplicity_free(&self) -> bool {
        self.0.is_multiplicity_free()
    }

    fn is_pointed(&self) -> bool {
        self.0.is_pointed()
    }

    fn is_abelian(&self) -> bool {
        self.0.is_abelian()
    }

    fn n(&self, a: usize, b: usize, c: usize) -> PyResult<usize> {
        self.check_indices([a, b, c])?;
        Ok(self.0.n(a, b, c))
    }

    fn fuse(&self, a: usize, b: usize) -> PyResult<Vec<(usize, usize)>> {
        self.check_indices([a, b])?;
        Ok(self.0.fuse(a, b))
    }

    fn fusion_matrix(&self, a: usize) -> PyResult<Vec<Vec<usize>>> {
        self.check_indices([a])?;
        Ok(self.0.fusion_matrix(a))
    }

    fn admissible_triples(&self) -> Vec<(usize, usize, usize)> {
        self.0.admissible_triples()
    }

    fn quantum_dimensions(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.quantum_dimensions())
            .map(wrap_exprs)
            .map_err(symrs_error)
    }

    fn total_quantum_dimension_squared(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.total_quantum_dimension_squared())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn total_quantum_dimension(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.total_quantum_dimension())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn topological_entanglement_entropy(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.topological_entanglement_entropy())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        let dimensions = py
            .detach(|| self.0.quantum_dimensions())
            .map_err(symrs_error)?;
        let terms = self
            .0
            .labels()
            .iter()
            .zip(&dimensions)
            .map(|(label, dimension)| {
                format!(
                    r"d_{{\text{{{}}}}} = {}",
                    escape_latex_text(label),
                    latex(dimension)
                )
            })
            .collect::<Vec<_>>();
        Ok(inline_math(&terms.join(r", \quad ")))
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let dimensions = py
            .detach(|| self.0.quantum_dimensions())
            .map_err(symrs_error)?;
        let object_rows = self
            .0
            .labels()
            .iter()
            .zip(&dimensions)
            .map(|(label, dimension)| vec![label.clone(), inline_math(&latex(dimension))])
            .collect::<Vec<_>>();
        let fusion_rows = self.fusion_table();
        let headings = std::iter::once("⊗")
            .chain(self.0.labels().iter().map(String::as_str))
            .collect::<Vec<_>>();
        Ok(card(
            "Fusion ring",
            "Quantum dimensions and fusion table",
            &[("Rank", self.0.rank().to_string())],
        ) + &table(&["Simple object", "Quantum dimension"], &object_rows)
            + &table(&headings, &fusion_rows))
    }
}

impl FusionRing {
    fn check_indices(&self, indices: impl IntoIterator<Item = usize>) -> PyResult<()> {
        let rank = self.0.rank();
        if let Some(index) = indices.into_iter().find(|&index| index >= rank) {
            return Err(symrs_error(TopologicalOrderError::InvalidObjectIndex {
                index,
                rank,
            }));
        }
        Ok(())
    }

    fn fusion_table(&self) -> Vec<Vec<String>> {
        (0..self.0.rank())
            .map(|a| {
                std::iter::once(self.0.label(a).to_owned())
                    .chain((0..self.0.rank()).map(|b| {
                        self.0
                            .fuse(a, b)
                            .into_iter()
                            .map(|(c, n)| {
                                let label = self.0.label(c);
                                if n == 1 {
                                    label.to_owned()
                                } else {
                                    format!("{n} {label}")
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(" + ")
                    }))
                    .collect()
            })
            .collect()
    }
}

impl From<native::FusionRing> for FusionRing {
    fn from(ring: native::FusionRing) -> Self {
        Self(ring)
    }
}

/// A multiplicity-free fusion ring with an exact associator.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct FusionCategory(native::FusionCategory);

impl AsRef<native::FusionCategory> for FusionCategory {
    fn as_ref(&self) -> &native::FusionCategory {
        &self.0
    }
}

impl From<native::FusionCategory> for FusionCategory {
    fn from(category: native::FusionCategory) -> Self {
        Self(category)
    }
}

// Python names the bracketings explicitly instead of exposing a separate block class.
type FBlock = (Vec<usize>, Vec<usize>, Rows);
type FIndex = (usize, usize, usize, usize, usize, usize);
type Vertex = (usize, usize, usize);

#[pymethods]
impl FusionCategory {
    /// The six indices are `(a, b, c, d, left_channel, right_channel)`.
    #[new]
    #[pyo3(signature = (ring, f_symbols, verify=false))]
    fn new(
        py: Python<'_>,
        ring: &FusionRing,
        f_symbols: BTreeMap<FIndex, Scalar>,
        verify: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let symbols = f_symbols
                .into_iter()
                .map(|((a, b, c, d, e, f), Scalar(value))| {
                    (native::FSymbolKey { a, b, c, d, e, f }, value)
                })
                .collect();
            let ring = ring.0.clone();
            if verify {
                native::FusionCategory::new_verified(ring, symbols)
            } else {
                native::FusionCategory::new(ring, symbols)
            }
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn ring(&self) -> FusionRing {
        self.0.ring().clone().into()
    }

    /// Return zero for inadmissible channels.
    fn f_symbol(&self, a: usize, b: usize, c: usize, d: usize, e: usize, f: usize) -> PyExpr {
        PyExpr::from_expr(self.0.f_symbol(a, b, c, d, e, f))
    }

    /// Return `(left_channels, right_channels, entries)` for one associator block.
    fn f_matrix(&self, a: usize, b: usize, c: usize, d: usize) -> PyResult<FBlock> {
        let block = self.0.f_matrix(a, b, c, d).map_err(symrs_error)?;
        Ok((
            block.left_channels().to_vec(),
            block.right_channels().to_vec(),
            expr_rows(block.entries()),
        ))
    }

    fn verify_pentagon(&self, py: Python<'_>) -> PyResult<PentagonReport> {
        py.detach(|| self.0.verify_pentagon())
            .map(PentagonReport)
            .map_err(symrs_error)
    }

    fn verify_triangle(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_triangle()).map_err(symrs_error)
    }

    fn verify_unitarity(&self, py: Python<'_>) -> PyResult<UnitarityReport> {
        py.detach(|| self.0.verify_unitarity())
            .map(UnitarityReport)
            .map_err(symrs_error)
    }

    fn frobenius_schur_indicator(&self, py: Python<'_>, a: usize) -> PyResult<PyExpr> {
        py.detach(|| self.0.frobenius_schur_indicator(a))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn apply_gauge(&self, py: Python<'_>, gauge_dict: BTreeMap<Vertex, Scalar>) -> PyResult<Self> {
        py.detach(|| {
            let gauge = gauge_dict
                .into_iter()
                .map(|(vertex, Scalar(value))| (vertex, value))
                .collect();
            self.0.apply_gauge(&gauge)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    fn check_gauge_equivalence(
        &self,
        py: Python<'_>,
        other: &Self,
    ) -> PyResult<GaugeEquivalenceResult> {
        py.detach(|| self.0.check_gauge_equivalence(&other.0))
            .map(GaugeEquivalenceResult)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let ring = self.0.ring();
        let (dimension_squared, indicators) = py
            .detach(|| {
                let dimension_squared = ring.total_quantum_dimension_squared()?;
                let indicators = (0..ring.rank())
                    .map(|a| self.0.frobenius_schur_indicator(a))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok::<_, TopologicalOrderError>((dimension_squared, indicators))
            })
            .map_err(symrs_error)?;
        let rows = ring
            .labels()
            .iter()
            .zip(&indicators)
            .map(|(label, value)| vec![label.clone(), inline_math(&latex(value))])
            .collect::<Vec<_>>();
        Ok(card(
            "Fusion category",
            "Exact associator",
            &[
                ("Rank", ring.rank().to_string()),
                (
                    "Total quantum dimension squared",
                    inline_math(&latex(&dimension_squared)),
                ),
            ],
        ) + &table(&["Simple object", "Frobenius–Schur indicator"], &rows))
    }
}

/// An exact pentagon certificate and its nonzero residuals.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct PentagonReport(native::PentagonReport);

type PentagonIndices = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
);

#[pymethods]
impl PentagonReport {
    #[getter]
    fn checked_count(&self) -> usize {
        self.0.checked_count()
    }

    fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    #[getter]
    fn residuals(&self) -> Vec<(PentagonIndices, PyExpr)> {
        self.0
            .residuals()
            .iter()
            .map(|residual| {
                let [a, b, c, d, e, f, g, h, i] = residual.indices();
                (
                    (a, b, c, d, e, f, g, h, i),
                    PyExpr::from_expr(residual.residual().clone()),
                )
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let rows = self
            .0
            .residuals()
            .iter()
            .map(|residual| {
                vec![
                    format!("{:?}", residual.indices()),
                    inline_math(&latex(residual.residual())),
                ]
            })
            .collect::<Vec<_>>();
        card(
            "Pentagon certificate",
            "Associator coherence",
            &[("Equations checked", self.0.checked_count().to_string())],
        ) + &check_badge("Pentagon", self.0.is_valid())
            + &table(&["Indices", "Residual"], &rows)
    }
}

/// Block-by-block unitarity certificate for the associator.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct UnitarityReport(native::UnitarityReport);

type UnitarityEntry = ((usize, usize, usize, usize), (usize, usize), PyExpr);

#[pymethods]
impl UnitarityReport {
    #[getter]
    fn blocks_checked(&self) -> usize {
        self.0.blocks_checked()
    }

    fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    #[getter]
    fn residuals(&self) -> Vec<UnitarityEntry> {
        self.0
            .residuals()
            .iter()
            .map(|residual| {
                let [a, b, c, d] = residual.block();
                let [left, right] = residual.columns();
                (
                    (a, b, c, d),
                    (left, right),
                    PyExpr::from_expr(residual.residual().clone()),
                )
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let rows = self
            .0
            .residuals()
            .iter()
            .map(|residual| {
                vec![
                    format!("{:?}", residual.block()),
                    format!("{:?}", residual.columns()),
                    inline_math(&latex(residual.residual())),
                ]
            })
            .collect::<Vec<_>>();
        card(
            "Unitarity certificate",
            "Associator blocks",
            &[("Blocks checked", self.0.blocks_checked().to_string())],
        ) + &check_badge("Unitarity", self.0.is_valid())
            + &table(&["Block", "Columns", "Residual"], &rows)
    }
}

/// An exact gauge witness, a proven obstruction, or an undecided result.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct GaugeEquivalenceResult(native::GaugeEquivalenceResult);

#[pymethods]
impl GaugeEquivalenceResult {
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0 {
            native::GaugeEquivalenceResult::Equivalent(_) => "equivalent",
            native::GaugeEquivalenceResult::Inequivalent(_) => "inequivalent",
            native::GaugeEquivalenceResult::Undetermined(_) => "undetermined",
        }
    }

    #[getter]
    fn reason(&self) -> Option<&str> {
        match &self.0 {
            native::GaugeEquivalenceResult::Equivalent(_) => None,
            native::GaugeEquivalenceResult::Inequivalent(reason)
            | native::GaugeEquivalenceResult::Undetermined(reason) => Some(reason),
        }
    }

    #[getter]
    fn gauge_factors(&self) -> Option<BTreeMap<Vertex, PyExpr>> {
        self.0.gauge_factors().map(|factors| {
            factors
                .iter()
                .map(|(&vertex, factor)| (vertex, PyExpr::from_expr(factor.clone())))
                .collect()
        })
    }

    fn is_equivalent(&self) -> bool {
        self.0.is_equivalent()
    }

    fn _repr_html_(&self) -> String {
        let tone = if self.0.is_equivalent() {
            Tone::Success
        } else {
            Tone::Caution
        };
        let header = card(
            "Gauge equivalence",
            "Normalized change of trivalent basis",
            &[],
        ) + &badge(self.status(), tone);
        match &self.0 {
            native::GaugeEquivalenceResult::Equivalent(factors) => {
                let rows = factors
                    .iter()
                    .map(|(vertex, factor)| {
                        vec![format!("{vertex:?}"), inline_math(&latex(factor))]
                    })
                    .collect::<Vec<_>>();
                header + &table(&["Vertex", "Gauge factor"], &rows)
            }
            native::GaugeEquivalenceResult::Inequivalent(reason)
            | native::GaugeEquivalenceResult::Undetermined(reason) => {
                header + &table(&["Reason"], &[vec![reason.clone()]])
            }
        }
    }
}

/// Solve the pentagon equations, returning gauge representatives.
#[pyfunction]
#[pyo3(signature = (ring, include_nonunitary=false, limits=None))]
fn solve_pentagon(
    py: Python<'_>,
    ring: &FusionRing,
    include_nonunitary: bool,
    limits: Option<&TopologicalOrderLimits>,
) -> PyResult<Vec<FusionCategory>> {
    let options = native::PentagonSolveOptions::default()
        .with_limits(TopologicalOrderLimits::native(limits))
        .with_include_nonunitary(include_nonunitary);
    py.detach(|| native::solve_pentagon_with_options(&ring.0, options))
        .map(|categories| categories.into_iter().map(FusionCategory::from).collect())
        .map_err(symrs_error)
}

#[pyfunction]
fn zn_fusion_ring(py: Python<'_>, n: usize) -> PyResult<FusionRing> {
    py.detach(|| native::zn_fusion_ring(n))
        .map(FusionRing)
        .map_err(symrs_error)
}

#[pyfunction]
fn zn_category(py: Python<'_>, n: usize) -> PyResult<FusionCategory> {
    py.detach(|| native::zn_category(n))
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn zn_twisted_category(py: Python<'_>, n: usize, omega_p: usize) -> PyResult<FusionCategory> {
    py.detach(|| native::zn_twisted_category(n, omega_p))
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn toric_code_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::toric_code_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn double_semion_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::double_semion_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn fibonacci_ring(py: Python<'_>) -> PyResult<FusionRing> {
    py.detach(native::fibonacci_ring)
        .map(FusionRing)
        .map_err(symrs_error)
}

#[pyfunction]
fn fibonacci_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::fibonacci_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn ising_ring(py: Python<'_>) -> PyResult<FusionRing> {
    py.detach(native::ising_ring)
        .map(FusionRing)
        .map_err(symrs_error)
}

#[pyfunction]
fn ising_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::ising_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn su2_k_ring(py: Python<'_>, k: usize) -> PyResult<FusionRing> {
    py.detach(|| native::su2_k_ring(k))
        .map(FusionRing)
        .map_err(symrs_error)
}

#[pyfunction]
fn su2_k_category(py: Python<'_>, k: usize) -> PyResult<FusionCategory> {
    py.detach(|| native::su2_k_category(k))
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn vec_s3_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::vec_s3_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}

#[pyfunction]
fn rep_s3_ring(py: Python<'_>) -> PyResult<FusionRing> {
    py.detach(native::rep_s3_ring)
        .map(FusionRing)
        .map_err(symrs_error)
}

#[pyfunction]
fn rep_s3_category(py: Python<'_>) -> PyResult<FusionCategory> {
    py.detach(native::rep_s3_category)
        .map(FusionCategory)
        .map_err(symrs_error)
}
