//! Exact braidings, ribbon twists, and modular tensor categories.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_condmat::topological_order::TopologicalOrderError;
use symrs_condmat::topological_order::braiding::{self as native, RSymbolKey};
use symrs_condmat::topological_order::fusion::FusionCategory as NativeFusionCategory;

use super::fusion::{FusionCategory, FusionRing};
use super::{
    TopologicalOrderLimits, check_badge, expr_rows, limits as native_limits, modular_latex,
};
use crate::coerce::{Rows, Scalar, fraction, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html::{card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BraidedCategory>()?;
    module.add_class::<HexagonReport>()?;
    module.add_class::<ModularData>()?;
    module.add_function(wrap_pyfunction!(semion_category, module)?)?;
    module.add_function(wrap_pyfunction!(antisemion_category, module)?)?;
    module.add_function(wrap_pyfunction!(toric_code_mtc, module)?)?;
    module.add_function(wrap_pyfunction!(double_semion_mtc, module)?)?;
    module.add_function(wrap_pyfunction!(fibonacci_mtc, module)?)?;
    module.add_function(wrap_pyfunction!(ising_mtc, module)?)?;
    module.add_function(wrap_pyfunction!(su2_k_mtc, module)?)?;
    module.add_function(wrap_pyfunction!(zn_modular_category, module)?)?;
    module.add_function(wrap_pyfunction!(svec_category, module)?)?;
    module.add_function(wrap_pyfunction!(deligne_product, module)?)?;
    module.add_function(wrap_pyfunction!(solve_hexagon, module)?)
}

/// A commutative multiplicity-free fusion category with normalized exact R-symbols.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct BraidedCategory(native::BraidedCategory);

#[pymethods]
impl BraidedCategory {
    /// Validate exact R-symbols; `verify` also certifies the pentagon and both hexagons.
    #[new]
    #[pyo3(signature = (fusion_category, r_symbols, verify=false))]
    fn new(
        py: Python<'_>,
        fusion_category: &FusionCategory,
        r_symbols: BTreeMap<(usize, usize, usize), Scalar>,
        verify: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let fusion = AsRef::<NativeFusionCategory>::as_ref(fusion_category).clone();
            let symbols = r_symbols
                .into_iter()
                .map(|((a, b, c), Scalar(value))| (RSymbolKey { a, b, c }, value))
                .collect();
            if verify {
                native::BraidedCategory::new_verified(fusion, symbols)
            } else {
                native::BraidedCategory::new(fusion, symbols)
            }
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Associator and fusion rules underlying this braiding.
    #[getter]
    fn fusion_category(&self) -> FusionCategory {
        self.0.fusion_category().clone().into()
    }

    /// Ring of simple-object isomorphism classes.
    #[getter]
    fn ring(&self) -> FusionRing {
        self.0.ring().clone().into()
    }

    /// The coefficient of `a` over `b`, or zero for an inadmissible channel.
    fn r_symbol(&self, a: usize, b: usize, c: usize) -> PyExpr {
        PyExpr::from_expr(self.0.r_symbol(a, b, c))
    }

    /// The monodromy eigenvalue `R_c^{ab} R_c^{ba}`.
    fn double_braid(&self, a: usize, b: usize, c: usize) -> PyExpr {
        PyExpr::from_expr(self.0.double_braid(a, b, c))
    }

    /// Ribbon twists in object order.
    fn topological_twists(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.topological_twists())
            .map(wrap_exprs)
            .map_err(symrs_error)
    }

    /// The twist of one simple object; rejects an out-of-range index.
    fn topological_twist(&self, py: Python<'_>, a: usize) -> PyResult<PyExpr> {
        py.detach(|| self.0.topological_twist(a))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Certifies both hexagons over every admissible channel.
    fn verify_hexagon(&self, py: Python<'_>) -> PyResult<HexagonReport> {
        py.detach(|| self.0.verify_hexagon())
            .map(HexagonReport)
            .map_err(symrs_error)
    }

    /// Certifies unit, duality, and ribbon-balancing equations.
    fn verify_balancing(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_balancing()).map_err(symrs_error)
    }

    /// Certifies unitary associators and braiding coefficients.
    fn verify_unitarity(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_unitarity()).map_err(symrs_error)
    }

    /// Exact normalized Hopf links, twists, and Gauss sums.
    fn modular_data(&self, py: Python<'_>) -> PyResult<ModularData> {
        py.detach(|| self.0.modular_data())
            .map(ModularData)
            .map_err(symrs_error)
    }

    /// Whether the vacuum is the only transparent simple object.
    fn is_modular(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_modular()).map_err(symrs_error)
    }

    /// Whether every simple object is transparent.
    fn is_symmetric(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_symmetric()).map_err(symrs_error)
    }

    /// Indices of the transparent simple objects.
    fn mueger_center(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        py.detach(|| self.0.mueger_center()).map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| braided_html(&self.0)).map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!("BraidedCategory(rank={})", self.0.ring().rank())
    }
}

type HexagonIndices = (usize, usize, usize, usize, usize, usize);

/// Exact coherence certificate for both braiding hexagons.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct HexagonReport(native::HexagonReport);

#[pymethods]
impl HexagonReport {
    #[getter]
    fn checked_count(&self) -> usize {
        self.0.checked_count()
    }

    fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    #[getter]
    fn residuals(&self) -> Vec<(&'static str, HexagonIndices, PyExpr)> {
        self.0
            .residuals()
            .iter()
            .map(|residual| {
                let [a, b, c, d, e, g] = residual.indices();
                (
                    hexagon_kind(residual.kind()),
                    (a, b, c, d, e, g),
                    PyExpr::from_expr(residual.residual().clone()),
                )
            })
            .collect()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| hexagon_html(&self.0))
    }

    fn __repr__(&self) -> String {
        format!(
            "HexagonReport(checked={}, residuals={})",
            self.0.checked_count(),
            self.0.residuals().len()
        )
    }
}

/// Exact ribbon data, including the possibly singular normalized Hopf-link matrix.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct ModularData(native::ModularData);

#[pymethods]
impl ModularData {
    #[getter]
    fn s_matrix(&self) -> Rows {
        expr_rows(self.0.s_matrix())
    }

    #[getter]
    fn t_diagonal(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.t_diagonal().iter().cloned())
    }

    #[getter]
    fn gauss_sum_plus(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gauss_sum_plus().clone())
    }

    #[getter]
    fn gauss_sum_minus(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gauss_sum_minus().clone())
    }

    #[getter]
    fn chiral_central_charge_mod_8(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match self.0.chiral_central_charge_mod_8() {
            Some(value) => Ok(Some(fraction(py, &value)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn total_quantum_dimension(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total_quantum_dimension().clone())
    }

    #[getter]
    fn topological_entanglement_entropy(&self) -> PyExpr {
        PyExpr::from_expr(self.0.topological_entanglement_entropy().clone())
    }

    fn verify_s_unitarity(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_s_unitarity())
    }

    fn verify_s_symmetry(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_s_symmetry())
    }

    fn verify_s_squared_is_charge_conjugation(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_s_squared_is_charge_conjugation())
    }

    fn verify_verlinde(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_verlinde())
    }

    fn verify_modular_st_relation(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_modular_st_relation())
    }

    fn is_modular(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_modular())
    }

    fn ground_state_degeneracy_torus(&self) -> usize {
        self.0.ground_state_degeneracy_torus()
    }

    fn ground_state_degeneracy(&self, py: Python<'_>, genus: u32) -> PyResult<PyExpr> {
        py.detach(|| self.0.ground_state_degeneracy(genus))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| modular_latex(self.0.s_matrix(), self.0.t_diagonal()))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| modular_html(&self.0))
    }

    fn __repr__(&self) -> String {
        format!("ModularData(rank={})", self.0.s_matrix().len())
    }
}

/// The semion modular category.
#[pyfunction]
fn semion_category(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::semion_category)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The opposite semion modular category.
#[pyfunction]
fn antisemion_category(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::antisemion_category)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The toric-code modular category.
#[pyfunction]
fn toric_code_mtc(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::toric_code_mtc)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The double-semion modular category.
#[pyfunction]
fn double_semion_mtc(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::double_semion_mtc)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The Fibonacci modular category.
#[pyfunction]
fn fibonacci_mtc(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::fibonacci_mtc)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The Ising modular category.
#[pyfunction]
fn ising_mtc(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::ising_mtc)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The positive-chirality `SU(2)_k` modular category.
#[pyfunction]
fn su2_k_mtc(py: Python<'_>, k: usize) -> PyResult<BraidedCategory> {
    py.detach(|| native::su2_k_mtc(k))
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The pointed modular category on cyclic labels `0..n-1`.
#[pyfunction]
fn zn_modular_category(py: Python<'_>, n: usize, p: usize) -> PyResult<BraidedCategory> {
    py.detach(|| native::zn_modular_category(n, p))
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// Super vector spaces; symmetric but not modular.
#[pyfunction]
fn svec_category(py: Python<'_>) -> PyResult<BraidedCategory> {
    py.detach(native::svec_category)
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// The Deligne product with componentwise fusion, associator, and braiding.
#[pyfunction]
fn deligne_product(
    py: Python<'_>,
    left: &BraidedCategory,
    right: &BraidedCategory,
) -> PyResult<BraidedCategory> {
    let left = left.0.clone();
    let right = right.0.clone();
    py.detach(move || native::deligne_product(&left, &right))
        .map(BraidedCategory)
        .map_err(symrs_error)
}

/// Enumerate every invertible braiding for a fixed exact associator.
#[pyfunction]
#[pyo3(signature = (category, limits=None))]
fn solve_hexagon(
    py: Python<'_>,
    category: &FusionCategory,
    limits: Option<&TopologicalOrderLimits>,
) -> PyResult<Vec<BraidedCategory>> {
    let options = native_limits(limits);
    let category = AsRef::<NativeFusionCategory>::as_ref(category).clone();
    py.detach(move || native::solve_hexagon(&category, options))
        .map(|solutions| solutions.into_iter().map(BraidedCategory).collect())
        .map_err(symrs_error)
}

fn braided_html(category: &native::BraidedCategory) -> Result<String, TopologicalOrderError> {
    let ring = category.ring();
    let rank = ring.rank();
    let dimensions = ring.quantum_dimensions()?;
    let twists = category.topological_twists()?;
    let report = category.verify_hexagon()?;
    let balancing = category.verify_balancing()?;
    let unitarity = category.verify_unitarity()?;
    let mueger = category.mueger_center()?;
    let modular = mueger.as_slice() == [0];
    let symmetric = mueger.len() == rank;

    let mut html = card(
        "Braided category",
        "Exact R-symbols, ribbon twists, and coherence",
        &[
            ("Rank", rank.to_string()),
            ("Modular", yes_no(modular).to_owned()),
            ("Symmetric", yes_no(symmetric).to_owned()),
            (
                "Müger center",
                mueger
                    .iter()
                    .map(|&a| format!("{} ({})", a, ring.label(a)))
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
        ],
    );
    html.push_str(&format!(
        r#"<div class="symrs-checks">{}{}{}</div>"#,
        check_badge("Hexagon", report.is_valid()),
        check_badge("Balancing", balancing),
        check_badge("Unitarity", unitarity),
    ));
    let rows = (0..rank)
        .map(|a| {
            vec![
                a.to_string(),
                ring.label(a).to_owned(),
                ring.dual(a).to_string(),
                dimensions[a].to_string(),
                twists[a].to_string(),
            ]
        })
        .collect::<Vec<_>>();
    html.push_str(&table(
        &["Index", "Anyon", "Dual", "Quantum dimension", "Twist"],
        &rows,
    ));
    if modular {
        html.push_str(&modular_card(&category.modular_data()?));
    }
    Ok(html)
}

fn modular_card(data: &native::ModularData) -> String {
    let central_charge = data
        .chiral_central_charge_mod_8()
        .map_or_else(|| "not certified".to_owned(), |value| value.to_string());
    let summary = card(
        "Modular invariants",
        "Exact Hopf links, Gauss sums, and chiral central charge",
        &[
            (
                "Total quantum dimension",
                data.total_quantum_dimension().to_string(),
            ),
            (
                "Topological entanglement entropy",
                data.topological_entanglement_entropy().to_string(),
            ),
            (
                "Gauss sum (positive twist)",
                data.gauss_sum_plus().to_string(),
            ),
            (
                "Gauss sum (inverse twist)",
                data.gauss_sum_minus().to_string(),
            ),
            ("Chiral central charge c₋ mod 8", central_charge),
        ],
    );
    let checks = format!(
        r#"<div class="symrs-checks">{}{}{}{}{}{}</div>"#,
        check_badge("S unitarity", data.verify_s_unitarity()),
        check_badge("S symmetry", data.verify_s_symmetry()),
        check_badge("S² = C", data.verify_s_squared_is_charge_conjugation()),
        check_badge("Verlinde", data.verify_verlinde()),
        check_badge("(ST)³", data.verify_modular_st_relation()),
        check_badge("Modular", data.is_modular()),
    );
    summary + &checks
}

fn modular_html(data: &native::ModularData) -> String {
    let rows = data
        .t_diagonal()
        .iter()
        .enumerate()
        .map(|(a, twist)| vec![a.to_string(), twist.to_string()])
        .collect::<Vec<_>>();
    modular_card(data) + &table(&["Index", "Twist"], &rows)
}

fn hexagon_html(report: &native::HexagonReport) -> String {
    let summary = card(
        "Hexagon report",
        "Exact coherence residuals for both braiding hexagons",
        &[
            ("Equations checked", report.checked_count().to_string()),
            ("Residuals", report.residuals().len().to_string()),
        ],
    );
    let checks = format!(
        r#"<div class="symrs-checks">{}</div>"#,
        check_badge("Hexagon", report.is_valid()),
    );
    let residuals = report.residuals();
    if residuals.is_empty() {
        return summary + &checks;
    }
    let rows = residuals
        .iter()
        .map(|residual| {
            let [a, b, c, d, e, g] = residual.indices();
            vec![
                hexagon_kind(residual.kind()).to_owned(),
                format!("({a}, {b}, {c}, {d}, {e}, {g})"),
                residual.residual().to_string(),
            ]
        })
        .collect::<Vec<_>>();
    summary
        + &checks
        + &table(
            &["Hexagon", "Indices (a, b, c, d, e/f, g)", "Residual"],
            &rows,
        )
}

const fn hexagon_kind(kind: native::HexagonKind) -> &'static str {
    match kind {
        native::HexagonKind::First => "first",
        native::HexagonKind::Second => "second",
    }
}

const fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
