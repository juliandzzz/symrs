//! Exact Abelian Chern–Simons K-matrices and their discriminant modular data.

use num_bigint::BigInt;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_condmat::topological_order::k_matrix::{
    self as native, AbelianModularData as NativeAbelianModularData,
    DiscriminantGroup as NativeDiscriminantGroup, KMatrix as NativeKMatrix,
    LagrangianSubgroup as NativeLagrangianSubgroup,
};

use super::{TopologicalOrderLimits, check_badge, expr_rows, modular_latex};
use crate::coerce::{Rows, fraction, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KMatrix>()?;
    module.add_class::<DiscriminantGroup>()?;
    module.add_class::<AbelianModularData>()?;
    module.add_class::<LagrangianSubgroup>()?;
    module.add_function(wrap_pyfunction!(laughlin_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(toric_code_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(double_semion_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(zn_gauge_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(twisted_zn_gauge_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(jain_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(halperin_k_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(e8_k_matrix, module)?)
}

/// A nondegenerate symmetric integral K-matrix with optional charge and spin data.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct KMatrix(NativeKMatrix);

#[pymethods]
impl KMatrix {
    /// Build a K-matrix from a symmetric nonsingular integer matrix.
    ///
    /// 'charge_vector' sets the electric charge, 'spin_vector' overrides the
    /// diagonal parities, and 'limits' caps the matrix dimension. All entries
    /// are Python integers; floating-point values are rejected.
    #[new]
    #[pyo3(signature = (entries, charge_vector=None, spin_vector=None, limits=None))]
    fn new(
        py: Python<'_>,
        entries: Vec<Vec<BigInt>>,
        charge_vector: Option<Vec<BigInt>>,
        spin_vector: Option<Vec<BigInt>>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Self> {
        let native_limits = super::limits(limits);
        py.detach(move || {
            let matrix = NativeKMatrix::with_limits(entries, native_limits)?;
            let matrix = match charge_vector {
                Some(charge) => matrix.with_charge_vector(charge)?,
                None => matrix,
            };
            match spin_vector {
                Some(spin) => matrix.with_spin_vector(spin),
                None => Ok(matrix),
            }
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Number of lattice coordinates.
    #[getter]
    fn dim(&self) -> usize {
        self.0.dim()
    }

    /// K-matrix entries in row-major order.
    #[getter]
    fn entries(&self) -> Vec<Vec<BigInt>> {
        self.0.entries().to_vec()
    }

    /// Electric charge vector, or None when it was not supplied.
    #[getter]
    fn charge_vector(&self) -> Option<Vec<BigInt>> {
        self.0.charge_vector().map(|charge| charge.to_vec())
    }

    /// Spin vector in the current basis.
    #[getter]
    fn spin_vector(&self) -> Vec<BigInt> {
        self.0.spin_vector().to_vec()
    }

    /// Signed determinant of the K-matrix.
    #[getter]
    fn determinant(&self) -> BigInt {
        self.0.determinant().clone()
    }

    /// Chiral central charge, equal to the signature difference.
    #[getter]
    fn chiral_central_charge(&self) -> i64 {
        self.0.chiral_central_charge()
    }

    /// Ground-state degeneracy on a torus, equal to the discriminant order.
    fn ground_state_degeneracy_torus(&self) -> BigInt {
        self.0.ground_state_degeneracy_torus()
    }

    /// Ground-state degeneracy on a closed orientable surface of the given genus.
    fn ground_state_degeneracy(&self, genus: u32) -> BigInt {
        self.0.ground_state_degeneracy(genus)
    }

    /// Whether all local excitations have integral spin, i.e. K has even diagonal.
    fn is_bosonic(&self) -> bool {
        self.0.is_bosonic()
    }

    /// Whether an odd-spin local fermion occurs in the integral lattice.
    fn is_fermionic(&self) -> bool {
        self.0.is_fermionic()
    }

    /// Whether the lattice has no nontrivial discriminant cosets.
    fn is_unimodular(&self) -> bool {
        self.0.is_unimodular()
    }

    /// Exact rational inverse of the K-matrix, as fractions.Fraction rows.
    fn inverse(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.0
            .inverse()
            .iter()
            .map(|row| row.iter().map(|value| fraction(py, value)).collect())
            .collect()
    }

    /// Numbers of positive and negative directions and their difference.
    fn signature(&self) -> (usize, usize, i64) {
        self.0.signature()
    }

    /// Hall conductance in units of e²/h, if a charge vector was supplied.
    fn hall_conductance(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match self.0.hall_conductance() {
            Some(value) => Ok(Some(fraction(py, &value)?)),
            None => Ok(None),
        }
    }

    /// Electric charge of an integral representative, if a charge vector was supplied.
    fn anyon_charge(&self, py: Python<'_>, l: Vec<BigInt>) -> PyResult<Option<Py<PyAny>>> {
        match self.0.anyon_charge(&l).map_err(symrs_error)? {
            Some(value) => Ok(Some(fraction(py, &value)?)),
            None => Ok(None),
        }
    }

    /// ½ lᵀK⁻¹l modulo one, in [0, 1).
    fn topological_spin(&self, py: Python<'_>, l: Vec<BigInt>) -> PyResult<Py<PyAny>> {
        let spin = self.0.topological_spin(&l).map_err(symrs_error)?;
        fraction(py, &spin)
    }

    /// Unreduced ½ lᵀK⁻¹l.
    fn raw_self_statistics(&self, py: Python<'_>, l: Vec<BigInt>) -> PyResult<Py<PyAny>> {
        let spin = self.0.raw_self_statistics(&l).map_err(symrs_error)?;
        fraction(py, &spin)
    }

    /// Exchange phase of the given representative.
    fn exchange_phase(&self, l: Vec<BigInt>) -> PyResult<PyExpr> {
        self.0
            .exchange_phase(&l)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Mutual pairing l₁ᵀK⁻¹l₂ modulo one, in [0, 1).
    fn mutual_statistics(
        &self,
        py: Python<'_>,
        l1: Vec<BigInt>,
        l2: Vec<BigInt>,
    ) -> PyResult<Py<PyAny>> {
        let pairing = self.0.mutual_statistics(&l1, &l2).map_err(symrs_error)?;
        fraction(py, &pairing)
    }

    /// Mutual braiding phase of two discriminant classes.
    fn braiding_phase(&self, l1: Vec<BigInt>, l2: Vec<BigInt>) -> PyResult<PyExpr> {
        self.0
            .braiding_phase(&l1, &l2)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Topological entanglement entropy ½ ln(|det K|).
    fn topological_entanglement_entropy(&self) -> PyExpr {
        PyExpr::from_expr(self.0.topological_entanglement_entropy())
    }

    /// Block-diagonal direct sum, with charge data only if both factors supply it.
    fn stack(&self, other: &Self) -> PyResult<Self> {
        self.0.stack(&other.0).map(Self).map_err(symrs_error)
    }

    /// Apply K ↦ WᵀKW for a unimodular integral W and transform charge and spin.
    fn apply_gl_z_transform(&self, py: Python<'_>, w: Vec<Vec<BigInt>>) -> PyResult<Self> {
        py.detach(|| self.0.apply_gl_z_transform(&w))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Check the supplied unimodular congruence of the two matrices.
    fn verify_congruence(
        &self,
        py: Python<'_>,
        other: &Self,
        w: Vec<Vec<BigInt>>,
    ) -> PyResult<bool> {
        py.detach(|| self.0.verify_congruence(&other.0, &w))
            .map_err(symrs_error)
    }

    /// Compute the exact Smith decomposition of the discriminant group.
    fn discriminant_group(&self, py: Python<'_>) -> PyResult<DiscriminantGroup> {
        py.detach(|| self.0.discriminant_group())
            .map(DiscriminantGroup)
            .map_err(symrs_error)
    }

    /// Enumerate the exact modular data of an even K-matrix.
    #[pyo3(signature = (limits=None))]
    fn modular_data(
        &self,
        py: Python<'_>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<AbelianModularData> {
        let native_limits = super::limits(limits);
        py.detach(|| self.0.modular_data(native_limits))
            .map(AbelianModularData)
            .map_err(symrs_error)
    }

    /// Enumerate the Lagrangian subgroups of a bosonic K-matrix.
    #[pyo3(signature = (limits=None))]
    fn lagrangian_subgroups(
        &self,
        py: Python<'_>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Vec<LagrangianSubgroup>> {
        let native_limits = super::limits(limits);
        py.detach(|| self.0.lagrangian_subgroups(native_limits))
            .map(|subgroups| subgroups.into_iter().map(LagrangianSubgroup).collect())
            .map_err(symrs_error)
    }

    /// Whether the bosonic phase admits a fully gapped boundary to the vacuum.
    #[pyo3(signature = (limits=None))]
    fn is_gappable_boundary(
        &self,
        py: Python<'_>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<bool> {
        let native_limits = super::limits(limits);
        py.detach(|| self.0.is_gappable_boundary(native_limits))
            .map_err(symrs_error)
    }

    /// Compare necessary, not sufficient, invariants of stable equivalence.
    fn is_stably_equivalent_invariants(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        py.detach(|| self.0.is_stably_equivalent_invariants(&other.0))
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let matrix = bmatrix(
            self.0
                .entries()
                .iter()
                .map(|row| row.iter().map(ToString::to_string)),
        );
        let mut body = format!("K = {matrix}");
        if let Some(charge) = self.0.charge_vector() {
            let charge = bmatrix(charge.iter().map(|value| [value.to_string()]));
            body.push_str(&format!(r",\quad \mathfrak{{q}} = {charge}"));
        }
        let determinant = self.0.determinant();
        let chiral = self.0.chiral_central_charge();
        body.push_str(&format!(
            r",\quad \det K = {determinant},\quad c_- = {chiral}"
        ));
        inline_math(&body)
    }

    fn _repr_html_(&self) -> String {
        let n = self.0.dim();
        let (positive, negative, difference) = self.0.signature();
        let statistics = if self.0.is_bosonic() {
            "bosonic"
        } else {
            "fermionic"
        };
        let subtitle = format!("{n} × {n} exact integer matrix");
        let summary = card(
            "K-matrix Chern–Simons lattice",
            &subtitle,
            &[
                ("Determinant", self.0.determinant().to_string()),
                (
                    "Ground-state degeneracy",
                    self.0.ground_state_degeneracy_torus().to_string(),
                ),
                ("Signature", format!("({positive}, {negative})")),
                ("Chiral central charge", difference.to_string()),
                ("Statistics", statistics.to_owned()),
                ("Unimodular", yes_no(self.0.is_unimodular()).to_owned()),
                (
                    "Charge vector",
                    optional_vector_text(self.0.charge_vector()),
                ),
                ("Spin vector", vector_text(self.0.spin_vector())),
            ],
        );
        let headers: Vec<String> = std::iter::once("i \\ j".to_owned())
            .chain((1..=n).map(|column| column.to_string()))
            .collect();
        let header_refs: Vec<&str> = headers.iter().map(String::as_str).collect();
        let rows: Vec<Vec<String>> = self
            .0
            .entries()
            .iter()
            .enumerate()
            .map(|(row, entries)| {
                std::iter::once((row + 1).to_string())
                    .chain(entries.iter().map(ToString::to_string))
                    .collect()
            })
            .collect();
        summary + &table(&header_refs, &rows)
    }

    fn __repr__(&self) -> String {
        let dim = self.0.dim();
        let determinant = self.0.determinant();
        format!("KMatrix(dim={dim}, determinant={determinant})")
    }
}

/// The finite discriminant group ℤⁿ/Kℤⁿ in Smith coordinates.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct DiscriminantGroup(NativeDiscriminantGroup);

#[pymethods]
impl DiscriminantGroup {
    /// Nontrivial positive Smith factors, in divisibility order.
    #[getter]
    fn invariant_factors(&self) -> Vec<BigInt> {
        self.0.invariant_factors().to_vec()
    }

    /// Full positive Smith diagonal, including unit factors.
    #[getter]
    fn smith_diagonal(&self) -> Vec<BigInt> {
        self.0.smith_diagonal().to_vec()
    }

    /// Number of discriminant cosets.
    #[getter]
    fn order(&self) -> BigInt {
        self.0.order().clone()
    }

    /// The left unimodular Smith transform U, with S = UKV.
    fn u_matrix(&self) -> Vec<Vec<BigInt>> {
        dense_rows(self.0.u_matrix())
    }

    /// The right unimodular Smith transform V, with S = UKV.
    fn v_matrix(&self) -> Vec<Vec<BigInt>> {
        dense_rows(self.0.v_matrix())
    }

    /// Whether the vacuum is the only coset.
    fn is_trivial(&self) -> bool {
        self.0.is_trivial()
    }

    /// All canonical representatives in lexicographic Smith order, beginning with the vacuum.
    #[pyo3(signature = (limits=None))]
    fn elements(
        &self,
        py: Python<'_>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Vec<Vec<BigInt>>> {
        let native_limits = super::limits(limits);
        py.detach(|| self.0.elements(native_limits))
            .map_err(symrs_error)
    }

    /// The representative U⁻¹r of the coset containing l.
    fn canonicalize(&self, l: Vec<BigInt>) -> PyResult<Vec<BigInt>> {
        self.0.canonicalize(&l).map_err(symrs_error)
    }

    /// Add two cosets and return the canonical representative.
    fn add_cosets(&self, a: Vec<BigInt>, b: Vec<BigInt>) -> PyResult<Vec<BigInt>> {
        self.0.add_cosets(&a, &b).map_err(symrs_error)
    }

    /// The canonical representative of the additive inverse.
    fn negate_coset(&self, a: Vec<BigInt>) -> PyResult<Vec<BigInt>> {
        self.0.negate_coset(&a).map_err(symrs_error)
    }

    /// Whether two representatives differ by a vector in Kℤⁿ.
    fn are_equivalent(&self, l1: Vec<BigInt>, l2: Vec<BigInt>) -> PyResult<bool> {
        self.0.are_equivalent(&l1, &l2).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let summary = card(
            "Discriminant group",
            "Finite group ℤⁿ / Kℤⁿ in Smith coordinates",
            &[
                ("Order", self.0.order().to_string()),
                (
                    "Invariant factors",
                    factors_text(self.0.invariant_factors()),
                ),
                ("Trivial", yes_no(self.0.is_trivial()).to_owned()),
            ],
        );
        let rows: Vec<Vec<String>> = self
            .0
            .smith_diagonal()
            .iter()
            .enumerate()
            .map(|(index, factor)| vec![(index + 1).to_string(), factor.to_string()])
            .collect();
        summary + &table(&["Smith index", "Diagonal factor"], &rows)
    }

    fn __repr__(&self) -> String {
        let order = self.0.order();
        format!("DiscriminantGroup(order={order})")
    }
}

/// Exact bosonic modular matrices, indexed by a common list of anyon representatives.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct AbelianModularData(NativeAbelianModularData);

#[pymethods]
impl AbelianModularData {
    /// Anyon representatives in the row and column order of all three matrices.
    #[getter]
    fn anyons(&self) -> Vec<Vec<BigInt>> {
        self.0.anyons().to_vec()
    }

    /// Normalized Fourier matrix, with the negative sign in the braiding exponent.
    #[getter]
    fn s_matrix(&self) -> Rows {
        expr_rows(self.0.s_matrix())
    }

    /// Diagonal entries of T₀, the topological twists, starting with 1 for the vacuum.
    #[getter]
    fn t0_diagonal(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.t0_diagonal().iter().cloned())
    }

    /// Diagonal entries of T, including the framing phase exp(−2πic₋/24).
    #[getter]
    fn t_diagonal(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.t_diagonal().iter().cloned())
    }

    /// Exact normalized Gauss sum Σₐ θₐ/√|det K|, evaluated by Gauss–Milgram.
    #[getter]
    fn gauss_sum(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gauss_sum())
    }

    /// Topological twist matrix, with zero off the diagonal.
    fn t0_matrix(&self) -> Rows {
        expr_rows(&self.0.t0_matrix())
    }

    /// Modular T matrix, with zero off the diagonal.
    fn t_matrix(&self) -> Rows {
        expr_rows(&self.0.t_matrix())
    }

    /// Verifies S is unitary by character orthogonality.
    fn verify_unitarity(&self) -> bool {
        self.0.verify_unitarity()
    }

    /// Verifies S² = C and (ST)³ = C, where C is charge conjugation.
    fn verify_modular_relations(&self) -> bool {
        self.0.verify_modular_relations()
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| modular_latex(self.0.s_matrix(), self.0.t_diagonal()))
    }

    fn _repr_html_(&self) -> String {
        let count = self.0.anyons().len();
        let shown = count.min(DISPLAY_LIMIT);
        let summary = card(
            "Abelian modular data",
            "Exact S and T matrices on the discriminant group",
            &[
                ("Anyons", count.to_string()),
                ("Gauss sum", inline_math(&latex(&self.0.gauss_sum()))),
            ],
        );
        let unitarity = check_badge("Unitarity", self.0.verify_unitarity());
        let relations = check_badge("Modular relations", self.0.verify_modular_relations());
        let checks = format!(
            "<div style=\"display:flex;gap:.5em;flex-wrap:wrap;margin:.4em 0\">{unitarity}{relations}</div>"
        );
        let anyon_rows: Vec<Vec<String>> = self
            .0
            .anyons()
            .iter()
            .zip(self.0.t0_diagonal())
            .take(shown)
            .enumerate()
            .map(|(index, (anyon, twist))| {
                vec![
                    index.to_string(),
                    vector_text(anyon),
                    inline_math(&latex(twist)),
                ]
            })
            .collect();
        let twists = details(
            &format!("Anyons and topological twists ({shown} of {count})"),
            &table(&["Anyon", "Representative", "Twist"], &anyon_rows),
        );
        let headers: Vec<String> = std::iter::once("Anyon".to_owned())
            .chain((0..shown).map(|column| column.to_string()))
            .collect();
        let header_refs: Vec<&str> = headers.iter().map(String::as_str).collect();
        let s_rows: Vec<Vec<String>> = self
            .0
            .s_matrix()
            .iter()
            .take(shown)
            .enumerate()
            .map(|(row, entries)| {
                std::iter::once(row.to_string())
                    .chain(
                        entries
                            .iter()
                            .take(shown)
                            .map(|value| inline_math(&latex(value))),
                    )
                    .collect()
            })
            .collect();
        let matrix = details(
            &format!("S matrix ({shown} of {count} rows and columns)"),
            &table(&header_refs, &s_rows),
        );
        summary + &checks + &twists + &matrix
    }

    fn __repr__(&self) -> String {
        let anyons = self.0.anyons().len();
        format!("AbelianModularData(anyons={anyons})")
    }
}

/// A maximal condensable subgroup of a nonchiral bosonic discriminant form.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
pub(super) struct LagrangianSubgroup(NativeLagrangianSubgroup);

#[pymethods]
impl LagrangianSubgroup {
    /// All elements of the subgroup, with the vacuum first.
    #[getter]
    fn elements(&self) -> Vec<Vec<BigInt>> {
        self.0.elements.clone()
    }

    /// One generating set, not necessarily minimal.
    #[getter]
    fn generators(&self) -> Vec<Vec<BigInt>> {
        self.0.generators.clone()
    }

    fn _repr_html_(&self) -> String {
        let generators = self
            .0
            .generators
            .iter()
            .map(|generator| vector_text(generator))
            .collect::<Vec<_>>()
            .join("; ");
        let summary = card(
            "Lagrangian subgroup",
            "Maximal isotropic subgroup of the discriminant group",
            &[
                ("Elements", self.0.elements.len().to_string()),
                ("Generators", generators),
            ],
        );
        let rows: Vec<Vec<String>> = self
            .0
            .elements
            .iter()
            .enumerate()
            .map(|(index, element)| vec![index.to_string(), vector_text(element)])
            .collect();
        summary + &table(&["Element", "Representative"], &rows)
    }

    fn __repr__(&self) -> String {
        let elements = self.0.elements.len();
        let generators = self.0.generators.len();
        format!("LagrangianSubgroup(elements={elements}, generators={generators})")
    }
}

/// Laughlin phase with filling 1/m, including the opposite chirality for m < 0.
#[pyfunction]
fn laughlin_k_matrix(py: Python<'_>, m: i64) -> PyResult<KMatrix> {
    py.detach(|| native::laughlin(m))
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Toric code, the untwisted ℤ₂ gauge theory.
#[pyfunction]
fn toric_code_k_matrix(py: Python<'_>) -> PyResult<KMatrix> {
    py.detach(native::toric_code)
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Double-semion phase, with opposite-chirality semions.
#[pyfunction]
fn double_semion_k_matrix(py: Python<'_>) -> PyResult<KMatrix> {
    py.detach(native::double_semion)
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Untwisted ℤₙ gauge theory, for n ≥ 1.
#[pyfunction]
fn zn_gauge_k_matrix(py: Python<'_>, n: i64) -> PyResult<KMatrix> {
    py.detach(|| native::zn_gauge_theory(n))
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Twisted ℤₙ gauge theory in the basis K = [[2 twist, n], [n, 0]].
#[pyfunction]
fn twisted_zn_gauge_k_matrix(py: Python<'_>, n: i64, twist: i64) -> PyResult<KMatrix> {
    py.detach(|| native::twisted_zn_gauge_theory(n, twist))
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Jain hierarchy with p filled composite-fermion levels and filling p/(2p + 1).
#[pyfunction]
fn jain_k_matrix(py: Python<'_>, p: usize) -> PyResult<KMatrix> {
    py.detach(|| native::jain_hierarchy(p))
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Two-component Halperin phase with diagonal exponents m, n and coupling l.
#[pyfunction]
fn halperin_k_matrix(py: Python<'_>, m: i64, n: i64, l: i64) -> PyResult<KMatrix> {
    py.detach(|| native::halperin(m, n, l))
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Bosonic invertible E₈ phase, using the Cartan matrix with arm lengths 2, 4 and 1.
#[pyfunction]
fn e8_k_matrix(py: Python<'_>) -> PyResult<KMatrix> {
    py.detach(native::e8_state)
        .map(KMatrix)
        .map_err(symrs_error)
}

/// Rows and columns rendered before an HTML table is truncated.
const DISPLAY_LIMIT: usize = 8;

fn dense_rows(matrix: &DenseMatrix<BigInt>) -> Vec<Vec<BigInt>> {
    (0..matrix.rows())
        .map(|row| {
            (0..matrix.cols())
                .map(|column| matrix[(row, column)].clone())
                .collect()
        })
        .collect()
}

fn vector_text(vector: &[BigInt]) -> String {
    let body = vector
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("({body})")
}

fn optional_vector_text(vector: Option<&[BigInt]>) -> String {
    vector.map_or_else(|| "not set".to_owned(), vector_text)
}

fn factors_text(factors: &[BigInt]) -> String {
    if factors.is_empty() {
        "trivial".to_owned()
    } else {
        factors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
