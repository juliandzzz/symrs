//! Exact Hubbard, Kitaev, and matrix-product-state lattice models.

use std::sync::Arc;

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::{Symbol, SymbolicExprMatrix};
use symrs_condmat::lattice::{hubbard, kitaev, mps};

use super::Exact;
use crate::coerce::{self, Rows, Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, matrix_latex};
use crate::display::html::card;
use crate::support::{symrs_error, type_error};

/// Registers the lattice submodule on the condensed-matter module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<HubbardOrder>()?;
    module.add_class::<HubbardExpansion>()?;
    module.add_class::<KitaevPhase>()?;
    module.add_class::<KitaevChain>()?;
    module.add_class::<KitaevEdgeModes>()?;
    module.add_class::<KitaevHoneycomb>()?;
    module.add_class::<UniformMps>()?;
    module.add_class::<MpoSite>()?;
    module.add_class::<InfiniteMps>()?;
    module.add_function(wrap_pyfunction!(half_filled_hubbard, module)?)?;
    module.add_function(wrap_pyfunction!(aklt_mps, module)?)?;
    module.add_function(wrap_pyfunction!(aklt_spin_z, module)?)?;
    module.add_function(wrap_pyfunction!(aklt_bond_hamiltonian, module)?)
}

/// The order of the half-filled strong-coupling expansion.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.lattice")]
#[derive(Clone, Copy, PartialEq)]
enum HubbardOrder {
    Second,
    Third,
    Fourth,
}

impl From<HubbardOrder> for hubbard::HubbardOrder {
    fn from(value: HubbardOrder) -> Self {
        match value {
            HubbardOrder::Second => Self::Second,
            HubbardOrder::Third => Self::Third,
            HubbardOrder::Fourth => Self::Fourth,
        }
    }
}

/// Sparse spin-basis coefficients of the half-filled effective Hamiltonian.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct HubbardExpansion(hubbard::HubbardExpansion);

type SparseFractionColumn = Vec<(usize, Py<PyAny>)>;

#[pymethods]
impl HubbardExpansion {
    /// Dimension of the spin block (`2^sites`).
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// Nonzero `(bra, coefficient)` entries for `ket`, or None outside the basis.
    fn column(
        &self,
        py: Python<'_>,
        order: HubbardOrder,
        ket: usize,
    ) -> PyResult<Option<SparseFractionColumn>> {
        let entries = py.detach(|| {
            self.0.column(order.into(), ket).map(|column| {
                column
                    .map(|(bra, value)| (bra, value.clone()))
                    .collect::<Vec<_>>()
            })
        });
        let Some(entries) = entries else {
            return Ok(None);
        };
        entries
            .into_iter()
            .map(|(bra, value)| Ok((bra, coerce::fraction(py, &value)?)))
            .collect::<PyResult<Vec<_>>>()
            .map(Some)
    }

    /// Exact `⟨bra|H_order|ket⟩`; missing sparse entries are zero and invalid indices give None.
    fn matrix_element(
        &self,
        py: Python<'_>,
        order: HubbardOrder,
        bra: usize,
        ket: usize,
    ) -> PyResult<Option<Py<PyAny>>> {
        py.detach(|| self.0.matrix_element(order.into(), bra, ket))
            .map(|value| coerce::fraction(py, &value))
            .transpose()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Hubbard expansion",
            "Effective spin Hamiltonian through fourth order",
            &[("Basis dimension", self.0.dimension().to_string())],
        )
    }

    fn __repr__(&self) -> String {
        format!("HubbardExpansion(dimension={})", self.0.dimension())
    }
}

/// Block-diagonalizes the half-filled Hubbard Hamiltonian through fourth order.
#[pyfunction]
fn half_filled_hubbard(
    py: Python<'_>,
    sites: usize,
    bonds: &Bound<'_, PyAny>,
) -> PyResult<HubbardExpansion> {
    let bonds = bond_list(bonds)?;
    py.detach(move || hubbard::half_filled_hubbard(sites, &bonds))
        .map(HubbardExpansion)
        .map_err(symrs_error)
}

/// The bulk phase of the infinite Kitaev chain.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.lattice")]
#[derive(Clone, Copy, PartialEq)]
enum KitaevPhase {
    Trivial,
    Topological,
    Gapless,
}

impl From<kitaev::KitaevPhase> for KitaevPhase {
    fn from(value: kitaev::KitaevPhase) -> Self {
        match value {
            kitaev::KitaevPhase::Trivial => Self::Trivial,
            kitaev::KitaevPhase::Topological => Self::Topological,
            kitaev::KitaevPhase::Gapless => Self::Gapless,
        }
    }
}

/// Uniform spinless Kitaev chain in the real pairing gauge.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct KitaevChain(kitaev::KitaevChain);

#[pymethods]
impl KitaevChain {
    #[new]
    fn new(
        py: Python<'_>,
        hopping: &Bound<'_, PyAny>,
        pairing: &Bound<'_, PyAny>,
        chemical_potential: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let hopping = coerce::rational(hopping)?;
        let pairing = coerce::rational(pairing)?;
        let chemical_potential = coerce::rational(chemical_potential)?;
        py.detach(move || kitaev::KitaevChain::new(hopping, pairing, chemical_potential))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Pfaffians of the `k = 0` and `k = π` Majorana blocks, in that order.
    fn bulk_pfaffians(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let [zero, pi] = py.detach(|| self.0.bulk_pfaffians());
        Ok((coerce::fraction(py, &zero)?, coerce::fraction(py, &pi)?))
    }

    /// Classifies the infinite chain, including gap closings away from `0, π`.
    fn bulk_phase(&self, py: Python<'_>) -> KitaevPhase {
        py.detach(|| self.0.bulk_phase()).into()
    }

    /// Zero-energy candidates cut from each open end of a chain of `sites` sites.
    fn edge_modes(&self, py: Python<'_>, sites: usize) -> PyResult<KitaevEdgeModes> {
        py.detach(|| self.0.edge_modes(sites))
            .map(KitaevEdgeModes)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let [zero, pi] = self.0.bulk_pfaffians();
        card(
            "Kitaev chain",
            "Class-D bulk Pfaffians",
            &[
                (
                    "Phase",
                    match self.0.bulk_phase() {
                        kitaev::KitaevPhase::Trivial => "Trivial",
                        kitaev::KitaevPhase::Topological => "Topological",
                        kitaev::KitaevPhase::Gapless => "Gapless",
                    }
                    .into(),
                ),
                ("Pfaffian at k = 0", zero.to_string()),
                ("Pfaffian at k = π", pi.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("KitaevChain(phase={:?})", self.0.bulk_phase())
    }
}

/// Left and right Majorana candidates cut from the semi-infinite edges.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct KitaevEdgeModes(kitaev::KitaevEdgeModes);

type MajoranaProfile = Vec<(Py<PyAny>, Py<PyAny>)>;

#[pymethods]
impl KitaevEdgeModes {
    /// The vectors `(left, right)`, each as `[a_j, b_j]` in ascending site order.
    fn vectors(&self, py: Python<'_>) -> PyResult<(MajoranaProfile, MajoranaProfile)> {
        let (left, right) = py.detach(|| self.0.vectors());
        Ok((fraction_pairs(py, &left)?, fraction_pairs(py, &right)?))
    }

    /// `||i A v||² / ||v||²`; zero certifies both candidates are exact zero modes.
    fn residual_squared(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.residual_squared());
        coerce::fraction(py, &value)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Majorana edge candidates",
            "Finite-chain residual",
            &[("Squared residual", self.0.residual_squared().to_string())],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "KitaevEdgeModes(residual_squared={})",
            self.0.residual_squared()
        )
    }
}

/// Flux-free Kitaev honeycomb model with real rational bond couplings.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct KitaevHoneycomb(kitaev::KitaevHoneycomb);

#[pymethods]
impl KitaevHoneycomb {
    #[new]
    fn new(
        py: Python<'_>,
        j_x: &Bound<'_, PyAny>,
        j_y: &Bound<'_, PyAny>,
        j_z: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let j_x = coerce::rational(j_x)?;
        let j_y = coerce::rational(j_y)?;
        let j_z = coerce::rational(j_z)?;
        py.detach(move || kitaev::KitaevHoneycomb::new(j_x, j_y, j_z))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The ordered Majorana branches `[-E, E]` at real bond angles `theta_x, theta_y`.
    fn flux_free_spectrum(
        &self,
        py: Python<'_>,
        theta_x: &Bound<'_, PyAny>,
        theta_y: &Bound<'_, PyAny>,
    ) -> PyResult<(PyExpr, PyExpr)> {
        let theta_x = coerce::expr(theta_x)?;
        let theta_y = coerce::expr(theta_y)?;
        let [negative, positive] = py
            .detach(|| self.0.flux_free_spectrum(&theta_x, &theta_y))
            .map_err(symrs_error)?;
        Ok((PyExpr::from_expr(negative), PyExpr::from_expr(positive)))
    }

    /// Exact `E²` at unit Gaussian-rational bond phases `exp(i theta_x)`, `exp(i theta_y)`.
    fn flux_free_energy_squared_at_phases(
        &self,
        py: Python<'_>,
        phase_x: Exact,
        phase_y: Exact,
    ) -> PyResult<Py<PyAny>> {
        let Exact(phase_x) = phase_x;
        let Exact(phase_y) = phase_y;
        let value = py
            .detach(|| {
                self.0
                    .flux_free_energy_squared_at_phases(&phase_x, &phase_y)
            })
            .map_err(symrs_error)?;
        coerce::fraction(py, &value)
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let [negative, positive] = self
            .0
            .flux_free_spectrum(
                &symrs::Expr::symbol("theta_x"),
                &symrs::Expr::symbol("theta_y"),
            )
            .map_err(symrs_error)?;
        Ok(inline_math(&format!(
            r"E_- = {},\qquad E_+={}",
            latex(&negative),
            latex(&positive)
        )))
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.lattice.KitaevHoneycomb>"
    }
}

/// A uniform MPS specified by one square virtual matrix per physical basis state.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct UniformMps(Arc<mps::UniformMps>);

#[pymethods]
impl UniformMps {
    #[new]
    fn new(py: Python<'_>, ket: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ket = matrices(ket)?;
        py.detach(|| mps::UniformMps::new(ket))
            .map(Arc::new)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The ordinary double-layer transfer in the module's virtual-pair order.
    fn transfer_matrix(&self) -> PyResult<Rows> {
        coerce::guarded_matrix_rows(self.0.transfer_matrix())
    }

    /// Contracts the transfer with one MPO tensor, including its virtual bonds.
    fn mpo_transfer(&self, py: Python<'_>, site: PyRef<'_, MpoSite>) -> PyResult<Rows> {
        let site = &site.0;
        let matrix = py
            .detach(|| self.0.mpo_transfer(site))
            .map_err(symrs_error)?;
        coerce::guarded_matrix_rows(&matrix)
    }

    /// Evaluates a contiguous open-bond MPO on a periodic ring, divided by the ring norm.
    fn periodic_expectation(
        &self,
        py: Python<'_>,
        sites: usize,
        mpo: Vec<PyRef<'_, MpoSite>>,
    ) -> PyResult<PyExpr> {
        let mpo: Vec<_> = mpo.iter().map(|site| site.0.clone()).collect();
        py.detach(|| self.0.periodic_expectation(sites, &mpo))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Resolves the exact thermodynamic environment used by `InfiniteMps`.
    fn thermodynamic(&self, py: Python<'_>, variable: Variable) -> PyResult<InfiniteMps> {
        let state = Arc::clone(&self.0);
        let variable = variable.0;
        let check = variable.clone();
        py.detach(|| state.thermodynamic(&check).map(|_| ()))
            .map_err(symrs_error)?;
        Ok(InfiniteMps { state, variable })
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"T = {}", matrix_latex(self.0.transfer_matrix())))
    }

    fn __repr__(&self) -> String {
        format!(
            "UniformMps(transfer_dimension={})",
            self.0.transfer_matrix().rows()
        )
    }
}

/// One MPO tensor: a grid of physical operators indexed by `(left bond, right bond)`.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct MpoSite(mps::MpoSite);

#[pymethods]
impl MpoSite {
    #[new]
    fn new(py: Python<'_>, blocks: &Bound<'_, PyAny>) -> PyResult<Self> {
        let blocks = mpo_blocks(blocks)?;
        py.detach(|| mps::MpoSite::new(blocks))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let (left, right) = self.0.bond_shape();
        card(
            "Matrix-product operator site",
            "Virtual bond grid of physical operators",
            &[
                ("Left bond", left.to_string()),
                ("Right bond", right.to_string()),
                (
                    "Physical dimension",
                    self.0.physical_dimension().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.lattice.MpoSite>"
    }
}

/// The thermodynamic MPS environment, owned through a shared uniform state.
#[pyclass(frozen, module = "symrs.condmat.lattice")]
struct InfiniteMps {
    state: Arc<mps::UniformMps>,
    variable: Symbol,
}

#[pymethods]
impl InfiniteMps {
    /// Evaluates a contiguous open-bond MPO in the thermodynamic limit.
    fn expectation(&self, py: Python<'_>, mpo: Vec<PyRef<'_, MpoSite>>) -> PyResult<PyExpr> {
        let mpo: Vec<_> = mpo.iter().map(|site| site.0.clone()).collect();
        let (state, variable) = (Arc::clone(&self.state), self.variable.clone());
        py.detach(move || state.thermodynamic(&variable)?.expectation(&mpo))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// `⟨left(0) right(separation)⟩` without subtracting the disconnected part.
    fn two_point(
        &self,
        py: Python<'_>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        separation: usize,
    ) -> PyResult<PyExpr> {
        let left = matrix(left)?;
        let right = matrix(right)?;
        let (state, variable) = (Arc::clone(&self.state), self.variable.clone());
        py.detach(move || {
            state
                .thermodynamic(&variable)?
                .two_point(&left, &right, separation)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// The longest transfer correlation length in site units, `1/log(λ₀/|λ₁|)`.
    fn correlation_length(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let (state, variable) = (Arc::clone(&self.state), self.variable.clone());
        py.detach(move || state.thermodynamic(&variable)?.correlation_length())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The one-cut entanglement spectrum as `(squared Schmidt value, multiplicity)`.
    fn entanglement_spectrum(
        &self,
        py: Python<'_>,
        variable: Variable,
    ) -> PyResult<Vec<(PyExpr, usize)>> {
        let spectral = variable.0;
        let (state, environment) = (Arc::clone(&self.state), self.variable.clone());
        py.detach(move || {
            state
                .thermodynamic(&environment)?
                .entanglement_spectrum(&spectral)
        })
        .map(|spectrum| {
            spectrum
                .into_iter()
                .map(|(value, multiplicity)| (PyExpr::from_expr(value), multiplicity))
                .collect()
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Thermodynamic matrix-product state",
            "Exact transfer fixed-point model",
            &[
                ("Spectral variable", self.variable.name().to_owned()),
                (
                    "Transfer dimension",
                    self.state.transfer_matrix().rows().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("InfiniteMps(variable={})", self.variable.name())
    }
}

/// The spin-1 AKLT state in the Cartesian `(x, y, z)` basis.
#[pyfunction]
fn aklt_mps(py: Python<'_>) -> PyResult<UniformMps> {
    py.detach(mps::aklt_mps)
        .map(|state| UniformMps(Arc::new(state)))
        .map_err(symrs_error)
}

/// The spin-1 `S^z` operator in the AKLT physical basis.
#[pyfunction]
fn aklt_spin_z(py: Python<'_>) -> PyResult<Rows> {
    let matrix = py.detach(mps::aklt_spin_z).map_err(symrs_error)?;
    coerce::guarded_matrix_rows(&matrix)
}

/// The two-site AKLT Hamiltonian `B + B²/3`.
#[pyfunction]
fn aklt_bond_hamiltonian(py: Python<'_>) -> PyResult<(MpoSite, MpoSite)> {
    let [left, right] = py.detach(mps::aklt_bond_hamiltonian).map_err(symrs_error)?;
    Ok((MpoSite(left), MpoSite(right)))
}

fn bond_list(value: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize, BigRational)>> {
    coerce::items(value)?
        .map(|bond| {
            let bond = bond?;
            let entries = coerce::items(&bond)?.collect::<PyResult<Vec<_>>>()?;
            let [left, right, weight] = entries.as_slice() else {
                return Err(type_error(&bond, "a (left, right, weight) bond"));
            };
            let site = |value: &Bound<'_, PyAny>| {
                value
                    .extract::<usize>()
                    .map_err(|_| type_error(value, "a nonnegative site index"))
            };
            Ok((site(left)?, site(right)?, coerce::rational(weight)?))
        })
        .collect()
}

fn matrix(value: &Bound<'_, PyAny>) -> PyResult<SymbolicExprMatrix> {
    let rows = coerce::items(value)?
        .map(|row| {
            let row = row?;
            coerce::items(&row)?
                .map(|entry| entry?.extract::<Scalar>())
                .collect()
        })
        .collect::<PyResult<Vec<_>>>()?;
    coerce::matrix(rows)
}

fn matrices(value: &Bound<'_, PyAny>) -> PyResult<Vec<SymbolicExprMatrix>> {
    coerce::items(value)?.map(|item| matrix(&item?)).collect()
}

fn mpo_blocks(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<SymbolicExprMatrix>>> {
    coerce::items(value)?.map(|row| matrices(&row?)).collect()
}

fn fraction_pairs(py: Python<'_>, values: &[[BigRational; 2]]) -> PyResult<MajoranaProfile> {
    values
        .iter()
        .map(|value| {
            Ok((
                coerce::fraction(py, &value[0])?,
                coerce::fraction(py, &value[1])?,
            ))
        })
        .collect()
}
