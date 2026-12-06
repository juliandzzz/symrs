//! Exact cubic momentum stabilizers and interpolator subduction.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::irreps::{
    CubicGroup, IrrepError, LatticeInterpolator, spin_projector, subduce_spin,
};

use crate::core::PyExpr;
use crate::display::html::card;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCubicGroup>()?;
    module.add_class::<PyLatticeInterpolator>()
}

/// CubicGroup(momentum=(0, 0, 0), *, double_cover=True)
///
/// The exact cubic stabilizer of an integer lattice momentum.
///
/// At rest this is O_h^D (96 elements) or O_h (48 elements). Moving groups fix
/// the selected momentum itself, not its star. Setting double_cover=False
/// identifies the two quaternion lifts of each spatial transformation.
/// Axis, face-diagonal, and body-diagonal momenta give Dic4, Dic2, and Dic3
/// in the double cover. Other directions give C4 with a mirror or C2 without.
#[pyclass(frozen, name = "CubicGroup", module = "symrs.qft.lattice")]
struct PyCubicGroup(CubicGroup);

#[pymethods]
impl PyCubicGroup {
    #[new]
    #[pyo3(signature = (momentum=(0, 0, 0), *, double_cover=true))]
    fn new(py: Python<'_>, momentum: (i64, i64, i64), double_cover: bool) -> Self {
        Self(py.detach(|| CubicGroup::new(momentum.into(), double_cover)))
    }

    /// Cubic group name: O_h^D, O_h, Dic4/2/3, D4/2/3, C4, C2, or C1 (str).
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    /// Number of elements (int).
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// Selected lattice momentum as a tuple[int, int, int].
    #[getter]
    fn momentum(&self) -> (i64, i64, i64) {
        let [x, y, z] = self.0.momentum();
        (x, y, z)
    }

    /// Whether distinct spin lifts of each spatial action are retained (bool).
    #[getter]
    fn double_cover(&self) -> bool {
        self.0.double_cover()
    }

    /// Dimensions by irrep label (dict[str, int]).
    #[getter]
    fn irrep_dimensions(&self) -> BTreeMap<&'static str, u8> {
        self.0.irrep_dimensions()
    }

    /// Element triples (quaternion, signed spatial matrix, inverted), with identity first.
    /// Each quaternion is a (w, x, y, z) tuple of Expr; single-cover coordinates
    /// choose a canonical lift. Matrices are list[list[int]] acting on column
    /// polar vectors. The bool marks an improper transformation.
    #[getter]
    fn elements(&self, py: Python<'_>) -> Vec<PyCubicElement> {
        py.detach(|| {
            self.0
                .elements()
                .iter()
                .map(|element| {
                    let [w, x, y, z] = element.quaternion().map(PyExpr::from_expr);
                    (
                        (w, x, y, z),
                        element.rotation().map(Vec::from).into(),
                        element.inverted(),
                    )
                })
                .collect()
        })
    }

    /// Return the element index of left * right (int); the right element acts first.
    fn multiply(&self, left: usize, right: usize) -> PyResult<usize> {
        self.0.multiply(left, right).map_err(irrep_error)
    }

    /// Return exact character rows (dict[str, list[Expr]]), one column per element.
    /// Only rest-frame labels include g/u inversion parity.
    fn character_table(&self, py: Python<'_>) -> BTreeMap<&'static str, Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .character_table()
                .into_iter()
                .map(|(name, row)| (name, py_exprs(row)))
                .collect()
        })
    }

    /// Return nonzero multiplicities (dict[str, int]) for spin twice_spin / 2.
    /// Parity is the intrinsic sign (+1 or -1) used for reflected elements;
    /// fixed nonzero momentum does not carry an independent parity label.
    #[pyo3(signature = (twice_spin, parity=1))]
    fn subduce(
        &self,
        py: Python<'_>,
        twice_spin: u32,
        parity: i8,
    ) -> PyResult<BTreeMap<&'static str, u64>> {
        py.detach(|| subduce_spin(&self.0, twice_spin, parity))
            .map_err(irrep_error)
    }

    /// Return central isotypic projector coefficients (list[Expr]) in element order.
    /// These are d * conjugate(character) / order, not normalized CG coefficients.
    fn projector(&self, py: Python<'_>, irrep: &str) -> PyResult<Vec<PyExpr>> {
        Ok(py_exprs(
            py.detach(|| self.0.projector(irrep)).map_err(irrep_error)?,
        ))
    }

    /// Return the exact projector matrix (list[list[Expr]]) for a spin/parity seed.
    /// The column basis is the unnormalized symmetric-power monomial basis.
    /// Dense matrices are available for dimension at most 64.
    #[pyo3(signature = (irrep, twice_spin, parity=1))]
    fn spin_projector(
        &self,
        py: Python<'_>,
        irrep: &str,
        twice_spin: u32,
        parity: i8,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        py.detach(|| spin_projector(&self.0, irrep, twice_spin, parity))
            .map(py_matrix)
            .map_err(irrep_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "CubicGroup(momentum={:?}, double_cover={})",
            self.momentum(),
            if self.double_cover() { "True" } else { "False" }
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "Cubic momentum stabilizer",
            self.name(),
            &[
                ("Momentum", format!("{:?}", self.momentum())),
                ("Order", self.order().to_string()),
                (
                    "Cover",
                    if self.double_cover() {
                        "Double"
                    } else {
                        "Single"
                    }
                    .to_owned(),
                ),
                (
                    "Irreps",
                    self.0
                        .irrep_dimensions()
                        .keys()
                        .copied()
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            ],
        )
    }
}

/// LatticeInterpolator(twice_spin, parity=1, derivatives=0)
///
/// A local continuum spin/parity seed tensored with ordered polar spatial derivatives.
///
/// This is a representation model, not a field, flavor, or color contraction;
/// no operator identities such as equations of motion are imposed.
#[pyclass(frozen, name = "LatticeInterpolator", module = "symrs.qft.lattice")]
pub(super) struct PyLatticeInterpolator(pub(super) LatticeInterpolator);

#[pymethods]
impl PyLatticeInterpolator {
    #[new]
    #[pyo3(signature = (twice_spin, parity=1, derivatives=0))]
    fn new(twice_spin: u32, parity: i8, derivatives: u32) -> PyResult<Self> {
        LatticeInterpolator::new(twice_spin, parity, derivatives)
            .map(Self)
            .map_err(irrep_error)
    }

    /// Twice the local seed spin (int).
    #[getter]
    fn twice_spin(&self) -> u32 {
        self.0.twice_spin()
    }

    /// Intrinsic parity of the local seed, +1 or -1 (int).
    #[getter]
    fn parity(&self) -> i8 {
        self.0.parity()
    }

    /// Number of ordered polar spatial derivatives (int).
    #[getter]
    fn derivatives(&self) -> u32 {
        self.0.derivatives()
    }

    /// Representation dimension (int): (twice_spin + 1) * 3**derivatives.
    #[getter]
    fn dimension(&self) -> u64 {
        self.0.dimension()
    }

    /// Return nonzero irrep multiplicities in group (dict[str, int]).
    fn subduce(
        &self,
        py: Python<'_>,
        group: &PyCubicGroup,
    ) -> PyResult<BTreeMap<&'static str, u64>> {
        py.detach(|| self.0.subduce(&group.0)).map_err(irrep_error)
    }

    /// Return the element action as an exact list[list[Expr]] matrix.
    /// Columns are spin monomials times lexicographic x,y,z derivative words;
    /// the derivative word index varies fastest. Dense limit: dimension 64.
    fn action(
        &self,
        py: Python<'_>,
        group: &PyCubicGroup,
        element: usize,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        py.detach(|| self.0.action(&group.0, element))
            .map(py_matrix)
            .map_err(irrep_error)
    }

    /// Return the isotypic projector as an exact list[list[Expr]] matrix.
    /// Uses the action basis, with no row/copy selection or CG normalization.
    /// Dense matrices are available for dimension at most 64.
    fn projector(
        &self,
        py: Python<'_>,
        group: &PyCubicGroup,
        irrep: &str,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        py.detach(|| self.0.projector(&group.0, irrep))
            .map(py_matrix)
            .map_err(irrep_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "LatticeInterpolator(twice_spin={}, parity={}, derivatives={})",
            self.twice_spin(),
            self.parity(),
            self.derivatives()
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "Lattice interpolator",
            "Local seed and ordered spatial derivatives",
            &[
                ("Twice spin", self.twice_spin().to_string()),
                ("Intrinsic parity", format!("{:+}", self.parity())),
                ("Derivatives", self.derivatives().to_string()),
                ("Dimension", self.dimension().to_string()),
            ],
        )
    }
}

// (Hamilton quaternion, signed polar-vector matrix, inversion flag).
type PyCubicElement = ((PyExpr, PyExpr, PyExpr, PyExpr), Vec<Vec<i8>>, bool);

fn py_exprs(values: Vec<Expr>) -> Vec<PyExpr> {
    values.into_iter().map(PyExpr::from_expr).collect()
}

fn py_matrix(matrix: Vec<Vec<Expr>>) -> Vec<Vec<PyExpr>> {
    matrix.into_iter().map(py_exprs).collect()
}

fn irrep_error(error: IrrepError) -> PyErr {
    let message = error.to_string();
    match error {
        IrrepError::ElementIndex { .. } => PyIndexError::new_err(message),
        IrrepError::DimensionOverflow => PyOverflowError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}
