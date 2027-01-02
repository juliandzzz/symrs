//! Projective little groups and exact spin-half double covers.

use pyo3::prelude::*;
use symrs_condmat::symmetry as sym;

use super::{
    Fraction3, Fraction4, PyMagneticGroup, PyPointGroup, PyRotation, PySeitz, fractions3,
    fractions4,
};
use crate::coerce::{fraction, rational_triple};
use crate::display::html::card;
use crate::support::symrs_error;

/// Registers the projective little-group and spin double-cover types.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySpin>()?;
    module.add_class::<PyProjectiveLittleGroup>()?;
    module.add_class::<PySpinSign>()?;
    module.add_class::<PySpinDoubleCover>()
}

/// The intrinsic action of rotations and time reversal on spin.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Spin",
    module = "symrs.condmat.symmetry"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PySpin {
    Spinless,
    Half,
}

impl From<PySpin> for sym::Spin {
    fn from(value: PySpin) -> Self {
        match value {
            PySpin::Spinless => Self::Spinless,
            PySpin::Half => Self::Half,
        }
    }
}

/// A magnetic little co-group and its normalized antiunitary-twisted factor system.
#[pyclass(
    frozen,
    name = "ProjectiveLittleGroup",
    module = "symrs.condmat.symmetry"
)]
struct PyProjectiveLittleGroup(sym::ProjectiveLittleGroup);

#[pymethods]
impl PyProjectiveLittleGroup {
    /// Keeps exactly those operations fixing momentum modulo Z^3.
    #[new]
    fn new(
        py: Python<'_>,
        group: &PyMagneticGroup,
        momentum: [Bound<'_, PyAny>; 3],
        spin: PySpin,
    ) -> PyResult<Self> {
        let momentum = rational_triple(&momentum)?;
        py.detach(|| sym::ProjectiveLittleGroup::new(&group.0, momentum, spin.into()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The canonical momentum coset representative as three Fractions.
    #[getter]
    fn momentum(&self, py: Python<'_>) -> PyResult<Fraction3> {
        fractions3(py, self.0.momentum())
    }

    /// One Seitz representative per little co-group element.
    #[getter]
    fn representatives(&self) -> Vec<PySeitz> {
        self.0
            .representatives()
            .iter()
            .cloned()
            .map(PySeitz)
            .collect()
    }

    /// Returns (gh, f(g,h)) for U_g U_h = exp(2πi f(g,h)) U_gh, or None for an
    /// out-of-range index. The phase is a Fraction in [0, 1).
    fn multiply(
        &self,
        py: Python<'_>,
        left: usize,
        right: usize,
    ) -> PyResult<Option<(usize, Py<PyAny>)>> {
        let product = py.detach(|| {
            self.0
                .multiply(left, right)
                .map(|(index, turns)| (index, turns.clone()))
        });
        match product {
            Some((index, turns)) => Ok(Some((index, fraction(py, &turns)?))),
            None => Ok(None),
        }
    }

    /// Checks normalization, associativity, and the exact twisted cocycle identity.
    fn verify_twisted_cocycle(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_twisted_cocycle())
    }

    /// Whether this antiunitary element squares to -I on the Bloch fiber.
    fn certifies_kramers(&self, py: Python<'_>, index: usize) -> bool {
        py.detach(|| self.0.certifies_kramers(index))
    }

    /// Whether two unitary elements commute but anticommute on the Bloch fiber.
    fn certifies_anticommuting_pair(&self, py: Python<'_>, left: usize, right: usize) -> bool {
        py.detach(|| self.0.certifies_anticommuting_pair(left, right))
    }

    /// Certifies energy-eigenspace dimension divisible by four at this momentum.
    fn certifies_fourfold_sticking(
        &self,
        py: Python<'_>,
        splitter: usize,
        exchange: usize,
        kramers: usize,
    ) -> bool {
        py.detach(|| {
            self.0
                .certifies_fourfold_sticking(splitter, exchange, kramers)
        })
    }

    fn _repr_html_(&self) -> String {
        card(
            "Projective little group",
            "Exact momentum stabilizer",
            &[
                ("Momentum", {
                    let [x, y, z] = self.0.momentum();
                    format!("({x}, {y}, {z})")
                }),
                (
                    "Representative count",
                    self.0.representatives().len().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.0.momentum();
        format!(
            "ProjectiveLittleGroup(momentum=({x}, {y}, {z}), order={})",
            self.0.representatives().len(),
        )
    }
}

/// The central sign of a lift relative to the canonical quaternion section.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "SpinSign",
    module = "symrs.condmat.symmetry"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PySpinSign {
    Positive,
    Negative,
}

impl From<PySpinSign> for sym::SpinSign {
    fn from(value: PySpinSign) -> Self {
        match value {
            PySpinSign::Positive => Self::Positive,
            PySpinSign::Negative => Self::Negative,
        }
    }
}

impl From<sym::SpinSign> for PySpinSign {
    fn from(value: sym::SpinSign) -> Self {
        match value {
            sym::SpinSign::Positive => Self::Positive,
            sym::SpinSign::Negative => Self::Negative,
        }
    }
}

/// Exact spin-half lifts in an invariant positive-definite lattice metric.
#[pyclass(frozen, name = "SpinDoubleCover", module = "symrs.condmat.symmetry")]
struct PySpinDoubleCover(sym::SpinDoubleCover);

#[pymethods]
impl PySpinDoubleCover {
    #[new]
    fn new(py: Python<'_>, group: &PyPointGroup) -> Self {
        Self(py.detach(|| sym::SpinDoubleCover::new(&group.0)))
    }

    /// The signed squares of the normalized (w, x, y, z) components as four
    /// Fractions, or None for a rotation outside the point group.
    fn quaternion_signed_squares(
        &self,
        py: Python<'_>,
        rotation: &PyRotation,
        sign: PySpinSign,
    ) -> PyResult<Option<Fraction4>> {
        let squares = py.detach(|| self.0.quaternion_signed_squares(&rotation.0, sign.into()));
        squares.map(|values| fractions4(py, &values)).transpose()
    }

    /// The sign in lift(left) lift(right) = sign lift(left right), or None for a nonmember.
    fn product_sign(&self, left: &PyRotation, right: &PyRotation) -> Option<PySpinSign> {
        self.0.product_sign(&left.0, &right.0).map(PySpinSign::from)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Spin double cover",
            "Exact axial pullback of SU(2) → SO(3)",
            &[(
                "Base point-group order",
                self.0.base_group_order().to_string(),
            )],
        )
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.symmetry.SpinDoubleCover>"
    }
}
