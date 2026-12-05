//! Exact crystallographic symmetry in primitive fractional coordinates.

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_condmat::symmetry as sym;

use crate::coerce::{fraction, rational};
use crate::core::latex::{bmatrix, inline_math, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

mod indicators;
mod projective;

type Fraction3 = (Py<PyAny>, Py<PyAny>, Py<PyAny>);
type Fraction4 = (Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>);

/// Registers the crystallographic symmetry operators on the condmat submodule.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRotation>()?;
    module.add_class::<PyCrystalPointGroup>()?;
    module.add_class::<PyPointGroup>()?;
    module.add_class::<PySeitz>()?;
    module.add_class::<PySpatialKind>()?;
    module.add_class::<PyMagneticGroup>()?;
    projective::register(module)?;
    indicators::register(module)?;
    module.add(
        "__doc__",
        "Exact crystallographic and magnetic symmetry. Fractional-vector arguments are length-3 sequences of exact rationals; fixed-size outputs are tuples of fractions.Fraction.",
    )?;
    Ok(())
}

/// An integral unimodular lattice rotation on direct fractional coordinates.
#[pyclass(frozen, eq, name = "Rotation", module = "symrs.condmat.symmetry")]
#[derive(Clone, PartialEq, Eq)]
struct PyRotation(sym::Rotation);

#[pymethods]
impl PyRotation {
    /// Three rows of three integers; the determinant must be ±1.
    #[new]
    fn new(entries: [[BigInt; 3]; 3]) -> PyResult<Self> {
        sym::Rotation::new(entries).map(Self).map_err(symrs_error)
    }

    #[staticmethod]
    fn identity() -> Self {
        Self(sym::Rotation::identity())
    }

    /// The 3x3 integer matrix as a list of three lists of three ints.
    #[getter]
    fn matrix(&self) -> [[BigInt; 3]; 3] {
        self.0.matrix().clone()
    }

    #[getter]
    fn is_proper(&self) -> bool {
        self.0.is_proper()
    }

    fn multiply(&self, rhs: &PyRotation) -> Self {
        Self(self.0.multiply(&rhs.0))
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// Finite order, or None for an infinite-order automorphism.
    #[getter]
    fn order(&self) -> Option<usize> {
        self.0.order()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"R = {}",
            bmatrix(
                self.0
                    .matrix()
                    .iter()
                    .map(|row| row.iter().map(ToString::to_string))
            )
        ))
    }

    fn __repr__(&self) -> String {
        format!("Rotation({:?})", self.0.matrix())
    }
}

macro_rules! crystal_point_groups {
    ($($variant:ident),* $(,)?) => {
        /// One of the 32 crystallographic point-group types in Schoenflies notation.
        #[pyclass(eq, frozen, name = "CrystalPointGroup", module = "symrs.condmat.symmetry")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum PyCrystalPointGroup {
            $($variant,)*
        }

        impl From<PyCrystalPointGroup> for sym::CrystalPointGroup {
            fn from(value: PyCrystalPointGroup) -> Self {
                match value {
                    $(PyCrystalPointGroup::$variant => Self::$variant,)*
                }
            }
        }

        impl From<sym::CrystalPointGroup> for PyCrystalPointGroup {
            fn from(value: sym::CrystalPointGroup) -> Self {
                match value {
                    $(sym::CrystalPointGroup::$variant => Self::$variant,)*
                }
            }
        }
    };
}

crystal_point_groups!(
    C1, Ci, C2, Cs, C2h, D2, C2v, D2h, C4, S4, C4h, D4, C4v, D2d, D4h, C3, C3i, D3, C3v, D3d, C6,
    C3h, C6h, D6, C6v, D3h, D6h, T, Th, O, Td, Oh,
);

#[pymethods]
impl PyCrystalPointGroup {
    /// Looks up a class by its short Hermann–Mauguin symbol, e.g. "4mm".
    #[staticmethod]
    fn from_symbol(symbol: &str) -> PyResult<Self> {
        sym::CrystalPointGroup::ALL
            .into_iter()
            .find(|class| class.symbol() == symbol)
            .map(Self::from)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown short Hermann–Mauguin symbol {symbol:?}; available: {}",
                    Self::symbols().join(", ")
                ))
            })
    }

    /// The 32 short Hermann–Mauguin symbols in catalog order.
    #[staticmethod]
    fn symbols() -> Vec<&'static str> {
        sym::CrystalPointGroup::ALL
            .iter()
            .map(|class| class.symbol())
            .collect()
    }

    /// All 32 classes in catalog order.
    #[staticmethod]
    fn all() -> Vec<Self> {
        sym::CrystalPointGroup::ALL
            .into_iter()
            .map(Self::from)
            .collect()
    }

    /// The short Hermann–Mauguin symbol.
    #[getter]
    fn symbol(&self) -> &'static str {
        sym::CrystalPointGroup::from(*self).symbol()
    }

    /// Integral generators in representative primitive bases.
    fn generators(&self) -> Vec<PyRotation> {
        sym::CrystalPointGroup::from(*self)
            .generators()
            .into_iter()
            .map(PyRotation)
            .collect()
    }

    /// The exact finite point-group closure.
    fn group(&self) -> PyPointGroup {
        PyPointGroup(sym::CrystalPointGroup::from(*self).group())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Crystal point group",
            "Hermann–Mauguin classification",
            &[("Symbol", self.symbol().to_owned())],
        )
    }
}

/// A finite subgroup of GL(3, Z), generated by integral rotations.
#[pyclass(frozen, eq, name = "PointGroup", module = "symrs.condmat.symmetry")]
#[derive(Clone, PartialEq, Eq)]
struct PyPointGroup(sym::PointGroup);

#[pymethods]
impl PyPointGroup {
    /// Enumerates the exact closure of the supplied rotations.
    #[new]
    fn new(py: Python<'_>, generators: Vec<PyRef<'_, PyRotation>>) -> PyResult<Self> {
        let generators: Vec<_> = generators.iter().map(|op| op.0.clone()).collect();
        py.detach(|| sym::PointGroup::generated_by(&generators))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Rotations in deterministic ascending matrix order; includes the identity.
    #[getter]
    fn rotations(&self) -> Vec<PyRotation> {
        self.0
            .rotations()
            .map(|op| PyRotation(op.clone()))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.0.rotations().len()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Point group",
            "Exact lattice symmetries",
            &[
                ("Order", self.0.rotations().len().to_string()),
                (
                    "Proper operations",
                    self.0
                        .rotations()
                        .filter(|r| r.is_proper())
                        .count()
                        .to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("PointGroup(order={})", self.__len__())
    }
}

/// An affine operation x ↦ R x + t with an optional time-reversal tag.
#[pyclass(frozen, eq, name = "Seitz", module = "symrs.condmat.symmetry")]
#[derive(Clone, PartialEq, Eq)]
struct PySeitz(sym::Seitz);

#[pymethods]
impl PySeitz {
    /// Translation is a length-3 sequence of exact rationals and is reduced to [0, 1)^3.
    #[new]
    #[pyo3(signature = (rotation, translation, antiunitary = false))]
    fn new(
        rotation: &PyRotation,
        translation: [Bound<'_, PyAny>; 3],
        antiunitary: bool,
    ) -> PyResult<Self> {
        sym::Seitz::new(rotation.0.clone(), rationals(translation)?, antiunitary)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn identity() -> Self {
        Self(sym::Seitz::identity())
    }

    #[getter]
    fn rotation(&self) -> PyRotation {
        PyRotation(self.0.rotation().clone())
    }

    /// The canonical translation coset representative as three Fractions.
    #[getter]
    fn translation(&self, py: Python<'_>) -> PyResult<Fraction3> {
        fractions3(py, self.0.translation())
    }

    #[getter]
    fn is_antiunitary(&self) -> bool {
        self.0.is_antiunitary()
    }

    /// Composition in the quotient, applying rhs first.
    fn multiply(&self, rhs: &PySeitz) -> Self {
        Self(self.0.multiply(&rhs.0))
    }

    /// Returns (product, carry) with carry the removed integer lattice translation.
    fn multiply_with_carry(
        &self,
        py: Python<'_>,
        rhs: &PySeitz,
    ) -> (PySeitz, (BigInt, BigInt, BigInt)) {
        let (op, [x, y, z]) = py.detach(|| self.0.multiply_with_carry(&rhs.0));
        (Self(op), (x, y, z))
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// Unreduced reciprocal action (-1)^antiunitary R^(-T) k as three Fractions.
    fn act_on_momentum(
        &self,
        py: Python<'_>,
        momentum: [Bound<'_, PyAny>; 3],
    ) -> PyResult<Fraction3> {
        let momentum = rationals(momentum)?;
        let image = py
            .detach(|| self.0.act_on_momentum(&momentum))
            .map_err(symrs_error)?;
        fractions3(py, &image)
    }

    /// Classifies the spatial part, ignoring time reversal.
    fn spatial_kind(&self, py: Python<'_>) -> PyResult<PySpatialKind> {
        py.detach(|| self.0.spatial_kind())
            .map(PySpatialKind::from)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let rotation = bmatrix(
            self.0
                .rotation()
                .matrix()
                .iter()
                .map(|row| row.iter().map(ToString::to_string)),
        );
        let translation = bmatrix(self.0.translation().iter().map(|x| [rational_latex(x)]));
        inline_math(&format!(
            r"\left\{{\,{}\mid {}\,\right\}}{}",
            rotation,
            translation,
            if self.0.is_antiunitary() {
                r"\,\mathcal{T}"
            } else {
                ""
            }
        ))
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.0.translation();
        format!(
            "Seitz(rotation={:?}, translation=({x}, {y}, {z}), antiunitary={})",
            self.0.rotation().matrix(),
            self.0.is_antiunitary(),
        )
    }
}

/// Origin-independent spatial type of a Seitz coset. Complex enums are frozen in PyO3.
#[pyclass(eq, name = "SpatialKind", module = "symrs.condmat.symmetry")]
#[derive(Clone, Debug, PartialEq, Eq)]
enum PySpatialKind {
    Identity {},
    Translation {},
    Rotation { order: usize },
    Screw { order: usize },
    Reflection {},
    Glide {},
    Inversion {},
    Rotoinversion { order: usize },
}

#[pymethods]
impl PySpatialKind {
    fn __repr__(&self) -> String {
        format!("SpatialKind.{self:?}")
    }
}

impl From<sym::SpatialKind> for PySpatialKind {
    fn from(kind: sym::SpatialKind) -> Self {
        match kind {
            sym::SpatialKind::Identity => Self::Identity {},
            sym::SpatialKind::Translation => Self::Translation {},
            sym::SpatialKind::Rotation { order } => Self::Rotation { order },
            sym::SpatialKind::Screw { order } => Self::Screw { order },
            sym::SpatialKind::Reflection => Self::Reflection {},
            sym::SpatialKind::Glide => Self::Glide {},
            sym::SpatialKind::Inversion => Self::Inversion {},
            sym::SpatialKind::Rotoinversion { order } => Self::Rotoinversion { order },
        }
    }
}

/// A magnetic space group modulo its full unitary translation subgroup Z^3.
#[pyclass(frozen, name = "MagneticGroup", module = "symrs.condmat.symmetry")]
#[derive(Clone)]
struct PyMagneticGroup(sym::MagneticGroup);

#[pymethods]
impl PyMagneticGroup {
    /// Generates all distinct Seitz cosets; the identity is first.
    #[new]
    fn new(py: Python<'_>, generators: Vec<PyRef<'_, PySeitz>>) -> PyResult<Self> {
        let generators: Vec<_> = generators.iter().map(|op| op.0.clone()).collect();
        py.detach(|| sym::MagneticGroup::generated_by(&generators))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn point_group(&self) -> PyPointGroup {
        PyPointGroup(self.0.point_group().clone())
    }

    /// Operations in deterministic closure order; the identity is first.
    #[getter]
    fn operations(&self) -> Vec<PySeitz> {
        self.0.operations().iter().cloned().map(PySeitz).collect()
    }

    fn __len__(&self) -> usize {
        self.0.operations().len()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Magnetic group",
            "Seitz representatives modulo lattice translations",
            &[
                ("Order", self.0.operations().len().to_string()),
                (
                    "Antiunitary operations",
                    self.0
                        .operations()
                        .iter()
                        .filter(|op| op.is_antiunitary())
                        .count()
                        .to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("MagneticGroup(order={})", self.__len__())
    }
}

fn rationals([x, y, z]: [Bound<'_, PyAny>; 3]) -> PyResult<[BigRational; 3]> {
    Ok([rational(&x)?, rational(&y)?, rational(&z)?])
}

fn fractions3(py: Python<'_>, [x, y, z]: &[BigRational; 3]) -> PyResult<Fraction3> {
    Ok((fraction(py, x)?, fraction(py, y)?, fraction(py, z)?))
}

fn fractions4(py: Python<'_>, [w, x, y, z]: &[BigRational; 4]) -> PyResult<Fraction4> {
    Ok((
        fraction(py, w)?,
        fraction(py, x)?,
        fraction(py, y)?,
        fraction(py, z)?,
    ))
}
