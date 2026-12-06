//! Molecular point-group character tables and symmetry-adapted combinations.

use pyo3::prelude::*;
use symrs_amo_optics::amo::point_group::{self, PermutationRepresentation};

use crate::coerce::fraction;
use crate::display::html::{card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    super::angular::register(module)?;
    super::integrals::register(module)?;
    module.add_class::<PointGroup>()?;
    module.add_class::<CharacterTable>()?;
    module.add_class::<Irrep>()?;
    module.add_class::<Sign>()?;
    module.add_class::<SignedPermutation>()?;
    module.add_class::<VibrationalMode>()?;
    module.add(
        "__doc__",
        "Atomic angular momentum, molecular symmetry and exact Gaussian orbital integrals.",
    )
}

/// Molecular point groups with built-in character tables.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.amo_optics.amo")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PointGroup {
    C2v,
    C3v,
    D2h,
    D3h,
    Td,
    Oh,
}

#[pymethods]
impl PointGroup {
    fn table(&self) -> CharacterTable {
        CharacterTable(*self)
    }

    fn _repr_html_(&self) -> String {
        self.table()._repr_html_()
    }
}

/// Conjugacy classes, irreducible characters and symmetry projections.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct CharacterTable(PointGroup);

#[pymethods]
impl CharacterTable {
    #[getter]
    fn order(&self) -> usize {
        self.native().order()
    }

    /// Class labels and sizes in table order, with the identity first.
    #[getter]
    fn classes(&self) -> Vec<(&'static str, usize)> {
        self.native()
            .classes()
            .iter()
            .map(|class| (class.label(), class.size()))
            .collect()
    }

    #[getter]
    fn irreps(&self) -> Vec<Irrep> {
        self.native().irreps().iter().copied().map(Irrep).collect()
    }

    fn irrep(&self, label: &str) -> Option<Irrep> {
        self.native().irrep(label).map(Irrep)
    }

    fn decompose(&self, characters: Vec<i64>) -> PyResult<Vec<(Irrep, u64)>> {
        let multiplicities = self.native().decompose(&characters).map_err(symrs_error)?;
        Ok(multiplicities
            .into_iter()
            .map(|(irrep, copies)| (Irrep(irrep), copies))
            .collect())
    }

    /// Whether an irrep is infrared and Raman active, respectively.
    fn vibrational_activity(&self, irrep: &str) -> PyResult<(bool, bool)> {
        let activity = self
            .native()
            .vibrational_activity(irrep)
            .map_err(symrs_error)?;
        Ok((activity.infrared, activity.raman))
    }

    fn vibrational_modes(&self, fixed_atoms: Vec<u32>) -> PyResult<Vec<VibrationalMode>> {
        let modes = self
            .native()
            .vibrational_modes(&fixed_atoms)
            .map_err(symrs_error)?;
        Ok(modes.into_iter().map(VibrationalMode).collect())
    }

    /// Project a basis vector onto an irrep; group actions by conjugacy class.
    fn project_basis_vector(
        &self,
        py: Python<'_>,
        actions: Vec<Vec<SignedPermutation>>,
        irrep: &str,
        seed: usize,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let actions = native_actions(actions);
        let coefficients = py
            .detach(|| {
                PermutationRepresentation::new(self.0.into(), &actions)?
                    .project_basis_vector(irrep, seed)
            })
            .map_err(symrs_error)?;
        coefficients
            .iter()
            .map(|value| fraction(py, value))
            .collect()
    }

    /// Basis of the projected subspace as unnormalized exact rational combinations.
    fn salc_basis(
        &self,
        py: Python<'_>,
        actions: Vec<Vec<SignedPermutation>>,
        irrep: &str,
    ) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let actions = native_actions(actions);
        let basis = py
            .detach(|| PermutationRepresentation::new(self.0.into(), &actions)?.salc_basis(irrep))
            .map_err(symrs_error)?;
        basis
            .iter()
            .map(|vector| vector.iter().map(|value| fraction(py, value)).collect())
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let native = self.native();
        let mut headers = vec!["Irrep"];
        headers.extend(native.classes().iter().map(|class| class.label()));
        let sizes = std::iter::once("Class size".to_owned())
            .chain(
                native
                    .classes()
                    .iter()
                    .map(|class| class.size().to_string()),
            )
            .collect();
        let rows: Vec<_> = std::iter::once(sizes)
            .chain(native.irreps().iter().map(|irrep| {
                std::iter::once(irrep.label().to_owned())
                    .chain(irrep.characters().iter().map(ToString::to_string))
                    .collect()
            }))
            .collect();
        card(
            "Character table",
            "Molecular point group",
            &[("Group order", native.order().to_string())],
        ) + &table(&headers, &rows)
    }

    fn __repr__(&self) -> String {
        format!("CharacterTable(PointGroup.{:?})", self.0)
    }
}

/// Irreducible character and its dimension.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct Irrep(point_group::Irrep);

#[pymethods]
impl Irrep {
    #[getter]
    fn label(&self) -> &'static str {
        self.0.label()
    }

    #[getter]
    fn dimension(&self) -> u8 {
        self.0.dimension()
    }

    #[getter]
    fn characters(&self) -> Vec<i8> {
        self.0.characters().to_vec()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Irreducible representation",
            "Characters in conjugacy class order",
            &[
                ("Label", self.0.label().to_owned()),
                ("Dimension", self.0.dimension().to_string()),
                (
                    "Characters",
                    self.0
                        .characters()
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Irrep(label={:?}, dimension={})",
            self.0.label(),
            self.0.dimension()
        )
    }
}

/// Sign with which an operation maps one basis vector to another.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.amo_optics.amo")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sign {
    Positive,
    Negative,
}

/// A molecular symmetry operation acting on an ordered basis.
#[pyclass(frozen, from_py_object, module = "symrs.amo_optics.amo")]
#[derive(Clone)]
struct SignedPermutation(point_group::SignedPermutation);

#[pymethods]
impl SignedPermutation {
    #[new]
    fn new(images: Vec<(usize, Sign)>) -> PyResult<Self> {
        let images = images
            .into_iter()
            .map(|(target, sign)| (target, sign.into()))
            .collect();
        point_group::SignedPermutation::new(images)
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .images()
            .iter()
            .enumerate()
            .map(|(index, (target, sign))| {
                vec![
                    index.to_string(),
                    target.to_string(),
                    match sign {
                        point_group::Sign::Positive => "+1",
                        point_group::Sign::Negative => "−1",
                    }
                    .to_owned(),
                ]
            })
            .collect();
        table(&["Basis index", "Image index", "Sign"], &rows)
    }

    fn __repr__(&self) -> &'static str {
        "SignedPermutation()"
    }
}

/// An irrep in the vibrational representation, with multiplicity and activity.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct VibrationalMode(point_group::VibrationalMode);

#[pymethods]
impl VibrationalMode {
    #[getter]
    fn irrep(&self) -> Irrep {
        Irrep(self.0.irrep)
    }

    #[getter]
    fn multiplicity(&self) -> u64 {
        self.0.multiplicity
    }

    #[getter]
    fn infrared(&self) -> bool {
        self.0.activity.infrared
    }

    #[getter]
    fn raman(&self) -> bool {
        self.0.activity.raman
    }

    fn _repr_html_(&self) -> String {
        card(
            "Vibrational mode",
            "Selection rules in the molecular point group",
            &[
                (
                    "Irreducible representation",
                    self.0.irrep.label().to_owned(),
                ),
                ("Multiplicity", self.0.multiplicity.to_string()),
                ("Infrared active", self.0.activity.infrared.to_string()),
                ("Raman active", self.0.activity.raman.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "VibrationalMode(irrep={:?}, multiplicity={})",
            self.0.irrep.label(),
            self.0.multiplicity
        )
    }
}

impl CharacterTable {
    fn native(&self) -> &'static point_group::CharacterTable {
        point_group::PointGroup::from(self.0).table()
    }
}

impl From<PointGroup> for point_group::PointGroup {
    fn from(value: PointGroup) -> Self {
        match value {
            PointGroup::C2v => Self::C2v,
            PointGroup::C3v => Self::C3v,
            PointGroup::D2h => Self::D2h,
            PointGroup::D3h => Self::D3h,
            PointGroup::Td => Self::Td,
            PointGroup::Oh => Self::Oh,
        }
    }
}

impl From<Sign> for point_group::Sign {
    fn from(value: Sign) -> Self {
        match value {
            Sign::Positive => Self::Positive,
            Sign::Negative => Self::Negative,
        }
    }
}

fn native_actions(
    actions: Vec<Vec<SignedPermutation>>,
) -> Vec<Vec<point_group::SignedPermutation>> {
    actions
        .into_iter()
        .map(|class| class.into_iter().map(|op| op.0).collect())
        .collect()
}
