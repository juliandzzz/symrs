//! Exact finite permutation groups and characters.
use crate::coerce::fractions;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigUint;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::{
    Permutation,
    combinatorics::polya::{CycleIndex, PolyaLimits},
    group_theory::{BsgsGroup, CharacterTable, ConjugacyClass, GroupStructureLimits},
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPermutation>()?;
    module.add_class::<PyFiniteGroup>()?;
    module.add_class::<PyCharacterTable>()?;
    Ok(())
}

#[pyclass(frozen, name = "Permutation", module = "symrs.algebra")]
struct PyPermutation(Permutation);

#[pymethods]
impl PyPermutation {
    #[new]
    fn new(images: Vec<usize>) -> PyResult<Self> {
        Permutation::new(images).map(Self).map_err(symrs_error)
    }
    #[getter]
    fn images(&self) -> Vec<usize> {
        self.0.images().to_vec()
    }
    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }
    fn is_even(&self) -> bool {
        self.0.is_even()
    }
    fn apply(&self, point: usize) -> PyResult<usize> {
        self.0.apply(point).map_err(symrs_error)
    }
    fn compose(&self, right: &Self) -> PyResult<Self> {
        self.0.compose(&right.0).map(Self).map_err(symrs_error)
    }
    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\left[{}\right]",
            self.0
                .images()
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

#[pyclass(frozen, name = "FiniteGroup", module = "symrs.algebra")]
pub(super) struct PyFiniteGroup(BsgsGroup);

#[pymethods]
impl PyFiniteGroup {
    #[staticmethod]
    fn from_generators(
        py: Python<'_>,
        degree: usize,
        generators: Vec<PyRef<'_, PyPermutation>>,
    ) -> PyResult<Self> {
        let generators: Vec<_> = generators.into_iter().map(|g| g.0.clone()).collect();
        py.detach(|| BsgsGroup::new(degree, &generators))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn symmetric(py: Python<'_>, degree: usize) -> PyResult<Self> {
        py.detach(|| standard_group(degree, GroupFamily::Symmetric))
            .map(Self)
    }
    #[staticmethod]
    fn alternating(py: Python<'_>, degree: usize) -> PyResult<Self> {
        py.detach(|| standard_group(degree, GroupFamily::Alternating))
            .map(Self)
    }
    #[staticmethod]
    fn cyclic(py: Python<'_>, degree: usize) -> PyResult<Self> {
        py.detach(|| standard_group(degree, GroupFamily::Cyclic))
            .map(Self)
    }
    #[staticmethod]
    fn dihedral(py: Python<'_>, degree: usize) -> PyResult<Self> {
        py.detach(|| standard_group(degree, GroupFamily::Dihedral))
            .map(Self)
    }
    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }
    #[getter]
    fn order(&self) -> BigUint {
        self.0.order().clone()
    }
    fn contains(&self, permutation: &PyPermutation) -> bool {
        self.0.contains(&permutation.0)
    }
    fn orbits(&self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.detach(|| self.0.orbits())
    }
    fn conjugacy_classes(&self, py: Python<'_>) -> PyResult<Vec<(PyPermutation, usize)>> {
        py.detach(|| self.0.conjugacy_classes(GroupStructureLimits::default()))
            .map(|classes| class_rows(&classes))
            .map_err(symrs_error)
    }
    fn character_table(&self, py: Python<'_>) -> PyResult<PyCharacterTable> {
        py.detach(|| CharacterTable::new(&self.0))
            .map(PyCharacterTable)
            .map_err(symrs_error)
    }
    fn sylow_subgroup(&self, py: Python<'_>, prime: u64) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .sylow_subgroup(prime, GroupStructureLimits::default())
        })
        .map(Self)
        .map_err(symrs_error)
    }
    fn burnside_orbit_count(&self, py: Python<'_>, colors: usize) -> PyResult<BigUint> {
        py.detach(|| {
            self.cycle_index()
                .map(|index| index.count_colorings(colors))
        })
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Finite permutation group",
            "Base and strong generators",
            &[
                ("Degree", self.0.degree().to_string()),
                ("Order", self.0.order().to_string()),
                ("Base", format!("{:?}", self.0.base())),
            ],
        )
    }
}

impl PyFiniteGroup {
    pub(super) fn cycle_index(&self) -> PyResult<CycleIndex> {
        CycleIndex::from_group(&self.0, PolyaLimits::default()).map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "CharacterTable", module = "symrs.algebra")]
struct PyCharacterTable(CharacterTable);

#[pymethods]
impl PyCharacterTable {
    #[getter]
    fn classes(&self) -> Vec<(PyPermutation, usize)> {
        class_rows(self.0.classes())
    }
    fn verify_row_orthogonality(&self) -> bool {
        self.0.verify_row_orthogonality()
    }
    fn verify_column_orthogonality(&self) -> bool {
        self.0.verify_column_orthogonality()
    }
    #[getter]
    fn irreducibles(&self, py: Python<'_>) -> PyResult<Vec<Vec<CyclotomicValue>>> {
        self.0
            .irreducibles()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| {
                        let coefficients = fractions(py, v.coefficients().iter())?;
                        Ok((v.conductor(), coefficients))
                    })
                    .collect()
            })
            .collect()
    }
    fn _repr_html_(&self) -> String {
        let classes: Vec<_> = self
            .0
            .classes()
            .iter()
            .map(|c| format!("{:?} ({})", c.representative().images(), c.size()))
            .collect();
        let headers: Vec<_> = classes.iter().map(String::as_str).collect();
        let rows: Vec<_> = self
            .0
            .irreducibles()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| format!("ζ{}: {:?}", value.conductor(), value.coefficients()))
                    .collect()
            })
            .collect();
        html::table(&headers, &rows)
    }
}

type CyclotomicValue = (usize, Vec<Py<PyAny>>);

fn class_rows(classes: &[ConjugacyClass]) -> Vec<(PyPermutation, usize)> {
    classes
        .iter()
        .map(|c| (PyPermutation(c.representative().clone()), c.size()))
        .collect()
}

enum GroupFamily {
    Symmetric,
    Alternating,
    Cyclic,
    Dihedral,
}

fn standard_group(degree: usize, family: GroupFamily) -> PyResult<BsgsGroup> {
    if (degree < 3 && matches!(family, GroupFamily::Dihedral))
        || (degree == 0 && matches!(family, GroupFamily::Cyclic))
    {
        return Err(PyValueError::new_err(
            "degree must be at least 1 for cyclic or 3 for dihedral actions",
        ));
    }
    // A transitive action stores up to `degree` dense transversal permutations.
    if degree.saturating_mul(degree) > (1 << 30) / size_of::<usize>() {
        return Err(PyValueError::new_err("group transversal exceeds one GiB"));
    }
    let mut generators = Vec::new();
    if degree >= 2 && !matches!(family, GroupFamily::Alternating) {
        generators.push(
            Permutation::new((1..degree).chain([0]).collect::<Vec<_>>()).map_err(symrs_error)?,
        );
    }
    match family {
        GroupFamily::Symmetric if degree >= 2 => {
            let mut images: Vec<_> = (0..degree).collect();
            images.swap(0, 1);
            generators.push(Permutation::new(images).map_err(symrs_error)?);
        }
        GroupFamily::Alternating => {
            for i in 2..degree {
                symrs::check_cancelled().map_err(symrs_error)?;
                let mut images: Vec<_> = (0..degree).collect();
                (images[0], images[1], images[i]) = (1, i, 0);
                generators.push(Permutation::new(images).map_err(symrs_error)?);
            }
        }
        GroupFamily::Dihedral => {
            generators.push(
                Permutation::new(
                    (0..degree)
                        .map(|i| (degree - i) % degree)
                        .collect::<Vec<_>>(),
                )
                .map_err(symrs_error)?,
            );
        }
        _ => {}
    }
    BsgsGroup::new(degree, &generators).map_err(symrs_error)
}
