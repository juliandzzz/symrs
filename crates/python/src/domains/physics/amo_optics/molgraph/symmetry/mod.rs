//! BSGS symmetry certificates, Pólya actions, and signed stereochemistry.

use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs::math::{
    combinatorics::polya::{CycleIndex, PolyaLimits},
    group_theory::BsgsGroup,
};

use super::{MolecularGraph, native};
use crate::coerce::{Variable, fraction, variables};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MolecularSymmetry>()?;
    module.add_class::<SubstitutionCycleIndex>()?;
    module.add_class::<Stereocenter>()?;
    module.add_class::<StereoConfiguration>()?;
    module.add_class::<Stereochemistry>()?;
    module.add_class::<CyclohexaneFaces>()?;
    module.add_function(wrap_pyfunction!(molecular_symmetry, module)?)?;
    module.add_function(wrap_pyfunction!(stereochemistry, module)?)
}

/// Full molecular automorphism group and the requested substitution action.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct MolecularSymmetry {
    group: BsgsGroup,
    index: CycleIndex,
}

#[pymethods]
impl MolecularSymmetry {
    #[getter]
    fn group_order(&self) -> BigUint {
        self.group.order().clone()
    }

    #[getter]
    fn base(&self) -> Vec<usize> {
        self.group.base().to_vec()
    }

    #[getter]
    fn strong_generators(&self) -> Vec<Vec<usize>> {
        self.group
            .strong_generators()
            .iter()
            .map(|p| p.images().to_vec())
            .collect()
    }

    #[getter]
    fn orbits(&self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.detach(|| self.group.orbits())
    }

    #[getter]
    fn cycle_index(&self) -> SubstitutionCycleIndex {
        SubstitutionCycleIndex(self.index.clone())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Molecular symmetry",
            "Base and strong generating set",
            &[
                ("Group order", self.group.order().to_string()),
                ("Atoms", self.group.degree().to_string()),
                ("Substitution sites", self.index.degree().to_string()),
            ],
        )
    }
}

/// Compute a constitution-preserving group and its Pólya substitution action.
#[pyfunction]
#[pyo3(signature = (graph, *, sites=None, max_atoms=None, max_automorphisms=None, max_search_steps=None))]
fn molecular_symmetry(
    py: Python<'_>,
    graph: &MolecularGraph,
    sites: Option<Vec<usize>>,
    max_atoms: Option<usize>,
    max_automorphisms: Option<usize>,
    max_search_steps: Option<usize>,
) -> PyResult<MolecularSymmetry> {
    let mut limits = native::MolecularSymmetryLimits::default();
    if let Some(max_atoms) = max_atoms {
        limits = limits.with_max_atoms(max_atoms);
    }
    if let Some(max_automorphisms) = max_automorphisms {
        limits = limits.with_max_automorphisms(max_automorphisms);
    }
    if let Some(max_search_steps) = max_search_steps {
        limits = limits.with_max_search_steps(max_search_steps);
    }
    py.detach(|| -> Result<_, native::MolGraphError> {
        let symmetry = native::molecular_symmetry(&graph.0, limits)?;
        let polya = PolyaLimits::default();
        let index = match sites {
            Some(sites) => symmetry.substitution_cycle_index(&sites, polya)?,
            None => symmetry.cycle_index(polya)?,
        };
        Ok(MolecularSymmetry {
            group: symmetry.group().clone(),
            index,
        })
    })
    .map_err(symrs_error)
}

/// Exact cycle types of a finite substitution action, including fixed points.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct SubstitutionCycleIndex(CycleIndex);

#[pymethods]
impl SubstitutionCycleIndex {
    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Vec<usize>, Py<PyAny>)>> {
        self.0
            .terms()
            .map(|(cycles, coefficient)| Ok((cycles.to_vec(), fraction(py, &coefficient)?)))
            .collect()
    }

    fn count_colorings(&self, py: Python<'_>, colors: usize) -> BigUint {
        py.detach(|| self.0.count_colorings(colors))
    }

    fn inventory(&self, py: Python<'_>, colors: Vec<Variable>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .inventory(&variables(colors), PolyaLimits::default())
                .map(|p| PyExpr::from_expr(p.to_expr()))
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Pólya cycle index",
            "Exact substitution action",
            &[
                ("Degree", self.0.degree().to_string()),
                ("Cycle types", self.0.terms().len().to_string()),
            ],
        )
    }
}

/// An ordered ligand frame for a tetrahedral carbon or a carbon–carbon alkene.
#[pyclass(eq, from_py_object, frozen, module = "symrs.amo_optics.molgraph")]
#[derive(Clone, Copy, PartialEq)]
struct Stereocenter(native::Stereocenter);

#[pymethods]
impl Stereocenter {
    #[staticmethod]
    fn tetrahedral(atom: usize, ligands: [usize; 4]) -> Self {
        Self(native::Stereocenter::Tetrahedral { atom, ligands })
    }

    #[staticmethod]
    fn alkene(endpoints: [usize; 2], ligands: [[usize; 2]; 2]) -> Self {
        Self(native::Stereocenter::Alkene { endpoints, ligands })
    }

    fn _repr_html_(&self) -> String {
        let (kind, sites, ligands) = match self.0 {
            native::Stereocenter::Tetrahedral { atom, ligands } => {
                ("Tetrahedral", atom.to_string(), format!("{ligands:?}"))
            }
            native::Stereocenter::Alkene { endpoints, ligands } => {
                ("Alkene", format!("{endpoints:?}"), format!("{ligands:?}"))
            }
        };
        html::card(
            "Stereocenter",
            kind,
            &[("Sites", sites), ("Ligand frame", ligands)],
        )
    }
}

/// Orientation relative to a supplied ligand frame, not a CIP assignment.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    module = "symrs.amo_optics.molgraph"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum StereoConfiguration {
    Reference,
    Inverted,
}

/// Certified stereocenters and the action relating their orientations.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct Stereochemistry(native::Stereochemistry);

#[pymethods]
impl Stereochemistry {
    #[getter]
    fn centers(&self) -> Vec<Stereocenter> {
        self.0.centers().iter().copied().map(Stereocenter).collect()
    }

    fn count_stereoisomers(&self, py: Python<'_>) -> BigUint {
        py.detach(|| self.0.count_stereoisomers())
    }

    fn equivalent(
        &self,
        py: Python<'_>,
        left: Vec<StereoConfiguration>,
        right: Vec<StereoConfiguration>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let native = |orientations: Vec<StereoConfiguration>| {
                orientations
                    .into_iter()
                    .map(|orientation| match orientation {
                        StereoConfiguration::Reference => native::StereoConfiguration::Reference,
                        StereoConfiguration::Inverted => native::StereoConfiguration::Inverted,
                    })
                    .collect::<Vec<_>>()
            };
            self.0.equivalent(&native(left), &native(right))
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        html::card(
            "Molecular stereochemistry",
            "Signed action on certified centers",
            &[
                ("Centers", self.0.centers().len().to_string()),
                ("Stereoisomers", self.count_stereoisomers(py).to_string()),
            ],
        )
    }
}

/// Certify supplied carbon stereocenters and derive their configuration equivalence.
#[pyfunction]
fn stereochemistry(
    py: Python<'_>,
    graph: &MolecularGraph,
    centers: Vec<Stereocenter>,
) -> PyResult<Stereochemistry> {
    py.detach(|| {
        let symmetry =
            native::molecular_symmetry(&graph.0, native::MolecularSymmetryLimits::default())?;
        native::stereochemistry(
            &symmetry,
            centers.into_iter().map(|center| center.0).collect(),
        )
    })
    .map(Stereochemistry)
    .map_err(symrs_error)
}

/// Proper rotations of twelve up/down slots in a planar cyclohexane model.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct CyclohexaneFaces(native::CyclohexaneFaces);

#[pymethods]
impl CyclohexaneFaces {
    #[new]
    fn new() -> PyResult<Self> {
        native::CyclohexaneFaces::new()
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn group_order(&self) -> BigUint {
        self.0.group().order().clone()
    }

    fn cycle_index(&self, py: Python<'_>) -> PyResult<SubstitutionCycleIndex> {
        py.detach(|| self.0.cycle_index(PolyaLimits::default()))
            .map(SubstitutionCycleIndex)
            .map_err(symrs_error)
    }

    fn orbit_representative(&self, coloring: [u32; 12]) -> PyResult<Vec<u32>> {
        self.0
            .orbit_representative(&coloring)
            .map(|result| result.to_vec())
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn mirror(coloring: [u32; 12]) -> Vec<u32> {
        native::CyclohexaneFaces::mirror(&coloring).to_vec()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Cyclohexane face action",
            "Proper rotations of a planar ring",
            &[
                ("Group order", self.0.group().order().to_string()),
                ("Slots", self.0.group().degree().to_string()),
            ],
        )
    }
}
