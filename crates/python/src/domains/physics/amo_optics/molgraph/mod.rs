//! Labeled molecular graphs, topological descriptors, and exact π-electron models.

use std::num::NonZeroU16;

use num_bigint::BigUint;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::Symbol;
use symrs_algebra::UniPolynomial;
use symrs_amo_optics::amo::molgraph as native;

use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::{html, svg};
use crate::support::symrs_error;

mod huckel;
mod symmetry;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MolecularGraph>()?;
    module.add_class::<Atom>()?;
    module.add_class::<Bond>()?;
    module.add_class::<BondOrder>()?;
    module.add_class::<MatchingNumbers>()?;
    module.add_function(wrap_pyfunction!(matching_numbers, module)?)?;
    module.add_function(wrap_pyfunction!(wiener_index, module)?)?;
    symmetry::register(module)?;
    huckel::register(module)?;
    module.add(
        "__doc__",
        "Exact molecular graph symmetry, stereochemistry, and homogeneous Hückel theory.",
    )
}

/// An immutable graph of explicit atoms and undirected bonds.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct MolecularGraph(native::MolecularGraph);

#[pymethods]
impl MolecularGraph {
    #[new]
    fn new(py: Python<'_>, atoms: Vec<Atom>, bonds: Vec<Bond>) -> PyResult<Self> {
        py.detach(|| {
            native::MolecularGraph::new(
                atoms.into_iter().map(|atom| atom.0).collect(),
                bonds.into_iter().map(|bond| bond.0),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    fn atom(&self, index: usize) -> PyResult<Atom> {
        self.0.atom(index).map(Atom).map_err(symrs_error)
    }

    #[getter]
    fn bonds(&self) -> Vec<Bond> {
        self.0.bonds().map(Bond).collect()
    }

    fn bond_order(&self, a: usize, b: usize) -> Option<BondOrder> {
        self.0.bond_order(a, b).map(Into::into)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| -> Result<_, native::MolGraphError> {
            let nodes = (0..self.0.order())
                .map(|index| {
                    self.0
                        .atom(index)
                        .map(|atom| format!("{index}: Z={}", atom.atomic_number()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let edges = self
                .0
                .bonds()
                .map(|bond| {
                    let [a, b] = bond.endpoints();
                    (a, b, format!("{:?}", bond.order()), svg::Arrow::Undirected)
                })
                .collect::<Vec<_>>();
            Ok(svg::directed_graph_svg(
                "Molecular graph",
                &nodes,
                &edges,
                &[],
            ))
        })
        .map_err(symrs_error)
    }
}

/// Atomic number, optional isotope mass number, and formal charge.
#[pyclass(eq, from_py_object, frozen, module = "symrs.amo_optics.molgraph")]
#[derive(Clone, Copy, PartialEq)]
struct Atom(native::Atom);

#[pymethods]
impl Atom {
    #[new]
    #[pyo3(signature = (atomic_number, *, isotope=None, formal_charge=0))]
    fn new(atomic_number: u8, isotope: Option<u16>, formal_charge: i8) -> PyResult<Self> {
        let mut atom = native::Atom::new(atomic_number).map_err(symrs_error)?;
        if let Some(isotope) = isotope {
            let mass_number = NonZeroU16::new(isotope)
                .ok_or_else(|| PyValueError::new_err("isotope mass number must be positive"))?;
            atom = atom.with_isotope(mass_number);
        }
        Ok(Self(atom.with_formal_charge(formal_charge)))
    }

    #[getter]
    fn atomic_number(&self) -> u8 {
        self.0.atomic_number()
    }

    #[getter]
    fn isotope(&self) -> Option<u16> {
        self.0.isotope().map(NonZeroU16::get)
    }

    #[getter]
    fn formal_charge(&self) -> i8 {
        self.0.formal_charge()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Atom",
            "Constitutional vertex label",
            &[
                ("Atomic number", self.atomic_number().to_string()),
                (
                    "Isotope",
                    self.isotope()
                        .map_or_else(|| "Unspecified".to_owned(), |mass| mass.to_string()),
                ),
                ("Formal charge", self.formal_charge().to_string()),
            ],
        )
    }
}

/// An undirected bond with a constitutional order label.
#[pyclass(eq, from_py_object, frozen, module = "symrs.amo_optics.molgraph")]
#[derive(Clone, Copy, PartialEq)]
struct Bond(native::Bond);

#[pymethods]
impl Bond {
    #[new]
    #[pyo3(signature = (a, b, order=BondOrder::Single))]
    fn new(a: usize, b: usize, order: BondOrder) -> Self {
        Self(native::Bond::new(a, b, order.into()))
    }

    #[getter]
    fn endpoints(&self) -> (usize, usize) {
        let [a, b] = self.0.endpoints();
        (a, b)
    }

    #[getter]
    fn order(&self) -> BondOrder {
        self.0.order().into()
    }

    fn _repr_html_(&self) -> String {
        let (a, b) = self.endpoints();
        html::card(
            "Bond",
            "Constitutional edge label",
            &[
                ("Endpoints", format!("{a}, {b}")),
                ("Order", format!("{:?}", self.0.order())),
            ],
        )
    }
}

/// Constitutional bond labels. Aromatic is not inferred from alternating bonds.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    module = "symrs.amo_optics.molgraph"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

/// Exact counts of vertex-disjoint edge sets by cardinality.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct MatchingNumbers(native::MatchingNumbers);

#[pymethods]
impl MatchingNumbers {
    #[getter]
    fn coefficients(&self) -> Vec<BigUint> {
        self.0.coefficients().to_vec()
    }

    #[getter]
    fn hosoya_index(&self, py: Python<'_>) -> BigUint {
        py.detach(|| self.0.hosoya_index())
    }

    fn matching_polynomial(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| polynomial_expr(&self.0.matching_polynomial()))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&latex(
                &polynomial_expr(&self.0.matching_polynomial()).inner,
            ))
        })
    }
}

/// Count graph matchings, including the empty matching.
#[pyfunction]
#[pyo3(signature = (graph, *, max_atoms=None, max_states=None))]
fn matching_numbers(
    py: Python<'_>,
    graph: &MolecularGraph,
    max_atoms: Option<usize>,
    max_states: Option<usize>,
) -> PyResult<MatchingNumbers> {
    let mut limits = native::MatchingLimits::default();
    if let Some(max_atoms) = max_atoms {
        limits = limits.with_max_atoms(max_atoms);
    }
    if let Some(max_states) = max_states {
        limits = limits.with_max_states(max_states);
    }
    py.detach(|| native::matching_numbers(&graph.0, limits))
        .map(MatchingNumbers)
        .map_err(symrs_error)
}

/// Sum shortest-path distances over unordered pairs of vertices.
#[pyfunction]
fn wiener_index(py: Python<'_>, graph: &MolecularGraph) -> PyResult<BigUint> {
    py.detach(|| native::wiener_index(&graph.0))
        .map_err(symrs_error)
}

fn polynomial_expr(polynomial: &UniPolynomial) -> PyExpr {
    PyExpr::from_expr(polynomial.to_polynomial(&Symbol::new("x")).to_expr())
}

impl From<BondOrder> for native::BondOrder {
    fn from(order: BondOrder) -> Self {
        match order {
            BondOrder::Single => Self::Single,
            BondOrder::Double => Self::Double,
            BondOrder::Triple => Self::Triple,
            BondOrder::Aromatic => Self::Aromatic,
        }
    }
}

impl From<native::BondOrder> for BondOrder {
    fn from(order: native::BondOrder) -> Self {
        match order {
            native::BondOrder::Single => Self::Single,
            native::BondOrder::Double => Self::Double,
            native::BondOrder::Triple => Self::Triple,
            native::BondOrder::Aromatic => Self::Aromatic,
        }
    }
}
