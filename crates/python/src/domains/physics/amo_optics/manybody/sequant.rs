//! Exact SeQuant Wick products and dense contraction of orbital networks.

use super::{ContractionTree, parse_reference};
use crate::coerce::{ExprRational, fraction, fractions, into_rationals};
use crate::display::html::card;
use crate::support::symrs_error;
use num_bigint::BigUint;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use symrs_amo_optics::amo::manybody::sequant::{
    self, Contractions, Factor, Kind, LadderKind, Network, Planning, Space, Vacuum,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNetwork>()?;
    module.add_function(wrap_pyfunction!(wick, module)?)
}

/// Coefficient tensors on molecular orbital axes, with output axes first.
/// Factor slots refer to zero-based axes and may repeat or form hyperedges.
#[pyclass(frozen, eq, name = "Network", module = "symrs.amo_optics.manybody")]
#[derive(PartialEq)]
struct PyNetwork(Network);

type NamedSlots = (String, Vec<usize>);

#[pymethods]
impl PyNetwork {
    #[new]
    #[pyo3(signature=(axes,output_rank,factors=Vec::new()))]
    fn new(axes: Vec<String>, output_rank: usize, factors: Vec<NamedSlots>) -> PyResult<Self> {
        let axes = axes
            .into_iter()
            .map(|name| {
                let space = match name.as_str() {
                    "occupied" => Space::occupied(),
                    "virtual" => Space::virtuals(),
                    "active" => Space::active(),
                    "inactive" => Space::inactive(),
                    "ri" => Space::ri(),
                    "orbital" => Space::occupied().union(&Space::virtuals()),
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown orbital space: {name}"
                        )));
                    }
                };
                Ok(space.into())
            })
            .collect::<PyResult<Vec<_>>>()?;
        if output_rank > axes.len()
            || factors
                .iter()
                .flat_map(|(_, slots)| slots)
                .any(|&axis| axis >= axes.len())
        {
            return Err(PyValueError::new_err(
                "output or factor axis outside network",
            ));
        }
        let factors = factors
            .into_iter()
            .map(|(name, slots)| Factor::tensor(name, slots))
            .collect();
        Ok(Self(Network {
            axes,
            output_rank,
            factors,
        }))
    }

    #[getter]
    fn output_rank(&self) -> usize {
        self.0.output_rank
    }

    /// Disjoint sector names after projection, one list per axis.
    #[getter]
    fn sectors(&self) -> Vec<Vec<String>> {
        self.0
            .axes
            .iter()
            .map(|axis| axis.space.0.iter().map(|s| format!("{s:?}")).collect())
            .collect()
    }

    /// Factor labels and slots in contraction input order.
    #[getter]
    fn factors(&self) -> Vec<NamedSlots> {
        self.0
            .factors
            .iter()
            .map(|factor| {
                let label = match &factor.kind {
                    Kind::Tensor { name, .. } => name.clone(),
                    Kind::Delta(_) => "delta".into(),
                    Kind::Overlap(_) => "overlap".into(),
                    Kind::Ones => "ones".into(),
                    Kind::Normal { vacuum, creators } => format!("normal({vacuum:?},{creators})"),
                    Kind::SpinFree(vacuum) => format!("spin_free({vacuum:?})"),
                };
                (label, factor.axes.clone())
            })
            .collect()
    }

    /// Return the exact arithmetic cost and binary schedule for given axis extents.
    #[pyo3(signature=(extents,*,strategy="optimal"))]
    fn plan(
        &self,
        py: Python<'_>,
        extents: Vec<usize>,
        strategy: &str,
    ) -> PyResult<(BigUint, ContractionTree)> {
        let strategy = planning(strategy)?;
        py.detach(|| self.0.plan(&extents, strategy))
            .map(|plan| (plan.flops, ContractionTree((*plan.tree).clone())))
            .map_err(symrs_error)
    }

    /// Contract flat row-major arrays in factor order, omitting implicit ones factors.
    /// Repeated occurrences of the same factor must have identical entries.
    #[pyo3(signature=(extents,inputs,*,strategy="optimal"))]
    fn contract(
        &self,
        py: Python<'_>,
        extents: Vec<usize>,
        inputs: Vec<Vec<ExprRational>>,
        strategy: &str,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let strategy = planning(strategy)?;
        let result = py.detach(|| {
            let tensors = self
                .0
                .factors
                .iter()
                .filter(|factor| factor.kind != Kind::Ones);
            if extents.len() != self.0.axes.len() || inputs.len() != tensors.clone().count() {
                return Err(PyValueError::new_err(
                    "expected one extent per axis and one input per non-ones factor",
                ));
            }
            let mut arrays = BTreeMap::new();
            for (factor, values) in tensors.zip(inputs) {
                let size = factor
                    .axes
                    .iter()
                    .try_fold(1usize, |size, &axis| size.checked_mul(extents[axis]));
                if size != Some(values.len()) {
                    return Err(PyValueError::new_err(
                        "input length does not match factor extents",
                    ));
                }
                let entries = into_rationals(values);
                if arrays
                    .get(factor)
                    .is_some_and(|previous| previous != &entries)
                {
                    return Err(PyValueError::new_err(
                        "inconsistent entries for repeated factor",
                    ));
                }
                arrays.insert(factor, entries);
            }
            self.0
                .contract(&extents, strategy, |factor, coords| {
                    let index = factor
                        .axes
                        .iter()
                        .fold(0usize, |i, &axis| i * extents[axis] + coords[axis]);
                    arrays[factor][index].clone()
                })
                .map_err(symrs_error)
        })?;
        fractions(py, result)
    }

    fn _repr_html_(&self) -> String {
        card(
            "SeQuant network",
            "Orbital contraction",
            &[
                ("Axes", self.0.axes.len().to_string()),
                ("Output rank", self.output_rank().to_string()),
                ("Factors", self.0.factors.len().to_string()),
            ],
        )
    }
}

fn planning(strategy: &str) -> PyResult<Planning> {
    match strategy {
        "optimal" => Ok(Planning::Optimal),
        "greedy" => Ok(Planning::Greedy),
        _ => Err(PyValueError::new_err("strategy must be optimal or greedy")),
    }
}

/// Wick-expand normal blocks of (create/annihilate, axis) in physical word order.
/// Return exact (coefficient, network) pairs. Use singleton blocks for raw products.
#[pyfunction(signature=(network,blocks,*,vacuum="fermi",reference="spin_orbital",contractions="full"))]
fn wick(
    py: Python<'_>,
    network: &PyNetwork,
    blocks: Vec<Vec<(String, usize)>>,
    vacuum: &str,
    reference: &str,
    contractions: &str,
) -> PyResult<Vec<(Py<PyAny>, PyNetwork)>> {
    let reference = parse_reference(reference)?;
    let vacuum = match vacuum {
        "fermi" => Vacuum::Fermi,
        "true" => Vacuum::True,
        _ => return Err(PyValueError::new_err("vacuum must be true or fermi")),
    };
    let contractions = match contractions {
        "full" => Contractions::Full,
        "all" => Contractions::All,
        _ => return Err(PyValueError::new_err("contractions must be full or all")),
    };
    let blocks = blocks
        .into_iter()
        .map(|word| {
            word.into_iter()
                .map(|(kind, axis)| match kind.as_str() {
                    "create" => Ok((LadderKind::Create, axis)),
                    "annihilate" => Ok((LadderKind::Annihilate, axis)),
                    _ => Err(PyValueError::new_err(
                        "operator must be create or annihilate",
                    )),
                })
                .collect()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let expansion = py
        .detach(|| sequant::wick(&network.0, &blocks, vacuum, reference, contractions))
        .map_err(symrs_error)?;
    expansion
        .into_iter()
        .map(|(net, coefficient)| Ok((fraction(py, &coefficient)?, PyNetwork(net))))
        .collect()
}
