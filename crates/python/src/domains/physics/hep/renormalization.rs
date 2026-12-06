//! Scalar graph Hopf coproducts, forests, and exact minimal subtraction.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyListMethods, PyMapping, PyMappingMethods};
use symrs::math::hopf::HopfLimits;
use symrs::math::hopf::core::{GradedConnectedHopf, HopfElement};
use symrs_hep::graph::renormalization::{
    GraphForest, GraphGenerator, GraphHopf, MsError, MsLaurentSeries, ScalarPowerCounting,
    minimal_subtraction,
};

use crate::core::{Expr, PyExpr, Symbol};
use crate::support::symrs_error;

use super::graph::PyFeynmanGraph;
use super::rational_object;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(feynman_coproduct, module)?)?;
    module.add_function(wrap_pyfunction!(zimmermann_forests, module)?)?;
    module.add_function(wrap_pyfunction!(graph_minimal_subtraction, module)?)?;
    Ok(())
}

type GraphFactor = (Py<PyFeynmanGraph>, BTreeMap<usize, i128>);
type CoproductTerm = (Py<PyAny>, Vec<GraphFactor>, Vec<GraphFactor>);
type LaurentTerms = BTreeMap<i32, PyExpr>;
type Subtraction = (LaurentTerms, LaurentTerms, LaurentTerms, Option<String>);

/// Full scalar Connes–Kreimer coproduct of a connected positive-loop 1PI graph.
///
/// Terms are `(multiplicity, left_forest, right_forest)` with exact rational
/// multiplicities; each factor is `(graph, insertion_degrees)`. Insertion maps
/// associate zero-based vertex IDs with local UV degree bounds. Empty factor
/// lists represent the unit. The counting dimension is the integer part of
/// `d = dimension - 2*epsilon` for scalar `1/k**2` propagators.
#[pyfunction(signature = (graph, *, dimension=4))]
fn feynman_coproduct(
    py: Python<'_>,
    graph: Bound<'_, PyFeynmanGraph>,
    dimension: u32,
) -> PyResult<Vec<CoproductTerm>> {
    let root = graph.unbind();
    let (delta, loop_number) = py
        .detach(|| {
            let inner = root.get().as_inner().clone();
            let generator = GraphGenerator::new(inner, ScalarPowerCounting::new(dimension))?;
            let loop_number = generator.loop_number();
            let basis = HopfElement::basis(GraphForest::from_iter([generator]));
            GraphHopf
                .coproduct(&basis, HopfLimits::default())
                .map(|delta| (delta, loop_number))
        })
        .map_err(symrs_error)?;
    let bind_forest = |forest: &GraphForest| -> PyResult<Vec<GraphFactor>> {
        forest
            .components()
            .iter()
            .map(|component| wrap_factor(py, component, &root, loop_number))
            .collect()
    };
    delta
        .terms()
        .map(|((left, right), weight)| {
            Ok((
                rational_object(py, weight)?,
                bind_forest(left)?,
                bind_forest(right)?,
            ))
        })
        .collect()
}

/// Compatible nested or vertex-disjoint proper UV subgraphs, including the empty forest.
///
/// The innermost lists contain zero-based internal edge IDs in the input graph;
/// distinct embeddings are retained even when their graphs are isomorphic.
#[pyfunction(signature = (graph, *, dimension=4))]
fn zimmermann_forests(
    py: Python<'_>,
    graph: &PyFeynmanGraph,
    dimension: u32,
) -> PyResult<Vec<Vec<Vec<usize>>>> {
    py.detach(|| {
        let inner = graph.as_inner().clone();
        GraphGenerator::new(inner, ScalarPowerCounting::new(dimension))?
            .zimmermann_forests(HopfLimits::default())
            .map(|forests| {
                forests
                    .into_iter()
                    .map(|forest| {
                        forest
                            .into_iter()
                            .map(|edges| edges.into_iter().map(|edge| edge.index()).collect())
                            .collect()
                    })
                    .collect()
            })
    })
    .map_err(symrs_error)
}

/// Apply the Bogoliubov recursion and certify the root counterterm's pole coefficients.
///
/// `bare(graph, insertion_degrees)` supplies an exact mapping from integer
/// epsilon powers to coefficients, including enough positive orders for products
/// with lower-loop poles. Missing terms are treated as zero. Generated factors
/// retain native topology but have no Python-configured cut invariants.
///
/// Returns `(preparation, counterterm, renormalized, locality_error)`. The
/// certificate checks polynomial membership in `weights` (empty if omitted)
/// and bounds each monomial's weighted degree by the root's superficial UV
/// degree. The diagnostic is `None` when certified; a string means not certified,
/// which does not by itself prove nonlocality. The input rules must already
/// distinguish UV from IR poles and factorize on the scalar graph algebra.
#[pyfunction(signature = (graph, bare, *, dimension=4, weights=None))]
fn graph_minimal_subtraction(
    py: Python<'_>,
    graph: Bound<'_, PyFeynmanGraph>,
    bare: Py<PyAny>,
    dimension: u32,
    weights: Option<&Bound<'_, PyMapping>>,
) -> PyResult<Subtraction> {
    let weights = weights.map(read_weights).transpose()?.unwrap_or_default();
    let root = graph.unbind();
    py.detach(move || {
        let inner = root.get().as_inner().clone();
        let generator =
            GraphGenerator::new(inner, ScalarPowerCounting::new(dimension)).map_err(symrs_error)?;
        let loop_number = generator.loop_number();
        let degree = generator.superficial_degree();
        let result = minimal_subtraction(
            generator,
            |factor| {
                let terms = Python::attach(|py| {
                    let arg = wrap_factor(py, factor, &root, loop_number)?;
                    let value = bare.bind(py).call1(arg)?;
                    read_laurent_terms(value.cast::<PyMapping>()?)
                })?;
                MsLaurentSeries::from_terms(terms).map_err(symrs_error)
            },
            HopfLimits::default(),
        )
        .map_err(|error| match error {
            MsError::Rule(error) => error,
            other => symrs_error(other),
        })?;
        let locality_error = result
            .counterterm
            .certify_local_poles(&weights, degree)
            .err()
            .map(|error| error.to_string());
        Ok((
            wrap_laurent_terms(&result.preparation),
            wrap_laurent_terms(&result.counterterm),
            wrap_laurent_terms(&result.renormalized),
            locality_error,
        ))
    })
}

fn wrap_factor(
    py: Python<'_>,
    factor: &GraphGenerator,
    root: &Py<PyFeynmanGraph>,
    root_loops: usize,
) -> PyResult<GraphFactor> {
    // Only the root has full loop degree; reuse it to retain its configured kinematics.
    let graph = if factor.loop_number() == root_loops {
        root.clone_ref(py)
    } else {
        Py::new(py, PyFeynmanGraph::from_inner(factor.graph().clone()))?
    };
    let insertions = factor
        .counterterm_vertices()
        .map(|(vertex, degree)| (vertex.index(), degree))
        .collect();
    Ok((graph, insertions))
}

fn read_weights(value: &Bound<'_, PyMapping>) -> PyResult<BTreeMap<Symbol, u32>> {
    let mut weights = BTreeMap::new();
    for item in value.items()?.iter() {
        let (symbol, weight) = item.extract::<(Bound<'_, PyAny>, u32)>()?;
        if weights
            .insert(PyExpr::coerce_symbol(&symbol)?, weight)
            .is_some()
        {
            return Err(PyValueError::new_err(
                "duplicate symbol in locality weights",
            ));
        }
    }
    Ok(weights)
}

fn read_laurent_terms(value: &Bound<'_, PyMapping>) -> PyResult<Vec<(i32, Expr)>> {
    value
        .items()?
        .iter()
        .map(|item| {
            let (power, coefficient) = item.extract::<(i32, Bound<'_, PyAny>)>()?;
            Ok((power, PyExpr::coerce_expr(&coefficient)?))
        })
        .collect()
}

fn wrap_laurent_terms(value: &MsLaurentSeries) -> LaurentTerms {
    value
        .terms()
        .map(|(power, coefficient)| (power, PyExpr::from_expr(coefficient.clone())))
        .collect()
}
