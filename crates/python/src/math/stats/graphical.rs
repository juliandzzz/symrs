//! Dense factors and exact finite variable elimination.

use pyo3::prelude::*;
use symrs_stats::graphical;

use crate::coerce::{Scalar, expressions, scalars};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Factor>()?;
    module.add_class::<FactorGraph>()?;
    Ok(())
}

fn scope_text(factor: &graphical::Factor) -> String {
    let scope = factor.scope();
    if scope.len() == 0 {
        "Scalar".to_owned()
    } else {
        scope
            .map(|(id, cardinality)| format!("x{id} ({cardinality} states)"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// A table of nonnegative weights over `(variable_id, cardinality)` axes.
/// Values are row-major (the last axis varies fastest); states are zero-based.
#[pyclass(frozen, module = "symrs.stats")]
struct Factor(graphical::Factor);

#[pymethods]
impl Factor {
    fn _repr_html_(&self) -> String {
        let values = self.0.values();
        let rows = values
            .iter()
            .take(32)
            .enumerate()
            .map(|(index, value)| vec![index.to_string(), value.to_string()])
            .collect::<Vec<_>>();
        let summary = html::card(
            "Factor",
            "Weights in row-major order",
            &[
                ("Scope", scope_text(&self.0)),
                ("Entries", values.len().to_string()),
            ],
        );
        let label = if values.len() > rows.len() {
            "First 32 weights"
        } else {
            "Weights"
        };
        format!(
            "{summary}{}",
            html::details(label, &html::table(&["Flat index", "Weight"], &rows))
        )
    }

    #[new]
    fn new(py: Python<'_>, scope: Vec<(usize, usize)>, values: Vec<Scalar>) -> PyResult<Self> {
        py.detach(|| graphical::Factor::new(scope, scalars(values)))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn scope(&self) -> Vec<(usize, usize)> {
        self.0.scope().collect()
    }

    #[getter]
    fn values(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.values().iter().cloned()))
    }
}

/// A product of factors whose weights need not be normalized.
#[pyclass(frozen, module = "symrs.stats")]
struct FactorGraph(graphical::FactorGraph);

#[pymethods]
impl FactorGraph {
    fn _repr_latex_(&self) -> String {
        let factors = self.0.factors();
        let body = if factors.is_empty() {
            "1".to_owned()
        } else if factors.len() > 16 {
            format!(r"\prod_{{i=1}}^{{{}}}\phi_i", factors.len())
        } else {
            factors
                .iter()
                .enumerate()
                .map(|(i, factor)| {
                    let scope = factor
                        .scope()
                        .map(|(id, _)| format!("x_{{{id}}}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    if scope.is_empty() {
                        format!(r"\phi_{{{}}}", i + 1)
                    } else {
                        format!(r"\phi_{{{}}}\left({scope}\right)", i + 1)
                    }
                })
                .collect::<Vec<_>>()
                .join(r"\,")
        };
        inline_math(&format!(r"\Phi = {body}"))
    }

    fn _repr_html_(&self) -> String {
        let factors = self.0.factors();
        let rows = factors
            .iter()
            .take(32)
            .enumerate()
            .map(|(i, factor)| {
                vec![
                    (i + 1).to_string(),
                    scope_text(factor),
                    factor.values().len().to_string(),
                ]
            })
            .collect::<Vec<_>>();
        let summary = html::card(
            "Factor graph",
            "Product of finite nonnegative factors",
            &[("Factors", factors.len().to_string())],
        );
        let label = if factors.len() > rows.len() {
            "First 32 factors"
        } else {
            "Factors"
        };
        format!(
            "{summary}{}",
            html::details(label, &html::table(&["Factor", "Scope", "Entries"], &rows))
        )
    }

    fn _repr_svg_(&self) -> Option<String> {
        let factors = self.0.factors();
        const MAX_NODES: usize = 32;
        if factors.is_empty() || factors.len() > MAX_NODES {
            return None;
        }
        let mut nodes = (1..=factors.len())
            .map(|i| format!("φ{i}"))
            .collect::<Vec<_>>();
        let mut variables = std::collections::BTreeMap::new();
        let mut edges = Vec::new();
        for (i, factor) in factors.iter().enumerate() {
            for (id, _) in factor.scope() {
                let node = *variables.entry(id).or_insert_with(|| {
                    nodes.push(format!("x{id}"));
                    nodes.len() - 1
                });
                if nodes.len() > MAX_NODES {
                    return None;
                }
                edges.push((i, node, String::new(), svg::Arrow::Undirected));
            }
        }
        Some(svg::directed_graph_svg("Factor graph", &nodes, &edges, &[]))
    }

    #[new]
    fn new(py: Python<'_>, factors: Vec<Py<Factor>>) -> PyResult<Self> {
        py.detach(|| {
            let factors = factors
                .iter()
                .map(|factor| factor.get().0.clone())
                .collect();
            graphical::FactorGraph::new(factors)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Return `(posterior, partition)` given evidence as `(variable_id, state)` pairs.
    ///
    /// The posterior axes follow `query`. The elimination `order` must list each
    /// variable outside the query and evidence exactly once. The partition is the
    /// sum of compatible product weights, not necessarily a probability.
    fn eliminate(
        &self,
        py: Python<'_>,
        query: Vec<usize>,
        evidence: Vec<(usize, usize)>,
        order: Vec<usize>,
    ) -> PyResult<(Factor, PyExpr)> {
        py.detach(|| self.0.eliminate(&query, &evidence, &order))
            .map(|(posterior, partition)| (Factor(posterior), PyExpr::from_expr(partition)))
            .map_err(symrs_error)
    }
}
