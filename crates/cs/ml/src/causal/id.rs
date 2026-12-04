//! The Shpitser–Pearl ID recursion for joint interventional distributions.

use std::sync::Arc;

use thiserror::Error;

use super::graph::{Admg, GraphError, GraphView, Nodes};
use super::kernel::{Estimand, Kernel};

/// Nested, equally rooted C-forests certifying failure of nonparametric ID.
/// Each forest is bidirected-connected and no vertex has more than one child.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Hedge {
    larger: Admg,
    smaller: Admg,
    roots: Vec<String>,
}

/// Invalid joint intervention query, or a proof of non-identification.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum IdentificationError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("a joint interventional query must have at least one outcome")]
    EmptyOutcome,
    #[error("the interventional distribution is not identified; see the hedge witness")]
    NotIdentified(Box<Hedge>),
}

/// Identifies `P(outcomes | do(interventions))` from the joint observational law.
///
/// This is the complete Shpitser–Pearl ID algorithm for unconditional
/// node interventions in nonparametric recursive semi-Markovian causal
/// models (the ADMG is the latent projection, with no selection bias).
/// Observational masses must be positive for pointwise evaluation of the
/// returned ratios. The graph does not justify additional assumptions
/// such as linearity, and this API does not identify arbitrary conditional
/// interventional or cross-world distributions.
pub fn identify(
    graph: &Admg,
    outcomes: &[&str],
    interventions: &[&str],
) -> Result<Estimand, IdentificationError> {
    let outcomes = graph.nodes_named(outcomes)?;
    let interventions = graph.nodes_named(interventions)?;
    graph.check_disjoint(&outcomes, &interventions)?;
    if outcomes.is_empty() {
        return Err(IdentificationError::EmptyOutcome);
    }
    let view = graph.view();
    let observations = labels(&view, view.nodes());
    let law = Arc::new(Kernel::Marginal(observations.clone()));
    let kernel = identify_recursive(&outcomes, &interventions, law, &view)
        .map_err(IdentificationError::NotIdentified)?;
    let query = &outcomes | &interventions;
    let kernel = Kernel::close_trapdoors(kernel, &labels(&view, &query));
    Ok(Estimand::new(
        observations,
        labels(&view, &outcomes),
        labels(&view, &interventions),
        kernel,
    ))
}

impl Hedge {
    /// The C-forest meeting the intervention set.
    pub fn larger(&self) -> &Admg {
        &self.larger
    }

    /// Its nested C-forest disjoint from the intervention set.
    pub fn smaller(&self) -> &Admg {
        &self.smaller
    }

    /// Common childless vertices, all directed ancestors of the queried
    /// outcomes after deleting arrows into the intervention vertices.
    pub fn roots(&self) -> &[String] {
        &self.roots
    }
}

fn identify_recursive(
    outcomes: &Nodes,
    interventions: &Nodes,
    law: Arc<Kernel>,
    graph: &GraphView<'_>,
) -> Result<Arc<Kernel>, Box<Hedge>> {
    let vertices = graph.nodes();
    if interventions.is_empty() {
        return Ok(marginalize(law, graph, vertices.difference(outcomes)));
    }

    let ancestors = graph.ancestors(outcomes);
    if &ancestors != vertices {
        let law = marginalize(law, graph, vertices.difference(&ancestors));
        let interventions = interventions & &ancestors;
        return identify_recursive(outcomes, &interventions, law, &graph.retain(ancestors));
    }

    let remaining = graph.retain(vertices - interventions);
    let relevant = remaining.ancestors(outcomes);
    if &relevant != remaining.nodes() {
        return identify_recursive(outcomes, &(vertices - &relevant), law, graph);
    }

    let districts = remaining.districts();
    let [district] = districts.as_slice() else {
        let factors = districts
            .iter()
            .map(|district| {
                identify_recursive(district, &(vertices - district), Arc::clone(&law), graph)
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(marginalize(
            Kernel::product(factors),
            graph,
            remaining.nodes().difference(outcomes),
        ));
    };

    let full_districts = graph.districts();
    if full_districts.len() == 1 {
        let (larger, smaller) = graph.hedge_forests(&remaining, outcomes);
        return Err(Box::new(Hedge {
            larger,
            smaller,
            roots: labels(graph, outcomes),
        }));
    }

    let containing = full_districts
        .into_iter()
        .find(|component| district.is_subset(component))
        .expect("an induced district belongs to a full district");
    let kernel = district_kernel(law, graph, &containing);
    if &containing == district {
        return Ok(marginalize(kernel, graph, district.difference(outcomes)));
    }
    let interventions = interventions & &containing;
    identify_recursive(outcomes, &interventions, kernel, &graph.retain(containing))
}

fn district_kernel(
    mut prefix: Arc<Kernel>,
    graph: &GraphView<'_>,
    district: &Nodes,
) -> Arc<Kernel> {
    // The topological chain factors of Q[V] telescope through its prefix marginals.
    let mut factors = Vec::with_capacity(district.len());
    for node in graph.order().rev() {
        let preceding = Kernel::marginalize(Arc::clone(&prefix), [graph.label(node).to_owned()]);
        if district.contains(&node) {
            factors.push(Kernel::ratio(prefix, Arc::clone(&preceding)));
        }
        prefix = preceding;
    }
    factors.reverse();
    Kernel::product(factors)
}

fn marginalize<'a>(
    kernel: Arc<Kernel>,
    graph: &GraphView<'_>,
    nodes: impl Iterator<Item = &'a usize>,
) -> Arc<Kernel> {
    Kernel::marginalize(kernel, nodes.map(|&node| graph.label(node).to_owned()))
}

fn labels(graph: &GraphView<'_>, nodes: &Nodes) -> Vec<String> {
    graph
        .order()
        .filter(|node| nodes.contains(node))
        .map(|node| graph.label(node).to_owned())
        .collect()
}
