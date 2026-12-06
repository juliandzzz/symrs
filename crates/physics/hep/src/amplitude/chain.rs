//! Amplitude kernels: fermion-line Dirac chains, Lorentz links, and diagram
//! interference.
//!
//! A tree diagram is assembled in three layers: each fermion line becomes a
//! Dirac trace, each vector line becomes a metric link (or a momentum-dependent
//! unitary numerator for massive vectors), and each purely bosonic vertex
//! contributes its Lorentz tensor. The interference term between two diagrams
//! pairs the amplitude chain of one with the conjugate chain of the other, so
//! cross terms are included exactly.

use std::collections::BTreeMap;

use symrs_core::Expr;

use crate::dirac::{DiracChain, DiracElement, dirac_trace};
use crate::index::{Dimension, Index, IndexSpace};
use crate::kinematics::Momentum;
use crate::model::Spin;
use crate::tensor::TensorExpr;

use super::diagram::{Diagram, FermionLine, LineRef};
use super::reduce;
use super::vertex::{self, LorentzRule};
use super::{AmplitudeError, AmplitudeOptions};

/// One term of a fermion chain before tracing.
#[derive(Clone, Debug)]
struct ChainTerm {
    coefficient: Expr,
    elements: Vec<DiracElement>,
}

/// Squared amplitude contribution from an ordered pair of diagrams.
pub(crate) fn interference(
    left: &Diagram<'_>,
    right: &Diagram<'_>,
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let mut flows: BTreeMap<String, Vec<(usize, i32)>> = BTreeMap::new();
    let mut prefactor = Expr::integer(1);
    let mut tensor = TensorExpr::one();

    for (side, diagram) in [("L", left), ("R", right)] {
        for vertex in 0..diagram.vertices.len() {
            prefactor *= &diagram.rule(vertex).coupling;
        }
        for (edge_index, edge) in diagram.edges.iter().enumerate() {
            let q_name = format!("q{side}{edge_index}");
            flows.insert(
                q_name.clone(),
                edge.flow
                    .iter()
                    .map(|(leg, coefficient)| (*leg, *coefficient))
                    .collect(),
            );
            let denominator = reduce::substitute_propagator_momentum(
                &edge.particle.propagator_denominator,
                &q_name,
            )?;
            prefactor *= Expr::pow(denominator, -1)?;
            match edge.particle.spin {
                Spin::Scalar | Spin::Fermion => {}
                Spin::Vector => {
                    tensor = tensor.mul(&vector_link(diagram, side, edge_index, &q_name)?);
                }
            }
        }
        for vertex in 0..diagram.vertices.len() {
            let rule = diagram.rule(vertex);
            if vertex::classify(rule)? == LorentzRule::Metric {
                tensor = tensor.mul(&metric_vertex(diagram, side, vertex)?);
            }
        }
    }

    // External vector polarizations: sum over physical states with -g^{mu nu}.
    for (leg, external) in left.legs.iter().enumerate() {
        if external.particle.spin == Spin::Vector {
            if external.particle.mass != Expr::integer(0) {
                return Err(AmplitudeError::UnsupportedPolarization(
                    external.particle.name.clone(),
                ));
            }
            let label = format!("x{leg}");
            let factor = TensorExpr::metric(
                Index::lorentz(format!("L{label}")),
                Index::lorentz(format!("R{label}")),
            )?
            .scale(Expr::integer(-1));
            tensor = tensor.mul(&factor);
        }
    }

    for left_line in &left.fermion_lines {
        let right_line = right
            .fermion_lines
            .iter()
            .find(|line| line.key() == left_line.key())
            .ok_or_else(|| {
                AmplitudeError::InconsistentDiagram(
                    "diagram pair has different fermion-line content".to_owned(),
                )
            })?;
        tensor = tensor.mul(&fermion_line_trace(
            left, right, left_line, right_line, options,
        )?);
    }

    let contracted = tensor.contract(&options.dimensions)?;
    let scalar = contracted
        .scalar_value()
        .ok_or(AmplitudeError::FreeIndices)?;
    let expression = Expr::mul([prefactor, scalar]);
    reduce::reduce_expression(left.process, &expression, &flows)
}

fn attachment_label(
    diagram: &Diagram<'_>,
    side: &str,
    vertex: usize,
    slot: usize,
) -> Result<String, AmplitudeError> {
    match diagram.vertices[vertex].lines[slot] {
        LineRef::External(leg) => Ok(format!("{side}x{leg}")),
        LineRef::Internal(edge_index) => {
            let edge = &diagram.edges[edge_index];
            if edge.from == (vertex, slot) {
                Ok(format!("{side}e{edge_index}a"))
            } else if edge.to == (vertex, slot) {
                Ok(format!("{side}e{edge_index}b"))
            } else {
                Err(AmplitudeError::InconsistentDiagram(format!(
                    "edge {edge_index} does not touch vertex {vertex} slot {slot}"
                )))
            }
        }
    }
}

fn vector_link(
    diagram: &Diagram<'_>,
    side: &str,
    edge_index: usize,
    q_name: &str,
) -> Result<TensorExpr, AmplitudeError> {
    let edge = &diagram.edges[edge_index];
    let label_a = format!("{side}e{edge_index}a");
    let label_b = format!("{side}e{edge_index}b");
    let metric = TensorExpr::metric(
        Index::lorentz(label_a.clone()),
        Index::lorentz(label_b.clone()),
    )?;
    if edge.particle.mass == Expr::integer(0) {
        return Ok(metric.scale(Expr::integer(-1)));
    }
    let mass_squared = Expr::pow(edge.particle.mass.clone(), 2)?;
    let momentum = Momentum::new(q_name);
    let longitudinal = TensorExpr::momentum(momentum.clone(), Index::lorentz(label_a))
        .mul(&TensorExpr::momentum(momentum, Index::lorentz(label_b)))
        .scale(Expr::pow(mass_squared, -1)?);
    Ok(metric.scale(Expr::integer(-1)).add(&longitudinal))
}

fn metric_vertex(
    diagram: &Diagram<'_>,
    side: &str,
    vertex: usize,
) -> Result<TensorExpr, AmplitudeError> {
    let rule = diagram.rule(vertex);
    let slots = vertex::vector_slots(diagram.model(), rule)?;
    if slots.len() != 2 {
        return Err(AmplitudeError::UnsupportedLorentz(format!(
            "metric vertex needs two vector slots, found {}",
            slots.len()
        )));
    }
    let first = attachment_label(diagram, side, vertex, slots[0])?;
    let second = attachment_label(diagram, side, vertex, slots[1])?;
    Ok(TensorExpr::metric(
        Index::lorentz_down(first),
        Index::lorentz_down(second),
    )?)
}

pub(super) fn fermion_line_trace(
    left: &Diagram<'_>,
    right: &Diagram<'_>,
    left_line: &FermionLine,
    right_line: &FermionLine,
    options: &AmplitudeOptions,
) -> Result<TensorExpr, AmplitudeError> {
    let left_terms = chain_terms(left, left_line, "L")?;
    let right_terms = chain_terms(right, right_line, "R")?;
    let right_bar: Vec<ChainTerm> = right_terms
        .into_iter()
        .map(|term| ChainTerm {
            coefficient: term.coefficient,
            elements: term
                .elements
                .into_iter()
                .rev()
                .map(|element| match element {
                    DiracElement::ProjL => DiracElement::ProjR,
                    DiracElement::ProjR => DiracElement::ProjL,
                    element => element,
                })
                .collect(),
        })
        .collect();

    let left_projector = projector(left, left_line.left_leg, true);
    let right_projector = projector(right, right_line.right_leg, false);
    let mut trace = TensorExpr::zero();
    for left_term in &left_terms {
        for right_term in &right_bar {
            for (left_coefficient, left_elements) in &left_projector {
                for (right_coefficient, right_elements) in &right_projector {
                    let coefficient = Expr::mul([
                        left_term.coefficient.clone(),
                        right_term.coefficient.clone(),
                        left_coefficient.clone(),
                        right_coefficient.clone(),
                    ]);
                    if coefficient == Expr::integer(0) {
                        continue;
                    }
                    let mut elements = left_elements.clone();
                    elements.extend(left_term.elements.iter().cloned());
                    elements.extend(right_elements.iter().cloned());
                    elements.extend(right_term.elements.iter().cloned());
                    let chain = DiracChain::new(elements)?.scale(coefficient);
                    let dimension =
                        Dimension::from_expr(options.dimensions.dimension(IndexSpace::Lorentz));
                    let term = dirac_trace(&chain, &dimension)?;
                    trace = trace.add(&term);
                }
            }
        }
    }
    Ok(trace)
}

fn chain_terms(
    diagram: &Diagram<'_>,
    line: &FermionLine,
    side: &str,
) -> Result<Vec<ChainTerm>, AmplitudeError> {
    let mut terms = vec![ChainTerm {
        coefficient: Expr::integer(1),
        elements: Vec::new(),
    }];
    let model = diagram.model();
    for (position, &vertex) in line.vertices.iter().enumerate() {
        let rule = diagram.rule(vertex);
        match vertex::classify(rule)? {
            LorentzRule::Scalar => {}
            LorentzRule::Gamma | LorentzRule::GammaLeft => {
                let slot = vertex::gamma_vector_slot(model, rule)?;
                let label = attachment_label(diagram, side, vertex, slot)?;
                let mut insertion = vec![DiracElement::Gamma(Index::lorentz_down(label))];
                if vertex::classify(rule)? == LorentzRule::GammaLeft {
                    insertion.push(DiracElement::ProjL);
                }
                for term in &mut terms {
                    let mut elements = insertion.clone();
                    elements.extend(term.elements.iter().cloned());
                    term.elements = elements;
                }
            }
            LorentzRule::Metric => {
                return Err(AmplitudeError::UnsupportedLorentz(
                    "metric vertex on a fermion line".to_owned(),
                ));
            }
        }
        if let Some(&edge_index) = line.propagators.get(position) {
            let edge = &diagram.edges[edge_index];
            let q_name = format!("q{side}{edge_index}");
            let mass = edge.particle.mass.clone();
            let mut next = Vec::with_capacity(terms.len() * 2);
            for term in terms {
                let mut slash = term.clone();
                let mut elements = vec![DiracElement::Slash(Momentum::new(q_name.clone()))];
                elements.extend(slash.elements.iter().cloned());
                slash.elements = elements;
                next.push(slash);
                if mass != Expr::integer(0) {
                    let mut scalar = term;
                    scalar.coefficient = Expr::mul([scalar.coefficient, mass.clone()]);
                    next.push(scalar);
                }
            }
            terms = next;
        }
    }
    Ok(terms)
}

fn projector(diagram: &Diagram<'_>, leg: usize, left_end: bool) -> Vec<(Expr, Vec<DiracElement>)> {
    let external = &diagram.legs[leg];
    let sign = if left_end {
        external.left_sign()
    } else {
        external.right_sign()
    };
    let momentum = Momentum::new(format!("k{leg}"));
    let mut options = vec![(Expr::integer(1), vec![DiracElement::Slash(momentum)])];
    if external.particle.mass != Expr::integer(0) {
        options.push((
            Expr::mul([Expr::integer(sign), external.particle.mass.clone()]),
            Vec::new(),
        ));
    }
    options
}
