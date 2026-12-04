//! Interpretation of the ordered vertex rules.
//!
//! Built-in model rule heads are interpreted graphically: gamma inserts a
//! gamma matrix at the vertex's unique vector slot, gamma_left inserts
//! gamma^mu P_L, metric contracts the two vector slots with g_{mu nu}, and the
//! scalar head 1 contributes no Lorentz structure. Non-Abelian heads
//! (vector3, yang_mills4, ghost_momentum, and the electroweak vector4 family)
//! are recognised but not yet assembled.

use symrs_core::Expr;

use crate::model::{InteractionVertex, Model, Spin};

use super::AmplitudeError;

/// The Lorentz structure attached to a vertex.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LorentzRule {
    Scalar,
    Gamma,
    GammaLeft,
    Metric,
}

pub(crate) fn classify(rule: &InteractionVertex) -> Result<LorentzRule, AmplitudeError> {
    if rule.lorentz_factor == Expr::integer(1) {
        return Ok(LorentzRule::Scalar);
    }
    let Some(name) = rule.lorentz_factor.as_symbol().map(|symbol| symbol.name()) else {
        return Err(AmplitudeError::UnsupportedLorentz(format!(
            "{}",
            rule.lorentz_factor
        )));
    };
    match name {
        "gamma" => Ok(LorentzRule::Gamma),
        "gamma_left" => Ok(LorentzRule::GammaLeft),
        "metric" => Ok(LorentzRule::Metric),
        _ => Err(AmplitudeError::UnsupportedLorentz(name.to_owned())),
    }
}

/// Slots carrying a vector field, in rule order.
pub(crate) fn vector_slots(
    model: &Model,
    rule: &InteractionVertex,
) -> Result<Vec<usize>, AmplitudeError> {
    let mut slots = Vec::new();
    for (slot, name) in rule.particles.iter().enumerate() {
        let particle = model.particle(name).ok_or_else(|| {
            AmplitudeError::InconsistentDiagram(format!(
                "vertex rule refers to unknown particle {name:?}"
            ))
        })?;
        if particle.spin == Spin::Vector {
            slots.push(slot);
        }
    }
    Ok(slots)
}

/// The unique vector slot of a gamma or gamma_left vertex.
pub(crate) fn gamma_vector_slot(
    model: &Model,
    rule: &InteractionVertex,
) -> Result<usize, AmplitudeError> {
    let slots = vector_slots(model, rule)?;
    if slots.len() == 1 {
        Ok(slots[0])
    } else {
        Err(AmplitudeError::UnsupportedLorentz(format!(
            "gamma vertex {:?} needs exactly one vector slot, found {}",
            rule.particles,
            slots.len()
        )))
    }
}
