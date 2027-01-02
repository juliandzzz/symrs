//! Color factors for the first-pass amplitude kernel.
//!
//! The supported tree processes are color singlets built from Abelian
//! color_delta vertices or from one incoming fundamental/antifundamental pair
//! with Abelian color_delta vertices. In the latter case the amplitude is a
//! color Kronecker delta, so summing over external colors gives Nc. Full
//! generator and structure-constant contractions are rejected rather than
//! silently approximated.

use std::collections::BTreeSet;

use symrs_core::Expr;

use crate::index::Dimensions;
use crate::model::{ColorRepresentation, Process};

use super::diagram::Diagram;

use super::AmplitudeError;

pub(crate) fn process_color_factor(
    process: &Process,
    diagrams: &[Diagram<'_>],
    dimensions: &Dimensions,
) -> Result<Expr, AmplitudeError> {
    let model = process.model();
    let mut checked = BTreeSet::new();
    for diagram in diagrams {
        for vertex in &diagram.vertices {
            if !checked.insert(vertex.rule) {
                continue;
            }
            let rule = &model.vertices()[vertex.rule];
            if rule.color_factor == Expr::integer(1) {
                continue;
            }
            let Some(name) = rule.color_factor.as_symbol().map(|symbol| symbol.name()) else {
                return Err(AmplitudeError::UnsupportedColor(format!(
                    "{}",
                    rule.color_factor
                )));
            };
            match name {
                "color_delta" => {}
                _ => return Err(AmplitudeError::UnsupportedColor(name.to_owned())),
            }
        }
    }

    let mut fundamental = 0usize;
    let mut antifundamental = 0usize;
    for (index, name) in process
        .incoming()
        .iter()
        .chain(process.outgoing().iter())
        .enumerate()
    {
        let incoming = index < process.incoming().len();
        let particle = model
            .particle(name)
            .ok_or_else(|| AmplitudeError::UnknownParticle {
                leg: index,
                particle: name.clone(),
            })?;
        match particle.color {
            ColorRepresentation::Singlet => {}
            ColorRepresentation::Fundamental if incoming => fundamental += 1,
            ColorRepresentation::AntiFundamental if incoming => antifundamental += 1,
            _ => {
                return Err(AmplitudeError::UnsupportedColor(format!(
                    "external color representation {:?} of {name:?}",
                    particle.color
                )));
            }
        }
    }

    if fundamental == 0 && antifundamental == 0 {
        Ok(Expr::integer(1))
    } else if fundamental == 1 && antifundamental == 1 {
        Ok(dimensions.dimension(crate::index::IndexSpace::ColorFund))
    } else {
        Err(AmplitudeError::UnsupportedColor(
            "unbalanced external color charge".to_owned(),
        ))
    }
}

/// Color average factor for the initial state.
pub(crate) fn initial_color_average(
    process: &Process,
    dimensions: &Dimensions,
) -> Result<Expr, AmplitudeError> {
    let nc = dimensions.dimension(crate::index::IndexSpace::ColorFund);
    let adjoint = dimensions.dimension(crate::index::IndexSpace::ColorAdj);
    let mut factor = Expr::integer(1);
    for (index, name) in process.incoming().iter().enumerate() {
        let particle =
            process
                .model()
                .particle(name)
                .ok_or_else(|| AmplitudeError::UnknownParticle {
                    leg: index,
                    particle: name.clone(),
                })?;
        let divisor = match particle.color {
            ColorRepresentation::Singlet => continue,
            ColorRepresentation::Fundamental | ColorRepresentation::AntiFundamental => nc.clone(),
            ColorRepresentation::Adjoint => adjoint.clone(),
        };
        factor *= inverse(&divisor)?;
    }
    Ok(factor)
}

fn inverse(expr: &Expr) -> Result<Expr, AmplitudeError> {
    Ok(Expr::pow(expr.clone(), -1)?)
}
