//! Degree-two pullbacks for half-integral local exponents and elliptic diagnostics.

use std::collections::HashMap;

use symrs_algebra::parametric::sparse::split_variable;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::Symbol;

use super::{
    CanonicalError, CanonicalSystem, Matrix, Reduction, derivative_rational, map_matrix, moser,
    normalize,
};
use crate::flow::elliptic::EqualMassSunrise;
use crate::hyperlog::rationalize::QuadraticRationalization;

pub(super) fn quadratic(
    mut stage: Reduction,
    original: &Matrix,
    finite: Vec<RationalFunction>,
    infinity: bool,
) -> Result<CanonicalSystem, CanonicalError> {
    let variable = stage.parameter.clone();
    let parameter = stage.fresh_symbol("x");
    let (map, jacobian) = match (finite.as_slice(), infinity) {
        ([a, b], false) => {
            let chart = QuadraticRationalization::threshold(&variable, &parameter, a, b)
                .map_err(|error| CanonicalError::Algebra(error.to_string()))?;
            (chart.variable_map().clone(), chart.jacobian().clone())
        }
        // A single required branch point leaves the other free: take infinity or zero.
        ([a], _) => {
            let x = RationalFunction::variable(parameter.clone());
            (x.pow(2)?.add(a)?, x.add(&x)?)
        }
        ([], true) => {
            let x = RationalFunction::variable(parameter.clone());
            (x.pow(2)?, x.add(&x)?)
        }
        _ => return Err(CanonicalError::HalfIntegerOffsets { finite, infinity }),
    };
    let substitutions = HashMap::from([(variable.clone(), map.clone())]);
    stage.matrix = map_matrix(&stage.matrix, |entry| {
        Ok(entry.substitute(&substitutions)?.mul(&jacobian)?)
    })?;
    stage.gauge = map_matrix(&stage.gauge, |entry| Ok(entry.substitute(&substitutions)?))?;
    stage.parameter = parameter;
    stage.variable_map = Some(map.clone());
    // Continue on the current basis, including any Moser balances and integer
    // shifts already performed before the cover became necessary.
    stage
        .resolve_poles()
        .and_then(|()| moser::fuchsianize(&mut stage))
        .and_then(|()| normalize::normalize(&mut stage))
        .and_then(|()| super::finish(stage, original, &variable))
        .map_err(|source| match source {
            CanonicalError::Cancelled(_) => source,
            _ => CanonicalError::QuadraticCover {
                map: map.to_string(),
                source: Box::new(source),
            },
        })
}

impl Reduction {
    pub(super) fn split_spectator(&mut self, factor: &Polynomial) -> Result<(), CanonicalError> {
        let unsupported = || {
            CanonicalError::Unsupported(format!(
                "non-rational pole location in {}",
                factor.to_expr()
            ))
        };
        let x = &self.parameter;
        if split_variable::<u32>(factor, x)?.keys().next_back() != Some(&2)
            || factor.variables().contains(&self.epsilon)
        {
            return Err(unsupported());
        }
        // For P(x,t) = a(x)t + b(x), set one root x=v and solve t=-b(v)/a(v).
        // The conjugate root is rational by Viète. Never parametrize a chart coordinate
        // again: each step eliminates one original spectator from the pole problem.
        let mut candidate = None;
        for s in factor.variables() {
            if s == x
                || self
                    .spectator_map
                    .values()
                    .any(|value| super::contains_symbol(value, s))
            {
                continue;
            }
            let parts = split_variable::<u32>(factor, s)?;
            if parts.keys().next_back() == Some(&1) {
                candidate = Some((s.clone(), parts));
                break;
            }
        }
        let (spectator, mut parts) = candidate.ok_or_else(unsupported)?;
        let slope = parts.remove(&1).expect("linear spectator term");
        let constant = parts.remove(&0).ok_or_else(unsupported)?;
        let v = self.fresh_symbol("v");
        let map = RationalFunction::new(constant, slope)?
            .neg()
            .substitute(&HashMap::from([(
                self.parameter.clone(),
                RationalFunction::variable(v),
            )]))?;
        let substitutions = HashMap::from([(spectator.clone(), map.clone())]);
        let substitute = |entry: &RationalFunction| Ok(entry.substitute(&substitutions)?);
        self.matrix = map_matrix(&self.matrix, substitute)?;
        self.gauge = map_matrix(&self.gauge, substitute)?;
        if let Some(variable_map) = &mut self.variable_map {
            *variable_map = substitute(variable_map)?;
        }
        self.spectator_map.insert(spectator, map);
        Ok(())
    }

    fn fresh_symbol(&mut self, stem: &str) -> Symbol {
        let mut name = stem.to_owned();
        while self.reserved.iter().any(|s| s.name() == name) {
            name.push_str("_cover");
        }
        let symbol = Symbol::new(name);
        self.reserved.insert(symbol.clone());
        symbol
    }
}

/// Recognize a cyclic component by its exact scalar equation, not by counting poles.
pub(super) fn is_sunrise(
    matrix: &Matrix,
    variable: &Symbol,
    epsilon: &Symbol,
) -> Result<bool, CanonicalError> {
    if matrix.rows() != 2 {
        return Ok(false);
    }
    let sunrise = EqualMassSunrise::new(variable.clone(), epsilon.clone())
        .map_err(|error| CanonicalError::Algebra(error.to_string()))?;
    let reference = sunrise.operator().coefficients();
    let eps = RationalFunction::variable(epsilon.clone());
    for i in 0..2 {
        let j = 1 - i;
        let (a, b) = (&matrix[(i, i)], &matrix[(i, j)]);
        if b.is_zero() {
            continue;
        }
        // Eliminate I_j from I_i' = a I_i + b I_j, I_j' = c I_i + d I_j.
        let (c, d) = (&matrix[(j, i)], &matrix[(j, j)]);
        let h = d.add(&derivative_rational(b, variable)?.div(b)?)?;
        let p1 = a.add(&h)?.neg().mul(&reference[2])?;
        let p0 = a
            .mul(&h)?
            .sub(&derivative_rational(a, variable)?)?
            .sub(&b.mul(c)?)?
            .mul(&reference[2])?;
        // The reference uses D = 2 − 2δ; the flow uses D = 4 − 2ε. Also
        // recognize D = 2 and the regulated D = 2 − 2ε convention directly.
        for delta in [
            eps.sub(&RationalFunction::one())?,
            RationalFunction::zero(),
            eps.clone(),
        ] {
            let shift = HashMap::from([(epsilon.clone(), delta)]);
            if p1 == reference[1].substitute(&shift)? && p0 == reference[0].substitute(&shift)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
