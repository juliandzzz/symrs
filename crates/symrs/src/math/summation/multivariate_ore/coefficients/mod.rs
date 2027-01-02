//! Skew actions fix algebraic constants and act on their rational coordinates.

use std::collections::HashMap;

use crate::{RationalFunction, Symbol};

use super::{OreCoefficient, Result};

/// An operator with exact relation `T a = sigma(a) T + delta(a)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OreAction {
    /// `sigma = id`, `delta = d/dx`.
    Differential(Symbol),
    /// `sigma: x -> x + 1`, `delta = 0`.
    Shift(Symbol),
    /// `sigma = id`, `delta = x d/dx`.
    Euler(Symbol),
    /// `sigma: x -> ratio * x`, `delta = 0`; `ratio` is an invariant parameter.
    QShift {
        variable: Symbol,
        ratio: RationalFunction,
    },
}

impl OreAction {
    pub const fn variable(&self) -> &Symbol {
        match self {
            Self::Differential(symbol) | Self::Shift(symbol) | Self::Euler(symbol) => symbol,
            Self::QShift { variable, .. } => variable,
        }
    }

    pub(super) fn act(&self, coefficient: &OreCoefficient) -> Result<OreCoefficient> {
        let variable = self.variable();
        let x = || RationalFunction::variable(variable.clone());
        match self {
            Self::Differential(_) => {
                coefficient.map_coordinates(|c| Ok(c.partial_derivative(variable)?))
            }
            Self::Euler(_) => {
                coefficient.map_coordinates(|c| Ok(x().mul(&c.partial_derivative(variable)?)?))
            }
            Self::Shift(_) | Self::QShift { .. } => {
                let value = if let Self::QShift { ratio, .. } = self {
                    x().mul(ratio)?
                } else {
                    x().add(&RationalFunction::one())?
                };
                let replacements = HashMap::from([(variable.clone(), value)]);
                Ok(coefficient.substitute(&replacements)?)
            }
        }
    }

    pub(super) fn commute_past(
        &self,
        coefficient: OreCoefficient,
    ) -> Result<(OreCoefficient, OreCoefficient)> {
        let zero = || RationalFunction::zero().into();
        if !coefficient.symbols().any(|s| s == self.variable()) {
            return Ok((coefficient, zero()));
        }
        let image = self.act(&coefficient)?;
        match self {
            Self::Differential(_) | Self::Euler(_) => Ok((coefficient, image)),
            Self::Shift(_) | Self::QShift { .. } => Ok((image, zero())),
        }
    }
}

pub(super) fn commute(a: &OreAction, b: &OreAction) -> bool {
    use OreAction::{Differential, Euler, QShift, Shift};
    if a.variable() != b.variable() {
        return true;
    }
    match (a, b) {
        (Euler(_), Differential(_) | Shift(_)) | (Differential(_) | Shift(_), Euler(_)) => false,
        (QShift { ratio, .. }, Differential(_) | Shift(_))
        | (Differential(_) | Shift(_), QShift { ratio, .. }) => ratio.is_one(),
        _ => true,
    }
}

pub(super) fn symbols(f: &RationalFunction) -> impl Iterator<Item = &Symbol> {
    f.numerator()
        .variables()
        .iter()
        .chain(f.denominator().variables())
}
