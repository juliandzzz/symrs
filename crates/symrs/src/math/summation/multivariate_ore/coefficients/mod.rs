//! Skew coefficient actions on the shared exact rational-function field.

use std::collections::HashMap;

use crate::math::calculus::differentiate;
use crate::{Polynomial, RationalFunction, Symbol};

use super::Result;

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
}

pub(super) fn apply(
    action: &OreAction,
    coefficient: &RationalFunction,
) -> Result<(RationalFunction, RationalFunction)> {
    let variable = action.variable();
    if !symbols(coefficient).any(|s| s == variable) {
        return Ok((coefficient.clone(), RationalFunction::zero()));
    }
    let x = || RationalFunction::variable(variable.clone());
    match action {
        OreAction::Differential(_) => Ok((coefficient.clone(), derivative(coefficient, variable)?)),
        OreAction::Euler(_) => Ok((
            coefficient.clone(),
            x().mul(&derivative(coefficient, variable)?)?,
        )),
        OreAction::Shift(_) => Ok((
            substitute(coefficient, variable, x().add(&RationalFunction::one())?)?,
            RationalFunction::zero(),
        )),
        OreAction::QShift { ratio, .. } => Ok((
            substitute(coefficient, variable, x().mul(ratio)?)?,
            RationalFunction::zero(),
        )),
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

fn derivative(f: &RationalFunction, variable: &Symbol) -> Result<RationalFunction> {
    let a = f.numerator();
    let b = f.denominator();
    let da = Polynomial::from_expr(&differentiate(&a.to_expr(), variable)?)?;
    if *b == Polynomial::one() {
        return Ok(RationalFunction::from_polynomial(da));
    }
    let db = Polynomial::from_expr(&differentiate(&b.to_expr(), variable)?)?;
    Ok(RationalFunction::new(da.mul(b)? - a.mul(&db)?, b.mul(b)?)?)
}

fn substitute(
    f: &RationalFunction,
    variable: &Symbol,
    value: RationalFunction,
) -> Result<RationalFunction> {
    Ok(f.substitute(&HashMap::from([(variable.clone(), value)]))?)
}
