//! Logarithmic derivatives in regular primitive/hyperexponential towers.

use super::super::hermite;
use super::super::polynomial::{base_coordinates, monomial, scalar, split};
use super::super::residues::{Logarithms, Term, logarithms};
use super::super::{DifferentialTower, ExtensionKind, Result, RischError, RischUnsupported};
use crate::RationalFunction as Function;
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Solves `target = Dy/y + n D(argument)` with nonzero `y` in the tower and
/// integer `n`. Requires `exp(argument)` to be a regular new monomial.
/// For a regular extension the integer, if it exists, is unique.
pub fn parametric_log_derivative(
    tower: &DifferentialTower,
    target: &Function,
    argument: &Function,
) -> Result<Option<(Function, i64)>> {
    tower.validate(target)?;
    let mut extended = tower.clone();
    let symbol = tower.fresh_symbol("rate");
    extended.adjoin(symbol, ExtensionKind::Exponential, argument.clone())?;
    let level = extended.extensions().len();
    decompose(&extended, level, target, true)
}

pub(super) fn exponential_index(
    tower: &DifferentialTower,
    level: usize,
    target: &Function,
) -> Result<Option<i64>> {
    Ok(decompose(tower, level, target, true)?.map(|(_, n)| n))
}

pub(super) fn homogeneous(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
) -> Result<Option<Function>> {
    Ok(decompose(tower, level, &f.neg(), false)?.map(|(y, _)| y))
}

// At each level the residues determine the normal part of y. Pure exponential
// rates are exact derivatives, hence contribute no normal residues. Projecting
// off the lower field determines the exponent of the rate born at this level.
fn decompose(
    tower: &DifferentialTower,
    level: usize,
    target: &Function,
    separate_last: bool,
) -> Result<Option<(Function, i64)>> {
    let mut y = Function::one();
    let mut remainder = target.clone();
    let mut exponent = 0;
    for index in (0..=level).rev() {
        symrs_core::check_cancelled()?;
        if tower.level(&remainder) == index {
            let Some((normal, rest)) = strip_normal(tower, index, &remainder)? else {
                return Ok(None);
            };
            y = y.mul(&normal)?;
            remainder = rest;
        }
        let rates: Vec<_> = tower.extensions()[..level]
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.kind() == ExtensionKind::Exponential && tower.level(e.growth()) == index
            })
            .collect();
        let coordinates = if index == 0 {
            let columns: Vec<_> = rates.iter().map(|(_, e)| e.growth()).collect();
            let Some(coefficients) = base_coordinates(&columns, &remainder, tower.base_variable())?
            else {
                return Ok(None);
            };
            coefficients
        } else if let [(_, rate)] = rates.as_slice() {
            let variable = tower.extensions()[index - 1].generator();
            let project = |value: &Function| -> Result<Function> {
                let (n, d) = split(value, variable)?;
                Ok(value.sub(&n.div_rem(&d)?.0.coefficient(0))?)
            };
            let Some(c) = project(&remainder)?
                .div(&project(rate.growth())?)?
                .as_rational()
            else {
                return Ok(None);
            };
            vec![c]
        } else if rates.is_empty() {
            Vec::new()
        } else {
            return Err(RischUnsupported::CoupledEquation.into());
        };
        for ((position, rate), c) in rates.into_iter().zip(coordinates) {
            let Some(power) = integer_power(&c)? else {
                return Ok(None);
            };
            remainder = remainder.sub(&rate.growth().mul(&scalar(power))?)?;
            if separate_last && position + 1 == level {
                exponent = power;
            } else {
                y = monomial(rate.generator(), power, &y)?;
            }
        }
        if index > 0 && tower.level(&remainder) >= index {
            return Ok(None);
        }
    }
    let mut check = tower.derive(&y)?.div(&y)?;
    if separate_last {
        check = check.add(
            &tower.extensions()[level - 1]
                .growth()
                .mul(&scalar(exponent))?,
        )?;
    }
    if check != *target {
        return Err(RischError::Invariant("logarithmic derivative mismatch"));
    }
    Ok(Some((y, exponent)))
}

fn strip_normal(
    tower: &DifferentialTower,
    level: usize,
    target: &Function,
) -> Result<Option<(Function, Function)>> {
    let reduced = hermite::reduce(tower, level, target, &Function::zero())?;
    let terms = match logarithms(tower, &reduced) {
        Ok(Logarithms::Terms(terms)) => terms,
        Ok(Logarithms::Obstruction(_))
        | Err(RischError::Unsupported(RischUnsupported::AlgebraicResidues)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut normal = Function::one();
    let mut remainder = target.clone();
    for term in terms {
        let Term::Rational { residue, argument } = &term else {
            return Ok(None);
        };
        let Some(power) = integer_power(residue)? else {
            return Ok(None);
        };
        let magnitude = u32::try_from(power.unsigned_abs())
            .map_err(|_| RischUnsupported::Limit("logarithmic multiplicity"))?;
        if magnitude as usize > tower.limits().max_rde_degree {
            return Err(RischUnsupported::Limit("logarithmic multiplicity").into());
        }
        let factor = argument.pow(magnitude)?;
        normal = if power < 0 {
            normal.div(&factor)?
        } else {
            normal.mul(&factor)?
        };
        remainder = remainder.sub(&term.derivative(tower)?)?;
    }
    Ok(Some((normal, remainder)))
}

fn integer_power(value: &BigRational) -> Result<Option<i64>> {
    if !value.is_integer() {
        return Ok(None);
    }
    let power = value
        .to_i64()
        .ok_or(RischUnsupported::Limit("logarithmic exponent"))?;
    Ok(Some(power))
}
