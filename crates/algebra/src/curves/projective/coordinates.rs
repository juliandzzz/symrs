//! Interpret sparse polynomial exponents in a caller-supplied coordinate order.

use std::collections::BTreeMap;

use symrs_core::Symbol;

use crate::curves::CurveError;
use crate::polynomial::Polynomial;

pub(super) struct CoordinateOrder<'a> {
    indices: BTreeMap<&'a Symbol, usize>,
}

impl<'a> CoordinateOrder<'a> {
    pub(super) fn new(variables: &'a [Symbol]) -> Result<Self, CurveError> {
        let indices: BTreeMap<_, _> = variables.iter().zip(0..).collect();
        if indices.len() != variables.len() {
            return Err(CurveError::InvalidInput("coordinates must be distinct"));
        }
        Ok(Self { indices })
    }

    pub(super) fn position(&self, variable: &Symbol) -> Option<usize> {
        self.indices.get(variable).copied()
    }

    pub(super) fn positions(&self, polynomial: &Polynomial) -> Result<Vec<usize>, CurveError> {
        polynomial
            .variables()
            .iter()
            .map(|variable| {
                self.position(variable).ok_or(CurveError::InvalidInput(
                    "polynomial uses an undeclared coordinate",
                ))
            })
            .collect()
    }
}

pub(super) fn homogeneous_degree<'a>(
    powers: impl Iterator<Item = &'a [u32]>,
) -> Result<usize, CurveError> {
    let mut degrees = powers.map(total_degree);
    let degree = degrees
        .next()
        .transpose()?
        .filter(|&degree| degree > 0)
        .ok_or(CurveError::InvalidInput(
            "forms must be nonzero and have positive degree",
        ))?;
    for next in degrees {
        if next? != degree {
            return Err(CurveError::InvalidInput("forms must be homogeneous"));
        }
    }
    Ok(degree)
}

pub(super) fn total_degree(powers: &[u32]) -> Result<usize, CurveError> {
    powers.iter().try_fold(0usize, |degree, &power| {
        degree
            .checked_add(power as usize)
            .ok_or(CurveError::LimitExceeded("total degree"))
    })
}
