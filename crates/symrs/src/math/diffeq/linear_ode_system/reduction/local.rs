//! Coordinate changes for the Euler operator `theta = z d/dz`.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};
use symrs_core::check_cancelled;

use super::{ReductionError, ReductionPoint};
use crate::Symbol;

pub(super) struct Chart {
    to_local: HashMap<Symbol, RationalFunction>,
    to_global: HashMap<Symbol, RationalFunction>,
    weight: RationalFunction,
}

impl Chart {
    pub(super) fn new(variable: &Symbol, point: &ReductionPoint) -> Result<Self, ReductionError> {
        check_cancelled()?;
        let z = RationalFunction::variable(variable.clone());
        let mut to_local = HashMap::new();
        let mut to_global = HashMap::new();
        // The same symbol denotes z internally; the weight is z * dx/dz.
        let weight = match point {
            ReductionPoint::Finite(a) => {
                if a.denom().is_zero() {
                    return Err(ReductionError::InvalidPoint);
                }
                if !a.is_zero() {
                    let offset = RationalFunction::from_rational(BigRational::new(
                        a.numer().clone(),
                        a.denom().clone(),
                    ));
                    to_local.insert(variable.clone(), z.add(&offset)?);
                    to_global.insert(variable.clone(), z.sub(&offset)?);
                }
                z
            }
            ReductionPoint::Infinity => {
                let inverse = z.reciprocal()?;
                to_local.insert(variable.clone(), inverse.clone());
                to_global.insert(variable.clone(), inverse.clone());
                inverse.neg()
            }
        };
        Ok(Self {
            to_local,
            to_global,
            weight,
        })
    }

    pub(super) fn euler_system(
        &self,
        matrix: &RationalFunctionMatrix,
        variable: &Symbol,
    ) -> Result<RationalFunctionMatrix, ReductionError> {
        if matrix.rows() == 0 || matrix.rows() != matrix.columns() {
            return Err(ReductionError::InvalidDimensions);
        }
        map_entries(matrix, |entry| {
            if [entry.numerator(), entry.denominator()]
                .iter()
                .any(|poly| poly.variables().iter().any(|v| v != variable))
            {
                return Err(ReductionError::ForeignVariable);
            }
            Ok(substitute(entry, &self.to_local)?.mul(&self.weight)?)
        })
    }

    pub(super) fn restore_gauge(
        &self,
        matrix: &RationalFunctionMatrix,
    ) -> Result<RationalFunctionMatrix, ReductionError> {
        map_entries(matrix, |entry| substitute(entry, &self.to_global))
    }

    pub(super) fn restore_system(
        &self,
        matrix: &RationalFunctionMatrix,
    ) -> Result<RationalFunctionMatrix, ReductionError> {
        map_entries(matrix, |entry| {
            substitute(&entry.div(&self.weight)?, &self.to_global)
        })
    }
}

fn substitute(
    value: &RationalFunction,
    replacements: &HashMap<Symbol, RationalFunction>,
) -> Result<RationalFunction, ReductionError> {
    if replacements.is_empty() || value.is_zero() {
        return Ok(value.clone());
    }
    Ok(value.substitute(replacements)?)
}

pub(super) fn map_entries(
    matrix: &RationalFunctionMatrix,
    mut f: impl FnMut(&RationalFunction) -> Result<RationalFunction, ReductionError>,
) -> Result<RationalFunctionMatrix, ReductionError> {
    let mut entries = Vec::with_capacity(matrix.entries().len());
    for row in matrix.iter_rows() {
        check_cancelled()?;
        for value in row {
            entries.push(f(value)?);
        }
    }
    Ok(RationalFunctionMatrix::new(
        matrix.rows(),
        matrix.columns(),
        entries,
    )?)
}
