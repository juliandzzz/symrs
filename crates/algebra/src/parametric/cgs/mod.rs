//! Kapur–Sun–Wang comprehensive Gröbner systems over Q[parameters][variables].
//! The cells partition the entire parameter space, including inconsistent
//! fibers (basis `[1]`). No parameter has been inverted on an unguarded cell.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::check_cancelled;

use crate::commutative::CommutativeAlgebraError as Error;
use crate::groebner::ParametricIdeal;
use crate::{Polynomial, PolynomialIdeal, RationalFunction, Symbol};

/// A locally closed set `V(null_ideal) ∩ ⋂ D(non_null_polys[i])` and its
/// monic reduced lex basis, in the variable order passed to the solver.
#[derive(Clone, Debug)]
pub struct ConstructibleCell {
    pub null_ideal: PolynomialIdeal,
    pub non_null_polys: Vec<Polynomial>,
    pub basis: Vec<RationalFunction>,
}

#[cfg(test)]
mod tests;

impl ConstructibleCell {
    /// Evaluate a rational point without running a new Gröbner computation.
    /// `None` means the point lies outside this cell.
    pub fn specialize(
        &self,
        point: &HashMap<Symbol, BigRational>,
    ) -> Result<Option<Vec<Polynomial>>, Error> {
        check_cancelled()?;
        if point.len() != self.null_ideal.variables().len()
            || !self
                .null_ideal
                .variables()
                .iter()
                .all(|v| point.contains_key(v))
        {
            return Err(crate::ModuleIdealError::RingMismatch.into());
        }
        for equation in self.null_ideal.generators() {
            if !RationalFunction::from_polynomial(equation)
                .evaluate(point)?
                .is_zero()
            {
                return Ok(None);
            }
        }
        for guard in &self.non_null_polys {
            if RationalFunction::from_polynomial(guard.clone())
                .evaluate(point)?
                .is_zero()
            {
                return Ok(None);
            }
        }
        let substitutions = point
            .iter()
            .map(|(v, c)| (v.clone(), RationalFunction::from_rational(c.clone())))
            .collect();
        self.basis
            .iter()
            .map(|f| {
                check_cancelled()?;
                Ok(f.substitute(&substitutions)?.to_polynomial()?)
            })
            .collect::<Result<Vec<_>, Error>>()
            .map(Some)
    }
}

/// Compute a disjoint comprehensive Gröbner system over the algebraic closure.
/// Variables have descending lex priority; parameter order is immaterial.
pub fn comprehensive_groebner_system(
    generators: &[Polynomial],
    variables: &[Symbol],
    parameters: &[Symbol],
) -> Result<Vec<ConstructibleCell>, Error> {
    let mut pending = vec![Region {
        null: PolynomialIdeal::new([], parameters.iter().cloned())?,
        nonzero: Vec::new(),
    }];
    let mut cells = Vec::new();
    'regions: while let Some(mut region) = pending.pop() {
        check_cancelled()?;
        let mut system = region.null.generators();
        system.extend_from_slice(generators);
        let block = ParametricIdeal::lex_stratum(system, variables, region.null.variables())?;

        // The elimination ideal is necessary for consistency. Take the first
        // violated equation so that even the unit-ideal cells are disjoint.
        for equation in block.equations {
            let remainder = region.null.normal_form(&equation)?;
            if remainder.is_zero() {
                continue;
            }
            if let Some(inconsistent) = region.open(remainder.clone())? {
                cells.push(inconsistent.finish(vec![RationalFunction::one()]));
            }
            region = region.closed(remainder)?;
            if region.null.is_unit_ideal() {
                break;
            }
        }
        if region.null.is_unit_ideal() {
            continue;
        }

        // On this locus the chosen Dickson heads generate the specialized
        // initial ideal when their coefficients survive. Each exceptional
        // child strictly enlarges the null ideal, giving Noetherian descent.
        for initial in block.initials {
            let remainder = region.null.normal_form(&initial)?;
            if (remainder.variables().is_empty() && !remainder.is_zero())
                || region.nonzero.contains(&remainder)
            {
                continue;
            }
            let exceptional = region.closed(remainder.clone())?;
            if !exceptional.null.is_unit_ideal() {
                pending.push(exceptional);
            }
            let Some(open) = region.open(remainder)? else {
                continue 'regions;
            };
            region = open;
        }
        cells.push(region.finish(block.basis));
    }
    Ok(cells)
}

struct Region {
    null: PolynomialIdeal,
    nonzero: Vec<Polynomial>,
}

impl Region {
    fn open(&self, factor: Polynomial) -> Result<Option<Self>, Error> {
        if factor.is_zero() {
            return Ok(None);
        }
        let mut nonzero = self.nonzero.clone();
        let mut null = self.null.clone();
        if !factor.variables().is_empty() {
            null = null.saturate(&factor)?;
            if null.is_unit_ideal() {
                return Ok(None);
            }
            nonzero.push(factor);
        }
        Ok(Some(Self { null, nonzero }))
    }

    fn closed(&self, equation: Polynomial) -> Result<Self, Error> {
        let mut generators = self.null.generators();
        generators.push(equation);
        let mut null = PolynomialIdeal::new(generators, self.null.variables().iter().cloned())?;
        for factor in &self.nonzero {
            check_cancelled()?;
            null = null.saturate(factor)?;
            if null.is_unit_ideal() {
                break;
            }
        }
        Ok(Self {
            null,
            nonzero: self.nonzero.clone(),
        })
    }

    fn finish(self, basis: Vec<RationalFunction>) -> ConstructibleCell {
        ConstructibleCell {
            null_ideal: self.null,
            non_null_polys: self.nonzero,
            basis,
        }
    }
}
