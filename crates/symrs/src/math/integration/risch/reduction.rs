use crate::{Expr, RationalFunction as Function};

use super::super::rational::{IntegrationError, RationalIntegral, integrate_rational};
use super::hermite;
use super::polynomial::{fraction, monomial, scalar};
use super::rde::{self, RdeOutcome};
use super::residues::{Logarithms, Term, logarithms};
use super::tower::{DifferentialTower, ExtensionKind};
use super::{NonElementaryReason, Result, RischUnsupported};

pub(super) enum Decision {
    Elementary(Box<Witness>),
    NonElementary(NonElementaryReason),
}

pub(super) struct Witness {
    rational: Function,
    logarithms: Vec<Term>,
    base: Option<RationalIntegral>,
}

impl Witness {
    pub(super) fn derivative(&self, tower: &DifferentialTower) -> Result<Function> {
        let mut result = tower.derive(&self.rational)?;
        for term in &self.logarithms {
            result = result.add(&term.derivative(tower)?)?;
        }
        if let Some(base) = &self.base {
            result = result.add(&base.derivative()?)?;
        }
        Ok(result)
    }

    pub(super) fn to_expr(&self) -> Result<Expr> {
        let mut terms = vec![self.rational.to_expr()?];
        for term in &self.logarithms {
            terms.push(term.to_expr()?);
        }
        if let Some(base) = &self.base {
            terms.push(base.to_expr()?);
        }
        Ok(Expr::add(terms))
    }
}

pub(super) fn integrate(tower: &DifferentialTower, mut value: Function) -> Result<Decision> {
    let mut witness = Witness {
        rational: Function::zero(),
        logarithms: Vec::new(),
        base: None,
    };
    while !value.is_zero() {
        symrs_core::check_cancelled()?;
        let level = tower.level(&value);
        if level == 0 {
            witness.base = Some(match integrate_rational(&value, tower.base_variable()) {
                Ok(integral) => integral,
                Err(IntegrationError::UnsupportedDenominator) => {
                    return Err(RischUnsupported::RationalDenominator.into());
                }
                Err(IntegrationError::ResourceLimit { .. }) => {
                    return Err(RischUnsupported::Limit("base rational integration").into());
                }
                Err(error) => return Err(error.into()),
            });
            break;
        }
        let extension = &tower.extensions()[level - 1];
        let variable = extension.generator();
        let reduced = hermite::reduce(tower, level, &value, &Function::zero())?;
        witness.rational = witness.rational.add(&reduced.rational)?;
        let terms = match logarithms(tower, &reduced)? {
            Logarithms::Terms(terms) => terms,
            Logarithms::Obstruction(reason) => return Ok(Decision::NonElementary(reason)),
        };
        // Monic log arguments and conjugate ratios can contribute at infinity.
        let mut correction = Function::zero();
        if !terms.is_empty() {
            correction = fraction(&reduced.normal_numerator, &reduced.normal_denominator)?;
            for term in &terms {
                correction = correction.sub(&term.derivative(tower)?)?;
            }
            if tower.level(&correction) >= level {
                return Err(super::RischError::Invariant(
                    "incomplete residue cancellation",
                ));
            }
            witness.logarithms.extend(terms);
        }
        value = match extension.kind() {
            ExtensionKind::Exponential => {
                let mut constant = Function::zero();
                for (exponent, coefficient) in reduced.modes {
                    if exponent == 0 {
                        constant = coefficient;
                        continue;
                    }
                    let multiplier = extension.growth().mul(&scalar(exponent))?;
                    match rde::solve(tower, level - 1, &multiplier, &coefficient)? {
                        RdeOutcome::Solved(solution) => {
                            witness.rational = witness
                                .rational
                                .add(&monomial(variable, exponent, &solution)?)?;
                        }
                        RdeOutcome::NoSolution(obstruction) => {
                            return Ok(Decision::NonElementary(
                                NonElementaryReason::HyperexponentialRde {
                                    generator: variable.clone(),
                                    exponent,
                                    obstruction,
                                },
                            ));
                        }
                    }
                }
                constant.add(&correction)?
            }
            ExtensionKind::Logarithm => {
                match rde::primitive_polynomial(tower, extension, reduced.modes)? {
                    rde::PrimitiveReduction::Reduced { rational, constant } => {
                        witness.rational = witness.rational.add(&rational)?;
                        constant.add(&correction)?
                    }
                    rde::PrimitiveReduction::Obstruction(degree) => {
                        return Ok(Decision::NonElementary(
                            NonElementaryReason::PrimitivePolynomial {
                                generator: variable.clone(),
                                degree,
                            },
                        ));
                    }
                }
            }
        };
    }
    Ok(Decision::Elementary(Box::new(witness)))
}
