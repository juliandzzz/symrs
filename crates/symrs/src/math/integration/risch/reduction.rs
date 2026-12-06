use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{ParametricPolynomial as Poly, UniPolynomial};

use crate::{Expr, RationalFunction as Function};

use super::super::rational::{IntegrationError, RationalIntegral, integrate_rational};
use super::hermite;
use super::polynomial::{
    as_function, monomial, rational_factors, residue_polynomial, scalar, split,
};
use super::rde::{self, RdeOutcome};
use super::tower::{DifferentialTower, ExtensionKind};
use super::{NonElementaryReason, Result, RischUnsupported};

pub(super) enum Decision {
    Elementary(Box<Witness>),
    NonElementary(NonElementaryReason),
}

pub(super) struct Witness {
    rational: Function,
    logarithms: Vec<(BigRational, Function)>,
    base: Option<RationalIntegral>,
}

impl Witness {
    pub(super) fn derivative(&self, tower: &DifferentialTower) -> Result<Function> {
        let mut result = tower.derive(&self.rational)?;
        for (residue, argument) in &self.logarithms {
            let contribution = tower
                .derive(argument)?
                .div(argument)?
                .mul(&Function::from_rational(residue.clone()))?;
            result = result.add(&contribution)?;
        }
        if let Some(base) = &self.base {
            result = result.add(&base.derivative()?)?;
        }
        Ok(result)
    }

    pub(super) fn to_expr(&self) -> Result<Expr> {
        let mut terms = vec![self.rational.to_expr()?];
        for (residue, argument) in &self.logarithms {
            terms.push(Expr::mul([
                Expr::from(residue.clone()),
                Expr::log_abs(argument.to_expr()?),
            ]));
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
        let mut logarithmic_constant = Function::zero();
        match logarithms(
            tower,
            &reduced.normal_numerator,
            &reduced.normal_denominator,
        )? {
            Logarithms::Terms(terms) => {
                if extension.kind() == ExtensionKind::Exponential {
                    for (residue, argument) in &terms {
                        let (polynomial, _) = split(argument, variable)?;
                        let weighted_degree = Function::from_rational(residue.clone()).mul(
                            &scalar(polynomial.degree().expect("log argument is nonzero")),
                        )?;
                        logarithmic_constant =
                            logarithmic_constant.add(&extension.growth().mul(&weighted_degree)?)?;
                    }
                }
                witness.logarithms.extend(terms);
            }
            Logarithms::Obstruction(reason) => return Ok(Decision::NonElementary(reason)),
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
                constant.sub(&logarithmic_constant)?
            }
            ExtensionKind::Logarithm => {
                match rde::primitive_polynomial(tower, extension, reduced.modes)? {
                    rde::PrimitiveReduction::Reduced { rational, constant } => {
                        witness.rational = witness.rational.add(&rational)?;
                        constant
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

enum Logarithms {
    Terms(Vec<(BigRational, Function)>),
    Obstruction(NonElementaryReason),
}

fn logarithms(
    tower: &DifferentialTower,
    numerator: &Poly,
    denominator: &Poly,
) -> Result<Logarithms> {
    if numerator.is_zero() {
        return Ok(Logarithms::Terms(Vec::new()));
    }
    let residue_variable = tower.fresh_symbol("residue");
    let derivative = hermite::polynomial_derivative(tower, denominator)?;
    let residues = residue_polynomial(denominator, numerator, &derivative, &residue_variable)?;
    let coefficients: Option<Vec<_>> = (0..=residues.degree().expect("nonzero resultant"))
        .map(|degree| residues.coefficient(degree).as_rational())
        .collect();
    let Some(coefficients) = coefficients else {
        return Ok(Logarithms::Obstruction(
            NonElementaryReason::NonConstantResidues {
                generator: denominator.variable().clone(),
                residue_variable,
                polynomial: as_function(&residues)?,
            },
        ));
    };
    let mut terms = Vec::new();
    for (factor, _) in rational_factors(
        &UniPolynomial::from_coefficients(coefficients),
        &residue_variable,
    )? {
        if factor.degree() != Some(1) {
            return Err(RischUnsupported::AlgebraicResidues.into());
        }
        let residue = -factor.coefficient(0);
        if residue.is_zero() {
            continue;
        }
        let shifted =
            numerator.sub(&derivative.scale_by(&Function::from_rational(residue.clone()))?)?;
        let argument = denominator.gcd(&shifted)?;
        if argument.degree() != Some(0) {
            terms.push((residue, as_function(&argument)?));
        }
    }
    Ok(Logarithms::Terms(terms))
}
