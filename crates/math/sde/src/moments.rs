//! Exact Dynkin moment equations for polynomial drift and quadratic covariance.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::Zero;
use symrs::{
    AlgebraicRewrite, DomainCondition, Expr, ExprError, PolynomialUtilityOutcome,
    PolynomialUtilityUnsupported, Symbol, coefficient_in_variable, combine_fractional_powers,
    polynomial_in_variable,
};
use thiserror::Error;

use super::calculus::{SdeError, check_expression, checked_simplify};

const MAX_ORDER: u32 = 32;
const MAX_MOMENTS: usize = 256;
const MAX_TERM_UPDATES: usize = 32_768;
const MAX_PROJECTION_NODES: usize = 4_096;

/// Failure to derive a bounded, closed system of exact moment equations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MomentError {
    #[error("moment {resource} exceeds the limit of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
    #[error("drift and covariance must be polynomial in the state coordinates")]
    NotPolynomial,
    #[error(transparent)]
    Unsupported(#[from] PolynomialUtilityUnsupported),
    #[error("moment {requested:?} requires out-of-basis moment {required:?}")]
    NotClosed {
        requested: Vec<u32>,
        required: Vec<u32>,
    },
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Dynkin ODEs on all raw moments with total degree at most the requested order.
/// The process is assumed to have these moments and satisfy Dynkin's formula.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MomentSystem {
    time: Symbol,
    equations: BTreeMap<Vec<u32>, Terms>,
    domain: Vec<DomainCondition>,
}

impl MomentSystem {
    pub(super) fn from_ito(
        states: &[Symbol],
        time: &Symbol,
        drift: &[Expr],
        covariance: &symrs::SymbolicExprMatrix,
        order: u32,
    ) -> Result<Self, MomentError> {
        if order > MAX_ORDER {
            return Err(limit("total degree", MAX_ORDER as usize));
        }
        let mut basis = Vec::new();
        enumerate_moments(&mut vec![0; states.len()], 0, order, &mut basis)?;
        let domain = drift
            .iter()
            .flat_map(Expr::domain_conditions)
            .chain(covariance.domain_conditions())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut work = MAX_TERM_UPDATES;
        let coefficients = generator_coefficients(states, drift, covariance, &mut work)?;
        let equations = basis
            .into_iter()
            .map(|powers| {
                let row = dynkin_row(&powers, &coefficients, order, &mut work)?;
                Ok((powers, row))
            })
            .collect::<Result<_, MomentError>>()?;
        Ok(Self {
            time: time.clone(),
            equations,
            domain,
        })
    }

    /// Number of stored raw-moment equations, including the constant moment.
    pub fn equation_count(&self) -> usize {
        self.equations.len()
    }

    /// Independent time coordinate.
    pub fn time(&self) -> &Symbol {
        &self.time
    }

    /// Domain premises on the process, kept separate from moment expressions:
    /// a restriction on a state coordinate is not a restriction on its mean.
    pub fn process_domain(&self) -> &[DomainCondition] {
        &self.domain
    }

    /// Returns the raw-moment value and its time derivative for powers in state order.
    /// The zero multi-index is the constant `1`.
    pub fn equation(&self, powers: &[u32]) -> Result<Option<(Expr, Expr)>, MomentError> {
        self.equations
            .get(powers)
            .map(|row| {
                Ok((
                    self.raw_moment(powers),
                    evaluate(row, |needed| self.raw_moment(needed))?,
                ))
            })
            .transpose()
    }

    /// Returns the marginal variance and its ODE, rewrites `E[Xᵢ²]` as `Var[Xᵢ] + E[Xᵢ]²`.
    /// Other raw moments (e.g. mixed moments) are retained when needed.
    pub fn variance_equation(
        &self,
        coordinate: usize,
    ) -> Result<Option<(Expr, Expr)>, MomentError> {
        let dimension = self
            .equations
            .first_key_value()
            .expect("zeroth moment exists")
            .0
            .len();
        if coordinate >= dimension {
            return Ok(None);
        }
        let mut mean_powers = vec![0; dimension];
        mean_powers[coordinate] = 1;
        let mut second_powers = mean_powers.clone();
        second_powers[coordinate] = 2;
        let Some((mean_row, second_row)) = self
            .equations
            .get(&mean_powers)
            .zip(self.equations.get(&second_powers))
        else {
            return Ok(None);
        };
        let mean = self.raw_moment(&mean_powers);
        let variance = Expr::apply(
            "symrs::systems::sde::variance",
            [Expr::symbol(self.time.name()), Expr::integer(coordinate)],
        );
        let second = Expr::add([variance.clone(), Expr::pow(mean.clone(), 2)?]);
        let centralize = |powers: &[u32]| {
            if powers == second_powers {
                second.clone()
            } else {
                self.raw_moment(powers)
            }
        };
        let mean_derivative = evaluate(mean_row, centralize)?;
        let second_derivative = evaluate(second_row, centralize)?;
        let derivative = checked_simplify(Expr::add([
            second_derivative,
            Expr::mul([Expr::integer(-2), mean, mean_derivative]),
        ]))?;
        Ok(Some((variance, derivative)))
    }

    fn raw_moment(&self, powers: &[u32]) -> Expr {
        if powers.iter().all(|power| *power == 0) {
            return Expr::integer(1);
        }
        Expr::apply(
            "symrs::systems::sde::moment",
            std::iter::once(Expr::symbol(self.time.name()))
                .chain(powers.iter().copied().map(Expr::integer)),
        )
    }
}

fn enumerate_moments(
    powers: &mut [u32],
    coordinate: usize,
    remaining: u32,
    basis: &mut Vec<Vec<u32>>,
) -> Result<(), MomentError> {
    if coordinate == powers.len() {
        if basis.len() == MAX_MOMENTS {
            return Err(limit("basis size", MAX_MOMENTS));
        }
        basis.push(powers.to_vec());
        return Ok(());
    }
    for power in 0..=remaining {
        powers[coordinate] = power;
        enumerate_moments(powers, coordinate + 1, remaining - power, basis)?;
    }
    Ok(())
}

// Sparse monomials with Expr coefficients independent of all state coordinates.
type Terms = BTreeMap<Vec<u32>, Expr>;

struct GeneratorTerm {
    derivatives: SpatialDerivatives,
    coefficient: Terms,
}

enum SpatialDerivatives {
    First(usize),
    Second(usize, usize),
}

fn generator_coefficients(
    states: &[Symbol],
    drift: &[Expr],
    covariance: &symrs::SymbolicExprMatrix,
    work: &mut usize,
) -> Result<Vec<GeneratorTerm>, MomentError> {
    let mut result = Vec::new();
    for (i, drift) in drift.iter().enumerate() {
        let coefficient = project(drift, states, work)?;
        if !coefficient.is_empty() {
            result.push(GeneratorTerm {
                derivatives: SpatialDerivatives::First(i),
                coefficient,
            });
        }
    }
    for (i, j, entry) in covariance.iter_stored().filter(|(i, j, _)| i <= j) {
        check_projection_size(entry)?;
        let coefficient = project(&combine_fractional_powers(entry, None), states, work)?;
        if !coefficient.is_empty() {
            result.push(GeneratorTerm {
                derivatives: SpatialDerivatives::Second(i, j),
                coefficient,
            });
        }
    }
    Ok(result)
}

fn project(value: &Expr, states: &[Symbol], work: &mut usize) -> Result<Terms, MomentError> {
    // The value polynomial and its original process-domain guards have distinct roles.
    check_projection_size(value)?;
    let value = AlgebraicRewrite.simplify(value, &[], 0)?.expression;
    let mut terms = BTreeMap::from([(vec![0; states.len()], value)]);
    for (i, state) in states.iter().enumerate() {
        let mut next = BTreeMap::new();
        for (mut powers, coefficient) in terms {
            check_projection_size(&coefficient)?;
            let Some(degree) = polynomial_value(polynomial_in_variable(&coefficient, state))?
            else {
                continue;
            };
            if degree > MAX_ORDER {
                return Err(limit("polynomial coordinate degree", MAX_ORDER as usize));
            }
            consume(work, (degree as usize) + 1)?;
            for exponent in 0..=degree {
                let value =
                    polynomial_value(coefficient_in_variable(&coefficient, state, exponent))?;
                if !value.as_rational().is_some_and(Zero::is_zero) {
                    check_expression(&value)?;
                    powers[i] = exponent;
                    next.insert(powers.clone(), value);
                }
            }
        }
        terms = next;
    }
    Ok(terms)
}

fn dynkin_row(
    powers: &[u32],
    coefficients: &[GeneratorTerm],
    order: u32,
    work: &mut usize,
) -> Result<Terms, MomentError> {
    let mut terms: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for term in coefficients {
        let mut reduced = powers.to_vec();
        let (factor, divisor) = match term.derivatives {
            SpatialDerivatives::First(i) if powers[i] > 0 => {
                reduced[i] -= 1;
                (powers[i], 1)
            }
            SpatialDerivatives::Second(i, j) if powers[i] > 0 && powers[j] > u32::from(i == j) => {
                reduced[i] -= 1;
                reduced[j] -= 1;
                (
                    powers[i] * (powers[j] - u32::from(i == j)),
                    if i == j { 2 } else { 1 },
                )
            }
            _ => continue,
        };
        consume(work, term.coefficient.len())?;
        let factor = Expr::rational(factor, divisor).expect("nonzero constant denominator");
        for (offset, coefficient) in &term.coefficient {
            let required = reduced
                .iter()
                .zip(offset)
                .map(|(power, offset)| power + offset)
                .collect::<Vec<_>>();
            terms
                .entry(required)
                .or_default()
                .push(Expr::mul([factor.clone(), coefficient.clone()]));
        }
    }
    let mut row = BTreeMap::new();
    for (required, terms) in terms {
        let coefficient = checked_simplify(Expr::add(terms))?;
        if coefficient.as_rational().is_some_and(Zero::is_zero) {
            continue;
        }
        if required.iter().sum::<u32>() > order {
            return Err(MomentError::NotClosed {
                requested: powers.to_vec(),
                required,
            });
        }
        row.insert(required, coefficient);
    }
    Ok(row)
}

fn evaluate(row: &Terms, substitute: impl Fn(&[u32]) -> Expr) -> Result<Expr, SdeError> {
    checked_simplify(Expr::add(row.iter().map(|(powers, coefficient)| {
        Expr::mul([coefficient.clone(), substitute(powers)])
    })))
}

fn polynomial_value<T>(outcome: PolynomialUtilityOutcome<T>) -> Result<T, MomentError> {
    match outcome {
        PolynomialUtilityOutcome::Value(value) => Ok(value),
        PolynomialUtilityOutcome::NotPolynomial => Err(MomentError::NotPolynomial),
        PolynomialUtilityOutcome::Unsupported(reason) => Err(reason.into()),
    }
}

fn check_projection_size(value: &Expr) -> Result<(), MomentError> {
    let mut pending = vec![value];
    for _ in 0..MAX_PROJECTION_NODES {
        let Some(node) = pending.pop() else {
            return Ok(());
        };
        pending.extend(node.children());
    }
    if pending.is_empty() {
        Ok(())
    } else {
        Err(limit("polynomial tree size", MAX_PROJECTION_NODES))
    }
}

fn consume(work: &mut usize, amount: usize) -> Result<(), MomentError> {
    *work = work
        .checked_sub(amount)
        .ok_or_else(|| limit("term updates", MAX_TERM_UPDATES))?;
    Ok(())
}

fn limit(resource: &'static str, limit: usize) -> MomentError {
    MomentError::Limit { resource, limit }
}
