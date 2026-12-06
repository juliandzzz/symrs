use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use crate::{TcsError, TcsLimits};

use super::algebra::{AlgebraWork, multilinearize, polynomial_degree, rational, search_cost};

/// The non-input axioms enabled in a rational PC or PCR certificate.
#[derive(Clone, Copy, Debug)]
pub enum PcMode<'a> {
    /// Only the specified input equations are axioms.
    Rational,
    /// Also allow `x^2 - x = 0` for every variable in the declared ring.
    Boolean,
    /// Boolean axioms, plus `x + x_bar - 1 = 0` for the supplied disjoint pairs.
    Resolution(&'a [(Symbol, Symbol)]),
}

/// A local derivation rule. Line and input indices are zero-based.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PcRule {
    Input(usize),
    Boolean(Symbol),
    Complement(Symbol),
    Multiply {
        line: usize,
        variable: Symbol,
    },
    LinearCombination {
        left: usize,
        left_scale: BigRational,
        right: usize,
        right_scale: BigRational,
    },
}

/// A claimed polynomial equation `polynomial = 0`, with its justification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PcLine {
    pub polynomial: Polynomial,
    pub rule: PcRule,
}

/// Checks a rational PC/PCR refutation from the listed input equations.
///
/// Every line must have total degree at most `max_degree` and the last must
/// equal `1`. A mismatched equation or degree bound returns `false`.
///
/// # Errors
/// Returns an error for a malformed polynomial, invalid reference, unavailable
/// axiom, invalid ring or complement pair, or an exhausted resource limit.
pub fn verify_polynomial_calculus(
    variables: &[Symbol],
    inputs: &[Polynomial],
    mode: PcMode<'_>,
    proof: &[PcLine],
    max_degree: u32,
    limits: TcsLimits,
) -> Result<bool, TcsError> {
    let mut work = AlgebraWork::new(limits);
    work.ring(variables)?;
    work.states(inputs.len())?;
    work.states(proof.len())?;
    work.charge(&[inputs.len()])?;
    work.charge(&[proof.len()])?;
    for input in inputs {
        work.polynomial(input, Some(variables))?;
    }
    let complements = complement_map(variables, mode, &mut work)?;
    for (index, line) in proof.iter().enumerate() {
        work.polynomial(&line.polynomial, Some(variables))?;
        if polynomial_degree(&line.polynomial)? > u64::from(max_degree) {
            return Ok(false);
        }
        let earlier = &proof[..index];
        let referenced = |index: usize| {
            earlier
                .get(index)
                .map(|p| &p.polynomial)
                .ok_or(TcsError::InvalidInput(
                    "PC rule must reference an earlier line",
                ))
        };
        let matches = match &line.rule {
            PcRule::Input(input) => {
                let axiom = inputs
                    .get(*input)
                    .ok_or(TcsError::InvalidInput("invalid PC input index"))?;
                work.equal(axiom, &line.polynomial)?
            }
            PcRule::Boolean(variable) => {
                if matches!(mode, PcMode::Rational) {
                    return Err(TcsError::InvalidInput("Boolean axiom is not enabled"));
                }
                check_variable(variable, variables, &mut work)?;
                let axiom = Polynomial {
                    variables: vec![variable.clone()],
                    terms: BTreeMap::from([
                        (Monomial(Box::new([1])), -BigRational::one()),
                        (Monomial(Box::new([2])), BigRational::one()),
                    ]),
                };
                work.equal(&axiom, &line.polynomial)?
            }
            PcRule::Complement(variable) => {
                work.charge(&[search_cost(complements.len())])?;
                let other = complements.get(variable).ok_or(TcsError::InvalidInput(
                    "complement axiom requires a declared PCR pair",
                ))?;
                let sum = work.add(&variable_polynomial(variable), &variable_polynomial(other))?;
                let axiom = work.add(&sum, &-Polynomial::one())?;
                work.equal(&axiom, &line.polynomial)?
            }
            PcRule::Multiply {
                line: parent,
                variable,
            } => {
                check_variable(variable, variables, &mut work)?;
                let poly = referenced(*parent)?;
                if !poly.is_zero() && polynomial_degree(poly)? >= u64::from(max_degree) {
                    return Ok(false);
                }
                let product = work.multiply(poly, &variable_polynomial(variable))?;
                work.equal(&product, &line.polynomial)?
            }
            PcRule::LinearCombination {
                left,
                left_scale,
                right,
                right_scale,
            } => {
                rational(left_scale)?;
                rational(right_scale)?;
                let a = work.scale(referenced(*left)?, left_scale)?;
                let b = work.scale(referenced(*right)?, right_scale)?;
                let sum = work.add(&a, &b)?;
                work.equal(&sum, &line.polynomial)?
            }
        };
        if !matches {
            return Ok(false);
        }
    }
    match proof.last() {
        Some(line) => work.equal(&line.polynomial, &Polynomial::one()),
        None => Ok(false),
    }
}

/// Computes the canonical multilinear representative modulo all `x^2 - x`.
///
/// This does not substitute PCR complement variables. The ambient ring tag is retained.
///
/// # Errors
/// Returns an error for a malformed polynomial or an exhausted resource limit.
pub fn boolean_multilinear_reduce(
    polynomial: &Polynomial,
    limits: TcsLimits,
) -> Result<Polynomial, TcsError> {
    let mut work = AlgebraWork::new(limits);
    work.polynomial(polynomial, None)?;
    multilinearize(polynomial, &mut work)
}

fn complement_map<'a>(
    variables: &[Symbol],
    mode: PcMode<'a>,
    work: &mut AlgebraWork,
) -> Result<BTreeMap<&'a Symbol, &'a Symbol>, TcsError> {
    let mut map = BTreeMap::new();
    if let PcMode::Resolution(pairs) = mode {
        work.states(pairs.len())?;
        work.charge(&[pairs.len(), search_cost(variables.len()), 2])?;
        if pairs.len() > variables.len() / 2 {
            return Err(TcsError::InvalidInput(
                "PCR pairs must be disjoint declared variables",
            ));
        }
        for (variable, other) in pairs {
            if variables.binary_search(variable).is_err()
                || variables.binary_search(other).is_err()
                || variable == other
                || map.contains_key(variable)
                || map.contains_key(other)
            {
                return Err(TcsError::InvalidInput(
                    "PCR pairs must be disjoint declared variables",
                ));
            }
            map.insert(variable, other);
            map.insert(other, variable);
        }
    }
    Ok(map)
}

fn check_variable(
    variable: &Symbol,
    variables: &[Symbol],
    work: &mut AlgebraWork,
) -> Result<(), TcsError> {
    work.charge(&[search_cost(variables.len())])?;
    if variables.binary_search(variable).is_err() {
        return Err(TcsError::InvalidInput(
            "PC rule uses an undeclared variable",
        ));
    }
    Ok(())
}

fn variable_polynomial(variable: &Symbol) -> Polynomial {
    Polynomial {
        variables: vec![variable.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([1])), BigRational::one())]),
    }
}
