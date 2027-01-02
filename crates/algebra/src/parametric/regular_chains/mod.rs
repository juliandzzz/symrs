//! Disjoint square-free regular systems over the algebraic closure of Q.
//!
//! Projection proceeds from highest to lowest priority. Pseudo-division is
//! valid on the open set where its pivot survives; its complement is projected
//! separately with the vanished term removed. Before lifting an equation we
//! remove both repeated roots and roots forbidden by any inequation. Thus each
//! retained fibre is nonempty, and every lower component has a dense open set
//! of lifts. In particular no initial vanishes on a component of the preceding
//! saturated chain, even if a lower equation is reducible.

mod fibre;

use std::{collections::BTreeSet, convert::Infallible, sync::Arc};

use num_traits::{One, Signed, Zero};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use super::sparse::{self, PseudoRemainderError, join_variable, split_variable};
use crate::{CompactPoly, Polynomial, PolynomialError, Symbol, polynomial::canonical_support};

/// A triangular system together with its open conditions. Its points satisfy
/// all equations and make **every** inequation nonzero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegularChain {
    variables: Arc<[Symbol]>,
    equations: Vec<Polynomial>,
    inequations: Vec<Polynomial>,
}

impl RegularChain {
    /// Triangular equations, from lowest to highest main variable.
    #[must_use]
    pub fn equations(&self) -> &[Polynomial] {
        &self.equations
    }

    /// Nonvanishing conditions, including all nonconstant initials and
    /// separants and the pivots used to specialize this branch.
    #[must_use]
    pub fn inequations(&self) -> &[Polynomial] {
        &self.inequations
    }

    /// Highest-priority variable with positive degree, ignoring unused ring axes.
    #[must_use]
    pub fn main_variable(&self, polynomial: &Polynomial) -> Option<&Symbol> {
        self.variables.iter().find(|x| occurs(polynomial, x))
    }

    /// Leading coefficient in this order, or the polynomial itself for a constant.
    ///
    /// # Errors
    /// Fails for a malformed polynomial, an undeclared variable or cancellation.
    pub fn initial(&self, polynomial: &Polynomial) -> Result<Polynomial> {
        validate(polynomial, &self.variables.iter().collect())?;
        let Some(x) = self.main_variable(polynomial) else {
            return Ok(canonical_support(polynomial.clone()));
        };
        let (_, initial) = split_variable::<u32>(polynomial, x)?
            .pop_last()
            .expect("positive degree");
        Ok(canonical_support(initial))
    }

    /// Exact partial derivative in the main variable (zero for a constant).
    ///
    /// # Errors
    /// Fails for a malformed polynomial, an undeclared variable or cancellation.
    pub fn separant(&self, polynomial: &Polynomial) -> Result<Polynomial> {
        validate(polynomial, &self.variables.iter().collect())?;
        let Some(x) = self.main_variable(polynomial) else {
            return Ok(Polynomial::zero());
        };
        let axis = polynomial
            .variables()
            .binary_search(x)
            .expect("main variable");
        let (integer, denominator) = CompactPoly::from_polynomial(polynomial);
        let mut derivative = integer
            .partial_derivative(axis)
            .trim_unused_variables()
            .to_polynomial();
        if !denominator.is_one() {
            for coefficient in derivative.terms.values_mut() {
                check_cancelled()?;
                *coefficient /= &denominator;
            }
        }
        Ok(derivative)
    }

    /// Iterated pseudo-remainder, reducing highest main variable first.
    /// Each actual cancellation scales the dividend by the corresponding
    /// initial. A zero result certifies vanishing throughout the chain.
    ///
    /// # Errors
    /// Fails for invalid input, cancellation or an arithmetic representation failure.
    pub fn pseudo_remainder(&self, polynomial: &Polynomial) -> Result<Polynomial> {
        validate(polynomial, &self.variables.iter().collect())?;
        let mut remainder = polynomial.clone();
        for divisor in self.equations.iter().rev() {
            check_cancelled()?;
            if remainder.is_zero() {
                break;
            }
            let x = self
                .main_variable(divisor)
                .expect("chain equations are nonconstant");
            if degree(&remainder, x) < degree(divisor, x) {
                continue;
            }
            let coefficients = sparse::pseudo_remainder(
                split_variable(&remainder, x)?,
                &split_variable(divisor, x)?,
                |_| Ok(()),
            )?;
            remainder = join_variable(coefficients, x)?;
        }
        Ok(canonical_support(remainder))
    }
}

/// Failure of the input ring contract or an exact arithmetic operation.
#[derive(Debug, Error)]
pub enum RegularChainError {
    #[error("duplicate variable in regular chain order: {0}")]
    DuplicateVariable(Symbol),
    #[error("polynomial variable missing from regular chain order: {0}")]
    MissingVariable(Symbol),
    #[error("gcd indeterminate {0} occurs in a coefficient-chain constraint")]
    NotIndeterminate(Symbol),
    #[error("malformed polynomial ring, exponent vector or coefficient")]
    InvalidPolynomial,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Division(#[from] PseudoRemainderError<Infallible>),
}

type Result<T> = std::result::Result<T, RegularChainError>;

/// Decompose a common zero set into disjoint nonempty square-free regular
/// systems. `variables` lists the highest main variable first and includes
/// free variables. No equations gives affine space; inconsistency gives no chains.
///
/// # Errors
/// Fails on duplicate or omitted variables, malformed input, cancellation or
/// an arithmetic representation failure.
pub fn triangularize(
    polynomials: &[Polynomial],
    variables: &[Symbol],
) -> Result<Vec<RegularChain>> {
    triangularize_with_inequations(polynomials, &[], variables)
}

/// Decompose the locus where `polynomials` vanish and **each** polynomial in
/// `inequations` is nonzero. The same variable order and disjointness
/// guarantees as [`triangularize`] apply.
///
/// # Errors
/// Fails for invalid polynomial rings or variable orders, cancellation, or
/// arithmetic representation failure.
pub fn triangularize_with_inequations(
    polynomials: &[Polynomial],
    inequations: &[Polynomial],
    variables: &[Symbol],
) -> Result<Vec<RegularChain>> {
    check_cancelled()?;
    let mut ring = BTreeSet::new();
    for variable in variables {
        if !ring.insert(variable) {
            return Err(RegularChainError::DuplicateVariable(variable.clone()));
        }
    }
    let mut system = Conditions::default();
    for polynomial in polynomials {
        validate(polynomial, &ring)?;
        if !polynomial.is_zero() {
            system.equations.push(normalize(polynomial));
        }
    }
    let mut impossible = false;
    for guard in inequations {
        validate(guard, &ring)?;
        let guard = normalize(guard);
        impossible |= guard.is_zero();
        if !guard.variables().is_empty() && !system.inequations.contains(&guard) {
            system.inequations.push(guard);
        }
    }
    if impossible {
        return Ok(Vec::new());
    }
    decompose(system, variables)
}

/// Specialize the gcd in `variable` on a disjoint refinement of `chain`.
/// Each pair gives a coefficient chain and a polynomial that specializes to
/// the gcd up to a nonzero scalar at **every** point of that chain. The gcd
/// of two zero polynomials is zero. The indeterminate may be fresh or free
/// of all constraints; it is omitted from the returned coefficient orders.
///
/// # Errors
/// Fails if `variable` occurs in a chain constraint, if another input symbol
/// is undeclared, or on malformed input, cancellation or arithmetic failure.
pub fn regular_gcd(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
    chain: &RegularChain,
) -> Result<Vec<(RegularChain, Polynomial)>> {
    check_cancelled()?;
    if chain
        .equations
        .iter()
        .chain(&chain.inequations)
        .any(|p| occurs(p, variable))
    {
        return Err(RegularChainError::NotIndeterminate(variable.clone()));
    }
    let variables: Vec<_> = chain
        .variables
        .iter()
        .filter(|x| *x != variable)
        .cloned()
        .collect();
    let mut ring: BTreeSet<_> = variables.iter().collect();
    ring.insert(variable);
    validate(left, &ring)?;
    validate(right, &ring)?;
    let base = Conditions {
        equations: chain.equations.clone(),
        inequations: chain.inequations.iter().map(normalize).collect(),
    };
    let mut result = Vec::new();
    for (lower, gcd) in fibre::common_roots(base, &[normalize(left), normalize(right)], variable)? {
        for branch in decompose(lower, &variables)? {
            result.push((branch, gcd.clone()));
        }
    }
    Ok(result)
}

#[derive(Clone, Default)]
struct Conditions {
    equations: Vec<Polynomial>,
    inequations: Vec<Polynomial>,
}

fn decompose(system: Conditions, variables: &[Symbol]) -> Result<Vec<RegularChain>> {
    if system.equations.iter().any(|p| p.variables().is_empty()) {
        return Ok(Vec::new());
    }
    let initial = RegularChain {
        variables: variables.into(),
        equations: Vec::new(),
        inequations: Vec::new(),
    };
    let mut pending = vec![(system, initial)];
    for variable in variables {
        check_cancelled()?;
        let mut next = Vec::new();
        for (mut lower, mut upper) in pending {
            let mut equations = extract(&mut lower.equations, variable);
            let guards = extract(&mut lower.inequations, variable);
            if equations.is_empty() && guards.is_empty() {
                next.push((lower, upper));
                continue;
            }
            // Small pivots first: higher degrees are reduced before their initials
            // can introduce avoidable case splits.
            equations.sort_by_key(|p| (degree(p, variable), p.term_count()));
            let mut fibres = fibre::project(lower, &equations, &guards, variable)?;
            for guard in guards {
                if !upper.inequations.contains(&guard) {
                    upper.inequations.push(guard);
                }
            }
            let Some((lower, equation)) = fibres.pop() else {
                continue;
            };
            for (base, other) in fibres {
                next.push((base, upper.clone().lift(other, variable)));
            }
            next.push((lower, upper.lift(equation, variable)));
        }
        pending = next;
        if pending.is_empty() {
            break;
        }
    }
    Ok(pending
        .into_iter()
        .map(|(_, mut chain)| {
            chain.equations.reverse();
            chain
        })
        .collect())
}

impl RegularChain {
    fn lift(mut self, equation: Polynomial, variable: &Symbol) -> Self {
        if equation.is_zero() {
            return self;
        }
        let axis = equation
            .variables()
            .binary_search(variable)
            .expect("positive-degree lift");
        let polynomial = CompactPoly::from_polynomial(&equation).0;
        let initial = polynomial.coefficient_in(axis, degree(&equation, variable));
        let separant = polynomial.partial_derivative(axis);
        self.guard(initial);
        self.guard(separant);
        self.equations.push(equation);
        self
    }

    fn guard(&mut self, polynomial: CompactPoly) {
        let guard = polynomial.trim_unused_variables().to_polynomial();
        if !guard.variables().is_empty() && !self.inequations.contains(&guard) {
            self.inequations.push(guard);
        }
    }
}

impl Conditions {
    /// Split into zero / nonzero loci, deciding known associates and units here.
    fn split(mut self, coefficient: &Polynomial) -> (Option<Self>, Option<Self>) {
        let test = normalize(coefficient);
        if test.is_zero() || self.equations.contains(&test) {
            return (Some(self), None);
        }
        if test.variables().is_empty() || self.inequations.contains(&test) {
            return (None, Some(self));
        }
        let mut zero = self.clone();
        zero.equations.push(test.clone());
        self.inequations.push(test);
        (Some(zero), Some(self))
    }
}

fn extract(polynomials: &mut Vec<Polynomial>, variable: &Symbol) -> Vec<Polynomial> {
    polynomials
        .extract_if(.., |p| p.variables().binary_search(variable).is_ok())
        .collect()
}

fn occurs(p: &Polynomial, variable: &Symbol) -> bool {
    p.variables()
        .binary_search(variable)
        .is_ok_and(|axis| p.terms().any(|(powers, _)| powers[axis] != 0))
}

fn degree(p: &Polynomial, variable: &Symbol) -> u32 {
    let Ok(axis) = p.variables().binary_search(variable) else {
        return 0;
    };
    p.terms().map(|(powers, _)| powers[axis]).max().unwrap_or(0)
}

// All fibre arithmetic therefore starts with integral coefficients. Only a
// rational unit is removed here, never a possibly vanishing parameter factor.
fn normalize(p: &Polynomial) -> Polynomial {
    let primitive = CompactPoly::from_polynomial(p).0.primitive_part();
    let value = canonical_support(primitive.to_polynomial());
    if value
        .terms
        .last_key_value()
        .is_some_and(|(_, c)| c.is_negative())
    {
        -value
    } else {
        value
    }
}

fn validate(p: &Polynomial, ring: &BTreeSet<&Symbol>) -> Result<()> {
    check_cancelled()?;
    if !p.variables().is_sorted_by(|a, b| a < b) {
        return Err(RegularChainError::InvalidPolynomial);
    }
    for variable in p.variables() {
        if !ring.contains(variable) {
            return Err(RegularChainError::MissingVariable(variable.clone()));
        }
    }
    for (powers, coefficient) in p {
        check_cancelled()?;
        if powers.len() != p.variables().len()
            || coefficient.is_zero()
            || coefficient.denom().is_zero()
        {
            return Err(RegularChainError::InvalidPolynomial);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
