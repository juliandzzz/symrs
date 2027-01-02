//! Ritt–Wu pseudo-reduction and conditional polynomial theorem certificates.

use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::One;

use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Polynomial, Symbol};

use super::algebraic::distinct_variables;
use super::formula::{RealFormula, RelationOp};
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{
    add, coefficients, constant_value, degree, from_terms, multiply, power, reduced_ratio, scale,
    support,
};
use super::qe::decide_real_sentence;

/// An ascending, autoreduced set obtained by pseudo-remainders and univariate square-free reduction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicSet {
    chain: Vec<Equation>,
}

impl CharacteristicSet {
    /// The equations, in increasing leader rank.
    pub fn equations(&self) -> impl Iterator<Item = &Polynomial> {
        self.chain.iter().map(|equation| &equation.polynomial)
    }

    /// The nonconstant initials that must be nonzero for pseudo-reduction to prove implications.
    pub fn non_degeneracy_conditions(&self) -> impl Iterator<Item = &Polynomial> {
        self.chain
            .iter()
            .filter_map(|equation| equation.leader.as_ref().map(|leader| &leader.initial))
            .filter(|initial| constant_value(initial).is_none())
    }

    fn reduce(
        &self,
        polynomial: &Polynomial,
        work: &mut Work,
    ) -> Result<Polynomial, GeometryError> {
        let mut remainder = polynomial.clone();
        for equation in self.chain.iter().rev() {
            if remainder.is_zero() {
                break;
            }
            let Some(leader) = &equation.leader else {
                return Ok(Polynomial::zero());
            };
            remainder = pseudo_divide(&remainder, &equation.polynomial, &leader.variable, work)?;
        }
        Ok(remainder)
    }
}

/// A polynomial implication result for the nondegenerate locus of the hypotheses.
#[derive(Debug)]
pub enum WuProofResult {
    /// The conclusion pseudo-reduces to zero. The listed initials must be nonzero.
    Proved {
        characteristic_set: CharacteristicSet,
        non_degeneracy_conditions: Vec<Polynomial>,
    },
    /// A real point satisfying the hypotheses and non-degeneracy conditions, but not the conclusion.
    Disproved {
        counterexample: Vec<(Symbol, RealAlgebraic)>,
    },
    /// The pseudo-remainder did not vanish, but there is no real counterexample on this locus.
    Undetermined,
}

/// Computes the pseudo-remainder of `dividend` by a nonzero `divisor` in `variable`.
pub fn pseudo_rem(
    dividend: &Polynomial,
    divisor: &Polynomial,
    variable: &Symbol,
    limits: CadLimits,
) -> Result<Polynomial, GeometryError> {
    let mut work = Work::new(limits);
    work.validate_polynomial(dividend)?;
    work.validate_polynomial(divisor)?;
    if divisor.is_zero() {
        return Err(GeometryError::ZeroPolynomial);
    }
    pseudo_divide(dividend, divisor, variable, &mut work)
}

/// Constructs an ascending characteristic set, using the last variable in
/// `var_order` as the highest-ranking possible leader.
pub fn characteristic_set(
    hypotheses: &[Polynomial],
    var_order: &[Symbol],
    limits: CadLimits,
) -> Result<CharacteristicSet, GeometryError> {
    build_set(hypotheses, var_order, &mut Work::new(limits))
}

/// Applies the bounded Wu method using default resource limits.
pub fn wu_prove_theorem(
    hypotheses: &[Polynomial],
    conclusion: &Polynomial,
    var_order: &[Symbol],
) -> Result<WuProofResult, GeometryError> {
    wu_prove_theorem_with_limits(hypotheses, conclusion, var_order, CadLimits::default())
}

/// Proves an equality on the nondegenerate hypothesis locus by pseudo-reduction,
/// or certifies a counterexample there by real decision.
pub fn wu_prove_theorem_with_limits(
    hypotheses: &[Polynomial],
    conclusion: &Polynomial,
    var_order: &[Symbol],
    limits: CadLimits,
) -> Result<WuProofResult, GeometryError> {
    let mut work = Work::new(limits);
    validate_order(std::slice::from_ref(conclusion), var_order, &work)?;
    let characteristic_set = build_set(hypotheses, var_order, &mut work)?;
    let non_degeneracy_conditions: Vec<_> = characteristic_set
        .non_degeneracy_conditions()
        .cloned()
        .collect();
    if characteristic_set.reduce(conclusion, &mut work)?.is_zero() {
        return Ok(WuProofResult::Proved {
            characteristic_set,
            non_degeneracy_conditions,
        });
    }
    let constraints = hypotheses
        .iter()
        .cloned()
        .map(|p| RealFormula::atom(p, RelationOp::Eq))
        .chain(
            non_degeneracy_conditions
                .into_iter()
                .map(|p| RealFormula::atom(p, RelationOp::Ne)),
        )
        .chain([RealFormula::atom(conclusion.clone(), RelationOp::Ne)]);
    let sentence = var_order
        .iter()
        .rev()
        .fold(RealFormula::and_all(constraints), |formula, variable| {
            RealFormula::Exists(variable.clone(), Box::new(formula))
        });
    let decision = decide_real_sentence(&sentence, limits)?;
    if decision.is_true() {
        let counterexample = if var_order.is_empty() {
            Vec::new()
        } else {
            decision
                .evidence()
                .ok_or(GeometryError::Invariant(
                    "true existential lacks a counterexample",
                ))?
                .to_vec()
        };
        Ok(WuProofResult::Disproved { counterexample })
    } else {
        Ok(WuProofResult::Undetermined)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Leader {
    rank: usize,
    variable: Symbol,
    degree: u32,
    initial: Polynomial,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Equation {
    polynomial: Polynomial,
    leader: Option<Leader>,
}

impl Equation {
    fn new(polynomial: Polynomial, variables: &[Symbol]) -> Self {
        let leader = variables
            .iter()
            .enumerate()
            .rev()
            .find_map(|(rank, variable)| {
                let degree = degree(&polynomial, variable);
                (degree != 0).then(|| Leader {
                    rank,
                    variable: variable.clone(),
                    degree,
                    initial: coefficients(&polynomial, variable)
                        .remove(&degree)
                        .expect("nonzero initial"),
                })
            });
        Self { polynomial, leader }
    }

    fn rank(&self) -> (usize, u32) {
        self.leader
            .as_ref()
            .map_or((0, 0), |leader| (leader.rank + 1, leader.degree))
    }
}

fn build_set(
    hypotheses: &[Polynomial],
    order: &[Symbol],
    work: &mut Work,
) -> Result<CharacteristicSet, GeometryError> {
    validate_order(hypotheses, order, work)?;
    let mut pool = Vec::new();
    let mut known = HashSet::new();
    for polynomial in hypotheses.iter().filter(|p| !p.is_zero()) {
        insert(polynomial, order, &mut pool, &mut known, work)?;
    }
    loop {
        let set = ascending(&pool, work)?;
        let mut additions = Vec::new();
        for equation in &pool {
            let remainder = set.reduce(&equation.polynomial, work)?;
            if !remainder.is_zero() {
                additions.push(remainder);
            }
        }
        if additions.is_empty() {
            return Ok(set);
        }
        let before = pool.len();
        for remainder in &additions {
            insert(remainder, order, &mut pool, &mut known, work)?;
        }
        if pool.len() == before {
            return Err(GeometryError::Invariant("Ritt–Wu rank failed to decrease"));
        }
    }
}

fn validate_order(
    polynomials: &[Polynomial],
    order: &[Symbol],
    work: &Work,
) -> Result<(), GeometryError> {
    work.validate_variables(order.len())?;
    let names = distinct_variables(order.iter().cloned())?;
    for polynomial in polynomials {
        work.validate_polynomial(polynomial)?;
        if let Some(variable) = support(polynomial).difference(&names).next() {
            return Err(GeometryError::MissingVariable(variable.clone()));
        }
    }
    Ok(())
}

fn insert(
    polynomial: &Polynomial,
    order: &[Symbol],
    pool: &mut Vec<Equation>,
    known: &mut HashSet<Polynomial>,
    work: &mut Work,
) -> Result<(), GeometryError> {
    work.step(polynomial.term_count().max(1))?;
    let square_free;
    let candidate = match polynomial.variables() {
        // A rational univariate equation has no parameter-dependent content to lose.
        [variable] if degree(polynomial, variable) > 1 => {
            square_free =
                reduced_ratio(polynomial, &polynomial.partial_derivative(variable), work)?;
            square_free.numerator()
        }
        _ => polynomial,
    };
    let (_, coefficient) = candidate
        .terms()
        .next_back()
        .expect("nonzero Ritt candidate");
    let monic = scale(candidate, &coefficient.recip());
    work.validate_polynomial(&monic)?;
    if known.insert(monic.clone()) {
        pool.push(Equation::new(monic, order));
    }
    Ok(())
}

fn ascending(equations: &[Equation], work: &mut Work) -> Result<CharacteristicSet, GeometryError> {
    let mut sorted: Vec<_> = equations.iter().collect();
    sorted.sort_by_key(|equation| equation.rank());
    let mut chain: Vec<Equation> = Vec::new();
    for equation in sorted {
        work.step(chain.len().max(1))?;
        let Some(leader) = &equation.leader else {
            return Ok(CharacteristicSet {
                chain: vec![equation.clone()],
            });
        };
        let reduced = chain.iter().all(|other| {
            let earlier = other
                .leader
                .as_ref()
                .expect("nonconstant ascending equation");
            earlier.rank < leader.rank
                && degree(&equation.polynomial, &earlier.variable) < earlier.degree
        });
        if reduced {
            chain.push(equation.clone());
        }
    }
    Ok(CharacteristicSet { chain })
}

fn pseudo_divide(
    dividend: &Polynomial,
    divisor: &Polynomial,
    variable: &Symbol,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let mut remainder = dividend.clone();
    let divisor_terms = coefficients(divisor, variable);
    let (&divisor_degree, initial) = divisor_terms
        .last_key_value()
        .expect("nonzero pseudo-divisor");
    if divisor_degree == 0 {
        return Ok(Polynomial::zero());
    }
    let Some(mut power_left) = degree(dividend, variable).checked_sub(divisor_degree) else {
        return Ok(remainder);
    };
    power_left = power_left
        .checked_add(1)
        .ok_or(crate::PolynomialError::ExponentOverflow)?;
    let minus_one = -BigRational::one();
    while !remainder.is_zero() {
        crate::check_cancelled()?;
        let terms = coefficients(&remainder, variable);
        let (&leading_power, coefficient) =
            terms.last_key_value().expect("nonzero pseudo-remainder");
        let Some(shift) = leading_power.checked_sub(divisor_degree) else {
            break;
        };
        let monomial = from_terms([variable.clone()], [([shift], minus_one.clone())]);
        let subtractor = multiply(&multiply(&monomial, coefficient, work)?, divisor, work)?;
        remainder = add(&multiply(initial, &remainder, work)?, &subtractor, work)?;
        debug_assert!(remainder.is_zero() || degree(&remainder, variable) < leading_power);
        power_left -= 1;
    }
    if !remainder.is_zero() && power_left > 0 {
        remainder = multiply(&remainder, &power(initial, power_left, work)?, work)?;
    }
    Ok(scale(&remainder, &BigRational::one()))
}
