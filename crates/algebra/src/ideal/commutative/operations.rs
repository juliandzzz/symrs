use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::ideal::ideals::{LexIdeal, ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};
use crate::{
    GroebnerBasis, GroebnerLimits, Polynomial, PolynomialConversionError, PolynomialError, Symbol,
    UniPolynomial,
};

use super::error::CommutativeAlgebraError as Error;
use super::ring::{exponents, extend, lex_symbols, polynomial, rename};

impl PolynomialIdeal {
    /// Computes the quotient `self : divisor` in the same polynomial ring.
    pub fn quotient(&self, divisor: &Self) -> Result<Self, Error> {
        self.quotient_with_limits(divisor, ModuleIdealLimits::default())
    }

    /// Computes the ideal quotient with explicit resource limits.
    pub fn quotient_with_limits(
        &self,
        divisor: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, Error> {
        quotient_lex(self.lex(), divisor.lex(), limits).map(Self::from_lex)
    }

    /// Saturates this ideal by the powers of `factor`.
    pub fn saturate(&self, factor: &Polynomial) -> Result<Self, Error> {
        self.saturate_with_limits(factor, ModuleIdealLimits::default())
    }

    /// Saturates by the powers of `factor` with explicit resource limits.
    pub fn saturate_with_limits(
        &self,
        factor: &Polynomial,
        limits: ModuleIdealLimits,
    ) -> Result<Self, Error> {
        saturate_lex(self.lex(), factor, limits).map(Self::from_lex)
    }

    /// Saturates this ideal by the powers of a divisor ideal in the same ring.
    pub fn saturate_ideal(&self, divisor: &Self) -> Result<Self, Error> {
        self.saturate_ideal_with_limits(divisor, ModuleIdealLimits::default())
    }

    /// Saturates by the divisor ideal with explicit resource limits.
    pub fn saturate_ideal_with_limits(
        &self,
        divisor: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, Error> {
        saturate_ideal_lex(self.lex(), divisor.lex(), limits).map(Self::from_lex)
    }

    /// Tests algebraic radical membership over Q, not just vanishing on real points.
    pub fn radical_contains(&self, polynomial: &Polynomial) -> Result<bool, Error> {
        self.radical_contains_with_limits(polynomial, ModuleIdealLimits::default())
    }

    /// Tests radical membership with explicit resource limits.
    pub fn radical_contains_with_limits(
        &self,
        polynomial: &Polynomial,
        limits: ModuleIdealLimits,
    ) -> Result<bool, Error> {
        Ok(saturate_lex(self.lex(), polynomial, limits)?.is_unit_ideal())
    }

    /// Contracts this ideal to the ring on the variables not eliminated.
    pub fn eliminate(&self, variables: &[Symbol]) -> Result<Self, Error> {
        self.eliminate_with_limits(variables, ModuleIdealLimits::default())
    }

    /// Contracts to a smaller polynomial ring with explicit resource limits.
    pub fn eliminate_with_limits(
        &self,
        variables: &[Symbol],
        limits: ModuleIdealLimits,
    ) -> Result<Self, Error> {
        eliminate_lex(self.lex(), variables, limits).map(Self::from_lex)
    }
}

/// Computes I:J in the common declared ring.
pub fn ideal_quotient(
    ideal: &PolynomialIdeal,
    divisor: &PolynomialIdeal,
) -> Result<PolynomialIdeal, Error> {
    ideal.quotient(divisor)
}

/// Computes I:J with explicit Gröbner and exact-division bounds.
pub fn ideal_quotient_with_limits(
    ideal: &PolynomialIdeal,
    divisor: &PolynomialIdeal,
    limits: ModuleIdealLimits,
) -> Result<PolynomialIdeal, Error> {
    ideal.quotient_with_limits(divisor, limits)
}

/// Computes I:f^∞ by exact inverse-variable elimination.
pub fn ideal_saturation(
    ideal: &PolynomialIdeal,
    factor: &Polynomial,
) -> Result<PolynomialIdeal, Error> {
    ideal.saturate(factor)
}

/// Computes and certifies I:f^∞ subject to explicit resource limits.
pub fn ideal_saturation_with_limits(
    ideal: &PolynomialIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<PolynomialIdeal, Error> {
    ideal.saturate_with_limits(factor, limits)
}

/// Computes I:J^∞, the intersection of saturations by individual generators of J.
pub fn ideal_saturation_ideal(
    ideal: &PolynomialIdeal,
    divisor: &PolynomialIdeal,
) -> Result<PolynomialIdeal, Error> {
    ideal.saturate_ideal(divisor)
}

/// Computes I:J^∞ with explicit resource limits.
pub fn ideal_saturation_ideal_with_limits(
    ideal: &PolynomialIdeal,
    divisor: &PolynomialIdeal,
    limits: ModuleIdealLimits,
) -> Result<PolynomialIdeal, Error> {
    ideal.saturate_ideal_with_limits(divisor, limits)
}

/// Contracts I to the ring on the complement of `eliminated`.
pub fn eliminate_variables(
    ideal: &PolynomialIdeal,
    eliminated: &[Symbol],
) -> Result<PolynomialIdeal, Error> {
    ideal.eliminate(eliminated)
}

/// Contracts an ideal to a coordinate subring using a reordered lexicographic basis.
pub fn eliminate_variables_with_limits(
    ideal: &PolynomialIdeal,
    eliminated: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<PolynomialIdeal, Error> {
    ideal.eliminate_with_limits(eliminated, limits)
}

/// Tests whether f lies in √I (not just vanishing on real points).
pub fn radical_contains(ideal: &PolynomialIdeal, factor: &Polynomial) -> Result<bool, Error> {
    ideal.radical_contains(factor)
}

/// Tests radical membership by the Rabinowitsch unit-ideal criterion.
pub fn radical_contains_with_limits(
    ideal: &PolynomialIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<bool, Error> {
    ideal.radical_contains_with_limits(factor, limits)
}

/// Bounds dense eliminants and Gröbner work for the zero-dimensional radical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RadicalLimits {
    ideal: ModuleIdealLimits,
    max_eliminant_degree: usize,
}

impl RadicalLimits {
    /// Configures the ideal operations and the maximum univariate eliminant degree.
    pub const fn new(ideal: ModuleIdealLimits, max_eliminant_degree: usize) -> Self {
        Self {
            ideal,
            max_eliminant_degree,
        }
    }
}

impl Default for RadicalLimits {
    fn default() -> Self {
        Self::new(ModuleIdealLimits::default(), 64)
    }
}

/// Computes √I for a zero-dimensional quotient using Seidenberg’s lemma.
pub fn zero_dimensional_radical(ideal: &PolynomialIdeal) -> Result<PolynomialIdeal, Error> {
    zero_dimensional_radical_with_limits(ideal, RadicalLimits::default())
}

/// Adjoins square-free univariate eliminants using explicit degree and Gröbner bounds.
pub fn zero_dimensional_radical_with_limits(
    ideal: &PolynomialIdeal,
    limits: RadicalLimits,
) -> Result<PolynomialIdeal, Error> {
    zero_dimensional_radical_lex(ideal.lex(), limits).map(PolynomialIdeal::from_lex)
}

fn quotient_lex(
    ideal: &LexIdeal,
    divisor: &LexIdeal,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    ideal.require_same_ring(divisor)?;
    intersect_over_generators(ideal, divisor, limits, |f| {
        principal_quotient(ideal, f, limits)
    })
}

pub(super) fn saturate_lex(
    ideal: &LexIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    ideal.validate_polynomial(factor)?;
    if factor.is_zero() {
        return Ok(ideal.derive([Polynomial::one()], limits)?);
    }
    if ideal.is_zero() || ideal.is_unit_ideal() || factor.variables().is_empty() {
        return Ok(ideal.clone());
    }
    let (aux, extended) = extend(ideal.variables());
    let minus_t = polynomial(std::slice::from_ref(&aux), [(vec![1], -BigRational::one())])?;
    let relation = Polynomial::one() + minus_t.mul(factor)?;
    let mut system = ideal.generators();
    system.push(relation);
    let result = project(system, &extended, &[aux], limits)?;
    if !principal_quotient(&result, factor, limits)?.equals(&result)? {
        return Err(Error::Invariant(
            "inverse-variable contraction is not saturated",
        ));
    }
    certify_saturation(ideal, factor, &result, limits.groebner)?;
    Ok(result)
}

fn saturate_ideal_lex(
    ideal: &LexIdeal,
    divisor: &LexIdeal,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    ideal.require_same_ring(divisor)?;
    intersect_over_generators(ideal, divisor, limits, |f| saturate_lex(ideal, f, limits))
}

pub(super) fn eliminate_lex(
    ideal: &LexIdeal,
    eliminated: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    let eliminated: BTreeSet<_> = eliminated.iter().cloned().collect();
    for var in &eliminated {
        if !ideal.has_coordinate(var) {
            return Err(ModuleIdealError::UndeclaredVariable(var.name().to_owned()).into());
        }
    }
    if eliminated.is_empty() {
        return Ok(ideal.clone());
    }
    let result = project(
        ideal.generators(),
        &ideal.coordinate_symbols().cloned().collect::<Vec<_>>(),
        &eliminated.into_iter().collect::<Vec<_>>(),
        limits,
    )?;
    certify_inclusion(&result, ideal)?;
    Ok(result)
}

pub(super) fn zero_dimensional_radical_lex(
    ideal: &LexIdeal,
    limits: RadicalLimits,
) -> Result<LexIdeal, Error> {
    if ideal.is_unit_ideal() {
        return Ok(ideal.clone());
    }
    if !ideal.is_zero_dimensional() {
        return Err(Error::NotZeroDimensional);
    }
    let mut system = ideal.generators();
    for variable in ideal.coordinate_symbols() {
        let eliminant = if let Some(eliminant) = ideal.univariate_eliminant(variable) {
            eliminant
        } else {
            let others = ideal
                .coordinate_symbols()
                .filter(|v| *v != variable)
                .cloned()
                .collect::<Vec<_>>();
            eliminate_lex(ideal, &others, limits.ideal)?
                .univariate_eliminant(variable)
                .ok_or(Error::Invariant(
                    "zero-dimensional ideal has no univariate eliminant",
                ))?
        };
        let max_degree = limits.max_eliminant_degree;
        let dense =
            UniPolynomial::from_polynomial(&eliminant, variable, max_degree).map_err(|error| {
                match error {
                    PolynomialConversionError::DegreeLimit { .. } => Error::Limit {
                        resource: "radical eliminant degree",
                        limit: max_degree,
                    },
                    PolynomialConversionError::VariableMismatch(_) => {
                        Error::Invariant("univariate eliminant has a foreign variable")
                    }
                }
            })?;
        let square_free = dense
            .exact_quotient(&dense.gcd(&dense.derivative()))
            .ok_or(Error::Invariant(
                "eliminant GCD does not divide the eliminant",
            ))?;
        system.push(square_free.to_polynomial(variable));
    }
    let radical = ideal.derive(system, limits.ideal)?;
    certify_inclusion(ideal, &radical)?;
    Ok(radical)
}

fn intersect_over_generators(
    ideal: &LexIdeal,
    divisor: &LexIdeal,
    limits: ModuleIdealLimits,
    mut operation: impl FnMut(&Polynomial) -> Result<LexIdeal, Error>,
) -> Result<LexIdeal, Error> {
    let mut result = ideal.derive([Polynomial::one()], limits)?;
    for f in divisor.generators() {
        result = intersect_lex(&result, &operation(&f)?, limits)?;
    }
    certify_inclusion(ideal, &result)?;
    Ok(result)
}

fn principal_quotient(
    ideal: &LexIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    if factor.is_zero() {
        return Ok(ideal.derive([Polynomial::one()], limits)?);
    }
    if ideal.is_zero() || ideal.is_unit_ideal() || factor.variables().is_empty() {
        return Ok(ideal.clone());
    }
    let principal = ideal.derive([factor.clone()], limits)?;
    let common = intersect_lex(ideal, &principal, limits)?;
    let variables: Vec<_> = ideal.coordinate_symbols().cloned().collect();
    let quotients = common
        .generators()
        .iter()
        .map(|product| divide_exact(product, factor, &variables, limits.groebner))
        .collect::<Result<Vec<_>, _>>()?;
    let result = ideal.derive(quotients, limits)?;
    result.generators().iter().try_for_each(|q| {
        if ideal.contains(&q.mul(factor)?)? {
            Ok(())
        } else {
            Err(Error::Invariant(
                "quotient generator times divisor is outside the input ideal",
            ))
        }
    })?;
    Ok(result)
}

pub(super) fn intersect_lex(
    left: &LexIdeal,
    right: &LexIdeal,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    if left.is_unit_ideal() || right.is_zero() {
        return Ok(right.clone());
    }
    if right.is_unit_ideal() || left.is_zero() {
        return Ok(left.clone());
    }
    let (aux, extended) = extend(left.variables());
    let t = polynomial(std::slice::from_ref(&aux), [(vec![1], BigRational::one())])?;
    let one_minus_t = polynomial(
        std::slice::from_ref(&aux),
        [
            (vec![0], BigRational::one()),
            (vec![1], -BigRational::one()),
        ],
    )?;
    let mut system = left
        .generators()
        .iter()
        .map(|p| t.mul(p))
        .collect::<Result<Vec<_>, _>>()?;
    system.extend(
        right
            .generators()
            .iter()
            .map(|p| one_minus_t.mul(p))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let result = project(system, &extended, &[aux], limits)?;
    certify_inclusion(&result, left)?;
    certify_inclusion(&result, right)?;
    Ok(result)
}

fn project(
    system: Vec<Polynomial>,
    ring: &[Symbol],
    eliminated: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<LexIdeal, Error> {
    let retained: Vec<_> = ring
        .iter()
        .filter(|v| !eliminated.contains(v))
        .cloned()
        .collect();
    let order: Vec<_> = eliminated.iter().chain(&retained).cloned().collect();
    let ordered = lex_symbols(order.len());
    let rows = system
        .iter()
        .map(|p| rename(p, &order, &ordered))
        .collect::<Result<Vec<_>, _>>()?;
    let basis = GroebnerBasis::compute_with_limits(rows, limits.groebner)?;
    let last_eliminated = ordered[..eliminated.len()].last();
    let narrowed = basis.cloned_polynomials_where(|p| {
        p.variables()
            .iter()
            .all(|v| last_eliminated.is_none_or(|last| v > last))
    });
    let projected = narrowed
        .iter()
        .map(|p| rename(p, &ordered, &order))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(LexIdeal::new_with_limits(projected, retained, limits)?)
}

fn certify_saturation(
    ideal: &LexIdeal,
    factor: &Polynomial,
    result: &LexIdeal,
    limits: GroebnerLimits,
) -> Result<(), Error> {
    certify_inclusion(ideal, result)?;
    let mut remaining = limits.max_reduction_steps;
    result.generators().iter().try_for_each(|generator| {
        let mut remainder = ideal.normal_form(generator)?;
        while !remainder.is_zero() {
            remaining = remaining.checked_sub(1).ok_or(Error::Limit {
                resource: "saturation witness multiplications",
                limit: limits.max_reduction_steps,
            })?;
            let product = remainder.mul(factor)?;
            if product.term_count() > limits.max_terms_per_polynomial {
                return Err(Error::Limit {
                    resource: "saturation witness terms",
                    limit: limits.max_terms_per_polynomial,
                });
            }
            remainder = ideal.normal_form(&product)?;
        }
        Ok(())
    })
}

fn certify_inclusion(left: &LexIdeal, right: &LexIdeal) -> Result<(), Error> {
    left.generators().iter().try_for_each(|p| {
        if right.contains(p)? {
            Ok(())
        } else {
            Err(Error::Invariant("certified ideal inclusion failed"))
        }
    })
}

fn divide_exact(
    dividend: &Polynomial,
    divisor: &Polynomial,
    variables: &[Symbol],
    limits: GroebnerLimits,
) -> Result<Polynomial, Error> {
    let aligned = |p: &Polynomial| {
        p.terms()
            .map(|(powers, c)| (exponents(p.variables(), powers, variables), c.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let mut remainder = aligned(dividend);
    let divisor = aligned(divisor);
    let (divisor_lead, divisor_coefficient) = divisor.last_key_value().expect("divisor is nonzero");
    let mut quotient = BTreeMap::new();
    while let Some((lead, coefficient)) = remainder.last_key_value() {
        if quotient.len() >= limits.max_reduction_steps {
            return Err(Error::Limit {
                resource: "exact division steps",
                limit: limits.max_reduction_steps,
            });
        }
        if quotient.len() >= limits.max_terms_per_polynomial {
            return Err(Error::Limit {
                resource: "exact quotient terms",
                limit: limits.max_terms_per_polynomial,
            });
        }
        let shift = lead
            .iter()
            .zip(divisor_lead)
            .map(|(&a, &b)| a.checked_sub(b))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Invariant(
                "intersection generator is not exactly divisible",
            ))?;
        let scale = coefficient / divisor_coefficient;
        check_coefficient(&scale, limits)?;
        for (powers, c) in &divisor {
            let shifted = powers
                .iter()
                .zip(&shift)
                .map(|(&a, &b)| a.checked_add(b))
                .collect::<Option<Vec<_>>>()
                .ok_or(PolynomialError::ExponentOverflow)?;
            let updated = remainder.remove(&shifted).unwrap_or_default() - c * &scale;
            if !updated.is_zero() {
                check_coefficient(&updated, limits)?;
                remainder.insert(shifted, updated);
                if remainder.len() > limits.max_terms_per_polynomial {
                    return Err(Error::Limit {
                        resource: "exact division remainder terms",
                        limit: limits.max_terms_per_polynomial,
                    });
                }
            }
        }
        quotient.insert(shift, scale);
    }
    polynomial(variables, quotient)
}

fn check_coefficient(value: &BigRational, limits: GroebnerLimits) -> Result<(), Error> {
    if value.numer().bits().max(value.denom().bits()) > limits.max_coefficient_bits {
        return Err(Error::Limit {
            resource: "exact division coefficient bits",
            limit: usize::try_from(limits.max_coefficient_bits).unwrap_or(usize::MAX),
        });
    }
    Ok(())
}
