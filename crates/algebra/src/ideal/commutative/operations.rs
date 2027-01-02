use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::ideal::ideals::{GradedIdeal, ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};
use crate::{
    GroebnerBasis, GroebnerLimits, Polynomial, PolynomialConversionError, PolynomialError, Symbol,
    UniPolynomial,
};

use super::error::CommutativeAlgebraError as Error;
use super::field_saturation::saturate_over_field;
use super::ring::{exponents, extend, lex_symbols, polynomial, rename};
use crate::{Expr, MonomialOrder, groebner::ParametricIdeal};

// Localization is flat and commutes with intersections, elimination, and
// colons by finitely generated ideals. Compute these in Q[p,x] after
// clearing denominators, then invert all nonzero parameter polynomials.
impl ParametricIdeal {
    pub fn sum(&self, other: &Self) -> Result<Self, Error> {
        self.require_same_ring(other)?;
        let mut generators = self.generators()?;
        generators.extend(other.generators()?);
        Ok(Self::compute(
            &generators,
            Some(self.variables()),
            self.parameters(),
            MonomialOrder::Lex,
            self.groebner_limits(),
        )?)
    }

    pub fn intersection(&self, other: &Self) -> Result<Self, Error> {
        self.require_same_ring(other)?;
        if self.is_unit_ideal() || other.is_zero() {
            return Ok(other.clone());
        }
        if other.is_unit_ideal() || self.is_zero() || self.same_basis(other) {
            return Ok(self.clone());
        }
        let aux = self.auxiliary();
        let var = std::slice::from_ref(&aux);
        let t = polynomial(var, [(vec![1], BigRational::one())])?;
        let complement = Polynomial::one() + polynomial(var, [(vec![1], -BigRational::one())])?;
        let mut equations = Vec::new();
        for (ideal, weight) in [(self, t), (other, complement)] {
            for p in ideal.primitive_generators()? {
                symrs_core::check_cancelled()?;
                equations.push(weight.mul(&p)?);
            }
        }
        self.project_auxiliary(equations, &aux)
    }

    pub(super) fn auxiliary(&self) -> Symbol {
        let mut used = self.variables().to_vec();
        used.extend_from_slice(self.parameters());
        used.sort_unstable();
        super::ring::auxiliary(&used)
    }

    pub(super) fn project_auxiliary(
        &self,
        equations: Vec<Polynomial>,
        auxiliary: &Symbol,
    ) -> Result<Self, Error> {
        let mut order = vec![auxiliary.clone()];
        order.extend_from_slice(self.variables());
        Ok(
            Self::from_polynomials(equations, &order, self.parameters(), self.groebner_limits())?
                .project_prefix(1),
        )
    }

    pub fn quotient(&self, divisor: &Self) -> Result<Self, Error> {
        self.combine(divisor, PolynomialIdeal::quotient_with_limits)
    }

    pub fn saturate_ideal(&self, divisor: &Self) -> Result<Self, Error> {
        self.combine(divisor, PolynomialIdeal::saturate_ideal_with_limits)
    }

    pub fn saturate(&self, factor: &Expr) -> Result<Self, Error> {
        let numerator = self.clear_denominator(factor)?;
        let result = self
            .polynomial_model()?
            .saturate_with_limits(&numerator, self.module_limits())?;
        self.localize(&result)
    }

    pub fn eliminate(&self, variables: &[Symbol]) -> Result<Self, Error> {
        for v in variables {
            if !self.variables().contains(v) {
                return Err(ModuleIdealError::UndeclaredVariable(v.name().to_owned()).into());
            }
        }
        let mut order = self.variables().to_vec();
        order.sort_by_key(|v| !variables.contains(v));
        let prefix = order.iter().take_while(|v| variables.contains(v)).count();
        let lex = if order == self.variables() {
            self.groebner_basis_with_limits(MonomialOrder::Lex, self.groebner_limits())?
        } else {
            Self::from_polynomials(
                self.primitive_generators()?,
                &order,
                self.parameters(),
                self.groebner_limits(),
            )?
        };
        Ok(lex.project_prefix(prefix))
    }

    fn combine(
        &self,
        other: &Self,
        operation: impl FnOnce(
            &PolynomialIdeal,
            &PolynomialIdeal,
            ModuleIdealLimits,
        ) -> Result<PolynomialIdeal, Error>,
    ) -> Result<Self, Error> {
        self.require_same_ring(other)?;
        let result = operation(
            &self.polynomial_model()?,
            &other.polynomial_model()?,
            self.module_limits(),
        )?;
        self.localize(&result)
    }

    fn require_same_ring(&self, other: &Self) -> Result<(), Error> {
        if self.variables() != other.variables() || self.parameters() != other.parameters() {
            return Err(ModuleIdealError::RingMismatch.into());
        }
        Ok(())
    }

    pub(super) fn module_limits(&self) -> ModuleIdealLimits {
        ModuleIdealLimits::default().with_groebner(self.groebner_limits())
    }

    fn polynomial_model(&self) -> Result<PolynomialIdeal, Error> {
        let variables = self.variables().iter().chain(self.parameters()).cloned();
        Ok(PolynomialIdeal::new_with_limits(
            self.primitive_generators()?,
            variables,
            self.module_limits(),
        )?)
    }

    pub(super) fn localize(&self, model: &PolynomialIdeal) -> Result<Self, Error> {
        let variables: Vec<_> = self
            .variables()
            .iter()
            .filter(|v| model.variables().contains(v))
            .cloned()
            .collect();
        Ok(Self::from_polynomials(
            model.generators(),
            &variables,
            self.parameters(),
            self.groebner_limits(),
        )?)
    }
}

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
        quotient(self.graded(), divisor.graded(), limits).map(Self::from_graded)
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
        saturate(self.graded(), factor, limits).map(Self::from_graded)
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
        saturate_ideal(self.graded(), divisor.graded(), limits).map(Self::from_graded)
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
        Ok(saturate(self.graded(), polynomial, limits)?.is_unit_ideal())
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
        eliminate(self.graded(), variables, limits).map(Self::from_graded)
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

/// Computes I:f^∞ by exact field arithmetic or inverse-variable elimination.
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
    pub(super) ideal: ModuleIdealLimits,
    pub(super) max_eliminant_degree: usize,
}

impl RadicalLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            ideal: ModuleIdealLimits::unbounded(),
            max_eliminant_degree: usize::MAX,
        }
    }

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
        Self::new(ModuleIdealLimits::default(), 1_048_576)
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
    radical_by_eliminants(ideal.graded(), limits).map(PolynomialIdeal::from_graded)
}

fn quotient(
    ideal: &GradedIdeal,
    divisor: &GradedIdeal,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
    ideal.require_same_ring(divisor)?;
    intersect_over_generators(ideal, divisor, limits, |f| {
        principal_quotient(ideal, f, limits)
    })
}

pub(super) fn saturate(
    ideal: &GradedIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
    symrs_core::check_cancelled()?;
    ideal.validate_polynomial(factor)?;
    if factor.is_zero() {
        return Ok(ideal.derive([Polynomial::one()], limits)?);
    }
    if ideal.is_zero() || ideal.is_unit_ideal() || factor.variables().is_empty() {
        return Ok(ideal.clone());
    }
    if let Some(result) = saturate_over_field(ideal, factor, limits)? {
        return Ok(result);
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

fn saturate_ideal(
    ideal: &GradedIdeal,
    divisor: &GradedIdeal,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
    ideal.require_same_ring(divisor)?;
    intersect_over_generators(ideal, divisor, limits, |f| saturate(ideal, f, limits))
}

pub(super) fn eliminate(
    ideal: &GradedIdeal,
    eliminated: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
    symrs_core::check_cancelled()?;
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

pub(super) fn radical_by_eliminants(
    ideal: &GradedIdeal,
    limits: RadicalLimits,
) -> Result<GradedIdeal, Error> {
    symrs_core::check_cancelled()?;
    if ideal.is_unit_ideal() {
        return Ok(ideal.clone());
    }
    if !ideal.is_zero_dimensional() {
        return Err(Error::NotZeroDimensional);
    }
    let mut system = ideal.generators();
    for variable in ideal.coordinate_symbols() {
        symrs_core::check_cancelled()?;
        let eliminant = if let Some(eliminant) = ideal.univariate_eliminant(variable) {
            eliminant
        } else {
            let others = ideal
                .coordinate_symbols()
                .filter(|v| *v != variable)
                .cloned()
                .collect::<Vec<_>>();
            eliminate(ideal, &others, limits.ideal)?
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
    ideal: &GradedIdeal,
    divisor: &GradedIdeal,
    limits: ModuleIdealLimits,
    mut operation: impl FnMut(&Polynomial) -> Result<GradedIdeal, Error>,
) -> Result<GradedIdeal, Error> {
    let mut result = ideal.derive([Polynomial::one()], limits)?;
    for f in divisor.generators() {
        symrs_core::check_cancelled()?;
        result = intersect(&result, &operation(&f)?, limits)?;
    }
    certify_inclusion(ideal, &result)?;
    Ok(result)
}

pub(super) fn principal_quotient(
    ideal: &GradedIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
    if factor.is_zero() {
        return Ok(ideal.derive([Polynomial::one()], limits)?);
    }
    if ideal.is_zero() || ideal.is_unit_ideal() || factor.variables().is_empty() {
        return Ok(ideal.clone());
    }
    let principal = ideal.derive([factor.clone()], limits)?;
    let common = intersect(ideal, &principal, limits)?;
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

pub(super) fn intersect(
    left: &GradedIdeal,
    right: &GradedIdeal,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal, Error> {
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
) -> Result<GradedIdeal, Error> {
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
    Ok(GradedIdeal::new_with_limits(projected, retained, limits)?)
}

fn certify_saturation(
    ideal: &GradedIdeal,
    factor: &Polynomial,
    result: &GradedIdeal,
    limits: GroebnerLimits,
) -> Result<(), Error> {
    certify_inclusion(ideal, result)?;
    let mut remaining = limits.max_reduction_steps;
    result.generators().iter().try_for_each(|generator| {
        let mut remainder = ideal.normal_form(generator)?;
        while !remainder.is_zero() {
            symrs_core::check_cancelled()?;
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

fn certify_inclusion(left: &GradedIdeal, right: &GradedIdeal) -> Result<(), Error> {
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
        symrs_core::check_cancelled()?;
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
