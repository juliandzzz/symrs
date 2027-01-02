//! Certified multivariate polynomial factorization over Q.

mod lift;
mod wang;

#[cfg(test)]
mod scaling;

use std::{borrow::Cow, collections::BTreeMap};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    PolynomialFactorization,
};
use crate::modular::PrimePool;
use crate::{CompactPoly, Monomial, Polynomial, PolynomialError, Symbol};

/// Deterministic work limits for certified multivariate factorization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MultivariateFactorizationLimits {
    /// Maximum number of input terms.
    pub max_input_terms: usize,
    /// Maximum number of input variable slots, including inactive slots.
    pub max_variable_slots: usize,
    /// Maximum numerator or denominator bit length of an input coefficient.
    pub max_input_coefficient_bits: u64,
    /// Maximum number of image factor multisets tested across all components.
    pub max_recombination_subsets: usize,
    /// Maximum univariate image degree or total Taylor precision (degree + one).
    pub max_image_degree: usize,
    /// Number of integer specializations tried per primitive component.
    pub max_evaluation_points: usize,
    /// Aggregate budget for sparse Taylor shifts, products and correction solves.
    pub max_lift_work: usize,
    /// Per-image limits. `max_image_degree` replaces `univariate.max_degree`.
    /// Prime and modulus caps also apply to each CRT reconstruction, and
    /// the factorization node cap bounds recursive multivariate splitting.
    pub univariate: FactorizationLimits,
}

impl Default for MultivariateFactorizationLimits {
    fn default() -> Self {
        Self {
            max_input_terms: 1_048_576,
            max_variable_slots: 65_536,
            max_input_coefficient_bits: 1_048_576,
            max_recombination_subsets: 16_777_216,
            max_image_degree: 65_536,
            max_evaluation_points: 256,
            max_lift_work: 1_073_741_824,
            univariate: FactorizationLimits::default(),
        }
    }
}

impl MultivariateFactorizationLimits {
    /// Removes configured work budgets. Representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_input_terms: usize::MAX,
            max_variable_slots: usize::MAX,
            max_input_coefficient_bits: u64::MAX,
            max_recombination_subsets: usize::MAX,
            max_image_degree: usize::MAX,
            max_evaluation_points: usize::MAX,
            max_lift_work: usize::MAX,
            univariate: FactorizationLimits::unbounded(),
        }
    }

    /// Sets the input terms budget.
    #[must_use]
    pub const fn with_max_input_terms(mut self, value: usize) -> Self {
        self.max_input_terms = value;
        self
    }

    /// Sets the variable slots budget.
    #[must_use]
    pub const fn with_max_variable_slots(mut self, value: usize) -> Self {
        self.max_variable_slots = value;
        self
    }

    /// Sets the input coefficient bits budget.
    #[must_use]
    pub const fn with_max_input_coefficient_bits(mut self, value: u64) -> Self {
        self.max_input_coefficient_bits = value;
        self
    }

    /// Sets the recombination subsets budget.
    #[must_use]
    pub const fn with_max_recombination_subsets(mut self, value: usize) -> Self {
        self.max_recombination_subsets = value;
        self
    }

    /// Sets the univariate budget.
    #[must_use]
    pub const fn with_univariate(mut self, value: FactorizationLimits) -> Self {
        self.univariate = value;
        self
    }

    /// Sets the image degree and Taylor precision budget.
    #[must_use]
    pub const fn with_max_image_degree(mut self, max_image_degree: usize) -> Self {
        self.max_image_degree = max_image_degree;
        self
    }

    /// Sets the specialization search budget per primitive component.
    #[must_use]
    pub const fn with_max_evaluation_points(mut self, count: usize) -> Self {
        self.max_evaluation_points = count;
        self
    }

    /// Sets the total work budget for all modular Taylor lifts.
    #[must_use]
    pub const fn with_max_lift_work(mut self, work: usize) -> Self {
        self.max_lift_work = work;
        self
    }

    fn image_limits(self) -> FactorizationLimits {
        FactorizationLimits {
            max_degree: self.max_image_degree,
            ..self.univariate
        }
    }
}

/// A finite resource that can stop multivariate factorization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MultivariateFactorizationResource {
    InputTerms,
    VariableSlots,
    InputCoefficientBits,
    ImageDegree,
    EvaluationPoints,
    LiftWork,
    RecombinationSubsets,
    Univariate(FactorizationResource),
}

/// The finite bound reached before a complete result could be certified.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MultivariateFactorizationResourceLimit {
    pub resource: MultivariateFactorizationResource,
    pub limit: u64,
}

/// Result of bounded exact factorization over Q.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MultivariateFactorizationOutcome {
    Complete(MultivariatePolynomialFactorization),
    Zero,
    ResourceExhausted(MultivariateFactorizationResourceLimit),
}

/// A rational unit times distinct lexicographically monic irreducible factors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultivariatePolynomialFactorization {
    unit: BigRational,
    factors: Vec<MultivariatePolynomialFactor>,
}

impl MultivariatePolynomialFactorization {
    /// Returns the input's lexicographic leading coefficient.
    pub fn unit(&self) -> &BigRational {
        &self.unit
    }

    /// Returns factors ordered by variable names and then sparse term map.
    pub fn factors(&self) -> &[MultivariatePolynomialFactor] {
        &self.factors
    }
}

/// One monic irreducible factor and its positive multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultivariatePolynomialFactor {
    polynomial: Polynomial,
    multiplicity: u32,
}

impl MultivariatePolynomialFactor {
    /// Returns the factor, in its active variable ring.
    pub fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Returns the factor's exponent in the input.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
}

/// Errors in the exact arithmetic or factorization invariants.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum MultivariateFactorizationError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Univariate(#[from] FactorizationError),
    #[error("multivariate factorization invariant failed: {0}")]
    Invariant(&'static str),
}

/// Factors a rational polynomial using bounded specialization and Wang lifting.
/// Exhaustion returns no partial or unverified factors.
pub fn factor_multivariate_polynomial(
    polynomial: &Polynomial,
) -> Result<MultivariateFactorizationOutcome, MultivariateFactorizationError> {
    factor_multivariate_polynomial_with_limits(
        polynomial,
        MultivariateFactorizationLimits::default(),
    )
}

/// Factors a rational polynomial with the specified deterministic bounds.
///
/// Tiny inputs use injective mixed-radix charts. Larger inputs use a
/// full-degree square-free image of each primitive part, sparse modular
/// Taylor lifts, and exact recombination in the original integer ring.
pub fn factor_multivariate_polynomial_with_limits(
    polynomial: &Polynomial,
    limits: MultivariateFactorizationLimits,
) -> Result<MultivariateFactorizationOutcome, MultivariateFactorizationError> {
    factor_with(polynomial, limits, None)
}

/// Uses only the supplied primes for modular GCDs, image factorization and CRT.
pub fn factor_multivariate_polynomial_with_primes(
    polynomial: &Polynomial,
    limits: MultivariateFactorizationLimits,
    primes: &PrimePool,
) -> Result<MultivariateFactorizationOutcome, MultivariateFactorizationError> {
    factor_with(polynomial, limits, Some(primes))
}

fn factor_with(
    polynomial: &Polynomial,
    limits: MultivariateFactorizationLimits,
    primes: Option<&PrimePool>,
) -> Result<MultivariateFactorizationOutcome, MultivariateFactorizationError> {
    match factor_input(polynomial, limits, primes) {
        Ok(outcome) => Ok(outcome),
        Err(Failure::Exhausted(limit)) => {
            Ok(MultivariateFactorizationOutcome::ResourceExhausted(limit))
        }
        Err(Failure::Exact(error)) => Err(error),
    }
}

fn factor_input(
    polynomial: &Polynomial,
    limits: MultivariateFactorizationLimits,
    primes: Option<&PrimePool>,
) -> Result<MultivariateFactorizationOutcome, Failure> {
    use MultivariateFactorizationResource as Resource;

    symrs_core::check_cancelled()?;
    if polynomial.is_zero() {
        return Ok(MultivariateFactorizationOutcome::Zero);
    }
    if polynomial.variables().len() > limits.max_variable_slots {
        return Err(Failure::limit(
            Resource::VariableSlots,
            limits.max_variable_slots,
        ));
    }
    if polynomial.term_count() > limits.max_input_terms {
        return Err(Failure::limit(Resource::InputTerms, limits.max_input_terms));
    }
    if polynomial
        .terms()
        .any(|(_, value)| coefficient_bits(value) > limits.max_input_coefficient_bits)
    {
        return Err(Failure::Exhausted(MultivariateFactorizationResourceLimit {
            resource: Resource::InputCoefficientBits,
            limit: limits.max_input_coefficient_bits,
        }));
    }
    let (leading, unit) = polynomial
        .terms
        .last_key_value()
        .expect("nonzero input has a leading term");
    let unit = unit.clone();
    if leading.0.iter().all(|&exponent| exponent == 0) {
        return Ok(MultivariateFactorizationOutcome::Complete(
            MultivariatePolynomialFactorization {
                unit,
                factors: Vec::new(),
            },
        ));
    }
    let limit = limits.max_image_degree.min(u32::MAX as usize);
    let chart = Chart::new(polynomial);
    if chart.degrees.iter().any(|&degree| degree as usize > limit)
        || (chart.order.len() > 1
            && polynomial.terms().any(|(powers, _)| {
                powers.iter().map(|&p| u64::from(p)).sum::<u64>() >= limit as u64
            }))
    {
        return Err(Failure::limit(Resource::ImageDegree, limit));
    }
    let (input, _) = CompactPoly::from_polynomial(polynomial);
    let input = input.primitive_part();
    let one = input.pow(0)?;
    let integer_factors = wang::factor_primitive(&input, &one, limits, primes)?;
    if !reconstructs_primitive(
        &input,
        &one,
        integer_factors
            .iter()
            .map(|(factor, multiplicity)| (factor, *multiplicity)),
    )? {
        return Err(Failure::invariant(
            "reported factorization did not reconstruct the input",
        ));
    }
    let mut factors = integer_factors
        .iter()
        .map(|(factor, multiplicity)| MultivariatePolynomialFactor {
            polynomial: monic_factor(factor),
            multiplicity: *multiplicity,
        })
        .collect::<Vec<_>>();
    factors.sort_unstable_by(|a, b| {
        a.polynomial
            .variables()
            .cmp(b.polynomial.variables())
            .then_with(|| a.polynomial.terms.cmp(&b.polynomial.terms))
    });
    Ok(MultivariateFactorizationOutcome::Complete(
        MultivariatePolynomialFactorization { unit, factors },
    ))
}

pub(crate) fn square_free_part(
    polynomial: &Polynomial,
) -> Result<Polynomial, MultivariateFactorizationError> {
    let input = CompactPoly::from_polynomial(polynomial).0.primitive_part();
    let one = input.pow(0)?;
    let repeated = repeated_part(&input, &one, &CompactPoly::gcd_zp64)?;
    if repeated == one {
        return Ok(input.to_polynomial());
    }
    Ok(known_quotient(&input, &repeated)?.to_polynomial())
}

struct LiftBudget {
    limit: usize,
    left: usize,
}

impl LiftBudget {
    fn new(limit: usize) -> Self {
        Self { limit, left: limit }
    }

    fn charge(&mut self, work: usize) -> Result<(), Failure> {
        symrs_core::check_cancelled()?;
        self.left = self.left.checked_sub(work).ok_or_else(|| {
            Failure::limit(MultivariateFactorizationResource::LiftWork, self.limit)
        })?;
        Ok(())
    }
}

fn square_free(
    input: &CompactPoly,
    one: &CompactPoly,
    gcd: impl Fn(&CompactPoly, &CompactPoly) -> Result<CompactPoly, PolynomialError>,
) -> Result<Vec<(CompactPoly, u32)>, Failure> {
    let mut repeated = repeated_part(input, one, &gcd)?;
    if repeated == *one {
        return Ok(vec![(input.clone(), 1)]);
    }
    let mut support = known_quotient(input, &repeated)?;
    let mut multiplicity = 1u32;
    let mut components = Vec::new();
    loop {
        symrs_core::check_cancelled()?;
        if repeated == *one {
            // No factor in the support has a higher remaining multiplicity.
            components.push((support, multiplicity));
            break;
        }
        let overlap = gcd(&support, &repeated)?;
        if support != overlap {
            let component = known_quotient(&support, &overlap)?;
            if !is_unit(&component, one) {
                components.push((component, multiplicity));
            }
        }
        repeated = known_quotient(&repeated, &overlap)?;
        support = overlap;
        multiplicity = multiplicity
            .checked_add(1)
            .ok_or_else(|| Failure::invariant("square-free multiplicity overflow"))?;
    }
    Ok(components)
}

fn repeated_part(
    input: &CompactPoly,
    one: &CompactPoly,
    gcd: &impl Fn(&CompactPoly, &CompactPoly) -> Result<CompactPoly, PolynomialError>,
) -> Result<CompactPoly, PolynomialError> {
    let mut repeated = input.clone();
    for variable in 0..input.variables().len() {
        symrs_core::check_cancelled()?;
        let derivative = input.partial_derivative(variable);
        if !derivative.is_zero() {
            repeated = gcd(&repeated, &derivative)?;
            if repeated == *one {
                break;
            }
        }
    }
    Ok(repeated)
}

fn is_unit(polynomial: &CompactPoly, one: &CompactPoly) -> bool {
    polynomial.term_count() == 1 && (polynomial == one || polynomial.neg() == *one)
}

fn known_quotient(
    dividend: &CompactPoly,
    divisor: &CompactPoly,
) -> Result<CompactPoly, MultivariateFactorizationError> {
    dividend
        .div_exact(divisor)?
        .ok_or(MultivariateFactorizationError::Invariant(
            "known divisor failed exact division",
        ))
}

struct RecombinationBudget {
    tried: usize,
    limit: usize,
}

impl RecombinationBudget {
    fn charge(&mut self) -> Result<(), Failure> {
        symrs_core::check_cancelled()?;
        if self.tried == self.limit {
            return Err(Failure::limit(
                MultivariateFactorizationResource::RecombinationSubsets,
                self.limit,
            ));
        }
        self.tried += 1;
        Ok(())
    }
}

#[derive(Debug)]
enum Failure {
    Exhausted(MultivariateFactorizationResourceLimit),
    Exact(MultivariateFactorizationError),
}

impl Failure {
    fn limit(resource: MultivariateFactorizationResource, limit: usize) -> Self {
        Self::Exhausted(MultivariateFactorizationResourceLimit {
            resource,
            limit: limit as u64,
        })
    }

    fn invariant(message: &'static str) -> Self {
        Self::Exact(MultivariateFactorizationError::Invariant(message))
    }
}

impl From<symrs_core::Cancelled> for Failure {
    fn from(reason: symrs_core::Cancelled) -> Self {
        Self::Exact(reason.into())
    }
}

impl From<PolynomialError> for Failure {
    fn from(error: PolynomialError) -> Self {
        Self::Exact(error.into())
    }
}

impl From<MultivariateFactorizationError> for Failure {
    fn from(error: MultivariateFactorizationError) -> Self {
        Self::Exact(error)
    }
}

impl From<FactorizationError> for Failure {
    fn from(error: FactorizationError) -> Self {
        Self::Exact(error.into())
    }
}

fn coefficient_bits(coefficient: &BigRational) -> u64 {
    coefficient.numer().bits().max(coefficient.denom().bits())
}

fn monic_factor(factor: &CompactPoly) -> Polynomial {
    let mut factor = factor.to_polynomial();
    let leading = factor
        .terms
        .values()
        .next_back()
        .expect("factor is nonzero");
    if !leading.is_one() {
        let leading = leading.clone();
        for coefficient in factor.terms.values_mut() {
            *coefficient /= &leading;
        }
    }
    let mut active = vec![false; factor.variables().len()];
    for monomial in factor.terms.keys() {
        for (used, exponent) in active.iter_mut().zip(&monomial.0) {
            *used |= *exponent != 0;
        }
    }
    if active.iter().all(|&used| used) {
        return factor;
    }
    let variables = factor
        .variables
        .into_iter()
        .zip(&active)
        .filter_map(|(variable, used)| used.then_some(variable))
        .collect();
    let terms = factor
        .terms
        .into_iter()
        .map(|(monomial, coefficient)| {
            let exponents = monomial
                .0
                .iter()
                .zip(&active)
                .filter_map(|(exponent, used)| used.then_some(*exponent))
                .collect();
            (Monomial(exponents), coefficient)
        })
        .collect();
    Polynomial { variables, terms }
}

fn reconstructs_primitive<'a>(
    input: &CompactPoly,
    one: &CompactPoly,
    factors: impl IntoIterator<Item = (&'a CompactPoly, u32)>,
) -> Result<bool, PolynomialError> {
    let mut product = one.clone();
    for (factor, multiplicity) in factors {
        for _ in 0..multiplicity {
            symrs_core::check_cancelled()?;
            product = product.mul(factor)?;
        }
    }
    // Gauss's lemma relates the integer primitives up to sign. The rational
    // output restores the scale by making every factor lexicographically monic
    // and returning the original rational leading coefficient as the unit.
    Ok(product == *input || product.neg() == *input)
}

// The mixed-radix encoding is a ring homomorphism, injective on the degree
// box of the input. All exact factors lie in that box, since degrees add
// in each variable. Their images must therefore be among the multisets of
// the certified irreducible univariate image factors.
struct Chart {
    order: Vec<usize>,
    degrees: Vec<u32>,
}

impl Chart {
    fn new(polynomial: &Polynomial) -> Self {
        let mut degrees = vec![0; polynomial.variables().len()];
        for (exponents, _) in polynomial.terms() {
            for (bound, &degree) in degrees.iter_mut().zip(exponents) {
                *bound = (*bound).max(degree);
            }
        }
        let mut order = (0..degrees.len())
            .filter(|&i| degrees[i] != 0)
            .collect::<Vec<_>>();
        order.sort_by_key(|&i| degrees[i]);
        Self { order, degrees }
    }

    fn minimize_three_variable_degree(mut self, polynomial: &Polynomial) -> Self {
        let &[a, b, c] = self.order.as_slice() else {
            return self;
        };
        // The degree fits in 96 bits. A smaller leading coefficient also
        // limits coefficient growth in the univariate monic transform.
        let orders = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let order = orders
            .into_iter()
            .min_by_key(|&[a, b, c]| {
                let ra = u128::from(self.degrees[a]) + 1;
                let rb = u128::from(self.degrees[b]) + 1;
                polynomial
                    .terms()
                    .map(|(powers, coefficient)| {
                        let degree = u128::from(powers[a])
                            + ra * (u128::from(powers[b]) + rb * u128::from(powers[c]));
                        (degree, coefficient.numer().magnitude())
                    })
                    .max_by_key(|&(degree, _)| degree)
                    .expect("nonzero square-free component")
            })
            .expect("three variables have six possible orders");
        self.order.copy_from_slice(&order);
        self
    }

    fn check_degree(&self, polynomial: &Polynomial, limit: usize) -> Result<(), Failure> {
        for (exponents, _) in polynomial.terms() {
            self.checked_power(exponents, limit)?;
        }
        Ok(())
    }

    fn checked_power(&self, exponents: &[u32], limit: usize) -> Result<u32, Failure> {
        let limit = limit.min(u32::MAX as usize);
        let mut power = 0u32;
        for &i in self.order.iter().rev() {
            let next =
                u64::from(power) * (u64::from(self.degrees[i]) + 1) + u64::from(exponents[i]);
            if next > limit as u64 {
                return Err(Failure::limit(
                    MultivariateFactorizationResource::ImageDegree,
                    limit,
                ));
            }
            power = next as u32;
        }
        Ok(power)
    }

    fn encode(&self, polynomial: &Polynomial, limit: usize) -> Result<Polynomial, Failure> {
        let mut terms: BTreeMap<_, BigRational> = BTreeMap::new();
        for (powers, coefficient) in polynomial.terms() {
            let power = self.checked_power(powers, limit)?;
            terms
                .entry(Monomial(Box::new([power])))
                .and_modify(|sum| *sum += coefficient)
                .or_insert_with(|| coefficient.clone());
        }
        terms.retain(|_, coefficient| !coefficient.is_zero());
        Ok(Polynomial {
            variables: vec![Symbol::new("__kronecker")],
            terms,
        })
    }

    fn decode(&self, image: &CompactPoly, variables: &[Symbol]) -> Option<CompactPoly> {
        let terms = image
            .to_polynomial()
            .terms
            .into_iter()
            .map(|(monomial, coefficient)| {
                let mut power = u64::from(monomial.0[0]);
                let mut exponents = vec![0; self.degrees.len()];
                for &i in &self.order {
                    let radix = u64::from(self.degrees[i]) + 1;
                    exponents[i] = (power % radix) as u32;
                    power /= radix;
                }
                (power == 0).then_some((Monomial(exponents.into_boxed_slice()), coefficient))
            })
            .collect::<Option<_>>()?;
        Some(
            CompactPoly::from_polynomial(&Polynomial {
                variables: variables.to_vec(),
                terms,
            })
            .0,
        )
    }
}

fn recombine(
    mut remaining: CompactPoly,
    chart: &Chart,
    variables: &[Symbol],
    factored: PolynomialFactorization,
    budget: &mut RecombinationBudget,
) -> Result<Vec<CompactPoly>, Failure> {
    if let [atom] = factored.factors()
        && atom.multiplicity() == 1
    {
        return Ok(vec![remaining]);
    }
    let (atoms, mut multiplicities): (Vec<_>, Vec<_>) = factored
        .factors()
        .iter()
        .map(|factor| {
            // Clearing the reduced denominators of a monic polynomial gives a primitive.
            (
                CompactPoly::from_polynomial(factor.polynomial()).0,
                factor.multiplicity(),
            )
        })
        .unzip();
    let mut factors = Vec::new();
    loop {
        let atom_count = multiplicities.iter().sum::<u32>();
        let mut found = None;
        // Any proper split has a side with at most half the remaining atoms.
        // Testing smaller multisets first makes the first exact divisor irreducible.
        'subsets: for size in 1..=atom_count / 2 {
            let mut selected = vec![0; atoms.len()];
            fill_first(&mut selected, &multiplicities, size);
            loop {
                budget.charge()?;
                let image_factor = image_product(&atoms, &selected)?;
                if let Some(candidate) = chart.decode(&image_factor, variables)
                    && let Some(quotient) = remaining.div_exact(&candidate)?
                {
                    found = Some((candidate, quotient, selected));
                    break 'subsets;
                }
                if !advance(&mut selected, &multiplicities) {
                    break;
                }
            }
        }
        let Some((candidate, quotient, selected)) = found else {
            factors.push(remaining);
            return Ok(factors);
        };
        factors.push(candidate);
        remaining = quotient;
        for (remaining, used) in multiplicities.iter_mut().zip(selected) {
            *remaining -= used;
        }
    }
}

fn image_factors(outcome: FactorizationOutcome) -> Result<PolynomialFactorization, Failure> {
    match outcome {
        FactorizationOutcome::Complete(result) if !result.factors().is_empty() => Ok(result),
        FactorizationOutcome::ResourceExhausted(limit) => {
            Err(Failure::Exhausted(MultivariateFactorizationResourceLimit {
                resource: MultivariateFactorizationResource::Univariate(limit.resource),
                limit: limit.limit,
            }))
        }
        _ => Err(Failure::invariant(
            "a nonconstant square-free component had no univariate image factors",
        )),
    }
}

fn image_product<'a>(
    atoms: &'a [CompactPoly],
    selected: &[u32],
) -> Result<Cow<'a, CompactPoly>, PolynomialError> {
    let mut factors = atoms
        .iter()
        .zip(selected)
        .filter(|&(_, &power)| power != 0)
        .map(|(atom, &power)| {
            if power == 1 {
                Ok(Cow::Borrowed(atom))
            } else {
                atom.pow(power).map(Cow::Owned)
            }
        });
    let first = factors.next().expect("selected multiset is nonempty")?;
    factors.try_fold(first, |product, factor| {
        product.mul(&*factor?).map(Cow::Owned)
    })
}

fn fill_first(selected: &mut [u32], available: &[u32], mut size: u32) {
    for (count, &capacity) in selected.iter_mut().zip(available) {
        *count = size.min(capacity);
        size -= *count;
    }
    debug_assert_eq!(size, 0);
}

fn advance(selected: &mut [u32], available: &[u32]) -> bool {
    let mut suffix_selected = 0;
    let mut suffix_space = 0;
    for i in (0..selected.len()).rev() {
        if selected[i] != 0 && suffix_space != 0 {
            selected[i] -= 1;
            fill_first(
                &mut selected[i + 1..],
                &available[i + 1..],
                suffix_selected + 1,
            );
            return true;
        }
        suffix_selected += selected[i];
        suffix_space += available[i] - selected[i];
    }
    false
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One;

    use super::{
        Chart, MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
        MultivariateFactorizationResource, MultivariateFactorizationResourceLimit,
        MultivariatePolynomialFactorization, factor_multivariate_polynomial,
        factor_multivariate_polynomial_with_limits, factor_multivariate_polynomial_with_primes,
    };
    use crate::{Expr, FactorizationResource, Polynomial, PrimePool};

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).expect("fixture is a rational polynomial")
    }

    fn complete(input: &Polynomial) -> MultivariatePolynomialFactorization {
        match factor_multivariate_polynomial(input).expect("exact arithmetic") {
            MultivariateFactorizationOutcome::Complete(result) => result,
            other => panic!("expected complete result, got {other:?}"),
        }
    }

    #[test]
    fn large_sparse_linear_components_accept_larger_and_unbounded_images() {
        let input = polynomial(Expr::add([
            Expr::pow(Expr::symbol("x"), 1025).unwrap(),
            Expr::symbol("y"),
        ]));
        let expected = complete(&input);
        assert_eq!(expected.factors()[0].polynomial(), &input);
        let limits = MultivariateFactorizationLimits::unbounded();
        assert_eq!(limits.univariate, crate::FactorizationLimits::unbounded());
        for limits in [limits, limits.with_max_image_degree(1026)] {
            assert_eq!(
                factor_multivariate_polynomial_with_limits(&input, limits).unwrap(),
                MultivariateFactorizationOutcome::Complete(expected.clone())
            );
        }
        let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            factor_multivariate_polynomial_with_limits(&input, limits)
        });
        assert_eq!(
            cancelled,
            Err(super::MultivariateFactorizationError::Cancelled(
                symrs_core::Cancelled::timeout()
            ))
        );
    }

    #[test]
    fn default_images_certify_the_ternary_quartic_and_larger_products() {
        let limits = MultivariateFactorizationLimits::default();
        let vars = ["a", "b", "c", "d", "e"].map(Expr::symbol);
        let quartic = polynomial(Expr::add(
            vars[..3]
                .iter()
                .map(|x| Expr::pow(x.clone(), 4).unwrap())
                .chain([Expr::integer(1)]),
        ));
        let result = complete(&quartic);
        assert!(result.unit().is_one());
        assert_eq!(result.factors().len(), 1);
        assert_eq!(result.factors()[0].polynomial(), &quartic);
        assert_eq!(result.factors()[0].multiplicity(), 1);

        for count in 4..=5 {
            let a = polynomial(Expr::add(
                vars[..count].iter().cloned().chain([Expr::integer(1)]),
            ));
            let b = polynomial(Expr::add(
                vars[1..count]
                    .iter()
                    .cloned()
                    .chain([Expr::pow(vars[0].clone(), 2).unwrap(), Expr::integer(2)]),
            ));
            let input = a.mul(&b).unwrap();
            let chart = Chart::new(&input);
            assert!(chart.check_degree(&input, 64).is_err());
            assert!(chart.check_degree(&input, limits.max_image_degree).is_ok());
            let result = complete(&input);
            assert!(result.unit().is_one());
            assert_eq!(result.factors().len(), 2);
            for expected in [a, b] {
                assert!(
                    result.factors().iter().any(
                        |factor| factor.polynomial() == &expected && factor.multiplicity() == 1
                    )
                );
            }
        }
    }

    #[test]
    fn bivariate_product_fits_a_smaller_taylor_budget_than_its_encoded_degree() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = polynomial(Expr::add([
            Expr::pow(x.clone(), 5).unwrap(),
            Expr::pow(y.clone(), 3).unwrap(),
            Expr::integer(1),
        ]));
        let b = polynomial(Expr::add([
            Expr::mul([Expr::pow(x, 4).unwrap(), y.clone()]),
            Expr::pow(y, 6).unwrap(),
            Expr::integer(-2),
        ]));
        let input = a.mul(&b).unwrap();
        let MultivariateFactorizationOutcome::Complete(factored) =
            factor_multivariate_polynomial_with_limits(
                &input,
                MultivariateFactorizationLimits::default().with_max_image_degree(64),
            )
            .unwrap()
        else {
            panic!("expected an exact split under the small image budget")
        };
        assert!(factored.unit().is_one());
        assert_eq!(factored.factors().len(), 2);
        assert!(
            factored
                .factors()
                .iter()
                .all(|factor| factor.multiplicity() == 1)
        );
        assert!(
            factored
                .factors()
                .iter()
                .any(|factor| factor.polynomial() == &a)
        );
        assert!(
            factored
                .factors()
                .iter()
                .any(|factor| factor.polynomial() == &b)
        );
    }

    #[test]
    fn linear_contents_certify_four_and_five_variable_products_with_multiplicities() {
        let [t, u, x, y, z] = ["t", "u", "x", "y", "z"].map(Expr::symbol);
        let a = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
        let b = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([Expr::integer(-1), y.clone()]),
            Expr::integer(3),
        ]);
        let c = Expr::add([
            Expr::mul([Expr::integer(2), x.clone()]),
            Expr::mul([Expr::integer(3), y]),
            Expr::mul([Expr::integer(-1), z]),
            Expr::integer(5),
        ]);
        let d = Expr::add([t, x, Expr::integer(1)]);
        for linear in [d.clone(), Expr::add([d, u])] {
            let input = polynomial(Expr::mul([
                Expr::pow(a.clone(), 2).unwrap(),
                b.clone(),
                c.clone(),
                linear.clone(),
            ]));
            assert!(Chart::new(&input).check_degree(&input, 64).is_err());
            let result = complete(&input);
            let MultivariateFactorizationOutcome::Complete(factored) =
                factor_multivariate_polynomial_with_limits(
                    &input,
                    MultivariateFactorizationLimits::default().with_max_image_degree(64),
                )
                .unwrap()
            else {
                panic!("expected an exact split under the small image budget")
            };
            assert_eq!(result, factored);
            assert_eq!(result.unit(), &BigRational::from_integer(2.into()));
            assert_eq!(result.factors().len(), 4);
            let monic_c = Expr::mul([Expr::rational(1, 2).unwrap(), c.clone()]);
            for (expr, multiplicity) in [(a.clone(), 2), (b.clone(), 1), (monic_c, 1), (linear, 1)]
            {
                let expected = polynomial(expr);
                assert!(result.factors().iter().any(|factor| {
                    factor.polynomial() == &expected && factor.multiplicity() == multiplicity
                }));
            }
            let mut product = polynomial(Expr::from_normalized_rational(result.unit().clone()));
            for factor in result.factors() {
                for _ in 0..factor.multiplicity() {
                    product = product.mul(factor.polynomial()).unwrap();
                }
            }
            assert_eq!(product, input);
        }
    }

    #[test]
    fn total_taylor_precision_is_bounded_even_for_linear_components() {
        let [t, x, y] = ["t", "x", "y"].map(Expr::symbol);
        let content = Expr::add([Expr::pow(x, 8).unwrap(), y]);
        let inexact = polynomial(Expr::add([
            Expr::mul([t.clone(), content.clone()]),
            Expr::integer(1),
        ]));
        let exact = polynomial(Expr::mul([content, Expr::add([t, Expr::integer(1)])]));
        for (input, limit) in [(&inexact, 8), (&exact, 7)] {
            let limits = MultivariateFactorizationLimits::default().with_max_image_degree(limit);
            assert_eq!(
                factor_multivariate_polynomial_with_limits(input, limits).unwrap(),
                MultivariateFactorizationOutcome::ResourceExhausted(
                    MultivariateFactorizationResourceLimit {
                        resource: MultivariateFactorizationResource::ImageDegree,
                        limit: limit as u64,
                    }
                )
            );
        }
    }

    #[test]
    fn factors_mixed_three_variable_product_with_distinct_multiplicities() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let a = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
        let b = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([Expr::integer(-1), y.clone()]),
            Expr::integer(3),
        ]);
        let c = Expr::add([
            Expr::mul([Expr::integer(2), x]),
            Expr::mul([Expr::integer(3), y]),
            Expr::mul([Expr::integer(-1), z]),
            Expr::integer(5),
        ]);
        let scalar = |n, d| {
            Expr::from_normalized_rational(BigRational::new(BigInt::from(n), BigInt::from(d)))
        };
        let input = polynomial(Expr::mul([
            scalar(-5, 7),
            Expr::pow(a.clone(), 2).unwrap(),
            b.clone(),
            c.clone(),
        ]));
        let result = complete(&input);
        let a = polynomial(a);
        let b = polynomial(b);
        let c = polynomial(Expr::mul([scalar(1, 2), c]));
        assert_eq!(result.unit(), &BigRational::new((-10).into(), 7.into()));
        assert_eq!(result.factors().len(), 3);
        for (f, multiplicity) in [(&a, 2), (&b, 1), (&c, 1)] {
            assert!(
                result
                    .factors()
                    .iter()
                    .any(|factor| factor.polynomial() == f && factor.multiplicity() == multiplicity)
            );
        }
        let mut product = polynomial(Expr::from_normalized_rational(result.unit().clone()));
        for factor in result.factors() {
            for _ in 0..factor.multiplicity() {
                product = product.mul(factor.polynomial()).unwrap();
            }
        }
        assert_eq!(product, input);
    }

    #[test]
    fn groups_image_atoms_and_rejects_spurious_exact_divisors() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = polynomial(Expr::add([x.clone(), y.clone()]));
        let b = polynomial(Expr::add([x, Expr::mul([Expr::integer(2), y])]));
        let input = a.mul(&b).unwrap();
        let result = complete(&input);
        assert_eq!(result.unit(), &BigRational::one());
        let factors = result.factors();
        assert_eq!(factors.len(), 2);
        assert_eq!(factors[0].polynomial(), &a);
        assert_eq!(factors[1].polynomial(), &b);
        assert!(factors.iter().all(|factor| factor.multiplicity() == 1));

        // In the chart x=t, y=t², t and t+1 are spurious singleton factors of x+y.
        let irreducible = complete(&a);
        assert_eq!(irreducible.factors().len(), 1);
        assert_eq!(irreducible.factors()[0].polynomial(), &a);
        let limits = MultivariateFactorizationLimits {
            max_recombination_subsets: 1,
            ..MultivariateFactorizationLimits::default()
        };
        assert_eq!(
            factor_multivariate_polynomial_with_limits(&a, limits).unwrap(),
            MultivariateFactorizationOutcome::ResourceExhausted(
                MultivariateFactorizationResourceLimit {
                    resource: MultivariateFactorizationResource::RecombinationSubsets,
                    limit: 1,
                }
            )
        );
        assert_eq!(
            factor_multivariate_polynomial_with_limits(
                &a,
                MultivariateFactorizationLimits {
                    max_recombination_subsets: 2,
                    ..limits
                },
            )
            .unwrap(),
            MultivariateFactorizationOutcome::Complete(irreducible),
        );
    }

    #[test]
    fn handles_monomial_powers_and_inactive_variables() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let inactive = Expr::symbol("xy");
        let monomial = polynomial(Expr::mul([
            Expr::pow(x.clone(), 3).unwrap(),
            Expr::pow(y.clone(), 2).unwrap(),
        ]));
        let inactive = polynomial(inactive);
        let input = monomial + &inactive - inactive;
        assert_eq!(input.variables().len(), 3);
        let result = complete(&input);
        let factors = result.factors();
        assert_eq!(factors.len(), 2);
        assert_eq!(factors[0].polynomial(), &polynomial(x));
        assert_eq!(factors[0].multiplicity(), 3);
        assert_eq!(factors[1].polynomial(), &polynomial(y));
        assert_eq!(factors[1].multiplicity(), 2);
    }

    #[test]
    fn reports_explicit_image_degree_and_handles_zero_and_constants() {
        assert_eq!(
            factor_multivariate_polynomial(&Polynomial::zero()).unwrap(),
            MultivariateFactorizationOutcome::Zero
        );
        let constant = polynomial(Expr::integer(-3));
        let result = complete(&constant);
        assert_eq!(result.unit(), &BigRational::from_integer((-3).into()));
        assert!(result.factors().is_empty());

        let input = polynomial(Expr::add([
            Expr::pow(Expr::symbol("x"), 64).unwrap(),
            Expr::symbol("y"),
        ]));
        assert_eq!(
            factor_multivariate_polynomial_with_limits(
                &input,
                MultivariateFactorizationLimits::default().with_max_image_degree(64)
            )
            .unwrap(),
            MultivariateFactorizationOutcome::ResourceExhausted(
                MultivariateFactorizationResourceLimit {
                    resource: MultivariateFactorizationResource::ImageDegree,
                    limit: 64,
                }
            )
        );
    }

    #[test]
    fn honors_explicit_primes_without_charging_irreducible_images_for_recombination() {
        // The chart image t² + t + 1 is irreducible modulo 257.
        let input = polynomial(Expr::add([
            Expr::symbol("x"),
            Expr::symbol("y"),
            Expr::integer(1),
        ]));
        let limits = MultivariateFactorizationLimits {
            max_recombination_subsets: 0,
            ..MultivariateFactorizationLimits::default()
        };
        let primes = PrimePool::new(&[257]).unwrap();
        assert_eq!(
            factor_multivariate_polynomial_with_primes(&input, limits, &primes).unwrap(),
            MultivariateFactorizationOutcome::Complete(complete(&input)),
        );
        assert!(matches!(
            factor_multivariate_polynomial_with_primes(
                &input,
                limits,
                &PrimePool::new(&[]).unwrap()
            )
            .unwrap(),
            MultivariateFactorizationOutcome::ResourceExhausted(
                MultivariateFactorizationResourceLimit {
                    resource: MultivariateFactorizationResource::Univariate(
                        FactorizationResource::PrimeCandidates
                    ),
                    ..
                }
            )
        ));
    }

    #[test]
    fn constant_fast_path_preserves_input_limits() {
        let input = polynomial(Expr::rational(-13, 17).unwrap());
        let limits = MultivariateFactorizationLimits {
            max_input_coefficient_bits: 4,
            ..MultivariateFactorizationLimits::default()
        };
        assert_eq!(
            factor_multivariate_polynomial_with_limits(&input, limits).unwrap(),
            MultivariateFactorizationOutcome::ResourceExhausted(
                MultivariateFactorizationResourceLimit {
                    resource: MultivariateFactorizationResource::InputCoefficientBits,
                    limit: 4,
                }
            )
        );
        let limits = MultivariateFactorizationLimits {
            max_input_coefficient_bits: 5,
            max_recombination_subsets: 0,
            univariate: crate::FactorizationLimits {
                max_degree: 0,
                ..limits.univariate
            },
            ..limits
        };
        assert_eq!(
            factor_multivariate_polynomial_with_limits(&input, limits).unwrap(),
            MultivariateFactorizationOutcome::Complete(complete(&input)),
        );
    }

    #[test]
    fn preflight_checks_the_selected_chart_not_the_degree_sorted_one() {
        let [a, b, c] = ["a", "b", "c"].map(Expr::symbol);
        let input = polynomial(Expr::add([
            Expr::pow(a.clone(), 2).unwrap(),
            Expr::pow(b, 2).unwrap(),
            Expr::mul([a, Expr::pow(c, 2).unwrap()]),
            Expr::integer(1),
        ]));
        let limits = MultivariateFactorizationLimits::default().with_max_image_degree(18);
        assert!(Chart::new(&input).check_degree(&input, 18).is_err());
        assert_eq!(
            factor_multivariate_polynomial_with_limits(&input, limits).unwrap(),
            MultivariateFactorizationOutcome::Complete(complete(&input)),
        );
    }

    #[test]
    fn minimizes_the_actual_three_variable_image_degree() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let g = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            y.clone(),
            Expr::integer(3),
        ]);
        let h = Expr::add([
            Expr::mul([Expr::integer(2), x]),
            Expr::mul([Expr::integer(3), y]),
            z,
            Expr::integer(5),
        ]);
        let input = Polynomial::from_expr(&Expr::mul([g, h])).unwrap();
        let original = Chart::new(&input);
        assert!(original.check_degree(&input, 18).is_ok());
        assert!(original.check_degree(&input, 17).is_err());
        let minimized = original.minimize_three_variable_degree(&input);
        assert!(minimized.check_degree(&input, 16).is_ok());
        assert!(minimized.check_degree(&input, 15).is_err());
        let image = minimized
            .encode(&input, 16)
            .unwrap_or_else(|_| panic!("fits the chart"));
        assert_eq!(
            image.terms.values().next_back(),
            Polynomial::one().terms.values().next_back(),
        );
    }
}
