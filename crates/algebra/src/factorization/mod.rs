//! Complete factorization of univariate polynomials over Q.
//!
//! The implementation clears rational content, transforms primitive integer
//! input to a monic polynomial, performs characteristic-zero square-free
//! decomposition, then uses modular splitting, multifactor Hensel lifting,
//! and certified van Hoeij recombination (Zassenhaus for at most four factors).

mod cyclotomic;
pub use cyclotomic::{CyclotomicError, cyclotomic_polynomial};
mod dense;
mod field;
mod hensel;
pub use hensel::{HenselError, hensel_lift_pair};
pub mod multivariate_factorization;
mod van_hoeij;

use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use self::dense::IntegerPolynomial;
use crate::modular::{PrimePool, Zp64, large_prime_fields};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

/// Optional work bounds for factorization over Q. Unbounded by default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactorizationLimits {
    /// Largest input degree before dense conversion, and largest cyclotomic factor degree.
    pub max_degree: usize,
    /// Largest input or non-modular intermediate coefficient numerator, denominator, or integer in bits.
    pub max_coefficient_bits: u64,
    /// Global prime trial budget for splitting, also used per modular GCD.
    pub max_prime_candidates: usize,
    /// Largest Hensel modulus size in bits.
    pub max_lift_modulus_bits: u64,
    /// Largest number of modular-factor subsets examined globally.
    pub max_recombination_subsets: usize,
    /// Largest number of square-free factorization recursion nodes.
    pub max_factorization_nodes: usize,
}

impl Default for FactorizationLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl FactorizationLimits {
    /// Removes configured work budgets. Representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_prime_candidates: usize::MAX,
            max_lift_modulus_bits: u64::MAX,
            max_recombination_subsets: usize::MAX,
            max_factorization_nodes: usize::MAX,
        }
    }

    /// Sets the maximum dense input and cyclotomic factor degree.
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Sets the maximum input or non-modular intermediate coefficient size in bits.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }

    /// Sets the global prime trial budget for modular splitting and GCD.
    #[must_use]
    pub const fn with_max_prime_candidates(mut self, max_prime_candidates: usize) -> Self {
        self.max_prime_candidates = max_prime_candidates;
        self
    }

    /// Sets the maximum Hensel lifting modulus size in bits.
    #[must_use]
    pub const fn with_max_lift_modulus_bits(mut self, max_lift_modulus_bits: u64) -> Self {
        self.max_lift_modulus_bits = max_lift_modulus_bits;
        self
    }

    /// Sets the global budget for proper modular-factor subsets tried over the integers.
    #[must_use]
    pub const fn with_max_recombination_subsets(
        mut self,
        max_recombination_subsets: usize,
    ) -> Self {
        self.max_recombination_subsets = max_recombination_subsets;
        self
    }

    /// Sets the square-free factorization recursion node budget.
    #[must_use]
    pub const fn with_max_factorization_nodes(mut self, max_factorization_nodes: usize) -> Self {
        self.max_factorization_nodes = max_factorization_nodes;
        self
    }
}
/// A finite resource that can stop an otherwise exact factorization.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum FactorizationResource {
    /// The polynomial degree exceeds its configured bound.
    #[error("polynomial degree")]
    Degree,
    /// An input or non-modular intermediate coefficient exceeds its configured bit bound.
    #[error("coefficient bit length")]
    CoefficientBits,
    /// No usable square-free finite-field factorization was found within the prime trials.
    #[error("finite-field prime candidates")]
    PrimeCandidates,
    /// Factor reconstruction or trace certification needs a larger Hensel modulus.
    #[error("Hensel lifting modulus bits")]
    LiftModulusBits,
    /// Recombination exceeded its subset budget.
    #[error("recombination subset count")]
    RecombinationSubsets,
    /// Recursive factor splitting exceeded its node budget.
    #[error("factorization recursion nodes")]
    FactorizationNodes,
}

/// The exact configured limit reached before factorization could be completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactorizationResourceLimit {
    /// Resource whose bound was reached.
    pub resource: FactorizationResource,
    /// Configured maximum for that resource.
    pub limit: u64,
}

/// Input classes outside the supported univariate domain.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum FactorizationUnsupported {
    /// The polynomial has more than one indeterminate.
    #[error("multivariate polynomial factorization is not supported")]
    MultipleVariables,
}

/// Outcome of factorization, distinguishing complete, unsupported, and bounded cases.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FactorizationOutcome {
    /// Complete canonical factorization of a nonzero polynomial.
    Complete(PolynomialFactorization),
    /// The zero polynomial has no finite factorization.
    Zero,
    /// The input is outside the supported univariate domain.
    Unsupported(FactorizationUnsupported),
    /// A finite work bound prevented a completeness claim.
    ResourceExhausted(FactorizationResourceLimit),
}

/// Canonical unit times pairwise distinct monic factors to their multiplicities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialFactorization {
    unit: BigRational,
    factors: Vec<PolynomialFactor>,
}

impl PolynomialFactorization {
    /// Returns the exact rational unit, equal to the input leading coefficient.
    pub fn unit(&self) -> &BigRational {
        &self.unit
    }
    /// Returns monic irreducible factors in deterministic degree/coefficients order.
    pub fn factors(&self) -> &[PolynomialFactor] {
        &self.factors
    }
}

/// One monic irreducible factor and its positive multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialFactor {
    polynomial: Polynomial,
    multiplicity: u32,
}

impl PolynomialFactor {
    /// Returns the monic irreducible polynomial.
    pub fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }
    /// Returns its positive exponent in the input.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
}

/// Cancellation or a failed exact factorization invariant.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FactorizationError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// An exact algorithmic invariant failed; no result is returned.
    #[error("internal polynomial-factorization invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// Factors a univariate polynomial over Q without a work budget.
///
/// A successful nonzero result is canonical: its unit is the input leading
/// coefficient, factors are monic and irreducible, multiplicities are exact,
/// and factors are sorted by degree then ascending coefficient vector. Complete
/// is returned only after exact reconstruction and complete recombination.
/// Multivariate input, zero, and resource exhaustion have separate outcomes.
pub fn factor_univariate_polynomial(
    polynomial: &Polynomial,
) -> Result<FactorizationOutcome, FactorizationError> {
    factor_univariate_polynomial_with_limits(polynomial, FactorizationLimits::default())
}

/// Factors a univariate polynomial over Q under explicit deterministic limits.
pub fn factor_univariate_polynomial_with_limits(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
) -> Result<FactorizationOutcome, FactorizationError> {
    factor_with_default_fields(polynomial, limits, |_| false)
}

/// Factors over Q using the supplied prime pool, in order.
/// Each square-free component can reuse the pool, subject to the global
/// candidate budget. Exhaustion without a certificate returns
/// `ResourceExhausted(PrimeCandidates)`.
pub fn factor_univariate_polynomial_with_primes(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
    primes: &PrimePool,
) -> Result<FactorizationOutcome, FactorizationError> {
    finish_factorization(factor_with_fields(
        polynomial,
        limits,
        &mut Work::default(),
        |_| primes.fields(),
        primes.fields().take(limits.max_prime_candidates),
    ))
}

fn factor_kronecker_image_with_limits(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
) -> Result<FactorizationOutcome, FactorizationError> {
    // A small prime keeps Frobenius powers cheap on the denser Kronecker
    // images. Prefer it when the whole lift is guaranteed to fit a word.
    factor_with_default_fields(polynomial, limits, |component| {
        let degree = component.len() - 1;
        let norm_bits =
            dense::coefficient_bits(component) + u64::from(usize::BITS - degree.leading_zeros());
        let twice_bound_bits = norm_bits + as_u64(degree) + 1;
        // The first p-power above 2B is at most 2B*p, with p < 2^8.
        twice_bound_bits <= u64::from(u64::BITS) - 8
    })
}

fn finish_factorization(
    result: Result<FactorizationOutcome, InternalFailure>,
) -> Result<FactorizationOutcome, FactorizationError> {
    match result {
        Ok(outcome) => Ok(outcome),
        Err(InternalFailure::Resource(failure)) => Ok(FactorizationOutcome::ResourceExhausted(
            FactorizationResourceLimit {
                resource: failure.resource,
                limit: failure.limit,
            },
        )),
        Err(InternalFailure::Cancelled(reason)) => Err(reason.into()),
        Err(InternalFailure::Invariant(reason)) => {
            Err(FactorizationError::InvariantViolation(reason))
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkFailure {
    pub(crate) resource: FactorizationResource,
    pub(crate) limit: u64,
}

#[derive(Clone, Copy, Debug)]
enum InternalFailure {
    Cancelled(symrs_core::Cancelled),
    Resource(WorkFailure),
    Invariant(&'static str),
}

impl From<crate::modular::ff_kernel::KernelError> for InternalFailure {
    fn from(error: crate::modular::ff_kernel::KernelError) -> Self {
        use crate::modular::ff_kernel::KernelError;
        match error {
            KernelError::Cancelled(reason) => Self::Cancelled(reason),
            KernelError::Allocation => Self::Resource(WorkFailure {
                resource: FactorizationResource::Degree,
                limit: as_u64(MAX_DENSE_DEGREE),
            }),
            KernelError::Invariant(reason) => Self::Invariant(reason),
            KernelError::SplitLimit { .. } => {
                Self::Invariant("unexpected split budget in polynomial arithmetic")
            }
        }
    }
}

impl From<symrs_core::Cancelled> for InternalFailure {
    fn from(reason: symrs_core::Cancelled) -> Self {
        Self::Cancelled(reason)
    }
}

impl From<WorkFailure> for InternalFailure {
    fn from(failure: WorkFailure) -> Self {
        Self::Resource(failure)
    }
}

#[derive(Default)]
struct Work {
    prime_candidates: usize,
    recombination_subsets: usize,
    factorization_nodes: usize,
}

impl Work {
    fn charge_factorization_node(&mut self, limit: usize) -> Result<(), WorkFailure> {
        if self.factorization_nodes >= limit {
            return Err(WorkFailure {
                resource: FactorizationResource::FactorizationNodes,
                limit: as_u64(limit),
            });
        }
        self.factorization_nodes += 1;
        Ok(())
    }

    fn try_charge_prime_candidate(&mut self, limit: usize) -> bool {
        if self.prime_candidates == limit {
            return false;
        }
        self.prime_candidates += 1;
        true
    }

    fn charge_recombination_subset(&mut self, limit: usize) -> Result<(), WorkFailure> {
        if self.recombination_subsets == limit {
            return Err(WorkFailure {
                resource: FactorizationResource::RecombinationSubsets,
                limit: as_u64(limit),
            });
        }
        self.recombination_subsets += 1;
        Ok(())
    }
}

fn factor_with_default_fields(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
    prefer_small: impl Fn(&[BigInt]) -> bool,
) -> Result<FactorizationOutcome, FactorizationError> {
    finish_factorization(factor_with_fields(
        polynomial,
        limits,
        &mut Work::default(),
        |component| {
            default_fields(
                limits.max_lift_modulus_bits < 2 * LARGE_FACTOR_PRIME_BITS
                    || prefer_small(component),
            )
        },
        large_prime_fields(limits.max_prime_candidates),
    ))
}

fn default_fields(prefer_small: bool) -> impl Iterator<Item = Zp64> {
    static FIELDS: [OnceLock<Zp64>; FACTOR_PRIMES.len()] =
        [const { OnceLock::new() }; FACTOR_PRIMES.len()];
    // Interleave large lift primes with deterministic trace primes, even
    // when the trial budget is smaller than the large-prime table.
    let pairs = if prefer_small { 0 } else { LARGE_PRIME_COUNT };
    (0..pairs)
        .flat_map(|i| [i, LARGE_PRIME_COUNT + i])
        .chain(LARGE_PRIME_COUNT + pairs..FACTOR_PRIMES.len())
        .map(|i| *FIELDS[i].get_or_init(|| Zp64::new(FACTOR_PRIMES[i]).expect("prime table")))
        // The cached primes are a fast prefix, not a second trial budget.
        .chain(large_prime_fields(usize::MAX))
}

fn factor_with_fields<F: Iterator<Item = Zp64>>(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
    work: &mut Work,
    fields: impl Fn(&[BigInt]) -> F,
    gcd_fields: impl Iterator<Item = Zp64> + Clone,
) -> Result<FactorizationOutcome, InternalFailure> {
    symrs_core::check_cancelled()?;
    if polynomial.is_zero() {
        return Ok(FactorizationOutcome::Zero);
    }
    let mut variable_index = None;
    for (exponents, _) in polynomial.terms() {
        for (index, exponent) in exponents.iter().copied().enumerate() {
            if exponent == 0 {
                continue;
            }
            if variable_index.is_some_and(|active| active != index) {
                return Ok(FactorizationOutcome::Unsupported(
                    FactorizationUnsupported::MultipleVariables,
                ));
            }
            variable_index = Some(index);
        }
    }
    if let Some(index) = variable_index
        && let Some(factorization) =
            cyclotomic::factor_roots_of_unity(polynomial, index, limits, work)?
    {
        return Ok(FactorizationOutcome::Complete(factorization));
    }
    let Some(original) = rational_coefficients(polynomial, variable_index, limits)? else {
        return Ok(FactorizationOutcome::Zero);
    };
    let degree = original.len() - 1;
    let leading_coefficient = original.last().cloned().ok_or(InternalFailure::Invariant(
        "nonzero input had no coefficients",
    ))?;
    if degree == 0 {
        return Ok(FactorizationOutcome::Complete(PolynomialFactorization {
            unit: leading_coefficient,
            factors: Vec::new(),
        }));
    }

    let (primitive, scale) = clear_denominators(&original, limits)?;
    let transformed = if scale.is_one() {
        primitive
    } else {
        dense::monic_transform(&primitive, limits.max_coefficient_bits)?
    };
    if transformed.last() != Some(&BigInt::one()) {
        return Err(InternalFailure::Invariant(
            "integer transform was not monic",
        ));
    }
    let square_free =
        square_free_decomposition(&transformed, limits.max_coefficient_bits, gcd_fields)?;

    let mut transformed_factors = Vec::<(IntegerPolynomial, u32)>::new();
    for (component, multiplicity) in square_free {
        symrs_core::check_cancelled()?;
        transformed_factors.extend(
            factor_squarefree_monic(&component, limits, work, fields(&component))?
                .into_iter()
                .map(|factor| (factor, multiplicity)),
        );
    }
    let mut canonical = BTreeMap::<IntegerPolynomial, u32>::new();
    for (factor, multiplicity) in transformed_factors {
        let factor = if scale.is_one() {
            dense::check_coefficient_bits(&factor, limits.max_coefficient_bits)?;
            factor
        } else {
            dense::substitute_scale(&factor, &scale, limits.max_coefficient_bits)?
        };
        if factor.len() <= 1 {
            return Err(InternalFailure::Invariant(
                "transformed factor became constant",
            ));
        }
        let exponent = canonical.entry(factor).or_default();
        *exponent = exponent
            .checked_add(multiplicity)
            .ok_or(InternalFailure::Invariant("factor multiplicity overflowed"))?;
    }
    let variable = polynomial
        .variables()
        .get(variable_index.ok_or(InternalFailure::Invariant(
            "nonconstant polynomial has no active variable",
        ))?)
        .ok_or(InternalFailure::Invariant(
            "active variable index was invalid",
        ))?;
    let mut rational_factors = canonical
        .into_iter()
        .map(|(factor, multiplicity)| {
            let leading = factor.last().cloned().unwrap_or_default();
            let coefficients = if leading.is_one() {
                factor.into_iter().map(BigRational::from_integer).collect()
            } else {
                factor
                    .into_iter()
                    .map(|coefficient| BigRational::new(coefficient, leading.clone()))
                    .collect::<Vec<_>>()
            };
            (coefficients, multiplicity)
        })
        .collect::<Vec<_>>();
    rational_factors.sort_by(|left, right| {
        left.0
            .len()
            .cmp(&right.0.len())
            .then_with(|| left.0.cmp(&right.0))
    });

    verify_rational_reconstruction(
        &original,
        &leading_coefficient,
        &rational_factors,
        limits.max_coefficient_bits,
    )?;
    let factors = rational_factors
        .into_iter()
        .map(|(coefficients, multiplicity)| {
            Ok(PolynomialFactor {
                polynomial: polynomial_from_coefficients(variable, &coefficients)?,
                multiplicity,
            })
        })
        .collect::<Result<Vec<_>, InternalFailure>>()?;
    Ok(FactorizationOutcome::Complete(PolynomialFactorization {
        unit: leading_coefficient,
        factors,
    }))
}

const MAX_DENSE_DEGREE: usize = crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigRational>() - 1;

fn check_dense_degree(degree: usize) -> Result<(), WorkFailure> {
    if degree > MAX_DENSE_DEGREE {
        return Err(WorkFailure {
            resource: FactorizationResource::Degree,
            limit: as_u64(MAX_DENSE_DEGREE),
        });
    }
    Ok(())
}

fn rational_coefficients(
    polynomial: &Polynomial,
    variable_index: Option<usize>,
    limits: FactorizationLimits,
) -> Result<Option<Vec<BigRational>>, InternalFailure> {
    let mut degree = 0_usize;
    for (exponents, coefficient) in polynomial.terms() {
        let exponent = usize::try_from(
            variable_index
                .and_then(|index| exponents.get(index).copied())
                .unwrap_or(0),
        )
        .map_err(|_| WorkFailure {
            resource: FactorizationResource::Degree,
            limit: as_u64(limits.max_degree),
        })?;
        if exponent > limits.max_degree {
            return Err(WorkFailure {
                resource: FactorizationResource::Degree,
                limit: as_u64(limits.max_degree),
            }
            .into());
        }
        if coefficient.numer().bits().max(coefficient.denom().bits()) > limits.max_coefficient_bits
        {
            return Err(WorkFailure {
                resource: FactorizationResource::CoefficientBits,
                limit: limits.max_coefficient_bits,
            }
            .into());
        }
        degree = degree.max(exponent);
    }
    if polynomial.terms().next().is_none() {
        return Ok(None);
    }
    check_dense_degree(degree)?;
    let degree_failure = WorkFailure {
        resource: FactorizationResource::Degree,
        limit: as_u64(limits.max_degree),
    };
    let len = degree.checked_add(1).ok_or(degree_failure)?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(len)
        .map_err(|_| degree_failure)?;
    coefficients.resize_with(len, BigRational::zero);
    for (exponents, coefficient) in polynomial.terms() {
        let exponent = variable_index
            .and_then(|index| exponents.get(index).copied())
            .unwrap_or(0) as usize;
        coefficients[exponent] = coefficient.clone();
    }
    while coefficients.last().is_some_and(Zero::is_zero) {
        coefficients.pop();
    }
    Ok(Some(coefficients))
}

fn clear_denominators(
    coefficients: &[BigRational],
    limits: FactorizationLimits,
) -> Result<(IntegerPolynomial, BigInt), InternalFailure> {
    let mut denominator = BigInt::one();
    for coefficient in coefficients.iter().filter(|c| !c.is_integer()) {
        let gcd = dense::integer_gcd(&denominator, coefficient.denom());
        denominator = (denominator / gcd) * coefficient.denom();
        if denominator.bits() > limits.max_coefficient_bits {
            return Err(WorkFailure {
                resource: FactorizationResource::CoefficientBits,
                limit: limits.max_coefficient_bits,
            }
            .into());
        }
    }
    let mut integers = if denominator.is_one() {
        coefficients.iter().map(|c| c.numer().clone()).collect()
    } else {
        coefficients
            .iter()
            .map(|c| c.numer() * (&denominator / c.denom()))
            .collect::<Vec<_>>()
    };
    dense::check_coefficient_bits(&integers, limits.max_coefficient_bits)?;
    let content = dense::content(&integers);
    if content.is_zero() {
        return Err(InternalFailure::Invariant("nonzero input cleared to zero"));
    }
    if !content.is_one() {
        for coefficient in &mut integers {
            *coefficient /= &content;
        }
    }
    if integers.last().is_some_and(Signed::is_negative) {
        for coefficient in &mut integers {
            *coefficient = -std::mem::take(coefficient);
        }
    }
    dense::check_coefficient_bits(&integers, limits.max_coefficient_bits)?;
    let leading = integers.last().cloned().unwrap_or_default();
    if leading <= BigInt::zero() {
        return Err(InternalFailure::Invariant(
            "primitive part lacks positive leading coefficient",
        ));
    }
    Ok((integers, leading))
}

fn square_free_decomposition(
    polynomial: &[BigInt],
    bit_limit: u64,
    gcd_fields: impl Iterator<Item = Zp64> + Clone,
) -> Result<Vec<(IntegerPolynomial, u32)>, InternalFailure> {
    if polynomial.len() <= 1 || polynomial.last() != Some(&BigInt::one()) {
        return Err(InternalFailure::Invariant(
            "square-free input must be nonconstant and monic",
        ));
    }
    let derivative = dense::derivative(polynomial);
    dense::check_coefficient_bits(&derivative, bit_limit)?;
    let mut repeated = gcd_monic(polynomial, &derivative, bit_limit, gcd_fields.clone())?;
    if dense::is_one(&repeated) {
        return Ok(vec![(polynomial.to_vec(), 1)]);
    }
    let mut remaining = dense::exact_divide_monic(polynomial, &repeated, bit_limit)?.ok_or(
        InternalFailure::Invariant("derivative gcd did not divide input"),
    )?;
    let mut multiplicity = 1_u32;
    let mut result = Vec::new();
    while !dense::is_one(&remaining) {
        symrs_core::check_cancelled()?;
        let shared = gcd_monic(&remaining, &repeated, bit_limit, gcd_fields.clone())?;
        let component = dense::exact_divide_monic(&remaining, &shared, bit_limit)?.ok_or(
            InternalFailure::Invariant("square-free quotient was not exact"),
        )?;
        if !dense::is_one(&component) {
            result.push((component, multiplicity));
        }
        remaining = shared;
        repeated = dense::exact_divide_monic(&repeated, &remaining, bit_limit)?.ok_or(
            InternalFailure::Invariant("repeated-part quotient was not exact"),
        )?;
        multiplicity = multiplicity
            .checked_add(1)
            .ok_or(InternalFailure::Invariant("multiplicity overflowed"))?;
    }
    if !dense::is_one(&repeated) || result.is_empty() {
        return Err(InternalFailure::Invariant(
            "square-free decomposition did not terminate",
        ));
    }
    let mut product = vec![BigInt::one()];
    for (component, exponent) in &result {
        for _ in 0..*exponent {
            symrs_core::check_cancelled()?;
            product = dense::multiply(&product, component, bit_limit)?;
        }
    }
    if product != polynomial {
        return Err(InternalFailure::Invariant(
            "square-free decomposition failed reconstruction",
        ));
    }
    Ok(result)
}

fn gcd_monic(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
    gcd_fields: impl Iterator<Item = Zp64>,
) -> Result<IntegerPolynomial, InternalFailure> {
    if let Some(gcd) = dense::try_monic_gcd_image(left, right, bit_limit, gcd_fields)? {
        return Ok(gcd);
    }
    let gcd = dense::gcd_primitive(left, right, bit_limit)?;
    if gcd.is_empty() || gcd.last() != Some(&BigInt::one()) {
        return Err(InternalFailure::Invariant(
            "gcd of monic integer polynomials was not monic",
        ));
    }
    Ok(gcd)
}

fn factor_squarefree_monic(
    polynomial: &[BigInt],
    limits: FactorizationLimits,
    work: &mut Work,
    fields: impl Iterator<Item = Zp64>,
) -> Result<Vec<IntegerPolynomial>, InternalFailure> {
    work.charge_factorization_node(limits.max_factorization_nodes)?;
    if polynomial.len() <= 2 {
        return Ok(vec![polynomial.to_vec()]);
    }
    if polynomial.last() != Some(&BigInt::one()) {
        return Err(InternalFailure::Invariant(
            "square-free input was not monic",
        ));
    }
    let mut selected = None;
    for field in fields {
        symrs_core::check_cancelled()?;
        if !work.try_charge_prime_candidate(limits.max_prime_candidates) {
            break;
        }
        let reduced = crate::modular::ff_kernel::from_integers(field, polynomial);
        let factorization = field::factor_squarefree(field, reduced);
        match factorization {
            Ok(Some(factors)) => {
                selected = Some((field, factors));
                break;
            }
            Ok(None) => continue,
            Err(failure) => return Err(failure),
        }
    }
    let Some((field, modular_factors)) = selected else {
        return Err(WorkFailure {
            resource: FactorizationResource::PrimeCandidates,
            limit: as_u64(limits.max_prime_candidates),
        }
        .into());
    };
    if modular_factors.len() == 1 {
        return Ok(vec![polynomial.to_vec()]);
    }
    if modular_factors.len() > 4 {
        return van_hoeij::recombine(polynomial, &modular_factors, field, limits, work);
    }
    let bound = mignotte_bound(polynomial)?;
    let (lifted, modulus) = hensel::lift_to_bound(
        polynomial,
        &modular_factors,
        field,
        &bound,
        limits.max_lift_modulus_bits,
    )?;
    zassenhaus(
        polynomial.to_vec(),
        lifted.iter().map(Vec::as_slice).collect(),
        &modulus,
        limits,
        work,
    )
}

fn mignotte_bound(polynomial: &[BigInt]) -> Result<BigInt, InternalFailure> {
    let degree = polynomial
        .len()
        .checked_sub(1)
        .ok_or(InternalFailure::Invariant(
            "zero polynomial has no coefficient bound",
        ))?;
    let norm = polynomial
        .iter()
        .fold(BigInt::zero(), |sum, coefficient| sum + coefficient.abs());
    let power = u32::try_from(degree)
        .map_err(|_| InternalFailure::Invariant("degree did not fit coefficient-bound exponent"))?;
    // Landau-Mignotte: each factor coefficient is at most 2^deg(f) ||f||_2 <= 2^deg(f) ||f||_1.
    Ok((BigInt::one() << power) * norm)
}

fn zassenhaus(
    mut polynomial: IntegerPolynomial,
    mut lifted: Vec<&[BigInt]>,
    modulus: &BigInt,
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Vec<IntegerPolynomial>, InternalFailure> {
    let mut factors = Vec::new();
    while lifted.len() > 1 {
        let Some(split) = find_proper_factor(&polynomial, &lifted, modulus, limits, work)? else {
            break;
        };
        // All smaller subsets were ruled out, so the first exact divisor is
        // irreducible. Exact monic division leaves the complement of its image.
        work.charge_factorization_node(limits.max_factorization_nodes)?;
        factors.push(split.factor);
        polynomial = split.quotient;

        let mut chosen = split.indices.into_iter().peekable();
        let mut index = 0;
        lifted.retain(|_| {
            let keep = chosen.next_if_eq(&index).is_none();
            index += 1;
            keep
        });
    }
    factors.push(polynomial);
    Ok(factors)
}

struct RecombinationSplit {
    factor: IntegerPolynomial,
    quotient: IntegerPolynomial,
    indices: Vec<usize>,
}

fn find_proper_factor(
    polynomial: &[BigInt],
    lifted: &[&[BigInt]],
    modulus: &BigInt,
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Option<RecombinationSplit>, InternalFailure> {
    let dividend = dense::TrialDividend::new(polynomial);
    for size in 1..=lifted.len() / 2 {
        if let Some(split) = search_subsets(
            &dividend,
            lifted,
            modulus,
            size,
            0,
            &mut Vec::with_capacity(size),
            limits,
            work,
        )? {
            return Ok(Some(split));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn search_subsets(
    dividend: &dense::TrialDividend,
    lifted: &[&[BigInt]],
    modulus: &BigInt,
    size: usize,
    start: usize,
    chosen: &mut Vec<usize>,
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Option<RecombinationSplit>, InternalFailure> {
    if chosen.len() == size {
        symrs_core::check_cancelled()?;
        if lifted.len().is_multiple_of(2) && size == lifted.len() / 2 && !chosen.contains(&0) {
            return Ok(None);
        }
        work.charge_recombination_subset(limits.max_recombination_subsets)?;
        return Ok(trial_factor(
            dividend,
            lifted,
            modulus,
            chosen,
            limits.max_coefficient_bits,
        )?
        .map(|(factor, quotient)| RecombinationSplit {
            factor,
            quotient,
            indices: chosen.clone(),
        }));
    }
    let remaining = size - chosen.len();
    let last = lifted.len().saturating_sub(remaining);
    for index in start..=last {
        chosen.push(index);
        if let Some(split) = search_subsets(
            dividend,
            lifted,
            modulus,
            size,
            index + 1,
            chosen,
            limits,
            work,
        )? {
            chosen.pop();
            return Ok(Some(split));
        }
        chosen.pop();
    }
    Ok(None)
}

fn trial_factor(
    dividend: &dense::TrialDividend,
    lifted: &[&[BigInt]],
    modulus: &BigInt,
    chosen: &[usize],
    bit_limit: u64,
) -> Result<Option<(IntegerPolynomial, IntegerPolynomial)>, InternalFailure> {
    let (&first, rest) = chosen.split_first().expect("nonempty modular subset");
    let midpoint = modulus >> 1;
    let center = |coefficient: BigInt| {
        if coefficient > midpoint {
            coefficient - modulus
        } else {
            coefficient
        }
    };
    // Evaluation at zero commutes with the modular product. Reject a
    // hopeless subset before constructing all its other coefficients.
    let constant = rest.iter().fold(lifted[first][0].clone(), |value, &index| {
        (value * &lifted[index][0]) % modulus
    });
    if !dividend.accepts_constant(&center(constant)) {
        return Ok(None);
    }
    let mut residue = lifted[first].to_vec();
    for &index in rest {
        symrs_core::check_cancelled()?;
        residue = multiply_modulo(&residue, lifted[index], modulus);
    }
    let candidate = residue.into_iter().map(center).collect::<Vec<_>>();
    let Some(quotient) = dividend.divide_monic(&candidate, bit_limit)? else {
        return Ok(None);
    };
    dense::check_coefficient_bits(&candidate, bit_limit)?;
    Ok(Some((candidate, quotient)))
}

fn multiply_modulo(left: &[BigInt], right: &[BigInt], modulus: &BigInt) -> IntegerPolynomial {
    let mut result = vec![BigInt::zero(); left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            let index = i + j;
            result[index] += a * b;
        }
    }
    for coefficient in &mut result {
        *coefficient %= modulus;
    }
    result
}

fn verify_rational_reconstruction(
    original: &[BigRational],
    unit: &BigRational,
    factors: &[(Vec<BigRational>, u32)],
    bit_limit: u64,
) -> Result<(), InternalFailure> {
    let reconstructs = if unit.is_integer()
        && factors
            .iter()
            .all(|(factor, _)| factor.iter().all(BigRational::is_integer))
    {
        reconstructs_integers(original, unit.numer(), factors, bit_limit)?
    } else {
        let mut product = vec![unit.clone()];
        for (factor, multiplicity) in factors {
            for _ in 0..*multiplicity {
                symrs_core::check_cancelled()?;
                product = multiply_rational(&product, factor, bit_limit)?;
            }
        }
        product == original
    };
    if !reconstructs {
        return Err(InternalFailure::Invariant(
            "monic factors failed exact reconstruction",
        ));
    }
    Ok(())
}

fn reconstructs_integers(
    original: &[BigRational],
    unit: &BigInt,
    factors: &[(Vec<BigRational>, u32)],
    bit_limit: u64,
) -> Result<bool, InternalFailure> {
    let mut product = vec![unit.clone()];
    for (factor, multiplicity) in factors {
        let factor = factor.iter().map(|c| c.numer().clone()).collect::<Vec<_>>();
        for _ in 0..*multiplicity {
            symrs_core::check_cancelled()?;
            product = dense::multiply(&product, &factor, bit_limit)?;
        }
    }
    Ok(product.len() == original.len()
        && product
            .iter()
            .zip(original)
            .all(|(a, b)| b.is_integer() && a == b.numer()))
}

fn multiply_rational(
    left: &[BigRational],
    right: &[BigRational],
    bit_limit: u64,
) -> Result<Vec<BigRational>, InternalFailure> {
    let len = left
        .len()
        .checked_add(right.len())
        .and_then(|value| value.checked_sub(1))
        .ok_or(InternalFailure::Invariant(
            "rational product degree overflowed",
        ))?;
    let mut result = vec![BigRational::zero(); len];
    for (i, a) in left.iter().enumerate() {
        symrs_core::check_cancelled()?;
        for (j, b) in right.iter().enumerate() {
            let index = i + j;
            result[index] += a * b;
            if result[index]
                .numer()
                .bits()
                .max(result[index].denom().bits())
                > bit_limit
            {
                return Err(WorkFailure {
                    resource: FactorizationResource::CoefficientBits,
                    limit: bit_limit,
                }
                .into());
            }
        }
    }
    while result.last().is_some_and(Zero::is_zero) {
        result.pop();
    }
    Ok(result)
}

fn polynomial_from_coefficients(
    variable: &Symbol,
    coefficients: &[BigRational],
) -> Result<Polynomial, InternalFailure> {
    let mut terms = BTreeMap::new();
    for (degree, coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        let exponent = u32::try_from(degree)
            .map_err(|_| InternalFailure::Invariant("factor degree exceeded exponent type"))?;
        terms.insert(
            Monomial(vec![exponent].into_boxed_slice()),
            coefficient.clone(),
        );
    }
    Ok(Polynomial {
        variables: vec![variable.clone()],
        terms,
    })
}

fn as_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

const LARGE_FACTOR_PRIME_BITS: u64 = 30;
const LARGE_PRIME_COUNT: usize = 32;
const FACTOR_PRIMES: [u64; LARGE_PRIME_COUNT + 54] = [
    1_073_741_789,
    1_073_741_783,
    1_073_741_741,
    1_073_741_723,
    1_073_741_719,
    1_073_741_717,
    1_073_741_689,
    1_073_741_671,
    1_073_741_663,
    1_073_741_651,
    1_073_741_621,
    1_073_741_567,
    1_073_741_561,
    1_073_741_527,
    1_073_741_503,
    1_073_741_477,
    1_073_741_467,
    1_073_741_441,
    1_073_741_419,
    1_073_741_399,
    1_073_741_387,
    1_073_741_381,
    1_073_741_371,
    1_073_741_329,
    1_073_741_311,
    1_073_741_309,
    1_073_741_287,
    1_073_741_237,
    1_073_741_213,
    1_073_741_197,
    1_073_741_189,
    1_073_741_173,
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
    181,
    191,
    193,
    197,
    199,
    211,
    223,
    227,
    229,
    233,
    239,
    241,
    251,
];

#[cfg(test)]
mod tests;
