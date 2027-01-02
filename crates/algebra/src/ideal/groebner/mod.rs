//! Exact Gröbner bases and ideal operations over Q[x₁, ..., xₙ].
//!
//! Term orders use symbols sorted by name and only this module can construct a
//! certified `GroebnerBasis`.

mod f4;
pub use f4::ParametricIdeal;
mod fglm;
#[cfg(test)]
mod fixtures;
mod lifting;
mod packed;
mod quotient;

use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeSet, BinaryHeap, HashSet},
};

use thiserror::Error;

#[cfg(test)]
use crate::Expr;
pub(super) use crate::polynomial::canonical_support;
use crate::polynomial::union_variables;
use crate::{PackedMonomial, Polynomial, PolynomialError, Symbol};
use packed::{BasisRow, ScaledRow, check_term_count, record_bits};

/// Term order on the ring variables, sorted by symbol name.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MonomialOrder {
    /// Pure lexicographic order, with the first variable greatest.
    #[default]
    Lex,
    /// Total degree, then lexicographic order on equal degrees.
    Grlex,
    /// Total degree, then reverse lexicographic order on equal degrees.
    Grevlex,
}

impl MonomialOrder {
    fn compare(self, a: &PackedMonomial, b: &PackedMonomial) -> Ordering {
        RowOrder::from(self).compare(a, b)
    }

    fn leading_exponents(self, polynomial: &Polynomial) -> Option<&[u32]> {
        let mut terms = polynomial.terms();
        match self {
            Self::Lex => terms.next_back(),
            Self::Grlex | Self::Grevlex => terms.max_by(|(a, _), (b, _)| {
                let degree =
                    |exponents: &[u32]| exponents.iter().map(|&e| u64::from(e)).sum::<u64>();
                degree(a).cmp(&degree(b)).then_with(|| {
                    if self == Self::Grlex {
                        a.cmp(b)
                    } else {
                        b.iter().rev().cmp(a.iter().rev())
                    }
                })
            }),
        }
        .map(|(exponents, _)| exponents)
    }
}

/// Packed rows may have a trailing coefficient block. Its exponent only
/// breaks ties; in particular it never contributes to the primary degree.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct RowOrder {
    primary: MonomialOrder,
    coefficient_last: bool,
}

impl From<MonomialOrder> for RowOrder {
    fn from(primary: MonomialOrder) -> Self {
        Self {
            primary,
            coefficient_last: false,
        }
    }
}

impl RowOrder {
    pub(super) fn over_extension(primary: MonomialOrder) -> Self {
        Self {
            primary,
            coefficient_last: true,
        }
    }

    fn degree(self, m: &PackedMonomial) -> u64 {
        if self.primary == MonomialOrder::Lex {
            return 0;
        }
        let total = m.total_degree();
        if self.coefficient_last {
            total - u64::from(m.exponent(m.exponents().len() - 1))
        } else {
            total
        }
    }

    fn compare(self, a: &PackedMonomial, b: &PackedMonomial) -> Ordering {
        self.compare_cached(a, self.degree(a), b, self.degree(b))
    }

    fn compare_cached(
        self,
        a: &PackedMonomial,
        deg_a: u64,
        b: &PackedMonomial,
        deg_b: u64,
    ) -> Ordering {
        deg_a.cmp(&deg_b).then_with(|| {
            if self.primary != MonomialOrder::Grevlex {
                return a.cmp(b);
            }
            let n = a.exponents().len() - usize::from(self.coefficient_last);
            (0..n)
                .rev()
                .map(|index| b.exponent(index).cmp(&a.exponent(index)))
                .find(|ordering| !ordering.is_eq())
                .unwrap_or_else(|| a.cmp(b))
        })
    }
}

/// Work limits for exact Gröbner basis computation.
///
/// Reaching any limit returns [`GroebnerBasisError::ResourceLimit`], not a partial
/// basis. All limits are unbounded by default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroebnerLimits {
    /// Maximum number of input generators.
    pub max_generators: usize,
    /// Maximum number of distinct variables in the ring.
    pub max_variables: usize,
    /// Maximum number of critical pairs created.
    pub max_critical_pairs: usize,
    /// Maximum number of leading-term steps in polynomial reductions.
    pub max_reduction_steps: usize,
    /// Maximum number of terms in any intermediate polynomial.
    pub max_terms_per_polynomial: usize,
    /// Maximum sum of terms in the current basis; also bounds FGLM storage.
    pub max_total_basis_terms: usize,
    /// Maximum number of entries in one symbolic F4 matrix (targets + reducers).
    pub max_matrix_terms: usize,
    /// Maximum numerator or denominator bit length of a rational coefficient.
    pub max_coefficient_bits: u64,
}

impl Default for GroebnerLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl GroebnerLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_generators: usize::MAX,
            max_variables: usize::MAX,
            max_critical_pairs: usize::MAX,
            max_reduction_steps: usize::MAX,
            max_terms_per_polynomial: usize::MAX,
            max_total_basis_terms: usize::MAX,
            max_matrix_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    /// Sets the maximum input generator count.
    #[must_use]
    pub const fn with_max_generators(mut self, limit: usize) -> Self {
        self.max_generators = limit;
        self
    }

    /// Sets the maximum ring variable count.
    #[must_use]
    pub const fn with_max_variables(mut self, limit: usize) -> Self {
        self.max_variables = limit;
        self
    }

    /// Sets the maximum critical pair count.
    #[must_use]
    pub const fn with_max_critical_pairs(mut self, limit: usize) -> Self {
        self.max_critical_pairs = limit;
        self
    }

    /// Sets the maximum number of reduction steps.
    #[must_use]
    pub const fn with_max_reduction_steps(mut self, limit: usize) -> Self {
        self.max_reduction_steps = limit;
        self
    }

    /// Sets the maximum term count per polynomial.
    #[must_use]
    pub const fn with_max_terms_per_polynomial(mut self, limit: usize) -> Self {
        self.max_terms_per_polynomial = limit;
        self
    }

    /// Sets the maximum aggregate basis and FGLM quotient storage.
    #[must_use]
    pub const fn with_max_total_basis_terms(mut self, limit: usize) -> Self {
        self.max_total_basis_terms = limit;
        self
    }

    /// Sets the maximum number of terms in an F4 matrix.
    #[must_use]
    pub const fn with_max_matrix_terms(mut self, value: usize) -> Self {
        self.max_matrix_terms = value;
        self
    }

    /// Sets the maximum coefficient bit length.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, limit: u64) -> Self {
        self.max_coefficient_bits = limit;
        self
    }
}

/// The computation resource whose configured bound was reached.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum GroebnerResource {
    /// The input contained too many generators.
    #[error("generator count")]
    Generators,
    /// The ring contained too many variables.
    #[error("variable count")]
    Variables,
    /// Too many critical pairs were created.
    #[error("critical-pair count")]
    CriticalPairs,
    /// Too many leading-term reduction steps were required.
    #[error("reduction-step count")]
    ReductionSteps,
    /// An intermediate polynomial exceeded the term bound.
    #[error("polynomial term count")]
    PolynomialTerms,
    /// The current basis exceeded the total-term bound.
    #[error("basis term count")]
    BasisTerms,
    /// A symbolic F4 matrix exceeded its term bound.
    #[error("matrix term count")]
    MatrixTerms,
    /// A coefficient numerator or denominator exceeded the bit bound.
    #[error("coefficient bit length")]
    CoefficientBits,
    /// F4 or FGLM exhausted all candidate fields before certification.
    #[error("modular prime attempts")]
    PrimeAttempts,
}

/// Errors from exact Gröbner basis and ideal operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GroebnerBasisError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Exact polynomial arithmetic failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// Exact arithmetic in the coefficient field failed.
    #[error(transparent)]
    Coefficient(#[from] crate::RationalFunctionError),
    /// Discovery or reduction in an embedded coefficient field failed.
    #[error(transparent)]
    Extension(#[from] crate::ExtensionError),
    /// A variable or parameter occurs more than once.
    #[error("duplicate variable or parameter {0}")]
    DuplicateSymbol(String),
    /// A generator uses an undeclared indeterminate.
    #[error("expression contains variable {0} outside the declared ring")]
    UndeclaredSymbol(String),
    /// Only parameter polynomials are inverted in the coefficient field.
    #[error("denominator contains polynomial variable {0}")]
    VariableDenominator(String),
    /// The algorithm stopped at an explicit work bound; no basis was returned.
    #[error("Gröbner computation exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        /// The exhausted work bound.
        resource: GroebnerResource,
        /// The configured limit.
        limit: u64,
    },
    /// An internal algebraic invariant was violated.
    #[error("internal Gröbner invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// Counters and peak symbolic sizes for one completed computation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GroebnerStats {
    /// Candidate critical pairs created, including product-criterion skips.
    pub critical_pairs_created: usize,
    /// Pairs removed from the processing queue.
    pub critical_pairs_processed: usize,
    /// Pairs skipped by the relatively-prime leading-monomial criterion.
    pub product_criterion_skips: usize,
    /// Pairs skipped by the chain criterion.
    pub chain_criterion_skips: usize,
    /// Reducible leading terms cancelled by basis polynomials.
    pub polynomial_reductions: usize,
    /// All leading-term steps, including terms moved into a remainder.
    pub reduction_steps: usize,
    /// Largest term count in any checked intermediate polynomial.
    pub max_intermediate_terms: usize,
    /// Largest coefficient numerator/denominator bit length observed.
    pub max_coefficient_bits: u64,
    /// Largest aggregate term count in the evolving basis.
    pub peak_basis_terms: usize,
}

/// A reduced, monic Gröbner basis over the rationals.
///
/// Fields are private so an arbitrary generator list cannot be confused with a
/// certified Gröbner basis. Use [`GroebnerBasis::compute`] to construct one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GroebnerBasis {
    polynomials: Vec<Polynomial>,
    variables: Vec<Symbol>,
    limits: GroebnerLimits,
    order: MonomialOrder,
}

impl GroebnerBasis {
    /// Computes the reduced lexicographic Gröbner basis over Q.
    ///
    /// Zero, duplicate, and redundant generators are accepted. To bound growth,
    /// use [`Self::compute_with_limits`].
    pub fn compute(
        generators: impl IntoIterator<Item = Polynomial>,
    ) -> Result<Self, GroebnerBasisError> {
        Self::compute_with_limits(generators, GroebnerLimits::default())
    }

    /// Computes a basis using caller-selected resource limits.
    pub fn compute_with_limits(
        generators: impl IntoIterator<Item = Polynomial>,
        limits: GroebnerLimits,
    ) -> Result<Self, GroebnerBasisError> {
        Self::compute_with_order(generators, MonomialOrder::Lex, limits)
    }

    /// Computes the reduced basis in the specified order over Q.
    pub fn compute_with_order(
        generators: impl IntoIterator<Item = Polynomial>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Self, GroebnerBasisError> {
        let (inputs, variables) = collect_inputs(generators, &limits)?;
        if inputs
            .iter()
            .filter(|input| !input.is_zero())
            .take(2)
            .count()
            < 2
        {
            return buchberger(&inputs, variables, order, limits).map(|(basis, _)| basis);
        }
        compute_ordered_basis(&inputs, variables, order, limits)
    }

    /// Computes the reduced graded reverse lexicographic basis over Q.
    pub fn compute_grevlex(
        generators: impl IntoIterator<Item = Polynomial>,
    ) -> Result<Self, GroebnerBasisError> {
        Self::compute_with_order(
            generators,
            MonomialOrder::Grevlex,
            GroebnerLimits::default(),
        )
    }

    /// Returns the term order used for leading terms and reductions.
    pub fn order(&self) -> MonomialOrder {
        self.order
    }

    /// Computes the lexicographic basis with exact Buchberger work counters.
    pub fn compute_with_stats(
        generators: impl IntoIterator<Item = Polynomial>,
        limits: GroebnerLimits,
    ) -> Result<(Self, GroebnerStats), GroebnerBasisError> {
        let (inputs, variables) = collect_inputs(generators, &limits)?;
        buchberger(&inputs, variables, MonomialOrder::Lex, limits)
    }

    /// Returns whether this is the zero ideal (empty reduced basis).
    pub fn is_zero_ideal(&self) -> bool {
        self.polynomials.is_empty()
    }

    /// Returns the number of polynomials in the reduced basis.
    pub fn len(&self) -> usize {
        self.polynomials.len()
    }

    /// Returns whether the reduced basis is empty (same as `is_zero_ideal`).
    pub fn is_empty(&self) -> bool {
        self.polynomials.is_empty()
    }

    /// Returns whether two reduced bases contain the exact same polynomials.
    pub fn same_basis(&self, other: &Self) -> bool {
        self.polynomials == other.polynomials
    }

    /// Returns the first (principal) generator of a univariate reduced basis, if any.
    pub fn principal_generator(&self) -> Option<&Polynomial> {
        self.polynomials.first()
    }

    /// Returns whether the ideal is zero-dimensional with respect to `variables`.
    pub fn is_zero_dimensional(&self, variables: &[Symbol]) -> bool {
        variables.iter().all(|variable| {
            self.polynomials.iter().any(|polynomial| {
                let Some(leading_exponents) = self.order.leading_exponents(polynomial) else {
                    return false;
                };
                let mut variable_exponent = 0;
                for (symbol, exponent) in polynomial.variables().iter().zip(leading_exponents) {
                    if symbol == variable {
                        variable_exponent = *exponent;
                    } else if *exponent != 0 {
                        return false;
                    }
                }
                variable_exponent > 0
            })
        })
    }

    /// Returns the lowest positive-degree basis polynomial univariate in `variable`.
    /// Use lexicographic order for elimination guarantees.
    pub fn univariate_eliminant(&self, variable: &Symbol) -> Option<&Polynomial> {
        self.polynomials
            .iter()
            .filter(|polynomial| {
                polynomial.variables().len() == 1
                    && polynomial.variables().first() == Some(variable)
            })
            .min_by_key(|polynomial| {
                polynomial
                    .terms()
                    .map(|(exponents, _)| exponents[0])
                    .max()
                    .unwrap_or(0)
            })
    }

    /// Returns leading-monomial exponent vectors aligned to sorted `variables`,
    /// or `None` if a basis polynomial uses a variable outside `variables`.
    pub fn leading_monomials(&self, variables: &[Symbol]) -> Option<Vec<Vec<u32>>> {
        let mut result = Vec::with_capacity(self.polynomials.len());
        for polynomial in &self.polynomials {
            let Some(exponents) = self.order.leading_exponents(polynomial) else {
                continue;
            };
            let mut aligned = vec![0; variables.len()];
            for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
                let index = variables.binary_search(symbol).ok()?;
                aligned[index] = *exponent;
            }
            result.push(aligned);
        }
        Some(result)
    }

    /// Applies `f` to every basis polynomial in deterministic order.
    pub fn map_polynomials<T, E>(
        &self,
        mut f: impl FnMut(&Polynomial) -> Result<T, E>,
    ) -> Result<Vec<T>, E> {
        self.polynomials.iter().map(&mut f).collect()
    }

    /// Finds the first basis polynomial for which `f` yields `Some`.
    pub fn find_map_polynomial<'a, T>(
        &'a self,
        f: impl FnMut(&'a Polynomial) -> Option<T>,
    ) -> Option<T> {
        self.polynomials.iter().find_map(f)
    }

    /// Clones basis polynomials matching `predicate` in deterministic order.
    pub fn cloned_polynomials_where(
        &self,
        mut predicate: impl FnMut(&Polynomial) -> bool,
    ) -> Vec<Polynomial> {
        self.polynomials
            .iter()
            .filter(|polynomial| predicate(polynomial))
            .cloned()
            .collect()
    }

    /// Visits every basis polynomial in deterministic monomial order.
    pub fn for_each_polynomial(&self, mut f: impl FnMut(&Polynomial)) {
        for polynomial in &self.polynomials {
            f(polynomial);
        }
    }

    /// Computes the unique polynomial remainder modulo this Gröbner basis.
    pub fn normal_form(&self, polynomial: &Polynomial) -> Result<Polynomial, GroebnerBasisError> {
        symrs_core::check_cancelled()?;
        let variables = union_variables(&self.variables, &polynomial.variables);
        reduce_in_ring(
            polynomial,
            &self.polynomials,
            &variables,
            self.order.into(),
            self.limits,
        )
    }

    /// Returns whether the polynomial belongs to the ideal generated by this basis.
    pub fn contains(&self, polynomial: &Polynomial) -> Result<bool, GroebnerBasisError> {
        Ok(self.normal_form(polynomial)?.is_zero())
    }

    /// Returns true exactly when the ideal is the whole polynomial ring.
    pub fn is_unit_ideal(&self) -> bool {
        self.polynomials.len() == 1 && self.polynomials[0] == Polynomial::one()
    }
}

pub(super) fn reduce_in_ring(
    polynomial: &Polynomial,
    basis: &[Polynomial],
    variables: &[Symbol],
    order: RowOrder,
    limits: GroebnerLimits,
) -> Result<Polynomial, GroebnerBasisError> {
    check_variable_limit(variables.len(), &limits)?;
    let mut statistics = GroebnerStats::default();
    check_polynomial_bounds(polynomial, &limits, &mut statistics)?;
    let aligned = ScaledRow::from_polynomial(polynomial, variables, order);
    let reducers = basis
        .iter()
        .map(|polynomial| {
            ScaledRow::from_polynomial(polynomial, variables, order)
                .into_basis()
                .expect("finalized basis rows are nonzero")
        })
        .collect::<Vec<_>>();
    let remainder = aligned.reduce(reducers.iter(), &limits, &mut statistics)?;
    Ok(canonical_support(remainder.into_polynomial(variables)))
}

fn compute_ordered_basis(
    inputs: &[Polynomial],
    variables: Vec<Symbol>,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<GroebnerBasis, GroebnerBasisError> {
    let mut stats = GroebnerStats::default();
    for input in inputs {
        check_polynomial_bounds(input, &limits, &mut stats)?;
    }
    let initial_order = if order == MonomialOrder::Lex && variables.len() >= 2 {
        MonomialOrder::Grevlex
    } else {
        order
    };
    let source = match try_modular(inputs, &variables, initial_order, limits)? {
        Some(basis) => basis,
        None => buchberger(inputs, variables, initial_order, limits)?.0,
    };
    if initial_order == order {
        Ok(source)
    } else {
        source.grevlex_to_lex()
    }
}

impl GroebnerBasis {
    pub(super) fn grevlex_to_lex(&self) -> Result<Self, GroebnerBasisError> {
        debug_assert_eq!(self.order, MonomialOrder::Grevlex);
        symrs_core::check_cancelled()?;
        let order = MonomialOrder::Lex;
        if self.variables.len() <= 1 {
            return Ok(Self {
                order,
                ..self.clone()
            });
        }
        let variables = self.variables.clone();
        let limits = self.limits;
        if let Some(polynomials) = fglm::convert(&self.polynomials, &variables, &limits)? {
            return Ok(Self {
                polynomials,
                variables,
                order,
                limits,
            });
        }

        // A curve has no finite FGLM staircase. Its certified graded rows generate
        // the same ideal; primitive integer reduction avoids rational Lex replay.
        buchberger(&self.polynomials, variables, order, limits).map(|(basis, _)| basis)
    }
}

fn try_modular(
    inputs: &[Polynomial],
    variables: &[Symbol],
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Option<GroebnerBasis>, GroebnerBasisError> {
    let polynomials = f4::compute(inputs, variables, order, limits)?;
    let basis = GroebnerBasis {
        polynomials,
        variables: variables.to_vec(),
        order,
        limits,
    };
    for input in inputs {
        // Exact replay proves <G> ⊆ I; reduction of each input proves I ⊆ <G>.
        if !basis.contains(input)? {
            return Ok(None);
        }
    }
    Ok(Some(basis))
}

fn limit_as_u64(limit: usize) -> u64 {
    u64::try_from(limit).unwrap_or(u64::MAX)
}

fn resource_error(resource: GroebnerResource, limit: usize) -> GroebnerBasisError {
    GroebnerBasisError::ResourceLimit {
        resource,
        limit: limit_as_u64(limit),
    }
}

fn check_variable_limit(count: usize, limits: &GroebnerLimits) -> Result<(), GroebnerBasisError> {
    if count > limits.max_variables {
        return Err(resource_error(
            GroebnerResource::Variables,
            limits.max_variables,
        ));
    }
    Ok(())
}

fn monomial_lcm(left: &PackedMonomial, right: &PackedMonomial) -> PackedMonomial {
    if left.div_exact(right).is_some() {
        return left.clone();
    }
    if right.div_exact(left).is_some() {
        return right.clone();
    }
    let a = left.exponents();
    let b = right.exponents();
    let arity = a.len();
    debug_assert_eq!(arity, b.len());
    let exponents = a.zip(b).map(|(a, b)| a.max(b));
    if arity <= 20 {
        let mut lanes = [0; 20];
        for (slot, exponent) in lanes.iter_mut().zip(exponents) {
            *slot = exponent;
        }
        PackedMonomial::new(&lanes[..arity])
    } else {
        PackedMonomial::new(&exponents.collect::<Vec<_>>())
    }
}

fn relatively_prime(left: &PackedMonomial, right: &PackedMonomial) -> bool {
    left.exponents()
        .zip(right.exponents())
        .all(|(a, b)| a == 0 || b == 0)
}

fn check_polynomial_bounds(
    polynomial: &Polynomial,
    limits: &GroebnerLimits,
    statistics: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    check_term_count(polynomial.term_count(), limits, statistics)?;
    let bits = polynomial
        .terms()
        .map(|(_, c)| c.numer().bits().max(c.denom().bits()))
        .max()
        .unwrap_or(0);
    record_bits(bits, limits, statistics)
}

fn record_basis_growth(
    terms: &mut usize,
    added: usize,
    limits: &GroebnerLimits,
    statistics: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    let error = || resource_error(GroebnerResource::BasisTerms, limits.max_total_basis_terms);
    *terms = terms.checked_add(added).ok_or_else(error)?;
    if *terms > limits.max_total_basis_terms {
        return Err(error());
    }
    statistics.peak_basis_terms = statistics.peak_basis_terms.max(*terms);
    Ok(())
}

type CriticalPairQueue = BinaryHeap<Reverse<(u64, PackedMonomial, usize, usize)>>;
type CriticalPair = (usize, usize);

fn collect_inputs(
    generators: impl IntoIterator<Item = Polynomial>,
    limits: &GroebnerLimits,
) -> Result<(Vec<Polynomial>, Vec<Symbol>), GroebnerBasisError> {
    symrs_core::check_cancelled()?;
    let mut inputs = Vec::new();
    for generator in generators {
        symrs_core::check_cancelled()?;
        let count = inputs
            .len()
            .checked_add(1)
            .ok_or_else(|| resource_error(GroebnerResource::Generators, limits.max_generators))?;
        if count > limits.max_generators {
            return Err(resource_error(
                GroebnerResource::Generators,
                limits.max_generators,
            ));
        }
        inputs.push(generator);
    }

    let variables = inputs
        .iter()
        .flat_map(|polynomial| polynomial.variables.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    check_variable_limit(variables.len(), limits)?;
    Ok((inputs, variables))
}

/// The chart places the field generator last, including when some problem
/// variables do not occur in any generator.
pub(super) fn basis_in_chart(
    inputs: Vec<Polynomial>,
    variables: &[Symbol],
    order: RowOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Polynomial>, GroebnerBasisError> {
    check_variable_limit(variables.len(), &limits)?;
    if !order.coefficient_last || order.primary == MonomialOrder::Lex {
        return Ok(GroebnerBasis::compute_with_order(inputs, order.primary, limits)?.polynomials);
    }
    let (inputs, _) = collect_inputs(inputs, &limits)?;
    Ok(buchberger_rows(&inputs, variables, order, limits)?.0)
}

fn buchberger(
    inputs: &[Polynomial],
    variables: Vec<Symbol>,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<(GroebnerBasis, GroebnerStats), GroebnerBasisError> {
    let (polynomials, statistics) = buchberger_rows(inputs, &variables, order.into(), limits)?;
    Ok((
        GroebnerBasis {
            polynomials,
            variables,
            limits,
            order,
        },
        statistics,
    ))
}

fn buchberger_rows(
    inputs: &[Polynomial],
    variables: &[Symbol],
    order: RowOrder,
    limits: GroebnerLimits,
) -> Result<(Vec<Polynomial>, GroebnerStats), GroebnerBasisError> {
    let mut statistics = GroebnerStats::default();
    let mut basis = Vec::new();
    let mut basis_terms = 0;
    for generator in inputs {
        symrs_core::check_cancelled()?;
        check_polynomial_bounds(generator, &limits, &mut statistics)?;
        let Some(row) = ScaledRow::from_polynomial(generator, variables, order).into_basis() else {
            continue;
        };
        row.check_monic(&limits, &mut statistics)?;
        if basis.contains(&row) {
            continue;
        }
        record_basis_growth(&mut basis_terms, row.term_count(), &limits, &mut statistics)?;
        basis.push(row);
    }

    if basis.iter().any(BasisRow::is_constant) {
        return Ok((vec![Polynomial::one()], statistics));
    }

    let mut queue = CriticalPairQueue::new();
    let mut certified_pairs = HashSet::<CriticalPair>::new();
    for right in 1..basis.len() {
        for left in 0..right {
            add_critical_pair(
                left,
                right,
                &basis,
                &limits,
                &mut statistics,
                &mut queue,
                &mut certified_pairs,
            )?;
        }
    }

    while let Some(Reverse((_, lcm, left, right))) = queue.pop() {
        symrs_core::check_cancelled()?;
        statistics.critical_pairs_processed = statistics
            .critical_pairs_processed
            .checked_add(1)
            .ok_or_else(|| {
                resource_error(GroebnerResource::CriticalPairs, limits.max_critical_pairs)
            })?;

        if chain_criterion_applies(left, right, &lcm, &basis, &certified_pairs) {
            statistics.chain_criterion_skips += 1;
            certified_pairs.insert((left, right));
            continue;
        }

        let s = basis[left].s_polynomial(&basis[right], &lcm, &limits, &mut statistics)?;
        let remainder = s.reduce(basis.iter(), &limits, &mut statistics)?;
        let Some(row) = remainder.into_basis() else {
            certified_pairs.insert((left, right));
            continue;
        };
        row.check_monic(&limits, &mut statistics)?;
        let index = basis.len();
        record_basis_growth(&mut basis_terms, row.term_count(), &limits, &mut statistics)?;
        basis.push(row);
        // The new row supplies a standard representation for this S-polynomial.
        certified_pairs.insert((left, right));

        if basis[index].is_constant() {
            return Ok((vec![Polynomial::one()], statistics));
        }

        for left in 0..index {
            add_critical_pair(
                left,
                index,
                &basis,
                &limits,
                &mut statistics,
                &mut queue,
                &mut certified_pairs,
            )?;
        }
    }

    let polynomials = reduced_basis(&basis, variables, order, &limits, &mut statistics)?;
    Ok((polynomials, statistics))
}

fn add_critical_pair(
    left: usize,
    right: usize,
    basis: &[BasisRow],
    limits: &GroebnerLimits,
    statistics: &mut GroebnerStats,
    queue: &mut CriticalPairQueue,
    certified_pairs: &mut HashSet<CriticalPair>,
) -> Result<(), GroebnerBasisError> {
    symrs_core::check_cancelled()?;
    statistics.critical_pairs_created = statistics
        .critical_pairs_created
        .checked_add(1)
        .ok_or_else(|| {
            resource_error(GroebnerResource::CriticalPairs, limits.max_critical_pairs)
        })?;
    if statistics.critical_pairs_created > limits.max_critical_pairs {
        return Err(resource_error(
            GroebnerResource::CriticalPairs,
            limits.max_critical_pairs,
        ));
    }

    let left_leading = basis[left].leading_monomial();
    let right_leading = basis[right].leading_monomial();
    if relatively_prime(left_leading, right_leading) {
        statistics.product_criterion_skips += 1;
        certified_pairs.insert((left, right));
    } else {
        let lcm = monomial_lcm(left_leading, right_leading);
        let sugar = basis[left].pair_sugar(&basis[right], &lcm);
        queue.push(Reverse((sugar, lcm, left, right)));
    }
    Ok(())
}

fn chain_criterion_applies(
    left: usize,
    right: usize,
    pair_lcm: &PackedMonomial,
    basis: &[BasisRow],
    certified_pairs: &HashSet<CriticalPair>,
) -> bool {
    basis.iter().enumerate().any(|(middle, row)| {
        middle != left
            && middle != right
            && certified_pairs.contains(&ordered_pair(left, middle))
            && certified_pairs.contains(&ordered_pair(middle, right))
            && pair_lcm.div_exact(row.leading_monomial()).is_some()
    })
}

fn ordered_pair(left: usize, right: usize) -> CriticalPair {
    if left < right {
        (left, right)
    } else {
        (right, left)
    }
}

fn reduced_basis(
    basis: &[BasisRow],
    variables: &[Symbol],
    order: RowOrder,
    limits: &GroebnerLimits,
    statistics: &mut GroebnerStats,
) -> Result<Vec<Polynomial>, GroebnerBasisError> {
    // A row whose leading monomial is divisible by another is redundant.
    let minimal = basis
        .iter()
        .enumerate()
        .filter_map(|(index, row)| {
            let leading = row.leading_monomial();
            let redundant = basis.iter().enumerate().any(|(other, candidate)| {
                let divisor = candidate.leading_monomial();
                (divisor != leading || other < index) && leading.div_exact(divisor).is_some()
            });
            (!redundant).then_some(row)
        })
        .collect::<Vec<_>>();

    let mut output = Vec::with_capacity(minimal.len());
    for (index, row) in minimal.iter().enumerate() {
        let reducers = minimal
            .iter()
            .enumerate()
            .filter_map(|(other, candidate)| (other != index).then_some(*candidate));
        let remainder = row.monic().reduce(reducers, limits, statistics)?;
        remainder.verify_monic_leading(row.leading_monomial())?;
        let remainder = canonical_support(remainder.into_polynomial(variables));
        output.push((row.leading_monomial(), remainder));
    }
    output.sort_by(|left, right| order.compare(left.0, right.0));
    Ok(output
        .into_iter()
        .map(|(_, polynomial)| polynomial)
        .collect())
}

#[cfg(test)]
mod tests;
