use num_rational::BigRational;
use num_traits::One;
use thiserror::Error;

use crate::Symbol;

use super::polynomial::{NcMonomialOrder, NcPolynomial, NcWord};

/// Work bounds for two-sided completion, which need not terminate in general.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NcGroebnerLimits {
    max_degree: usize,
    max_basis_size: usize,
    max_steps: usize,
    max_terms: usize,
    max_coefficient_bits: u64,
}

impl NcGroebnerLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_basis_size: usize::MAX,
            max_steps: usize::MAX,
            max_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    /// Bounds word length (including ambiguity words), basis size, and symbolic work.
    /// Right-lex leading-term selection charges one step per additional term scanned.
    pub const fn new(max_degree: usize, max_basis_size: usize, max_steps: usize) -> Self {
        Self {
            max_degree,
            max_basis_size,
            max_steps,
            max_terms: 1_000_000,
            max_coefficient_bits: 1_048_576,
        }
    }

    /// Also configures the term count of intermediates and coefficient bit length.
    #[must_use]
    pub const fn with_arithmetic_limits(
        mut self,
        max_terms: usize,
        max_coefficient_bits: u64,
    ) -> Self {
        self.max_terms = max_terms;
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }
}

impl Default for NcGroebnerLimits {
    fn default() -> Self {
        Self::new(4_096, 8_192, 100_000_000)
    }
}

/// A resource that stopped completion or reduction.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum NcGroebnerResource {
    #[error("word degree")]
    Degree,
    #[error("basis size")]
    BasisSize,
    #[error("completion or reduction steps")]
    Steps,
    #[error("polynomial terms")]
    Terms,
    #[error("coefficient bits")]
    CoefficientBits,
}

/// A failed exact completion or normal form. No incomplete basis is returned.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum NcGroebnerError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("noncommutative Gröbner computation exceeded {resource} limit {limit}")]
    ResourceLimit {
        resource: NcGroebnerResource,
        limit: u64,
    },
}

/// Completion status of a two-sided Gröbner basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GroebnerStatus {
    /// All overlap and inclusion ambiguities have been resolved.
    Complete,
}

/// A certified, not necessarily reduced, two-sided Gröbner basis over Q.
#[derive(Clone, Debug)]
pub struct NcGroebnerBasis {
    rules: Vec<Rule>,
    order: NcMonomialOrder,
    limits: NcGroebnerLimits,
}

impl NcGroebnerBasis {
    /// Performs Bergman completion with deterministic default limits.
    pub fn compute(
        generators: impl IntoIterator<Item = NcPolynomial>,
        order: NcMonomialOrder,
    ) -> Result<Self, NcGroebnerError> {
        Self::compute_with_limits(generators, order, NcGroebnerLimits::default())
    }

    /// Completes every nondisjoint ambiguity, or reports the bound that prevented completion.
    pub fn compute_with_limits(
        generators: impl IntoIterator<Item = NcPolynomial>,
        order: NcMonomialOrder,
        limits: NcGroebnerLimits,
    ) -> Result<Self, NcGroebnerError> {
        symrs_core::check_cancelled()?;
        let rules = Completion {
            rules: Vec::new(),
            order,
            budget: Budget::new(limits),
        }
        .run(generators)?;
        Ok(Self {
            rules,
            order,
            limits,
        })
    }

    /// Every returned basis is complete; exhaustion is a typed error instead.
    pub fn status(&self) -> GroebnerStatus {
        GroebnerStatus::Complete
    }

    /// Returns the monic rules of the completed basis.
    pub fn polynomials(&self) -> impl ExactSizeIterator<Item = &NcPolynomial> {
        self.rules.iter().map(|rule| &rule.polynomial)
    }

    /// The unique linear combination of words containing no leading-rule subword.
    pub fn normal_form(&self, polynomial: &NcPolynomial) -> Result<NcPolynomial, NcGroebnerError> {
        symrs_core::check_cancelled()?;
        reduce(
            polynomial.clone(),
            &self.rules,
            self.order,
            &mut Budget::new(self.limits),
        )
    }

    /// Tests membership in the two-sided ideal.
    pub fn contains(&self, polynomial: &NcPolynomial) -> Result<bool, NcGroebnerError> {
        Ok(self.normal_form(polynomial)?.is_zero())
    }
}

#[derive(Clone, Debug)]
struct Rule {
    polynomial: NcPolynomial,
    leading: NcWord,
}

struct Completion {
    rules: Vec<Rule>,
    order: NcMonomialOrder,
    budget: Budget,
}

impl Completion {
    fn run(
        mut self,
        generators: impl IntoIterator<Item = NcPolynomial>,
    ) -> Result<Vec<Rule>, NcGroebnerError> {
        for generator in generators {
            self.budget.step()?;
            if self.adjoin(generator)? {
                return Ok(self.rules);
            }
        }
        let mut next = 0;
        while next < self.rules.len() {
            for other in 0..=next {
                if self.complete_pair(next, other)?
                    || (next != other && self.complete_pair(other, next)?)
                {
                    return Ok(self.rules);
                }
            }
            next += 1;
        }
        Ok(self.rules)
    }

    fn adjoin(&mut self, polynomial: NcPolynomial) -> Result<bool, NcGroebnerError> {
        let reduced = reduce(polynomial, &self.rules, self.order, &mut self.budget)?;
        let Some((leading, coefficient)) = self.budget.leading_term(&reduced, self.order)? else {
            return Ok(false);
        };
        let unit = leading.degree() == 0;
        if unit {
            self.rules.clear();
        }
        if self.rules.len() >= self.budget.limits.max_basis_size {
            return Err(limit(
                NcGroebnerResource::BasisSize,
                self.budget.limits.max_basis_size,
            ));
        }
        let polynomial = reduced.scale(&coefficient.recip());
        self.budget.check_polynomial(&polynomial)?;
        self.rules.push(Rule {
            polynomial,
            leading: leading.clone(),
        });
        Ok(unit)
    }

    fn complete_pair(&mut self, a: usize, b: usize) -> Result<bool, NcGroebnerError> {
        self.budget.step()?;
        let left = self.rules[a].leading.clone();
        let right = self.rules[b].leading.clone();
        let x = left.letters();
        let y = right.letters();
        for length in 1..x.len().min(y.len()) {
            self.budget.step()?;
            if x[x.len() - length..] == y[..length] {
                self.budget.check_joined_degree(x.len(), y.len() - length)?;
                let tail =
                    self.difference((a, &[], &y[length..]), (b, &x[..x.len() - length], &[]))?;
                if self.adjoin(tail)? {
                    return Ok(true);
                }
            }
        }
        if a != b {
            for (position, window) in y.windows(x.len()).enumerate() {
                self.budget.step()?;
                if x == window {
                    let tail = self
                        .difference((a, &y[..position], &y[position + x.len()..]), (b, &[], &[]))?;
                    if self.adjoin(tail)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    fn difference(
        &mut self,
        a: Context<'_>,
        b: Context<'_>,
    ) -> Result<NcPolynomial, NcGroebnerError> {
        let mut result = NcPolynomial::zero();
        for ((rule, left, right), scalar) in [(a, BigRational::one()), (b, -BigRational::one())] {
            self.rules[rule].add_tail(&mut result, left, right, &scalar, &mut self.budget)?;
        }
        Ok(result)
    }
}

impl Rule {
    fn add_tail(
        &self,
        output: &mut NcPolynomial,
        left: &[Symbol],
        right: &[Symbol],
        scalar: &BigRational,
        budget: &mut Budget,
    ) -> Result<(), NcGroebnerError> {
        for (word, coefficient) in self.polynomial.terms() {
            if word != &self.leading {
                budget.add_term(output, word.with_context(left, right), scalar * coefficient)?;
            }
        }
        Ok(())
    }
}

fn reduce(
    mut input: NcPolynomial,
    rules: &[Rule],
    order: NcMonomialOrder,
    budget: &mut Budget,
) -> Result<NcPolynomial, NcGroebnerError> {
    budget.check_polynomial(&input)?;
    let mut remainder = NcPolynomial::zero();
    while let Some((leading, _)) = budget.leading_term(&input, order)? {
        budget.step()?;
        let word = leading.clone();
        let scalar = input.remove_term(&word);
        if let Some((rule, position)) = first_reduction(&word, rules, budget)? {
            let suffix = position + rule.leading.degree();
            rule.add_tail(
                &mut input,
                &word.letters()[..position],
                &word.letters()[suffix..],
                &-scalar,
                budget,
            )?;
        } else {
            budget.add_term(&mut remainder, word, scalar)?;
        }
    }
    Ok(remainder)
}

fn first_reduction<'a>(
    word: &NcWord,
    rules: &'a [Rule],
    budget: &mut Budget,
) -> Result<Option<(&'a Rule, usize)>, NcGroebnerError> {
    for rule in rules {
        budget.step()?;
        if rule.leading.degree() == 0 {
            return Ok(Some((rule, 0)));
        }
        for (position, window) in word.letters().windows(rule.leading.degree()).enumerate() {
            budget.step()?;
            if window == rule.leading.letters() {
                return Ok(Some((rule, position)));
            }
        }
    }
    Ok(None)
}

type Context<'a> = (usize, &'a [Symbol], &'a [Symbol]);

struct Budget {
    limits: NcGroebnerLimits,
    remaining: usize,
}

impl Budget {
    fn new(limits: NcGroebnerLimits) -> Self {
        Self {
            limits,
            remaining: limits.max_steps,
        }
    }

    fn step(&mut self) -> Result<(), NcGroebnerError> {
        self.charge(1)
    }

    fn charge(&mut self, steps: usize) -> Result<(), NcGroebnerError> {
        symrs_core::check_cancelled()?;
        self.remaining = self
            .remaining
            .checked_sub(steps)
            .ok_or_else(|| limit(NcGroebnerResource::Steps, self.limits.max_steps))?;
        Ok(())
    }

    fn leading_term<'a>(
        &mut self,
        polynomial: &'a NcPolynomial,
        order: NcMonomialOrder,
    ) -> Result<Option<(&'a NcWord, &'a BigRational)>, NcGroebnerError> {
        if order == NcMonomialOrder::DegreeRightLex {
            // The canonical term map is left-lex; right-lex selection scans every entry.
            self.charge(polynomial.term_count().saturating_sub(1))?;
        }
        Ok(polynomial.leading_term(order))
    }

    fn check_polynomial(&mut self, polynomial: &NcPolynomial) -> Result<(), NcGroebnerError> {
        self.check_terms(polynomial)?;
        if let Some((word, _)) = polynomial.terms().next_back() {
            self.check_joined_degree(word.degree(), 0)?;
        }
        for (_, coefficient) in polynomial.terms() {
            self.step()?;
            self.check_coefficient(coefficient)?;
        }
        Ok(())
    }

    fn check_joined_degree(&self, left: usize, right: usize) -> Result<(), NcGroebnerError> {
        if left
            .checked_add(right)
            .is_none_or(|degree| degree > self.limits.max_degree)
        {
            return Err(limit(NcGroebnerResource::Degree, self.limits.max_degree));
        }
        Ok(())
    }

    fn add_term(
        &mut self,
        polynomial: &mut NcPolynomial,
        word: NcWord,
        coefficient: BigRational,
    ) -> Result<(), NcGroebnerError> {
        self.step()?;
        if let Some(coefficient) = polynomial.add_term(word, coefficient) {
            self.check_coefficient(coefficient)?;
        }
        self.check_terms(polynomial)
    }

    fn check_terms(&self, polynomial: &NcPolynomial) -> Result<(), NcGroebnerError> {
        if polynomial.term_count() > self.limits.max_terms {
            return Err(limit(NcGroebnerResource::Terms, self.limits.max_terms));
        }
        Ok(())
    }

    fn check_coefficient(&self, coefficient: &BigRational) -> Result<(), NcGroebnerError> {
        if coefficient.numer().bits().max(coefficient.denom().bits())
            > self.limits.max_coefficient_bits
        {
            return Err(NcGroebnerError::ResourceLimit {
                resource: NcGroebnerResource::CoefficientBits,
                limit: self.limits.max_coefficient_bits,
            });
        }
        Ok(())
    }
}

fn limit(resource: NcGroebnerResource, limit: usize) -> NcGroebnerError {
    NcGroebnerError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}
