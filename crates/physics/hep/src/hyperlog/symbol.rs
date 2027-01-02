//! Exact symbols of rational Goncharov hyperlogarithms.
//!
//! Slots are in differential order: the dlog in `dF` is appended on the
//! right. Letters lie in the multiplicative group of the rational-function
//! field modulo nonzero rational constants. Symbols forget positive-weight
//! integration constants and do not determine analytic branches.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry};
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::RationalFunctionError;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial,
};
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{DomainCondition, Expr, Symbol};
use thiserror::Error;

use super::algebra::{HyperlogExpr, HyperlogWord};
use super::rational::{dlog_edges, polynomial_dlog};

/// An obstruction to constructing or checking an exact symbol.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SymbolError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error("exact symbol factorization exhausted its resource bound: {0:?}")]
    FactorizationLimit(MultivariateFactorizationResourceLimit),
    #[error("zero is not a symbol tensor entry")]
    ZeroEntry,
    #[error("a symbol word entry must be an irreducible polynomial up to a rational unit: {0}")]
    NotIrreducible(Expr),
    #[error("nonzero guard {0} vanishes identically")]
    EmptyDomain(Expr),
    #[error("symbol inputs cannot use an opaque domain predicate: {0}")]
    UnsupportedPredicate(String),
    #[error("symbol extraction requires a rational constant coefficient, not {0}")]
    NonconstantCoefficient(Expr),
    #[error("a leading letter identically equal to the argument is not supported")]
    LeadingEndpointLetter,
    #[error("an all-zero nonempty hyperlogarithm word is singular at argument zero")]
    SingularZeroEndpoint,
    #[error("the classical polylogarithm symbol requires positive order")]
    InvalidPolylogOrder,
}

/// Ordered monic irreducible polynomial factors over the rationals.
#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SymbolWord(Vec<Factor>);

/// An exact rational linear combination of tensor words.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SymbolExpr(BTreeMap<SymbolWord, BigRational>);

/// The deconcatenation coproduct of a symbol, not the motivic coproduct
/// of its underlying iterated integral.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SymbolCoproduct(BTreeMap<(SymbolWord, SymbolWord), BigRational>);

impl SymbolWord {
    /// Builds a word from irreducible polynomial entries, removing rational units.
    ///
    /// # Errors
    /// Rejects entries that are zero, constant, reducible or outside the supported
    /// exact rational domain, and reports factorization bounds when exceeded.
    pub fn new(factors: impl IntoIterator<Item = Expr>) -> Result<Self, SymbolError> {
        let factors = factors
            .into_iter()
            .map(|entry| {
                symrs_core::check_cancelled()?;
                let mut factors = divisors(&rational_value(&entry)?)?;
                if matches!(factors.as_slice(), [(_, 1)]) {
                    Ok(factors.remove(0).0)
                } else {
                    Err(SymbolError::NotIrreducible(entry))
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self(factors))
    }

    /// Iterates over monic irreducible polynomials in tensor order.
    pub fn factors(&self) -> impl ExactSizeIterator<Item = &Polynomial> {
        self.0.iter().map(Factor::polynomial)
    }

    /// Returns the number of tensor slots.
    pub fn weight(&self) -> usize {
        self.0.len()
    }
}

impl SymbolExpr {
    /// Builds the zero symbol (no words).
    pub fn new() -> Self {
        Self::default()
    }

    /// Expands a tensor of nonzero rational functions by multiplicativity
    /// in each slot. A nonzero rational constant annihilates its slot,
    /// while the empty tensor is the weight-zero unit.
    ///
    /// # Errors
    /// Rejects zero entries, including in otherwise vanishing tensors, and
    /// reports unsupported rational inputs or incomplete exact factorization.
    pub fn from_tensor(entries: impl IntoIterator<Item = Expr>) -> Result<Self, SymbolError> {
        let mut result = Self::unit();
        for entry in entries {
            symrs_core::check_cancelled()?;
            result = result.with_appended(&divisors(&rational_value(&entry)?)?)?;
        }
        Ok(result)
    }

    /// Adds a term, combining identical words and dropping zero coefficients.
    pub fn add_term(&mut self, word: SymbolWord, coefficient: BigRational) -> &mut Self {
        if !coefficient.is_zero() {
            match self.0.entry(word) {
                Entry::Vacant(entry) => {
                    entry.insert(coefficient);
                }
                Entry::Occupied(mut entry) => {
                    *entry.get_mut() += coefficient;
                    if entry.get().is_zero() {
                        entry.remove();
                    }
                }
            }
        }
        self
    }

    /// Iterates over `(word, coefficient)` in canonical word order.
    pub fn terms(&self) -> impl Iterator<Item = (&SymbolWord, &BigRational)> {
        self.0.iter()
    }

    /// Returns whether all coefficients vanish.
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Multiplies symbols by shuffling their words with multiplicities.
    pub fn shuffle(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for (left, a) in self.terms() {
            for (right, b) in other.terms() {
                let mut prefix = Vec::with_capacity(left.weight() + right.weight());
                add_shuffles(&mut result, &mut prefix, &left.0, &right.0, &(a * b));
            }
        }
        result
    }

    /// Checks the adjacent dlog-wedge equations in the supplied variables.
    ///
    /// Each pair of adjacent slots must cancel independently for every
    /// fixed sequence of undeleted slots. Variables not supplied are held
    /// constant; pass every active variable to test full integrability.
    ///
    /// # Errors
    /// Returns an error if exact rational arithmetic cannot be completed.
    pub fn is_integrable(&self, variables: &[Symbol]) -> Result<bool, SymbolError> {
        symrs_core::check_cancelled()?;
        let variables: Vec<_> = variables
            .iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if variables.len() < 2 {
            return Ok(true);
        }
        let dlogs = self.partial_dlogs(&variables)?;
        for (i, _) in variables.iter().enumerate() {
            for j in i + 1..variables.len() {
                symrs_core::check_cancelled()?;
                if !self.wedges_cancel(&dlogs, i, j)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Checks that every first slot is a canonical factor of an allowed
    /// rational entry. Weight-zero words impose no condition.
    ///
    /// # Errors
    /// Returns an error if any allowed entry is zero, outside the rational
    /// domain, or cannot be factored exactly.
    pub fn first_entries_allowed(&self, allowed: &[Expr]) -> Result<bool, SymbolError> {
        let mut factors = BTreeSet::new();
        for entry in allowed {
            symrs_core::check_cancelled()?;
            factors.extend(
                divisors(&rational_value(entry)?)?
                    .into_iter()
                    .map(|(factor, _)| factor),
            );
        }
        Ok(self
            .0
            .keys()
            .all(|word| word.0.first().is_none_or(|entry| factors.contains(entry))))
    }

    /// Splits every word at every boundary, including the two unit splits.
    pub fn deconcatenate(&self) -> SymbolCoproduct {
        SymbolCoproduct(
            self.terms()
                .flat_map(|(word, coefficient)| {
                    (0..=word.weight()).map(move |split| {
                        let (left, right) = word.0.split_at(split);
                        (
                            (SymbolWord(left.to_vec()), SymbolWord(right.to_vec())),
                            coefficient.clone(),
                        )
                    })
                })
                .collect(),
        )
    }

    fn unit() -> Self {
        Self(BTreeMap::from([(
            SymbolWord::default(),
            BigRational::one(),
        )]))
    }

    fn with_appended(&self, divisors: &[(Factor, i64)]) -> Result<Self, SymbolError> {
        let mut result = Self::new();
        result.add_appended(self, divisors)?;
        Ok(result)
    }

    fn add_appended(
        &mut self,
        prefix: &Self,
        divisors: &[(Factor, i64)],
    ) -> Result<(), SymbolError> {
        for (word, coefficient) in prefix.terms() {
            symrs_core::check_cancelled()?;
            for (entry, power) in divisors {
                let mut word = word.clone();
                word.0.push(entry.clone());
                self.add_term(
                    word,
                    coefficient * BigRational::from_integer((*power).into()),
                );
            }
        }
        Ok(())
    }

    fn partial_dlogs(
        &self,
        variables: &[&Symbol],
    ) -> Result<BTreeMap<&Factor, Vec<RationalFunction>>, SymbolError> {
        let factors: BTreeSet<_> = self
            .0
            .keys()
            .filter(|word| word.weight() >= 2)
            .flat_map(|word| &word.0)
            .collect();
        factors
            .into_iter()
            .map(|factor| {
                symrs_core::check_cancelled()?;
                let partials = variables
                    .iter()
                    .map(|variable| polynomial_dlog(factor.polynomial(), variable))
                    .collect::<Result<_, _>>()?;
                Ok((factor, partials))
            })
            .collect()
    }

    fn wedges_cancel(
        &self,
        dlogs: &BTreeMap<&Factor, Vec<RationalFunction>>,
        i: usize,
        j: usize,
    ) -> Result<bool, SymbolError> {
        let mut sums = BTreeMap::<_, RationalFunction>::new();
        for (word, coefficient) in self.terms() {
            symrs_core::check_cancelled()?;
            let entries = &word.0;
            let scale = RationalFunction::from_rational(coefficient.clone());
            for (position, pair) in entries.windows(2).enumerate() {
                if pair[0] == pair[1] {
                    continue;
                }
                let left = &dlogs[&pair[0]];
                let right = &dlogs[&pair[1]];
                let wedge = left[i].mul(&right[j])?.sub(&left[j].mul(&right[i])?)?;
                if !wedge.is_zero() {
                    let complement: Vec<_> = entries[..position]
                        .iter()
                        .chain(&entries[position + 2..])
                        .collect();
                    let sum = sums
                        .entry((position, complement))
                        .or_insert_with(RationalFunction::zero);
                    *sum = sum.add(&scale.mul(&wedge)?)?;
                }
            }
        }
        Ok(sums.values().all(RationalFunction::is_zero))
    }
}

impl SymbolCoproduct {
    /// Iterates over `((prefix, suffix), coefficient)` terms.
    pub fn terms(&self) -> impl Iterator<Item = (&(SymbolWord, SymbolWord), &BigRational)> {
        self.0.iter()
    }

    /// Retains only terms of the requested left and right weights.
    pub fn project(&self, left_weight: usize, right_weight: usize) -> Self {
        Self(
            self.terms()
                .filter(|((left, right), _)| {
                    left.weight() == left_weight && right.weight() == right_weight
                })
                .map(|(words, coefficient)| (words.clone(), coefficient.clone()))
                .collect(),
        )
    }
}

impl HyperlogWord {
    /// Computes the symbol of `G(self; argument)` by its total differential,
    /// allowing both letters and endpoint to vary rationally.
    ///
    /// The zero basepoint uses its fixed unit tangent. The result is a
    /// generic rational-field identity, not a choice of branches or path.
    ///
    /// # Errors
    /// Rejects any leading letter identically equal to the endpoint, even
    /// when a particular integral there has a finite limit. Also rejects
    /// all-zero nonempty words at endpoint zero and unsupported rational
    /// inputs, and reports exact arithmetic or factorization failures.
    pub fn symbol(&self, argument: &Expr) -> Result<SymbolExpr, SymbolError> {
        symrs_core::check_cancelled()?;
        let mut calculator = Symbolizer::new(rational_value(argument)?);
        let letters = self
            .letters()
            .iter()
            .map(rational_value)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(calculator.word(&letters)?.clone())
    }
}

impl HyperlogExpr {
    /// Computes the symbol by rational linearity.
    ///
    /// # Errors
    /// In addition to errors from [`HyperlogWord::symbol`], rejects
    /// nonconstant coefficients; those do not act as scalars on symbols.
    pub fn symbol(&self, argument: &Expr) -> Result<SymbolExpr, SymbolError> {
        let mut calculator = Symbolizer::new(rational_value(argument)?);
        let mut result = SymbolExpr::new();
        for (word, coefficient) in self.terms() {
            symrs_core::check_cancelled()?;
            let scale = rational_value(coefficient)?
                .as_rational()
                .ok_or_else(|| SymbolError::NonconstantCoefficient(coefficient.clone()))?;
            let letters = word
                .letters()
                .iter()
                .map(rational_value)
                .collect::<Result<Vec<_>, _>>()?;
            for (word, coefficient) in calculator.word(&letters)?.terms() {
                result.add_term(word.clone(), &scale * coefficient);
            }
        }
        Ok(result)
    }
}

/// Computes `- (1 - argument) ⊗ argument^(⊗(order - 1))` directly.
/// Constant values have zero symbol wherever defined.
///
/// # Errors
/// Rejects order zero, `Li_1(1)`, and unsupported rational inputs or
/// factorizations.
pub fn classical_polylog_symbol(order: usize, argument: &Expr) -> Result<SymbolExpr, SymbolError> {
    symrs_core::check_cancelled()?;
    if order == 0 {
        return Err(SymbolError::InvalidPolylogOrder);
    }
    let argument = rational_value(argument)?;
    if argument.as_rational().is_some() {
        return if order == 1 && argument.is_one() {
            Err(SymbolError::ZeroEntry)
        } else {
            Ok(SymbolExpr::new())
        };
    }
    let mut symbol = SymbolExpr::new();
    symbol.add_term(SymbolWord::default(), -BigRational::one());
    symbol = symbol.with_appended(&divisors(&RationalFunction::one().sub(&argument)?)?)?;
    if order > 1 {
        let argument = divisors(&argument)?;
        for _ in 1..order {
            symbol = symbol.with_appended(&argument)?;
        }
    }
    Ok(symbol)
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Factor(Arc<Polynomial>);

impl Factor {
    fn polynomial(&self) -> &Polynomial {
        &self.0
    }
}

impl Ord for Factor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .variables()
            .cmp(other.0.variables())
            .then_with(|| self.0.terms().cmp(other.0.terms()))
    }
}

impl PartialOrd for Factor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Symbolizer {
    endpoint: RationalFunction,
    words: HashMap<Vec<RationalFunction>, SymbolExpr>,
    logarithms: HashMap<RationalFunction, Vec<(Factor, i64)>>,
}

impl Symbolizer {
    fn new(endpoint: RationalFunction) -> Self {
        Self {
            endpoint,
            words: HashMap::new(),
            logarithms: HashMap::new(),
        }
    }

    fn word(&mut self, letters: &[RationalFunction]) -> Result<&SymbolExpr, SymbolError> {
        if !self.words.contains_key(letters) {
            let symbol = self.expand(letters)?;
            self.words.insert(letters.to_vec(), symbol);
        }
        Ok(&self.words[letters])
    }

    fn expand(&mut self, letters: &[RationalFunction]) -> Result<SymbolExpr, SymbolError> {
        symrs_core::check_cancelled()?;
        if letters.is_empty() {
            return Ok(SymbolExpr::unit());
        }
        if self.endpoint.is_zero() {
            return if letters.iter().all(RationalFunction::is_zero) {
                Err(SymbolError::SingularZeroEndpoint)
            } else {
                Ok(SymbolExpr::new())
            };
        }
        if letters.first() == Some(&self.endpoint) {
            return Err(SymbolError::LeadingEndpointLetter);
        }
        let mut result = SymbolExpr::new();
        for (removed, ratio) in dlog_edges(letters, &self.endpoint)? {
            symrs_core::check_cancelled()?;
            let factors = match self.logarithms.entry(ratio) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let factors = divisors(entry.key())?;
                    entry.insert(factors)
                }
            };
            // Removing a single letter before a coincident endpoint yields
            // a singular shorter word, but with an identically zero dlog.
            if !factors.is_empty() {
                let factors = factors.clone();
                let mut shorter = letters.to_vec();
                shorter.remove(removed);
                result.add_appended(self.word(&shorter)?, &factors)?;
            }
        }
        Ok(result)
    }
}

fn divisors(rational: &RationalFunction) -> Result<Vec<(Factor, i64)>, SymbolError> {
    symrs_core::check_cancelled()?;
    if rational.is_zero() {
        return Err(SymbolError::ZeroEntry);
    }
    let mut result = Vec::new();
    for (polynomial, sign) in [(rational.numerator(), 1), (rational.denominator(), -1)] {
        if polynomial.variables().is_empty() {
            continue;
        }
        match factor_multivariate_polynomial(polynomial)? {
            MultivariateFactorizationOutcome::Complete(factorization) => {
                result.extend(factorization.factors().iter().map(|factor| {
                    (
                        Factor(Arc::new(factor.polynomial().clone())),
                        sign * i64::from(factor.multiplicity()),
                    )
                }));
            }
            MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
                return Err(SymbolError::FactorizationLimit(limit));
            }
            MultivariateFactorizationOutcome::Zero => unreachable!("both polynomials are nonzero"),
        }
    }
    Ok(result)
}

fn rational_value(entry: &Expr) -> Result<RationalFunction, SymbolError> {
    for condition in entry.domain_conditions() {
        match condition {
            DomainCondition::NonZero(expr) => {
                if RationalFunction::from_expr_algebraic(expr)?.is_zero() {
                    return Err(SymbolError::EmptyDomain(expr.clone()));
                }
            }
            DomainCondition::Predicate { name, .. } => {
                return Err(SymbolError::UnsupportedPredicate(name.to_string()));
            }
        }
    }
    Ok(RationalFunction::from_expr_algebraic(entry)?)
}

fn add_shuffles(
    output: &mut SymbolExpr,
    prefix: &mut Vec<Factor>,
    left: &[Factor],
    right: &[Factor],
    coefficient: &BigRational,
) {
    if let (Some((a, tail_a)), Some((b, tail_b))) = (left.split_first(), right.split_first()) {
        prefix.push(a.clone());
        add_shuffles(output, prefix, tail_a, right, coefficient);
        prefix.pop();
        prefix.push(b.clone());
        add_shuffles(output, prefix, left, tail_b, coefficient);
        prefix.pop();
    } else {
        let word = prefix.iter().chain(left).chain(right).cloned().collect();
        output.add_term(SymbolWord(word), coefficient.clone());
    }
}
