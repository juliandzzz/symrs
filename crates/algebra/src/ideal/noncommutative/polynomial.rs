use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map, btree_map::Entry};
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Symbol;

/// A word in the free monoid on named letters; the empty word is the unit.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct NcWord(Vec<Symbol>);

impl NcWord {
    /// Forms a word from letters in multiplication order.
    pub fn new(letters: impl IntoIterator<Item = Symbol>) -> Self {
        Self(letters.into_iter().collect())
    }

    /// The empty word (multiplicative unit).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Returns letters in multiplication order.
    pub fn letters(&self) -> &[Symbol] {
        &self.0
    }

    /// Number of letters.
    pub fn degree(&self) -> usize {
        self.0.len()
    }

    /// Concatenates words in left-to-right order.
    pub fn multiply(&self, right: &Self) -> Self {
        self.with_context(&[], right.letters())
    }

    pub(super) fn with_context(&self, left: &[Symbol], right: &[Symbol]) -> Self {
        Self::new(left.iter().chain(&self.0).chain(right).cloned())
    }
}

impl Ord for NcWord {
    fn cmp(&self, other: &Self) -> Ordering {
        NcMonomialOrder::DegreeLex.compare(self, other)
    }
}

impl PartialOrd for NcWord {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Admissible two-sided orders; letters compare by symbol name.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NcMonomialOrder {
    /// Graded lexicographic (deglex): degree, then lex from the left.
    #[default]
    DegreeLex,
    /// Degree, then lex from the right.
    DegreeRightLex,
}

impl NcMonomialOrder {
    /// Compares words under this admissible order.
    pub fn compare(self, left: &NcWord, right: &NcWord) -> Ordering {
        left.degree().cmp(&right.degree()).then_with(|| match self {
            Self::DegreeLex => left.0.cmp(&right.0),
            Self::DegreeRightLex => left.0.iter().rev().cmp(right.0.iter().rev()),
        })
    }
}

/// A canonical sparse linear combination of words over Q.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NcPolynomial(BTreeMap<NcWord, BigRational>);

impl NcPolynomial {
    /// Combines duplicate words and removes all zero coefficients.
    pub fn from_terms(terms: impl IntoIterator<Item = (NcWord, BigRational)>) -> Self {
        let mut polynomial = Self::zero();
        for (word, coefficient) in terms {
            polynomial.add_term(word, coefficient);
        }
        polynomial
    }

    /// The zero polynomial.
    pub fn zero() -> Self {
        Self::default()
    }

    /// The scalar one.
    pub fn one() -> Self {
        Self::monomial(NcWord::empty(), BigRational::one())
    }

    /// A coefficient times a single word.
    pub fn monomial(word: NcWord, coefficient: BigRational) -> Self {
        Self::from_terms([(word, coefficient)])
    }

    /// Whether every coefficient vanishes.
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// The number of nonzero terms.
    pub fn term_count(&self) -> usize {
        self.0.len()
    }

    /// Terms in ascending graded lexicographic order, independent of the basis order.
    pub fn terms(&self) -> impl DoubleEndedIterator<Item = (&NcWord, &BigRational)> {
        self.0.iter()
    }

    /// The greatest word and its nonzero coefficient in `order`.
    pub fn leading_term(&self, order: NcMonomialOrder) -> Option<(&NcWord, &BigRational)> {
        match order {
            NcMonomialOrder::DegreeLex => self.0.last_key_value(),
            NcMonomialOrder::DegreeRightLex => self
                .0
                .iter()
                .max_by(|(left, _), (right, _)| order.compare(left, right)),
        }
    }

    /// The exact sum.
    pub fn add(&self, right: &Self) -> Self {
        let mut sum = self.clone();
        for (word, coefficient) in right.terms() {
            sum.add_term(word.clone(), coefficient.clone());
        }
        sum
    }

    /// The exact difference.
    pub fn sub(&self, right: &Self) -> Self {
        let mut difference = self.clone();
        for (word, coefficient) in right.terms() {
            difference.add_term(word.clone(), -coefficient);
        }
        difference
    }

    /// The ordered free-algebra product.
    pub fn mul(&self, right: &Self) -> Self {
        let mut product = Self::zero();
        for (left_word, a) in self.terms() {
            for (right_word, b) in right.terms() {
                product.add_term(left_word.multiply(right_word), a * b);
            }
        }
        product
    }

    /// Multiplies every coefficient by an exact rational scalar.
    pub fn scale(&self, scalar: &BigRational) -> Self {
        if scalar.is_zero() {
            return Self::zero();
        }
        Self(
            self.terms()
                .map(|(word, c)| (word.clone(), c * scalar))
                .collect(),
        )
    }

    pub(super) fn remove_term(&mut self, word: &NcWord) -> BigRational {
        self.0
            .remove(word)
            .expect("term was selected from this polynomial")
    }

    pub(super) fn add_term(
        &mut self,
        word: NcWord,
        coefficient: BigRational,
    ) -> Option<&BigRational> {
        if coefficient.is_zero() {
            return self.0.get(&word);
        }
        match self.0.entry(word) {
            Entry::Vacant(slot) => Some(slot.insert(coefficient)),
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                    None
                } else {
                    Some(slot.into_mut())
                }
            }
        }
    }
}

impl FromIterator<(NcWord, BigRational)> for NcPolynomial {
    fn from_iter<T: IntoIterator<Item = (NcWord, BigRational)>>(iter: T) -> Self {
        Self::from_terms(iter)
    }
}

impl Extend<(NcWord, BigRational)> for NcPolynomial {
    fn extend<T: IntoIterator<Item = (NcWord, BigRational)>>(&mut self, iter: T) {
        for (word, coefficient) in iter {
            self.add_term(word, coefficient);
        }
    }
}

impl<'a> IntoIterator for &'a NcPolynomial {
    type Item = (&'a NcWord, &'a BigRational);
    type IntoIter = btree_map::Iter<'a, NcWord, BigRational>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl IntoIterator for NcPolynomial {
    type Item = (NcWord, BigRational);
    type IntoIter = btree_map::IntoIter<NcWord, BigRational>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl Neg for &NcPolynomial {
    type Output = NcPolynomial;

    fn neg(self) -> NcPolynomial {
        self.scale(&-BigRational::one())
    }
}

impl Neg for NcPolynomial {
    type Output = NcPolynomial;

    fn neg(self) -> NcPolynomial {
        -&self
    }
}

impl Add<&NcPolynomial> for &NcPolynomial {
    type Output = NcPolynomial;

    fn add(self, rhs: &NcPolynomial) -> NcPolynomial {
        NcPolynomial::add(self, rhs)
    }
}

impl Add<NcPolynomial> for NcPolynomial {
    type Output = NcPolynomial;

    fn add(self, rhs: NcPolynomial) -> NcPolynomial {
        NcPolynomial::add(&self, &rhs)
    }
}

impl Sub<&NcPolynomial> for &NcPolynomial {
    type Output = NcPolynomial;

    fn sub(self, rhs: &NcPolynomial) -> NcPolynomial {
        NcPolynomial::sub(self, rhs)
    }
}

impl Sub<NcPolynomial> for NcPolynomial {
    type Output = NcPolynomial;

    fn sub(self, rhs: NcPolynomial) -> NcPolynomial {
        NcPolynomial::sub(&self, &rhs)
    }
}

impl Mul<&NcPolynomial> for &NcPolynomial {
    type Output = NcPolynomial;

    fn mul(self, rhs: &NcPolynomial) -> NcPolynomial {
        NcPolynomial::mul(self, rhs)
    }
}

impl Mul<NcPolynomial> for NcPolynomial {
    type Output = NcPolynomial;

    fn mul(self, rhs: NcPolynomial) -> NcPolynomial {
        NcPolynomial::mul(&self, &rhs)
    }
}

impl AddAssign<&NcPolynomial> for NcPolynomial {
    fn add_assign(&mut self, rhs: &NcPolynomial) {
        for (word, coefficient) in rhs.terms() {
            self.add_term(word.clone(), coefficient.clone());
        }
    }
}

impl AddAssign<NcPolynomial> for NcPolynomial {
    fn add_assign(&mut self, rhs: NcPolynomial) {
        self.extend(rhs);
    }
}

impl SubAssign<&NcPolynomial> for NcPolynomial {
    fn sub_assign(&mut self, rhs: &NcPolynomial) {
        for (word, coefficient) in rhs.terms() {
            self.add_term(word.clone(), -coefficient);
        }
    }
}

impl SubAssign<NcPolynomial> for NcPolynomial {
    fn sub_assign(&mut self, rhs: NcPolynomial) {
        for (word, coefficient) in rhs {
            self.add_term(word, -coefficient);
        }
    }
}

impl Sum<NcPolynomial> for NcPolynomial {
    fn sum<I: Iterator<Item = NcPolynomial>>(iter: I) -> Self {
        let mut total = Self::zero();
        for polynomial in iter {
            total += polynomial;
        }
        total
    }
}

impl<'a> Sum<&'a NcPolynomial> for NcPolynomial {
    fn sum<I: Iterator<Item = &'a NcPolynomial>>(iter: I) -> Self {
        let mut total = Self::zero();
        for polynomial in iter {
            total += polynomial;
        }
        total
    }
}

impl Product<NcPolynomial> for NcPolynomial {
    fn product<I: Iterator<Item = NcPolynomial>>(iter: I) -> Self {
        iter.fold(Self::one(), |acc, polynomial| {
            NcPolynomial::mul(&acc, &polynomial)
        })
    }
}

impl<'a> Product<&'a NcPolynomial> for NcPolynomial {
    fn product<I: Iterator<Item = &'a NcPolynomial>>(iter: I) -> Self {
        iter.fold(Self::one(), |acc, polynomial| {
            NcPolynomial::mul(&acc, polynomial)
        })
    }
}
