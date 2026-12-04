//! Convergent multiple zeta values and exact reduction in the ascending convention.
//!
//! The indices of `ζ(k₁, …, kᵣ)` correspond to `0 < n₁ < … < nᵣ`, with
//! `kᵣ ≥ 2`. The empty index is the unit. Shuffle words are built by writing a
//! `1` followed by `kᵢ − 1` zeroes for each index in order.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

pub mod motivic;
mod reduction;

/// An admissible multiple zeta value in ascending summation order.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Mzv {
    indices: Vec<u32>,
    weight: u32,
}

/// A finite integer linear combination of admissible multiple zeta values.
pub type MzvExpansion = BTreeMap<Mzv, BigInt>;

/// Generators in the chosen rational MZV coordinates.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MzvGenerator {
    Z2,
    Z3,
    Z5,
    Z7,
    Z9,
    /// Ascending `ζ(3,5)`, with `5` the exponent of the larger summation index.
    Z35,
    /// Ascending `ζ(3,7)`, with `7` the exponent of the larger summation index.
    Z37,
}

/// A commutative monomial in the chosen MZV generators.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MzvMonomial([u32; MzvGenerator::ALL.len()]);

/// A sparse rational polynomial in the MZV generators.
///
/// Products are formal outside the supported reduction range; no independence
/// of arbitrary monomials as real periods is assumed.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MzvPolynomial(BTreeMap<MzvMonomial, BigRational>);

/// Errors in MZV construction and reduction.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum MzvError {
    #[error("MZV indices must be positive")]
    ZeroIndex,
    #[error("a nonempty ascending MZV must end in an index of at least two")]
    Divergent,
    #[error("MZV weight exceeds u32")]
    WeightOverflow,
    #[error("cannot reduce an MZV of weight {weight} and depth {depth}")]
    UnsupportedReduction { weight: u32, depth: usize },
    #[error("expected an even zeta weight of at least two, got {0}")]
    InvalidEvenWeight(u32),
}

impl Mzv {
    /// Constructs an admissible index, or the unit when the index is empty.
    ///
    /// # Errors
    /// Rejects zero indices, a trailing one, and weights exceeding `u32`.
    pub fn new(indices: impl Into<Vec<u32>>) -> Result<Self, MzvError> {
        let indices = indices.into();
        let weight = indices.iter().try_fold(0_u32, |sum, &index| {
            if index == 0 {
                return Err(MzvError::ZeroIndex);
            }
            sum.checked_add(index).ok_or(MzvError::WeightOverflow)
        })?;
        if indices.last() == Some(&1) {
            return Err(MzvError::Divergent);
        }
        Ok(Self { indices, weight })
    }

    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Expands the product by shuffling iterated-integral words.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn shuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, shuffle)
    }

    /// Expands the product by merging ascending summation indices.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn stuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, stuffle)
    }

    /// Returns the convergent relation `shuffle(self, rhs) − stuffle(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn double_shuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, double_shuffle)
    }

    fn expand(
        &self,
        rhs: &Self,
        product: fn(&[u32], &[u32]) -> WordExpansion<u32>,
    ) -> Result<MzvExpansion, MzvError> {
        let weight = self
            .weight
            .checked_add(rhs.weight)
            .ok_or(MzvError::WeightOverflow)?;
        Ok(product(&self.indices, &rhs.indices)
            .into_iter()
            .map(|(indices, count)| (Self { indices, weight }, count))
            .collect())
    }
}

impl MzvGenerator {
    const ALL: [Self; 7] = [
        Self::Z2,
        Self::Z3,
        Self::Z5,
        Self::Z7,
        Self::Z9,
        Self::Z35,
        Self::Z37,
    ];

    pub const fn weight(self) -> u32 {
        match self {
            Self::Z2 => 2,
            Self::Z3 => 3,
            Self::Z5 => 5,
            Self::Z7 => 7,
            Self::Z9 => 9,
            Self::Z35 => 8,
            Self::Z37 => 10,
        }
    }
}

impl MzvMonomial {
    /// Forms the monomial represented by a sequence of factors.
    ///
    /// # Panics
    /// Panics if one generator occurs more than `u32::MAX` times.
    #[must_use]
    pub fn from_factors(factors: impl IntoIterator<Item = MzvGenerator>) -> Self {
        let mut monomial = Self::default();
        for factor in factors {
            let exponent = &mut monomial.0[factor as usize];
            *exponent = exponent.checked_add(1).expect("MZV exponent exceeds u32");
        }
        monomial
    }

    pub const fn exponent(&self, generator: MzvGenerator) -> u32 {
        self.0[generator as usize]
    }

    /// Returns the generators with positive exponent, in generator order.
    pub fn powers(&self) -> impl Iterator<Item = (MzvGenerator, u32)> + '_ {
        MzvGenerator::ALL
            .into_iter()
            .zip(self.0)
            .filter(|&(_, exponent)| exponent != 0)
    }

    pub fn weight(&self) -> u64 {
        self.powers()
            .map(|(generator, exponent)| u64::from(generator.weight()) * u64::from(exponent))
            .sum()
    }

    fn times(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| {
            self.0[i]
                .checked_add(rhs.0[i])
                .expect("MZV exponent exceeds u32")
        }))
    }
}

impl MzvPolynomial {
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn one() -> Self {
        Self(BTreeMap::from([(
            MzvMonomial::default(),
            BigRational::one(),
        )]))
    }

    #[must_use]
    pub fn generator(generator: MzvGenerator) -> Self {
        Self(BTreeMap::from([(
            MzvMonomial::from_factors([generator]),
            BigRational::one(),
        )]))
    }

    pub fn terms(&self) -> &BTreeMap<MzvMonomial, BigRational> {
        &self.0
    }

    /// Adds a term, combining coefficients and removing zeros.
    pub fn add_term(&mut self, monomial: MzvMonomial, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(monomial) {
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

    /// Computes the formal polynomial product.
    ///
    /// # Panics
    /// Panics if a resulting exponent exceeds `u32::MAX`.
    #[must_use]
    pub fn times(&self, rhs: &Self) -> Self {
        let mut product = Self::zero();
        for (&left, lcoeff) in &self.0 {
            for (&right, rcoeff) in &rhs.0 {
                product.add_term(left.times(right), lcoeff * rcoeff);
            }
        }
        product
    }

    #[must_use]
    pub fn scaled(&self, factor: &BigRational) -> Self {
        let mut result = Self::zero();
        result.add_scaled(self, factor);
        result
    }

    /// Computes `ζ(2k)` as a rational multiple of `ζ(2)^k` via Bernoulli numbers.
    ///
    /// # Errors
    /// Returns [`MzvError::InvalidEvenWeight`] for weights below two or odd weights.
    pub fn even_zeta(weight: u32) -> Result<Self, MzvError> {
        if weight < 2 || !weight.is_multiple_of(2) {
            return Err(MzvError::InvalidEvenWeight(weight));
        }
        Ok(Self::positive_even_zeta(weight))
    }

    fn add_scaled(&mut self, rhs: &Self, factor: &BigRational) {
        if !factor.is_zero() {
            for (&monomial, coefficient) in &rhs.0 {
                self.add_term(monomial, coefficient * factor);
            }
        }
    }

    fn positive_even_zeta(weight: u32) -> Self {
        let k = weight / 2;
        // Euler: ζ(2k)/ζ(2)^k = (−1)^(k+1) B_(2k) 24^k / (2 (2k)!).
        let scale = BigInt::from(24).pow(k);
        let scale = if k.is_multiple_of(2) { -scale } else { scale };
        let factorial: BigInt = (1..=weight).map(BigInt::from).product();
        let coefficient = bernoulli(weight) * BigRational::new(scale, 2 * factorial);
        let mut result = Self::zero();
        let monomial = MzvMonomial::from_factors((0..k).map(|_| MzvGenerator::Z2));
        result.add_term(monomial, coefficient);
        result
    }
}

fn bernoulli(n: u32) -> BigRational {
    // Akiyama–Tanigawa triangle, retaining only the current row.
    let mut row = Vec::new();
    for m in 0..=n {
        row.push(BigRational::new(BigInt::one(), BigInt::from(m) + 1));
        for j in (1..row.len()).rev() {
            row[j - 1] = (&row[j - 1] - &row[j]) * BigInt::from(j);
        }
    }
    row.swap_remove(0)
}

fn shuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    word_product(&to_word(left), &to_word(right), None)
        .into_iter()
        .map(|(word, coefficient)| (from_word(&word), coefficient))
        .collect()
}

fn stuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    word_product(left, right, Some(|a, b| a + b))
}

fn double_shuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    let mut relation = shuffle(left, right);
    for (indices, coefficient) in stuffle(left, right) {
        *relation.entry(indices).or_default() -= coefficient;
    }
    relation.retain(|_, coefficient| !coefficient.is_zero());
    relation
}

fn to_word(indices: &[u32]) -> Vec<bool> {
    indices
        .iter()
        .flat_map(|&index| std::iter::once(true).chain((1..index).map(|_| false)))
        .collect()
}

fn from_word(word: &[bool]) -> Vec<u32> {
    word.split(|&letter| letter)
        .skip(1)
        .map(|zeroes| u32::try_from(zeroes.len() + 1).expect("word weight fits u32"))
        .collect()
}

// The rolling row stores products of suffixes; a merge uses the old diagonal.
fn word_product<T: Copy + Ord>(
    left: &[T],
    right: &[T],
    merge: Option<fn(T, T) -> T>,
) -> WordExpansion<T> {
    let (left, right) = if left.len() >= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    if right.is_empty() {
        return unit_product(left);
    }
    let mut row: Vec<_> = (0..=right.len())
        .map(|j| unit_product(&right[j..]))
        .collect();
    for i in (0..left.len()).rev() {
        let mut diagonal = std::mem::replace(&mut row[right.len()], unit_product(&left[i..]));
        for j in (0..right.len()).rev() {
            let mut terms = BTreeMap::new();
            prepend(&mut terms, left[i], &row[j]);
            prepend(&mut terms, right[j], &row[j + 1]);
            if let Some(merge) = merge {
                prepend(&mut terms, merge(left[i], right[j]), &diagonal);
            }
            diagonal = std::mem::replace(&mut row[j], terms);
        }
    }
    row.swap_remove(0)
}

fn prepend<T: Copy + Ord>(result: &mut WordExpansion<T>, first: T, tails: &WordExpansion<T>) {
    for (word, multiplicity) in tails {
        let word = std::iter::once(first).chain(word.iter().copied()).collect();
        *result.entry(word).or_default() += multiplicity;
    }
}

fn unit_product<T: Copy + Ord>(word: &[T]) -> WordExpansion<T> {
    BTreeMap::from([(word.to_vec(), BigInt::one())])
}

type WordExpansion<T> = BTreeMap<Vec<T>, BigInt>;

#[cfg(test)]
mod tests;
