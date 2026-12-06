//! The mod-two Steenrod algebra in its admissible-square basis.

use std::collections::BTreeSet;

use crate::{Result, TopologyError};

/// The support of an element of the tensor square in the admissible basis.
pub type AdemTensor = BTreeSet<(Vec<usize>, Vec<usize>)>;

/// A sum of admissible words `Sq^a Sq^b ⋯` over the field of two elements.
///
/// Each basis word is positive and satisfies `a >= 2*b` for adjacent entries.
/// An empty word denotes the unit; empty support denotes zero.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Mod2Adem {
    terms: BTreeSet<Vec<usize>>,
}

impl Mod2Adem {
    /// Returns the additive identity.
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Returns the multiplicative identity `Sq^0`.
    #[must_use]
    pub fn one() -> Self {
        Self::sq(0)
    }

    /// Constructs the single square `Sq^exponent`.
    #[must_use]
    pub fn sq(exponent: usize) -> Self {
        Self::from_support(BTreeSet::from([square_word(&exponent).to_vec()]))
    }

    /// Reduces a word of squares to the admissible basis. Zero entries are units.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the word degree exceeds `usize`.
    pub fn from_word(word: &[usize]) -> Result<Self> {
        word.iter()
            .try_fold(0_usize, |degree, &power| degree.checked_add(power))
            .ok_or(TopologyError::SizeOverflow)?;
        Ok(Self::from_support(reduce(
            word.iter().copied().filter(|&power| power != 0).collect(),
        )))
    }

    /// Lists the admissible basis in the given cohomological degree.
    #[must_use]
    pub fn basis(degree: usize) -> Vec<Self> {
        admissible_basis(degree)
            .into_iter()
            .map(|word| Self::from_support(BTreeSet::from([word])))
            .collect()
    }

    /// Iterates over the admissible words whose coefficients are one.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.terms.iter().map(Vec::as_slice)
    }

    /// Adds two elements over the field of two elements.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        Self::from_support(
            self.terms
                .symmetric_difference(&rhs.terms)
                .cloned()
                .collect(),
        )
    }

    /// Composes operations, with `rhs` acting first.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the input degrees cannot be added.
    pub fn multiply(&self, rhs: &Self) -> Result<Self> {
        self.max_degree()
            .checked_add(rhs.max_degree())
            .ok_or(TopologyError::SizeOverflow)?;
        let mut result = BTreeSet::new();
        for left in &self.terms {
            for right in &rhs.terms {
                for word in adem_product(left, right) {
                    toggle(&mut result, word);
                }
            }
        }
        Ok(Self::from_support(result))
    }

    /// Applies the Cartan coproduct `Δ(Sq^n) = Σ Sq^i ⊗ Sq^(n-i)` multiplicatively.
    #[must_use]
    pub fn coproduct(&self) -> AdemTensor {
        let mut result = BTreeSet::new();
        for word in &self.terms {
            for term in cartan_word(word) {
                toggle(&mut result, term);
            }
        }
        result
    }

    pub(super) fn from_support(terms: BTreeSet<Vec<usize>>) -> Self {
        Self { terms }
    }

    fn max_degree(&self) -> usize {
        self.terms()
            .map(|word| word.iter().sum())
            .max()
            .unwrap_or(0)
    }
}

pub(crate) fn admissible_basis(degree: usize) -> Vec<Vec<usize>> {
    let mut basis = Vec::new();
    admissible_suffix(degree, degree, &mut Vec::new(), &mut basis);
    basis
}

fn admissible_suffix(
    degree: usize,
    limit: usize,
    prefix: &mut Vec<usize>,
    basis: &mut Vec<Vec<usize>>,
) {
    if degree == 0 {
        basis.push(prefix.clone());
        return;
    }
    // The strictly positive tail is bounded by the geometric series a/2 + a/4 + … < a.
    for power in (degree / 2 + 1)..=limit.min(degree) {
        prefix.push(power);
        admissible_suffix(degree - power, power / 2, prefix, basis);
        prefix.pop();
    }
}

pub(crate) fn adem_product(left: &[usize], right: &[usize]) -> BTreeSet<Vec<usize>> {
    reduce([left, right].concat())
}

fn reduce(word: Vec<usize>) -> BTreeSet<Vec<usize>> {
    let mut pending = BTreeSet::from([word]);
    let mut reduced = BTreeSet::new();
    while let Some(word) = pending.pop_first() {
        let Some(i) = word.windows(2).position(|pair| pair[0] / 2 < pair[1]) else {
            reduced.insert(word);
            continue;
        };
        let (a, b) = (word[i], word[i + 1]);
        // Each replacement strictly increases lexicographic order in a fixed degree.
        for j in 0..=a / 2 {
            let (n, k) = (b - j - 1, a - 2 * j);
            if k & !n == 0 {
                let tail = square_word(&j);
                let rewrite = [&word[..i], &[a + b - j], tail, &word[i + 2..]].concat();
                toggle(&mut pending, rewrite);
            }
        }
    }
    reduced
}

fn cartan_word(word: &[usize]) -> AdemTensor {
    let mut prefix = BTreeSet::from([(Vec::new(), Vec::new())]);
    for &power in word {
        let mut next = BTreeSet::new();
        for (left, right) in prefix {
            for i in 0..=power {
                let lhs = adem_product(&left, square_word(&i));
                let rhs = adem_product(&right, square_word(&(power - i)));
                for a in &lhs {
                    for b in &rhs {
                        toggle(&mut next, (a.clone(), b.clone()));
                    }
                }
            }
        }
        prefix = next;
    }
    prefix
}

fn square_word(exponent: &usize) -> &[usize] {
    &std::slice::from_ref(exponent)[..usize::from(*exponent != 0)]
}

pub(super) fn toggle<T: Ord>(support: &mut BTreeSet<T>, term: T) {
    if !support.remove(&term) {
        support.insert(term);
    }
}

#[cfg(test)]
mod tests;
