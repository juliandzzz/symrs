//! Formal Goncharov coproduct of iterated integrals.
//!
//! For each subsequence of a Chen word, the left factor is the integral
//! on that subsequence with the original endpoints. The right factors are
//! the integrals on the omitted intervals, bounded by the chosen letters
//! and the original endpoints. An empty integral represents the unit.
//!
//! This records the subsequence formula before imposing relations among
//! iterated integrals. In particular, nonempty factors with coincident
//! endpoints or endpoint-letter collisions remain formal: evaluating such
//! factors may require a path and tangential basepoints. This operation
//! neither evaluates periods nor identifies them through their symbols.

use std::collections::{BTreeMap, btree_map::Entry};
use std::iter::once;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;
use thiserror::Error;

use super::algebra::{HyperlogExpr, HyperlogWord};

/// An obstruction to extending the formal coproduct by rational linearity.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoproductError {
    #[error("the formal coproduct requires a rational constant coefficient, not {0}")]
    NonconstantCoefficient(Expr),
}

/// The formal atom `I(start; letters; end)` in Chen order.
///
/// The first letter is closest to the start in integration order, the
/// reverse of the order in a Goncharov `G` word. Endpoints and letters are
/// exact expression labels, compared structurally without extra relations.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct IteratedIntegral {
    start: Expr,
    letters: Vec<Expr>,
    end: Expr,
}

/// One left integral tensored with a commutative product of right integrals.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CoproductTerm {
    left: Option<IteratedIntegral>,
    right: Vec<IteratedIntegral>,
}

/// A rational linear combination of formal two-factor coproduct terms.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GoncharovCoproduct(BTreeMap<CoproductTerm, BigRational>);

impl IteratedIntegral {
    /// Builds an integral with the supplied endpoint labels and Chen word.
    pub fn new(start: Expr, letters: impl IntoIterator<Item = Expr>, end: Expr) -> Self {
        Self {
            start,
            letters: letters.into_iter().collect(),
            end,
        }
    }

    /// Returns the start endpoint.
    pub fn start(&self) -> &Expr {
        &self.start
    }

    /// Returns the Chen word, nearest the start first.
    pub fn letters(&self) -> &[Expr] {
        &self.letters
    }

    /// Returns the end endpoint.
    pub fn end(&self) -> &Expr {
        &self.end
    }

    /// Returns the number of Chen letters.
    pub fn weight(&self) -> usize {
        self.letters.len()
    }

    /// Constructs the formal subsequence sum, including both unit splits.
    /// An empty integral yields just `1 ⊗ 1`.
    ///
    /// This enumerates `2^weight` index subsets before collecting equal terms.
    pub fn coproduct(&self) -> GoncharovCoproduct {
        let mut output = GoncharovCoproduct::default();
        self.add_subsequences(&mut output, &BigRational::one(), &mut Vec::new(), 0);
        output
    }

    fn add_subsequences(
        &self,
        output: &mut GoncharovCoproduct,
        coefficient: &BigRational,
        chosen: &mut Vec<usize>,
        begin: usize,
    ) {
        output.add_term(self.term(chosen), coefficient);
        for index in begin..self.weight() {
            chosen.push(index);
            self.add_subsequences(output, coefficient, chosen, index + 1);
            chosen.pop();
        }
    }

    fn term(&self, chosen: &[usize]) -> CoproductTerm {
        let left = (!chosen.is_empty()).then(|| {
            Self::new(
                self.start.clone(),
                chosen.iter().map(|&index| self.letters[index].clone()),
                self.end.clone(),
            )
        });
        let boundaries = chosen
            .iter()
            .map(|&index| (index, &self.letters[index]))
            .chain(once((self.weight(), &self.end)));
        let mut right = Vec::new();
        let (mut begin, mut start) = (0, &self.start);
        for (index, end) in boundaries {
            if begin < index {
                right.push(Self::new(
                    start.clone(),
                    self.letters[begin..index].iter().cloned(),
                    end.clone(),
                ));
            }
            (begin, start) = (index + 1, end);
        }
        right.sort_unstable();
        CoproductTerm { left, right }
    }
}

impl CoproductTerm {
    /// Returns the surviving subsequence integral, or `None` for the unit.
    pub fn left(&self) -> Option<&IteratedIntegral> {
        self.left.as_ref()
    }

    /// Returns the omitted-interval factors in canonical product order.
    /// The empty slice represents the unit.
    pub fn right(&self) -> &[IteratedIntegral] {
        &self.right
    }

    /// Returns the weights of the left integral and the right product.
    pub fn bidegree(&self) -> (usize, usize) {
        (
            self.left().map_or(0, IteratedIntegral::weight),
            self.right.iter().map(IteratedIntegral::weight).sum(),
        )
    }
}

impl GoncharovCoproduct {
    /// Iterates over `(term, coefficient)` in canonical term order.
    pub fn terms(&self) -> impl Iterator<Item = (&CoproductTerm, &BigRational)> {
        self.0.iter()
    }

    /// Retains only terms of the requested left and right weights.
    pub fn project(&self, left_weight: usize, right_weight: usize) -> Self {
        Self(
            self.terms()
                .filter(|(term, _)| term.bidegree() == (left_weight, right_weight))
                .map(|(term, coefficient)| (term.clone(), coefficient.clone()))
                .collect(),
        )
    }

    fn add_term(&mut self, term: CoproductTerm, coefficient: &BigRational) {
        match self.0.entry(term) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient.clone());
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += coefficient;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
        }
    }
}

impl HyperlogWord {
    /// Returns the formal Goncharov coproduct at `argument`.
    pub fn coproduct(&self, argument: &Expr) -> GoncharovCoproduct {
        chen_word(self.letters(), argument).coproduct()
    }
}

impl HyperlogExpr {
    /// Applies the formal coproduct by rational linearity.
    ///
    /// # Errors
    /// Rejects coefficients outside the rational constants.
    pub fn coproduct(&self, argument: &Expr) -> Result<GoncharovCoproduct, CoproductError> {
        let mut output = GoncharovCoproduct::default();
        for (word, coefficient) in self.terms() {
            let scalar = coefficient
                .as_rational()
                .ok_or_else(|| CoproductError::NonconstantCoefficient(coefficient.clone()))?;
            chen_word(word.letters(), argument).add_subsequences(
                &mut output,
                scalar,
                &mut Vec::new(),
                0,
            );
        }
        Ok(output)
    }
}

fn chen_word(letters: &[Expr], argument: &Expr) -> IteratedIntegral {
    IteratedIntegral::new(
        Expr::integer(0),
        letters.iter().rev().cloned(),
        argument.clone(),
    )
}
