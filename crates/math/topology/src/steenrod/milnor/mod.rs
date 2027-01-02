//! The mod-two Milnor basis, dual to monomials in the polynomial algebra on `ξ_i`.

use std::collections::BTreeSet;

use crate::{Result, TopologyError};

use super::adem::{Mod2Adem, toggle};

/// The support of an element of the tensor square in the Milnor basis.
pub type MilnorTensor = BTreeSet<(Vec<usize>, Vec<usize>)>;

/// A sum of Milnor basis elements `Sq(r_1, r_2, …)` over the field of two elements.
///
/// An exponent vector is indexed from `r_1` and omits trailing zeros; its degree
/// is `Σ (2^i - 1) r_i`. The empty vector represents the unit.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Mod2Milnor {
    terms: BTreeSet<Vec<usize>>,
}

impl Mod2Milnor {
    /// Returns the additive identity.
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Returns the multiplicative identity.
    #[must_use]
    pub fn one() -> Self {
        Self {
            terms: BTreeSet::from([Vec::new()]),
        }
    }

    /// Constructs the element dual to the given monomial in `ξ_1, ξ_2, …`.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the weighted degree exceeds `usize`.
    pub fn from_exponents(exponents: &[usize]) -> Result<Self> {
        let exponents = without_trailing_zeros(exponents);
        checked_degree(exponents).ok_or(TopologyError::SizeOverflow)?;
        Ok(Self {
            terms: BTreeSet::from([exponents.to_vec()]),
        })
    }

    /// Lists the Milnor basis in the given cohomological degree.
    #[must_use]
    pub fn basis(degree: usize) -> Vec<Self> {
        let weights: Vec<_> = weights().take_while(|&weight| weight <= degree).collect();
        let mut basis = Vec::new();
        enumerate_basis(degree, &weights, &mut vec![0; weights.len()], &mut basis);
        basis
    }

    /// Iterates over the Milnor exponent vectors whose coefficients are one.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.terms.iter().map(Vec::as_slice)
    }

    /// Adds two elements over the field of two elements.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            terms: self
                .terms
                .symmetric_difference(&rhs.terms)
                .cloned()
                .collect(),
        }
    }

    /// Composes operations by dualizing the coproduct of the polynomial generators.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the input degrees cannot be added.
    pub fn multiply(&self, rhs: &Self) -> Result<Self> {
        self.max_degree()
            .checked_add(rhs.max_degree())
            .ok_or(TopologyError::SizeOverflow)?;
        let mut terms = BTreeSet::new();
        for left in &self.terms {
            for right in &rhs.terms {
                add_product(&mut terms, left, right);
            }
        }
        Ok(Self { terms })
    }

    /// Returns the Cartan coproduct by dualizing multiplication of `ξ` monomials.
    #[must_use]
    pub fn coproduct(&self) -> MilnorTensor {
        let mut result = BTreeSet::new();
        for word in &self.terms {
            split_exponents(word, &mut Vec::new(), &mut Vec::new(), &mut result);
        }
        result
    }

    /// Expands an admissible-square element using `Sq^i = Sq(i)`.
    #[must_use]
    pub fn from_adem(value: &Mod2Adem) -> Self {
        let mut result = Self::zero();
        for word in value.terms() {
            for term in expand_squares(word) {
                toggle(&mut result.terms, term);
            }
        }
        result
    }

    /// Recovers admissible-square coordinates by unitriangular elimination.
    #[must_use]
    pub fn to_adem(&self) -> Mod2Adem {
        // To maximize the exponents in successive leftmost tensor factors of the
        // iterated dual coproduct, place each ξ_j in the first j factors.
        // The resulting admissible word pairs with its Milnor monomial with
        // coefficient one; every other Milnor term of that word has a larger key.
        let mut pending: BTreeSet<_> = self.terms().map(admissible_key).collect();
        let mut terms = BTreeSet::new();
        while let Some(word) = pending.pop_first() {
            for exponents in expand_squares(&word) {
                let key = admissible_key(&exponents);
                debug_assert!(key >= word);
                if key != word {
                    toggle(&mut pending, key);
                }
            }
            terms.insert(word);
        }
        Mod2Adem::from_support(terms)
    }

    fn max_degree(&self) -> usize {
        self.terms()
            .map(|term| {
                checked_degree(term).expect("the weighted degree was checked at construction")
            })
            .max()
            .unwrap_or(0)
    }
}

fn enumerate_basis(
    degree: usize,
    weights: &[usize],
    exponents: &mut [usize],
    basis: &mut Vec<Mod2Milnor>,
) {
    match weights {
        [] => basis.push(Mod2Milnor::one()),
        [_] => {
            exponents[0] = degree;
            basis.push(Mod2Milnor {
                terms: BTreeSet::from([without_trailing_zeros(exponents).to_vec()]),
            });
        }
        [rest @ .., weight] => {
            for count in 0..=degree / weight {
                exponents[rest.len()] = count;
                enumerate_basis(degree - count * weight, rest, exponents, basis);
            }
        }
    }
}

fn weights() -> impl Iterator<Item = usize> {
    std::iter::successors(Some(1_usize), |w| w.checked_mul(2)?.checked_add(1))
}

fn checked_degree(exponents: &[usize]) -> Option<usize> {
    if exponents.len() > usize::BITS as usize {
        return None;
    }
    exponents
        .iter()
        .zip(weights())
        .try_fold(0_usize, |degree, (&exponent, weight)| {
            degree.checked_add(exponent.checked_mul(weight)?)
        })
}

fn without_trailing_zeros(exponents: &[usize]) -> &[usize] {
    let len = exponents
        .iter()
        .rposition(|&power| power != 0)
        .map_or(0, |i| i + 1);
    &exponents[..len]
}

fn split_exponents(
    word: &[usize],
    left: &mut Vec<usize>,
    right: &mut Vec<usize>,
    result: &mut MilnorTensor,
) {
    let Some((&power, tail)) = word.split_first() else {
        // Each split is uniquely determined by the two output exponent vectors.
        result.insert((
            without_trailing_zeros(left).to_vec(),
            without_trailing_zeros(right).to_vec(),
        ));
        return;
    };
    for i in 0..=power {
        left.push(i);
        right.push(power - i);
        split_exponents(tail, left, right, result);
        left.pop();
        right.pop();
    }
}

fn expand_squares(word: &[usize]) -> BTreeSet<Vec<usize>> {
    let mut support = Mod2Milnor::one().terms;
    for &power in word {
        let mut next = BTreeSet::new();
        for term in &support {
            add_product(&mut next, term, &[power]);
        }
        support = next;
    }
    support
}

fn admissible_key(exponents: &[usize]) -> Vec<usize> {
    let mut key = Vec::with_capacity(exponents.len());
    let mut suffix = 0;
    for &exponent in exponents.iter().rev() {
        suffix = exponent + 2 * suffix;
        key.push(suffix);
    }
    key.reverse();
    key
}

fn add_product(result: &mut BTreeSet<Vec<usize>>, left: &[usize], right: &[usize]) {
    // In Δξ_k = Σ ξ_i^(2^j) ⊗ ξ_j (i+j=k), let x_ij count the occurrences of a summand.
    // The row and column budgets are Σ 2^j x_ij = r_i and Σ x_ij = s_j, respectively.
    let cells: Vec<_> = left
        .iter()
        .enumerate()
        .flat_map(|(row, &r)| {
            right.iter().enumerate().filter_map(move |(col, &s)| {
                let weight = 1_usize.checked_shl((col + 1) as u32)?;
                (s != 0 && r >= weight).then_some(Cell { row, col, weight })
            })
        })
        .collect();
    ProductMatrix {
        left: left.to_vec(),
        right: right.to_vec(),
        diagonals: vec![0; left.len() + right.len()],
    }
    .enumerate(&cells, result);
}

#[derive(Clone, Copy)]
struct Cell {
    row: usize,
    col: usize,
    weight: usize,
}

struct ProductMatrix {
    left: Vec<usize>,
    right: Vec<usize>,
    diagonals: Vec<usize>,
}

impl ProductMatrix {
    fn enumerate(&mut self, cells: &[Cell], result: &mut BTreeSet<Vec<usize>>) {
        let Some((&Cell { row, col, weight }, remaining)) = cells.split_first() else {
            self.add_boundary(result);
            return;
        };
        let diagonal = row + col + 1;
        let fixed = self.diagonals[diagonal];
        let max = (self.left[row] / weight).min(self.right[col]);
        for entry in 0..=max {
            // The multinomial on each diagonal is odd exactly when no bits carry.
            if fixed & entry == 0 {
                self.left[row] -= weight * entry;
                self.right[col] -= entry;
                self.diagonals[diagonal] = fixed | entry;
                self.enumerate(remaining, result);
                self.left[row] += weight * entry;
                self.right[col] += entry;
            }
        }
        self.diagonals[diagonal] = fixed;
    }

    fn add_boundary(&self, result: &mut BTreeSet<Vec<usize>>) {
        // The unspent budgets determine x_i0 and x_0j.
        let mut exponents = self.diagonals.clone();
        for residual in [&self.left, &self.right] {
            for (exponent, &entry) in exponents.iter_mut().zip(residual) {
                if *exponent & entry != 0 {
                    return;
                }
                *exponent |= entry;
            }
        }
        exponents.truncate(without_trailing_zeros(&exponents).len());
        toggle(result, exponents);
    }
}

#[cfg(test)]
mod tests;
