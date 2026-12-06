//! The odd-primary Steenrod algebra in the admissible Bockstein/reduced-power basis.

use std::collections::{BTreeMap, btree_map::Entry};

use crate::field::Zp64;
use crate::{Result, TopologyError};

/// A generator of the Steenrod algebra at an odd prime.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OddOperation {
    /// The reduced power `P^a`, of degree `2*a*(p-1)`. `P^0` is the unit.
    P(usize),
    /// The Bockstein `β`, of degree one and square zero.
    Beta,
}

use OddOperation::{Beta, P};

/// The support and nonzero coefficients of an admissible-basis tensor.
pub type OddAdemTensor = BTreeMap<(Vec<OddOperation>, Vec<OddOperation>), u64>;

/// A sum of admissible words in `β` and `P^a` over an odd prime field.
///
/// Admissible words contain no `P^0` or `ββ`. Consecutive powers `P^a` and `P^b`
/// satisfy `a >= p*b + ε`, where `ε` is one when a `β` lies between them and
/// zero otherwise. The empty word represents the unit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OddAdem {
    field: Zp64,
    terms: Support,
}

impl OddAdem {
    /// Returns zero at the specified prime.
    ///
    /// # Errors
    /// Returns [`TopologyError::ExpectedOddPrime`] if `prime` is not an odd prime.
    pub fn zero(prime: u64) -> Result<Self> {
        Ok(Self {
            field: odd_field(prime)?,
            terms: BTreeMap::new(),
        })
    }

    /// Returns the multiplicative identity at the specified prime.
    ///
    /// # Errors
    /// Returns [`TopologyError::ExpectedOddPrime`] if `prime` is not an odd prime.
    pub fn one(prime: u64) -> Result<Self> {
        Self::from_word(prime, &[])
    }

    /// Reduces a word of generators at the specified prime to the admissible basis.
    ///
    /// # Errors
    /// Returns [`TopologyError::ExpectedOddPrime`] if `prime` is not an odd prime,
    /// or [`TopologyError::SizeOverflow`] if the word degree exceeds `usize`.
    pub fn from_word(prime: u64, word: &[OddOperation]) -> Result<Self> {
        let field = odd_field(prime)?;
        checked_degree(field, word).ok_or(TopologyError::SizeOverflow)?;
        let word = word.iter().copied().filter(|&op| op != P(0)).collect();
        let mut terms = BTreeMap::new();
        reduce(field, word, 1, &mut terms);
        Ok(Self { field, terms })
    }

    /// Returns the odd prime characteristic.
    #[must_use]
    pub const fn prime(&self) -> u64 {
        self.field.characteristic()
    }

    /// Iterates over admissible words and their nonzero coefficients in `[1, p)`.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[OddOperation], u64)> {
        self.terms
            .iter()
            .map(|(word, &coeff)| (word.as_slice(), coeff))
    }

    /// Adds two elements with the same characteristic.
    ///
    /// # Errors
    /// Returns [`TopologyError::IncompatibleCoefficients`] for different primes.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.check_same_field(rhs)?;
        let mut result = self.clone();
        for (word, coeff) in rhs.terms() {
            add_term(self.field, &mut result.terms, word.to_vec(), coeff);
        }
        Ok(result)
    }

    /// Composes operations of the same characteristic, with `rhs` acting first.
    ///
    /// # Errors
    /// Returns [`TopologyError::IncompatibleCoefficients`] for different primes,
    /// or [`TopologyError::SizeOverflow`] if the input degrees cannot be added.
    pub fn multiply(&self, rhs: &Self) -> Result<Self> {
        self.check_same_field(rhs)?;
        self.max_degree()
            .checked_add(rhs.max_degree())
            .ok_or(TopologyError::SizeOverflow)?;
        let mut terms = BTreeMap::new();
        for (left, a) in self.terms() {
            for (right, b) in rhs.terms() {
                reduce(
                    self.field,
                    [left, right].concat(),
                    self.field.mul(a, b),
                    &mut terms,
                );
            }
        }
        Ok(Self {
            field: self.field,
            terms,
        })
    }

    /// Returns the Cartan coproduct in the graded tensor product.
    ///
    /// The Bockstein is primitive, and `Δ(P^n) = Σ P^i ⊗ P^(n-i)`. Products
    /// introduce the Koszul sign when two odd-degree factors cross.
    #[must_use]
    pub fn coproduct(&self) -> OddAdemTensor {
        let mut result = BTreeMap::new();
        for (word, coeff) in self.terms() {
            for (tensor, scalar) in cartan_word(self.field, word) {
                add_term(
                    self.field,
                    &mut result,
                    tensor,
                    self.field.mul(coeff, scalar),
                );
            }
        }
        result
    }

    fn check_same_field(&self, rhs: &Self) -> Result<()> {
        if self.field == rhs.field {
            Ok(())
        } else {
            Err(TopologyError::IncompatibleCoefficients)
        }
    }

    fn max_degree(&self) -> usize {
        self.terms()
            .map(|(word, _)| {
                checked_degree(self.field, word)
                    .expect("the word degree was checked at construction")
            })
            .max()
            .unwrap_or(0)
    }
}

fn odd_field(prime: u64) -> Result<Zp64> {
    Zp64::new(prime)
        .filter(|field| field.characteristic() != 2)
        .ok_or(TopologyError::ExpectedOddPrime(prime))
}

fn checked_degree(field: Zp64, word: &[OddOperation]) -> Option<usize> {
    word.iter().try_fold(0_usize, |degree, op| {
        let increment = match *op {
            Beta => 1,
            P(0) => 0,
            P(power) => usize::try_from(field.characteristic() - 1)
                .ok()?
                .checked_mul(power)?
                .checked_mul(2)?,
        };
        degree.checked_add(increment)
    })
}

type Support = BTreeMap<Vec<OddOperation>, u64>;

fn reduce(field: Zp64, word: Vec<OddOperation>, scale: u64, result: &mut Support) {
    let p = u128::from(field.characteristic());
    let mut pending = BTreeMap::from([(word, scale)]);
    while let Some((word, coeff)) = pending.pop_first() {
        let Some((i, relation)) = (0..word.len()).find_map(|i| {
            let relation = match word[i..] {
                [Beta, Beta, ..] => Relation::BetaSquared,
                [P(a), P(b), ..] if (a as u128) < p * b as u128 => Relation::Powers(a, b),
                [P(a), Beta, P(b), ..] if (a as u128) <= p * b as u128 => Relation::Mixed(a, b),
                _ => return None,
            };
            Some((i, relation))
        }) else {
            add_term(field, result, word, coeff);
            continue;
        };
        let (a, b, mixed, end) = match relation {
            Relation::BetaSquared => continue,
            Relation::Powers(a, b) => (a, b, false, i + 2),
            Relation::Mixed(a, b) => (a, b, true, i + 3),
        };
        for (replacement, scalar) in adem_terms(field, a, b, mixed) {
            let rewrite = [&word[..i], &replacement, &word[end..]].concat();
            // `Beta` sorts after powers; these rewrites are strictly lex-increasing.
            debug_assert!(rewrite > word);
            add_term(field, &mut pending, rewrite, field.mul(coeff, scalar));
        }
    }
}

enum Relation {
    BetaSquared,
    Powers(usize, usize),
    Mixed(usize, usize),
}

fn adem_terms(field: Zp64, a: usize, b: usize, mixed: bool) -> Support {
    let p = u128::from(field.characteristic());
    let mut result = BTreeMap::new();
    for j in 0..=(a as u128 / p) as usize {
        let n = (p - 1) * (b - j) as u128;
        let k = a as u128 - p * j as u128;
        let common = P(a + b - j);
        let tail = P(j);
        let sign = (a ^ j) & 1 != 0;
        if mixed {
            add_adem_term(field, &mut result, &[Beta, common, tail], sign, n, k);
            if k != 0 {
                add_adem_term(
                    field,
                    &mut result,
                    &[common, Beta, tail],
                    !sign,
                    n - 1,
                    k - 1,
                );
            }
        } else {
            add_adem_term(field, &mut result, &[common, tail], sign, n - 1, k);
        }
    }
    result
}

fn add_adem_term(
    field: Zp64,
    result: &mut Support,
    word: &[OddOperation],
    sign: bool,
    n: u128,
    k: u128,
) {
    let coeff = binomial(field, n, k);
    if coeff != 0 {
        let coeff = if sign { field.neg(coeff) } else { coeff };
        let word = word.iter().copied().filter(|&op| op != P(0)).collect();
        add_term(field, result, word, coeff);
    }
}

fn binomial(field: Zp64, mut n: u128, mut k: u128) -> u64 {
    let p = u128::from(field.characteristic());
    let mut result = 1;
    // Lucas digit products avoid computing (or storing) the integer binomial.
    while k != 0 {
        let (n_digit, k_digit) = ((n % p) as u64, (k % p) as u64);
        if k_digit > n_digit {
            return 0;
        }
        let mut numerator = 1;
        let mut denominator = 1;
        for i in 1..=k_digit.min(n_digit - k_digit) {
            numerator = field.mul(numerator, n_digit - i + 1);
            denominator = field.mul(denominator, i);
        }
        let digit = field
            .div(numerator, denominator)
            .expect("a factorial below p is invertible");
        result = field.mul(result, digit);
        n /= p;
        k /= p;
    }
    result
}

fn cartan_word(field: Zp64, word: &[OddOperation]) -> OddAdemTensor {
    let mut prefix = BTreeMap::from([((Vec::new(), Vec::new()), 1)]);
    for &op in word {
        let mut next = BTreeMap::new();
        for ((left, right), coeff) in prefix {
            let right_is_odd =
                right.iter().filter(|&&generator| generator == Beta).count() % 2 != 0;
            for (a, b) in cartan_generator(op) {
                let sign = a == Some(Beta) && right_is_odd;
                let coeff = if sign { field.neg(coeff) } else { coeff };
                let lhs = append_generator(field, &left, a);
                let rhs = append_generator(field, &right, b);
                for (u, a) in lhs {
                    for (v, &b) in &rhs {
                        add_term(
                            field,
                            &mut next,
                            (u.clone(), v.clone()),
                            field.mul(coeff, field.mul(a, b)),
                        );
                    }
                }
            }
        }
        prefix = next;
    }
    prefix
}

fn cartan_generator(
    op: OddOperation,
) -> impl Iterator<Item = (Option<OddOperation>, Option<OddOperation>)> {
    let limit = match op {
        Beta => 1,
        P(power) => power,
    };
    (0..=limit).map(move |i| match op {
        Beta if i == 0 => (None, Some(Beta)),
        Beta => (Some(Beta), None),
        P(n) => ((i != 0).then_some(P(i)), (i != n).then_some(P(n - i))),
    })
}

fn append_generator(field: Zp64, word: &[OddOperation], op: Option<OddOperation>) -> Support {
    let mut terms = BTreeMap::new();
    reduce(field, [word, op.as_slice()].concat(), 1, &mut terms);
    terms
}

fn add_term<T: Ord>(field: Zp64, terms: &mut BTreeMap<T, u64>, key: T, coeff: u64) {
    match terms.entry(key) {
        Entry::Vacant(entry) => {
            entry.insert(coeff);
        }
        Entry::Occupied(mut entry) => {
            let sum = field.add(*entry.get(), coeff);
            if sum == 0 {
                entry.remove();
            } else {
                *entry.get_mut() = sum;
            }
        }
    }
}

#[cfg(test)]
mod tests;
