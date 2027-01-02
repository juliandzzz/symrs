use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

pub(super) use super::super::partitions::partition_shapes as shapes;
use super::expansion::{Expansion, add_term};
use super::{SymmetricError, jacobi_trudi};

/// The five classical bases of the ring of symmetric functions over the rationals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymmetricBasis {
    /// Monomial symmetric functions m_λ.
    Monomial,
    /// Products p_λ of power sums.
    PowerSum,
    /// Products e_λ of elementary symmetric functions.
    Elementary,
    /// Products h_λ of complete homogeneous symmetric functions.
    Complete,
    /// Schur functions s_λ.
    Schur,
}

pub(super) fn convert(
    terms: &Expansion,
    source: SymmetricBasis,
    target: SymmetricBasis,
) -> Result<Expansion, SymmetricError> {
    use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};

    crate::check_cancelled()?;
    if source == target || terms.is_empty() {
        return Ok(terms.clone());
    }
    let schur = match source {
        Schur => return from_schur(terms, target),
        Monomial => change_monomials(terms, true)?,
        PowerSum => expand_characters(terms, false)?,
        Complete | Elementary => expand_complete(terms, source == Elementary)?,
    };
    if target == Schur {
        return Ok(schur);
    }
    from_schur(&schur, target)
}

fn from_schur(terms: &Expansion, target: SymmetricBasis) -> Result<Expansion, SymmetricError> {
    use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};
    match target {
        Schur => Ok(terms.clone()),
        Monomial => change_monomials(terms, false),
        PowerSum => expand_characters(terms, true),
        Complete | Elementary => jacobi_trudi::expand(terms, target == Elementary),
    }
}

pub(super) fn degree(terms: &Expansion) -> usize {
    terms.keys().map(|shape| weight(shape)).max().unwrap_or(0)
}

pub(super) fn weight(shape: &[usize]) -> usize {
    shape.iter().sum()
}

pub(super) fn conjugate(shape: &[usize]) -> Result<Vec<usize>, SymmetricError> {
    let mut height = shape.len();
    let width = shape.first().copied().unwrap_or(0);
    let mut result = Vec::new();
    result
        .try_reserve_exact(width)
        .map_err(|_| SymmetricError::SizeOverflow)?;
    for column in 1..=width {
        crate::check_cancelled()?;
        while shape[height - 1] < column {
            height -= 1;
        }
        result.push(height);
    }
    Ok(result)
}

pub(super) fn centralizer_order(shape: &[usize]) -> BigInt {
    shape
        .chunk_by(|a, b| a == b)
        .fold(BigInt::one(), |mut order, run| {
            for multiplicity in 1..=run.len() {
                order *= multiplicity * run[0];
            }
            order
        })
}

fn expand_complete(terms: &Expansion, elementary: bool) -> Result<Expansion, SymmetricError> {
    let mut schur = Expansion::new();
    for (content, coefficient) in terms {
        for (shape, count) in pieri(content)? {
            let index = if elementary {
                conjugate(&shape)?
            } else {
                shape
            };
            add_term(&mut schur, index, coefficient * count);
        }
    }
    Ok(schur)
}

// Pieri: each lower row may grow up to the old end of the row above.
// Enumerate just these interlacing shapes, assigning the unused boxes to row one.
fn pieri(content: &[usize]) -> Result<BTreeMap<Vec<usize>, BigInt>, crate::Cancelled> {
    let mut terms = BTreeMap::from([(Vec::new(), BigInt::one())]);
    for &part in content {
        let mut next = BTreeMap::<Vec<usize>, BigInt>::new();
        for (mut base, count) in terms {
            base.push(0);
            let mut shape = base.clone();
            let mut remaining = part;
            loop {
                crate::check_cancelled()?;
                shape[0] = base[0] + remaining;
                let len = shape.len() - usize::from(shape.last() == Some(&0));
                *next.entry(shape[..len].to_vec()).or_default() += &count;
                let mut row = 1;
                while row < shape.len() && (remaining == 0 || shape[row] == base[row - 1]) {
                    remaining += shape[row] - base[row];
                    shape[row] = base[row];
                    row += 1;
                }
                if row == shape.len() {
                    break;
                }
                remaining -= 1;
                shape[row] += 1;
            }
        }
        terms = next;
    }
    Ok(terms)
}

// The h-to-Schur columns are the Kostka rows for Schur-to-monomial
// conversion by Hall duality. In descending order inversion is unitriangular.
fn change_monomials(terms: &Expansion, invert: bool) -> Result<Expansion, SymmetricError> {
    let degrees: BTreeSet<_> = terms.keys().map(|shape| weight(shape)).collect();
    let mut result = Expansion::new();
    for degree in degrees {
        for index in shapes(degree) {
            crate::check_cancelled()?;
            let source = if invert { &result } else { terms };
            let sum: BigRational = pieri(&index)?
                .into_iter()
                .filter_map(|(shape, count)| source.get(&shape).map(|value| value * count))
                .sum();
            let value = if invert {
                terms.get(&index).cloned().unwrap_or_default() - sum
            } else {
                sum
            };
            add_term(&mut result, index, value);
        }
    }
    Ok(result)
}

fn expand_characters(terms: &Expansion, to_power: bool) -> Result<Expansion, SymmetricError> {
    let mut result = Expansion::new();
    for (index, coefficient) in terms {
        for output in shapes(weight(index)) {
            crate::check_cancelled()?;
            let (shape, cycle_type) = if to_power {
                (index, &output)
            } else {
                (&output, index)
            };
            let character = character(shape, cycle_type)?;
            if !character.is_zero() {
                let mut scalar = coefficient * character;
                if to_power {
                    scalar /= centralizer_order(cycle_type);
                }
                add_term(&mut result, output, scalar);
            }
        }
    }
    Ok(result)
}

// Murnaghan–Nakayama: moving a bead across k occupied positions contributes
// sign (-1)^k. Sorted beta numbers do not impose a machine-word degree bound.
fn character(shape: &[usize], cycle_type: &[usize]) -> Result<BigInt, crate::Cancelled> {
    let initial: Vec<_> = shape
        .iter()
        .rev()
        .enumerate()
        .map(|(i, part)| part + i)
        .collect();
    let mut states = BTreeMap::from([(initial, BigInt::one())]);
    for &length in cycle_type {
        let mut next = BTreeMap::<Vec<usize>, BigInt>::new();
        for (beads, count) in states {
            for (i, start) in beads.iter().enumerate() {
                crate::check_cancelled()?;
                let Some(end) = start.checked_sub(length) else {
                    continue;
                };
                let Err(j) = beads[..i].binary_search(&end) else {
                    continue;
                };
                let mut moved = beads.clone();
                moved.copy_within(j..i, j + 1);
                moved[j] = end;
                let value = next.entry(moved).or_default();
                if (i - j).is_multiple_of(2) {
                    *value += &count;
                } else {
                    *value -= &count;
                }
            }
        }
        states = next;
    }
    Ok(states.into_values().sum())
}
