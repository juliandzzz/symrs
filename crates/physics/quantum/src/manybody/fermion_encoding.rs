//! Exact fermion-to-Pauli encodings in a finite occupation basis.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::qinfo::stabilizer::{MAX_STABILIZER_QUBITS, Pauli, PauliPhase, PauliString};

use super::second_quant::{LadderKind, SqError, SqExpr, SqLimits, Statistics};

/// A sparse exact Pauli expansion. The rational coefficient multiplies the
/// entire phased string, including its global power of `i`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PauliExpansion {
    qubits: usize,
    terms: BTreeMap<PauliWord, BigRational>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum FermionEncodingError {
    #[error("fermion encoding requires fermionic statistics")]
    BosonicInput,
    #[error("requested {qubits} qubits, maximum is {MAX_STABILIZER_QUBITS}")]
    QubitLimit { qubits: usize },
    #[error("fermion encoding requires raw words with no tensor or delta factors")]
    NotRawWord,
    #[error("fermion encoding requires concrete orbital IDs")]
    AbstractOrbital,
    #[error("orbital {orbital} is outside the {qubits}-qubit register")]
    OrbitalOutOfRange { orbital: u64, qubits: usize },
    #[error(transparent)]
    Resource(#[from] SqError),
}

/// Maps rational sums of raw, concrete fermion words to occupation qubits.
/// Orbital `j` corresponds to bit `j`, and its sign string covers bits `< j`.
///
/// # Errors
/// Rejects words with abstract or out-of-register indices, reference-normal
/// colons or indexed factors, and inputs exceeding the register or work limits.
pub fn jordan_wigner(
    expr: &SqExpr,
    qubits: usize,
    limits: SqLimits,
) -> Result<PauliExpansion, FermionEncodingError> {
    encode(expr, qubits, limits, |orbital, _| {
        let bit = 1 << orbital;
        (bit, bit - 1, bit)
    })
}

/// Maps the same fermion words as [`jordan_wigner`] to Fenwick parity qubits.
/// Bit `j` stores the occupation parity on `[j + 1 - lowbit(j + 1), j]`.
/// The definition also applies to registers that are not powers of two.
///
/// # Errors
/// Returns the same input and resource errors as [`jordan_wigner`].
pub fn bravyi_kitaev(
    expr: &SqExpr,
    qubits: usize,
    limits: SqLimits,
) -> Result<PauliExpansion, FermionEncodingError> {
    encode(expr, qubits, limits, fenwick_masks)
}

impl PauliExpansion {
    pub fn qubit_count(&self) -> usize {
        self.qubits
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (PauliString, &BigRational)> {
        self.terms
            .iter()
            .map(|(word, coefficient)| (word.as_pauli(self.qubits), coefficient))
    }
}

fn encode(
    expr: &SqExpr,
    qubits: usize,
    limits: SqLimits,
    masks: impl Fn(usize, usize) -> (u64, u64, u64),
) -> Result<PauliExpansion, FermionEncodingError> {
    if expr.statistics() != Statistics::Fermionic {
        return Err(FermionEncodingError::BosonicInput);
    }
    if qubits > MAX_STABILIZER_QUBITS {
        return Err(FermionEncodingError::QubitLimit { qubits });
    }
    let mut budget = limits.budget();
    let mut result = BTreeMap::new();
    for (term, coefficient) in expr.terms() {
        budget.check_term(term)?;
        if !term.tensors().is_empty()
            || !term.deltas().is_empty()
            || term.blocks().iter().any(|b| b.reference().is_some())
        {
            return Err(FermionEncodingError::NotRawWord);
        }
        let ladders = term
            .blocks()
            .iter()
            .flat_map(|b| b.word())
            .map(|op| {
                let orbital = op
                    .index()
                    .concrete_orbital()
                    .ok_or(FermionEncodingError::AbstractOrbital)?;
                if orbital >= qubits as u64 {
                    return Err(FermionEncodingError::OrbitalOutOfRange { orbital, qubits });
                }
                let (x, prefix, occupation) = masks(orbital as usize, qubits);
                Ok((x, prefix, occupation, op.kind() == LadderKind::Annihilate))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let half_factors = BigInt::from(2).pow(ladders.len() as u32);
        let mut partial = BTreeMap::from([(PauliWord { x: 0, z: 0 }, coefficient / half_factors)]);
        for (x, prefix, occupation, annihilates) in ladders {
            let mut next = BTreeMap::new();
            for (word, coeff) in partial {
                budget.step()?;
                let negative = (word.z & x).count_ones() % 2 == 1;
                let coeff = if negative { -coeff } else { coeff };
                let x = word.x ^ x;
                let z = word.z ^ prefix;
                *next
                    .entry(PauliWord { x, z })
                    .or_insert_with(BigRational::zero) += &coeff;
                let other = PauliWord {
                    x,
                    z: z ^ occupation,
                };
                *next.entry(other).or_insert_with(BigRational::zero) +=
                    if annihilates { -coeff } else { coeff };
            }
            next.retain(|_, coefficient| !coefficient.is_zero());
            partial = next;
        }
        for (word, coeff) in partial {
            *result.entry(word).or_insert_with(BigRational::zero) += coeff;
        }
    }
    result.retain(|_, coefficient| !coefficient.is_zero());
    Ok(PauliExpansion {
        qubits,
        terms: result,
    })
}

fn fenwick_masks(orbital: usize, qubits: usize) -> (u64, u64, u64) {
    let mut flips = 0;
    let mut node = orbital + 1;
    while node <= qubits {
        flips |= 1 << (node - 1);
        node += node.isolate_lowest_one();
    }
    let parity = prefix_parity(orbital);
    (flips, parity, parity ^ prefix_parity(orbital + 1))
}

fn prefix_parity(mut end: usize) -> u64 {
    let mut mask = 0;
    while end != 0 {
        mask |= 1 << (end - 1);
        end &= end - 1;
    }
    mask
}

/// Ordered X(x)Z(z) basis: moving Z through X costs a sign, so coefficients
/// stay rational; on their overlap each XZ contributes −iY on export.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PauliWord {
    x: u64,
    z: u64,
}

impl PauliWord {
    fn as_pauli(self, qubits: usize) -> PauliString {
        let mut letters = [Pauli::I; MAX_STABILIZER_QUBITS];
        for (q, letter) in letters[..qubits].iter_mut().enumerate() {
            *letter = match ((self.x >> q) & 1, (self.z >> q) & 1) {
                (0, 0) => Pauli::I,
                (1, 0) => Pauli::X,
                (0, 1) => Pauli::Z,
                _ => Pauli::Y,
            };
        }
        let phase = [
            PauliPhase::PlusOne,
            PauliPhase::MinusI,
            PauliPhase::MinusOne,
            PauliPhase::PlusI,
        ][((self.x & self.z).count_ones() % 4) as usize];
        PauliString::new(&letters[..qubits], phase).expect("validated encoding width")
    }
}

#[cfg(test)]
#[path = "fermion_encoding_tests.rs"]
mod tests;
