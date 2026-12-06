//! Exact fermion-to-Pauli encodings in a finite occupation basis.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::qinfo::stabilizer::{MAX_STABILIZER_QUBITS, Pauli, PauliPhase, PauliString};

use super::second_quant::{IndexLabel, LadderKind, SqError, SqExpr, SqLimits, Statistics};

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
                let IndexLabel::Concrete(orbital) = *op.index().label() else {
                    return Err(FermionEncodingError::AbstractOrbital);
                };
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
mod tests {
    use super::*;
    use crate::manybody::second_quant::{
        Index, Ladder, OperatorBlock, OrbitalSpace, SqTerm, Vacuum,
    };
    use symrs::SymbolicExprMatrix;
    use symrs_core::Expr;

    const LIMITS: SqLimits = SqLimits::new(32, 10_000);

    #[test]
    fn encodings_obey_the_canonical_anticommutation_relations() {
        for map in [jordan_wigner, bravyi_kitaev] {
            for p in 0..5 {
                for q in 0..5 {
                    for p_kind in [LadderKind::Create, LadderKind::Annihilate] {
                        for q_kind in [LadderKind::Create, LadderKind::Annihilate] {
                            let a = ladder(p, p_kind);
                            let b = ladder(q, q_kind);
                            let anti = operator([(1, vec![a.clone(), b.clone()]), (1, vec![b, a])]);
                            let expected =
                                operator([(i64::from(p == q && p_kind != q_kind), vec![])]);
                            assert_eq!(map(&anti, 5, LIMITS), map(&expected, 5, LIMITS));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn encoded_ladders_act_correctly_on_every_five_mode_occupation() {
        for (map, basis) in [
            (jordan_wigner as Encoder, (|n| n) as fn(usize) -> usize),
            (bravyi_kitaev, fenwick_basis),
        ] {
            for orbital in 0..5 {
                for kind in [LadderKind::Create, LadderKind::Annihilate] {
                    let a = operator([(1, vec![ladder(orbital, kind)])]);
                    let matrix = exact_matrix(&map(&a, 5, LIMITS).unwrap());
                    let bit = 1 << orbital;
                    for occupation in 0usize..32 {
                        let allowed = (occupation & bit == 0) == (kind == LadderKind::Create);
                        let sign = if (occupation & (bit - 1)).count_ones() % 2 == 0 {
                            1
                        } else {
                            -1
                        };
                        for other in 0..32 {
                            let expected = if allowed && other == (occupation ^ bit) {
                                sign
                            } else {
                                0
                            };
                            assert_eq!(
                                matrix.entry(basis(other), basis(occupation)).unwrap(),
                                Expr::integer(expected)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_site_hubbard_has_the_exact_spectrum_in_both_bases() {
        use LadderKind::{Annihilate as A, Create as C};
        let hop =
            [(0, 2), (2, 0), (1, 3), (3, 1)].map(|(p, q)| (-1, vec![ladder(p, C), ladder(q, A)]));
        let interaction = [(0, 1), (2, 3)].map(|(p, q)| {
            (
                3,
                vec![ladder(p, C), ladder(p, A), ladder(q, C), ladder(q, A)],
            )
        });
        let h = operator(hop.into_iter().chain(interaction));
        // t=1, U=3: (U ± √(U² + 16 t²))/2 = −1, 4 in the half-filled singlet block.
        let levels: [&[i64]; 5] = [
            &[0],
            &[-1, -1, 1, 1],
            &[-1, 0, 0, 0, 3, 4],
            &[2, 2, 4, 4],
            &[6],
        ];
        for (map, basis) in [
            (jordan_wigner as Encoder, (|n| n) as fn(usize) -> usize),
            (bravyi_kitaev, fenwick_basis),
        ] {
            let full = exact_matrix(&map(&h, 4, LIMITS).unwrap());
            for (particles, expected) in levels.iter().enumerate() {
                let sector: Vec<_> = (0usize..16)
                    .filter(|n| n.count_ones() as usize == particles)
                    .map(basis)
                    .collect();
                for &column in &sector {
                    for row in (0..16).filter(|r| !sector.contains(r)) {
                        assert!(full.entry(row, column).unwrap().is_zero());
                    }
                }
                let block = SymbolicExprMatrix::from_rows(
                    sector
                        .iter()
                        .map(|&r| sector.iter().map(|&c| full.entry(r, c).unwrap()).collect())
                        .collect(),
                )
                .unwrap();
                let mut power = block.clone();
                // The first d trace moments determine the characteristic polynomial in dimension d.
                for k in 1..=expected.len() {
                    assert_eq!(
                        power.trace().unwrap(),
                        Expr::integer(expected.iter().map(|x| x.pow(k as u32)).sum::<i64>())
                    );
                    power = power.mul(&block).unwrap();
                }
            }
        }
    }

    #[test]
    fn encoding_checks_input_and_handles_the_last_register_bit() {
        let h = operator([(1, vec![ladder(63, LadderKind::Create)])]);
        for map in [jordan_wigner, bravyi_kitaev] {
            let encoded = map(&h, 64, LIMITS).unwrap();
            assert_eq!(encoded.qubit_count(), 64);
            assert_eq!(encoded.terms().len(), 2);
            assert_eq!(
                map(&h, 63, LIMITS),
                Err(FermionEncodingError::OrbitalOutOfRange {
                    orbital: 63,
                    qubits: 63
                })
            );
            assert_eq!(
                map(&h, 65, LIMITS),
                Err(FermionEncodingError::QubitLimit { qubits: 65 })
            );
            assert_eq!(
                map(&h, 64, SqLimits::new(32, 1)),
                Err(FermionEncodingError::Resource(SqError::StepLimit))
            );
            let abstract_word = operator([(
                1,
                vec![Ladder::create(Index::free(OrbitalSpace::General, "p"))],
            )]);
            assert_eq!(
                map(&abstract_word, 64, LIMITS),
                Err(FermionEncodingError::AbstractOrbital)
            );
            let colon = SqTerm::new(
                [],
                [],
                [OperatorBlock::normal(
                    Vacuum::True,
                    [ladder(0, LadderKind::Create)],
                )],
            );
            let expr = SqExpr::from_terms(
                Statistics::Fermionic,
                [(colon, BigRational::from_integer(1.into()))],
            );
            assert_eq!(
                map(&expr, 64, LIMITS),
                Err(FermionEncodingError::NotRawWord)
            );
            assert_eq!(
                map(&SqExpr::zero(Statistics::Bosonic), 64, LIMITS),
                Err(FermionEncodingError::BosonicInput)
            );
        }
    }

    type Encoder = fn(&SqExpr, usize, SqLimits) -> Result<PauliExpansion, FermionEncodingError>;

    fn ladder(orbital: u64, kind: LadderKind) -> Ladder {
        let index = Index::concrete(OrbitalSpace::General, orbital);
        match kind {
            LadderKind::Create => Ladder::create(index),
            LadderKind::Annihilate => Ladder::annihilate(index),
        }
    }

    fn operator(terms: impl IntoIterator<Item = (i64, Vec<Ladder>)>) -> SqExpr {
        SqExpr::from_terms(
            Statistics::Fermionic,
            terms.into_iter().map(|(coeff, word)| {
                (
                    SqTerm::new([], [], [OperatorBlock::raw(word)]),
                    BigRational::from_integer(coeff.into()),
                )
            }),
        )
    }

    fn fenwick_basis(occupation: usize) -> usize {
        (0..5)
            .map(|j| {
                let start = (j + 1) & j;
                let parity = (start..=j).map(|p| (occupation >> p) & 1).sum::<usize>() % 2;
                parity << j
            })
            .sum()
    }

    fn exact_matrix(expansion: &PauliExpansion) -> SymbolicExprMatrix {
        let dim = 1 << expansion.qubit_count();
        let mut real = vec![vec![BigRational::zero(); dim]; dim];
        let mut imag = real.clone();
        for (pauli, coefficient) in expansion.terms() {
            for input in 0..dim {
                let mut row = input;
                let mut phase = pauli.phase() as usize;
                for (q, letter) in pauli.letters().enumerate() {
                    let bit = 1 << q;
                    let occupied = (input & bit != 0) as usize;
                    match letter {
                        Pauli::I => {}
                        Pauli::X => row ^= bit,
                        Pauli::Y => {
                            row ^= bit;
                            phase += 1 + 2 * occupied;
                        }
                        Pauli::Z => phase += 2 * occupied,
                    }
                }
                let target = if phase.is_multiple_of(2) {
                    &mut real
                } else {
                    &mut imag
                };
                if phase % 4 < 2 {
                    target[row][input] += coefficient;
                } else {
                    target[row][input] -= coefficient;
                }
            }
        }
        assert!(imag.iter().flatten().all(BigRational::is_zero));
        SymbolicExprMatrix::from_rows(
            real.into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|value| Expr::from_rational(value).unwrap())
                        .collect()
                })
                .collect(),
        )
        .unwrap()
    }
}
