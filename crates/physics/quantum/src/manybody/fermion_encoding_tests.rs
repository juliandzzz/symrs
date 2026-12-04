use super::*;
use crate::manybody::second_quant::{Index, Ladder, OperatorBlock, OrbitalSpace, SqTerm, Vacuum};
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
                        let expected = operator([(i64::from(p == q && p_kind != q_kind), vec![])]);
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
    let hop = [(0, 2), (2, 0), (1, 3), (3, 1)].map(|(p, q)| (-1, vec![ladder(p, C), ladder(q, A)]));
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
