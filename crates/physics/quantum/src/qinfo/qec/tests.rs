use super::*;
use PauliPhase::{MinusI, MinusOne, PlusOne};

#[test]
fn five_qubit_code_has_distance_three_and_canonical_logical_pairs() {
    let generators = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"].map(positive);
    let code = StabilizerCode::from_stabilizers(5, &generators).unwrap();
    assert_parameters(&code, (5, 1, Some(3)));
    let changed_basis = [
        generators[2],
        generators[0].multiply(&generators[1]).unwrap(),
        generators[1],
        generators[3],
    ];
    let equivalent = StabilizerCode::from_stabilizers(5, &changed_basis).unwrap();
    assert_eq!(equivalent.logical_pairs(), code.logical_pairs());
}

#[test]
fn steane_css_code_has_distance_three_and_pure_logical_pairs() {
    let checks: &[&[u8]] = &[
        &[0, 0, 0, 1, 1, 1, 1],
        &[0, 1, 1, 0, 0, 1, 1],
        &[1, 0, 1, 0, 1, 0, 1],
    ];
    let code = StabilizerCode::from_css(7, checks, checks).unwrap();
    assert_parameters(&code, (7, 1, Some(3)));
    assert_pure_css_pairs(&code);
}

#[test]
fn shor_code_ignores_weight_two_stabilizers_in_the_distance() {
    let x_checks: &[&[u8]] = &[&[1, 1, 1, 1, 1, 1, 0, 0, 0], &[0, 0, 0, 1, 1, 1, 1, 1, 1]];
    let z_checks: &[&[u8]] = &[
        &[1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[0, 1, 1, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 1, 1, 0, 0, 0, 0],
        &[0, 0, 0, 0, 1, 1, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 1, 1, 0],
        &[0, 0, 0, 0, 0, 0, 0, 1, 1],
    ];
    let code = StabilizerCode::from_css(9, x_checks, z_checks).unwrap();
    assert_parameters(&code, (9, 1, Some(3)));
    assert_pure_css_pairs(&code);
}

#[test]
fn redundant_css_rows_do_not_reduce_the_number_of_logical_pairs() {
    let check = [1, 1, 1, 1];
    let code = StabilizerCode::from_css(4, &[&check, &[0; 4], &check], &[&check, &check]).unwrap();
    assert_parameters(&code, (4, 2, Some(2)));
    assert_pure_css_pairs(&code);
}

#[test]
fn signed_dependence_tracks_the_exact_pauli_product() {
    let minus_xx = pauli("XX", MinusOne);
    let zz = positive("ZZ");
    let yy = positive("YY");
    let code =
        StabilizerCode::from_stabilizers(2, &[minus_xx, zz, yy, minus_xx, positive("II")]).unwrap();
    assert_parameters(&code, (2, 0, None));
    assert_eq!(code.stabilizers(), &[minus_xx, zz]);
    assert_eq!(minus_xx.multiply(&zz).unwrap(), yy);
    assert!(matches!(
        StabilizerCode::from_stabilizers(2, &[minus_xx, zz, pauli("YY", MinusOne)]),
        Err(QecError::NegativeIdentity { generator: 2 })
    ));
    assert!(matches!(
        StabilizerCode::from_stabilizers(2, &[pauli("II", MinusOne)]),
        Err(QecError::NegativeIdentity { generator: 0 })
    ));
}

#[test]
fn invalid_pauli_generators_are_rejected() {
    assert!(matches!(
        StabilizerCode::from_stabilizers(2, &[positive("X")]),
        Err(QecError::GeneratorWidth {
            generator: 0,
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        StabilizerCode::from_stabilizers(1, &[pauli("Y", MinusI)]),
        Err(QecError::NonHermitianGenerator { generator: 0 })
    ));
    assert!(matches!(
        StabilizerCode::from_stabilizers(2, &[positive("XX"), positive("ZI")]),
        Err(QecError::AnticommutingGenerator { generator: 1 })
    ));
}

#[test]
fn invalid_css_matrices_are_rejected() {
    assert!(matches!(
        StabilizerCode::from_css(2, &[&[1, 1]], &[&[1, 0]]),
        Err(QecError::AnticommutingGenerator { generator: 1 })
    ));
    assert!(matches!(
        StabilizerCode::from_css(2, &[&[0, 0], &[1]], &[]),
        Err(QecError::CssRowWidth {
            check: Pauli::X,
            row: 1,
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        StabilizerCode::from_css(2, &[], &[&[0, 2]]),
        Err(QecError::NonBinaryCssEntry {
            check: Pauli::Z,
            row: 0,
            column: 1,
            value: 2
        })
    ));
}

#[test]
fn empty_and_maximum_width_codes_use_the_same_contract() {
    let empty = StabilizerCode::from_css(0, &[&[]], &[]).unwrap();
    assert_parameters(&empty, (0, 0, None));
    let width = MAX_STABILIZER_QUBITS;
    let unconstrained = StabilizerCode::from_stabilizers(width, &[]).unwrap();
    assert_parameters(&unconstrained, (width, width, Some(1)));
    let last = unconstrained.logical_pairs().last().unwrap();
    assert_eq!(last.x().letters().last(), Some(Pauli::X));
    assert_eq!(last.z().letters().last(), Some(Pauli::Z));
    let mut last_qubit = [0; MAX_STABILIZER_QUBITS];
    last_qubit[width - 1] = 1;
    let fixed_last = StabilizerCode::from_css(width, &[], &[&last_qubit]).unwrap();
    assert_parameters(&fixed_last, (width, width - 1, Some(1)));
    assert!(matches!(
        StabilizerCode::from_css(width + 1, &[], &[]),
        Err(QecError::QubitLimit { .. })
    ));
}

#[test]
fn concatenated_distance_four_code_is_independent_of_thread_count() {
    // Concatenate the [[4, 1, 2]] code with itself in four blocks.
    let mut generators = Vec::new();
    for block in 0..4 {
        for check in ["XXXX", "ZZII", "IIZZ"] {
            let padded = format!(
                "{}{}{}",
                "IIII".repeat(block),
                check,
                "IIII".repeat(3 - block)
            );
            generators.push(positive(&padded));
        }
    }
    generators.extend(["XXIIXXIIXXIIXXII", "ZIZIZIZIIIIIIIII", "IIIIIIIIZIZIZIZI"].map(positive));
    let code = StabilizerCode::from_stabilizers(16, &generators).unwrap();
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| assert_parameters(&code, (16, 1, Some(4))));
    }
    assert_pure_css_pairs(&code);
}

#[test]
fn three_qubit_codes_agree_with_an_explicit_pauli_group_search() {
    let letters = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    let paulis: Vec<_> = (0..64)
        .map(|index| {
            let row = std::array::from_fn::<_, 3, _>(|q| letters[(index >> (2 * q)) & 3]);
            PauliString::new(&row, PlusOne).unwrap()
        })
        .collect();
    for (index, a) in paulis.iter().enumerate() {
        for b in &paulis[index..] {
            if !a.commutes_with(b).unwrap() {
                continue;
            }
            let group = [paulis[0], *a, *b, a.multiply(b).unwrap()];
            let expected = paulis
                .iter()
                .filter(|op| {
                    op.commutes_with(a).unwrap()
                        && op.commutes_with(b).unwrap()
                        && group.iter().all(|member| member.letters().ne(op.letters()))
                })
                .map(|op| op.letters().filter(|&p| p != Pauli::I).count())
                .min();
            let code = StabilizerCode::from_stabilizers(3, &[*a, *b]).unwrap();
            assert_eq!(code.distance(), expected, "generators {a:?}, {b:?}");
        }
    }
}

fn assert_parameters(code: &StabilizerCode, (n, k, d): (usize, usize, Option<usize>)) {
    assert_eq!(code.qubit_count(), n);
    assert_eq!(code.stabilizers().len(), n - k);
    assert_eq!(code.logical_qubit_count(), k);
    assert_eq!(code.distance(), d);
    for (i, pair) in code.logical_pairs().iter().enumerate() {
        assert!(!pair.x().commutes_with(pair.z()).unwrap());
        for axis in [pair.x(), pair.z()] {
            assert_eq!(axis.phase(), PlusOne);
            for generator in code.stabilizers() {
                assert!(axis.commutes_with(generator).unwrap());
            }
            for earlier in &code.logical_pairs()[..i] {
                assert!(axis.commutes_with(earlier.x()).unwrap());
                assert!(axis.commutes_with(earlier.z()).unwrap());
            }
        }
    }
}

fn assert_pure_css_pairs(code: &StabilizerCode) {
    for pair in code.logical_pairs() {
        assert!(pair.x().letters().all(|p| matches!(p, Pauli::I | Pauli::X)));
        assert!(pair.z().letters().all(|p| matches!(p, Pauli::I | Pauli::Z)));
    }
}

fn positive(letters: &str) -> PauliString {
    pauli(letters, PlusOne)
}

fn pauli(letters: &str, phase: PauliPhase) -> PauliString {
    let row: Vec<_> = letters
        .bytes()
        .map(|letter| match letter {
            b'I' => Pauli::I,
            b'X' => Pauli::X,
            b'Y' => Pauli::Y,
            b'Z' => Pauli::Z,
            _ => panic!("invalid fixture letter {letter}"),
        })
        .collect();
    PauliString::new(&row, phase).unwrap()
}
