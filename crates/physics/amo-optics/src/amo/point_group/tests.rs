use super::*;

#[test]
fn tables_have_exact_row_and_column_orthogonality() {
    for (group, order) in [
        (PointGroup::C2v, 4),
        (PointGroup::C3v, 6),
        (PointGroup::D2h, 8),
        (PointGroup::D3h, 12),
        (PointGroup::Td, 24),
        (PointGroup::Oh, 48),
    ] {
        let table = group.table();
        assert_eq!(table.order(), order);
        assert_eq!(table.classes().len(), table.irreps().len());
        assert_eq!(table.classes()[0].label(), "E");
        for (i, lhs) in table.irreps().iter().enumerate() {
            assert_eq!(lhs.characters().len(), table.classes().len());
            for (j, rhs) in table.irreps().iter().enumerate() {
                let inner: i64 = lhs
                    .characters()
                    .iter()
                    .zip(rhs.characters())
                    .zip(table.classes())
                    .map(|((&a, &b), class)| i64::from(a) * i64::from(b) * class.size() as i64)
                    .sum();
                assert_eq!(
                    inner,
                    if i == j { order as i64 } else { 0 },
                    "{group:?}: {lhs:?} {rhs:?}"
                );
            }
        }
        for (i, class) in table.classes().iter().enumerate() {
            for j in 0..table.classes().len() {
                let inner: i64 = table
                    .irreps()
                    .iter()
                    .map(|irrep| {
                        i64::from(irrep.characters()[i]) * i64::from(irrep.characters()[j])
                    })
                    .sum();
                assert_eq!(
                    inner,
                    if i == j {
                        (order / class.size()) as i64
                    } else {
                        0
                    },
                    "{group:?}: {i} {j}"
                );
            }
        }
    }
}

#[test]
fn water_hydrogen_salcs_are_symmetric_and_antisymmetric() {
    // The molecular plane is yz; C2(z) and reflection in xz exchange the H atoms.
    let identity = permutation([0, 1]);
    let swap = permutation([1, 0]);
    let actions = [
        vec![identity.clone()],
        vec![swap.clone()],
        vec![swap],
        vec![identity],
    ];
    let rep = PermutationRepresentation::new(PointGroup::C2v, &actions).unwrap();
    assert_eq!(
        rep.project_basis_vector("A1", 0).unwrap(),
        fractions([1, 1], 2)
    );
    assert_eq!(
        rep.project_basis_vector("B2", 0).unwrap(),
        fractions([1, -1], 2)
    );
    assert_eq!(rep.salc_basis("A1").unwrap(), vec![fractions([1, 1], 1)]);
    assert_eq!(rep.salc_basis("B2").unwrap(), vec![fractions([1, -1], 1)]);
    assert!(rep.salc_basis("A2").unwrap().is_empty());
    assert!(rep.salc_basis("B1").unwrap().is_empty());
}

#[test]
fn ammonia_hydrogen_projectors_are_complete_and_produce_two_e_salcs() {
    // The nitrogen and C3 axis are out of the three-H 1s orbital basis.
    let actions = [
        vec![permutation([0, 1, 2])],
        vec![permutation([1, 2, 0]), permutation([2, 0, 1])],
        vec![
            permutation([0, 2, 1]),
            permutation([2, 1, 0]),
            permutation([1, 0, 2]),
        ],
    ];
    let rep = PermutationRepresentation::new(PointGroup::C3v, &actions).unwrap();
    assert_eq!(
        rep.project_basis_vector("A1", 0).unwrap(),
        fractions([1, 1, 1], 3)
    );
    assert_eq!(
        rep.project_basis_vector("E", 0).unwrap(),
        fractions([2, -1, -1], 3)
    );
    let a1 = rep.salc_basis("A1").unwrap();
    let e = rep.salc_basis("E").unwrap();
    assert_eq!(a1, vec![fractions([1, 1, 1], 1)]);
    assert_eq!(e, vec![fractions([2, -1, -1], 2), fractions([0, 1, -1], 1)]);
    assert!(rep.salc_basis("A2").unwrap().is_empty());
    let basis = [&a1[0], &e[0], &e[1]];
    for (i, v) in basis.into_iter().enumerate() {
        for w in &basis[..i] {
            assert!(dot(v, w).is_zero());
        }
    }
    for i in 0..3 {
        let columns = ["A1", "A2", "E"].map(|irrep| rep.project_basis_vector(irrep, i).unwrap());
        for j in 0..3 {
            let sum: BigRational = columns.iter().map(|column| &column[j]).sum();
            assert_eq!(sum, BigRational::from_integer(i64::from(i == j).into()));
        }
    }
}

#[test]
fn signed_orbitals_and_input_validation_respect_basis_order() {
    let positive = SignedPermutation::new(vec![(0, Sign::Positive)]).unwrap();
    let negative = SignedPermutation::new(vec![(0, Sign::Negative)]).unwrap();
    let actions = [
        vec![positive.clone()],
        vec![negative.clone()],
        vec![positive],
        vec![negative],
    ];
    let rep = PermutationRepresentation::new(PointGroup::C2v, &actions).unwrap();
    assert_eq!(
        rep.project_basis_vector("B1", 0).unwrap(),
        fractions([1], 1)
    );
    assert!(rep.project_basis_vector("B2", 0).unwrap()[0].is_zero());
    assert!(matches!(
        rep.project_basis_vector("B1", 1),
        Err(PointGroupError::SeedOutsideBasis { .. })
    ));
    assert!(matches!(
        rep.salc_basis("B3"),
        Err(PointGroupError::UnknownIrrep(_))
    ));
    assert!(matches!(
        SignedPermutation::new(vec![(0, Sign::Positive), (0, Sign::Negative)]),
        Err(PointGroupError::NotAPermutation {
            basis_index: 1,
            target: 0
        })
    ));
    assert!(matches!(
        PermutationRepresentation::new(PointGroup::C2v, &actions[..3]),
        Err(PointGroupError::WrongClassCount { .. })
    ));
    let mut invalid = actions.clone();
    invalid[1].clear();
    assert!(matches!(
        PermutationRepresentation::new(PointGroup::C2v, &invalid),
        Err(PointGroupError::WrongOperationCount { .. })
    ));
    invalid[1].push(permutation([0, 1]));
    assert!(matches!(
        PermutationRepresentation::new(PointGroup::C2v, &invalid),
        Err(PointGroupError::WrongBasisDimension { .. })
    ));
    invalid.swap(0, 3);
    assert!(matches!(
        PermutationRepresentation::new(PointGroup::C2v, &invalid),
        Err(PointGroupError::NonIdentity)
    ));
}

#[test]
fn vibrational_modes_resolve_dimensions_and_optical_activity() {
    let both = (true, true);
    let ir = (true, false);
    let raman = (false, true);
    let silent = (false, false);
    // Class-wise fixed nuclei for H2O (yz plane), NH3, BF3, CH4 and SF6.
    assert_eq!(
        modes(PointGroup::C2v, &[3, 1, 1, 3]),
        vec![("A1", 2, both), ("B2", 1, both)]
    );
    assert_eq!(
        modes(PointGroup::C3v, &[4, 1, 2]),
        vec![("A1", 2, both), ("E", 2, both)]
    );
    assert_eq!(
        modes(PointGroup::D3h, &[4, 1, 2, 4, 1, 2]),
        vec![("A1'", 1, raman), ("E'", 2, both), ("A2''", 1, ir)]
    );
    assert_eq!(
        modes(PointGroup::Td, &[5, 2, 1, 1, 3]),
        vec![("A1", 1, raman), ("E", 1, raman), ("T2", 2, both)]
    );
    assert_eq!(
        modes(PointGroup::Oh, &[7, 1, 1, 3, 3, 1, 1, 3, 1, 5]),
        vec![
            ("A1g", 1, raman),
            ("Eg", 1, raman),
            ("T2g", 1, raman),
            ("T1u", 2, ir),
            ("T2u", 1, silent)
        ]
    );
}

#[test]
fn centrosymmetric_selection_rules_exclude_shared_ir_and_raman_modes() {
    let d2h = PointGroup::D2h.table();
    for &irrep in d2h.irreps() {
        let label = irrep.label();
        let activity = d2h.vibrational_activity(label).unwrap();
        assert_eq!(activity.raman, label.ends_with('g'));
        assert_eq!(activity.infrared, matches!(label, "B1u" | "B2u" | "B3u"));
    }
    assert!(matches!(
        d2h.decompose(&[1, 0, 0, 0, 0, 0, 0, 0]),
        Err(PointGroupError::InvalidCharacters(_))
    ));
    let c2v = PointGroup::C2v.table();
    assert!(matches!(
        c2v.vibrational_modes(&[3, 4, 1, 3]),
        Err(PointGroupError::TooManyFixedAtoms { .. })
    ));
    assert!(matches!(
        c2v.vibrational_modes(&[2, 1, 1, 2]),
        Err(PointGroupError::TooFewAtoms)
    ));
}

fn permutation<const N: usize>(targets: [usize; N]) -> SignedPermutation {
    SignedPermutation::new(targets.map(|i| (i, Sign::Positive)).into()).unwrap()
}

fn fractions<const N: usize>(numerators: [i64; N], denominator: i64) -> Vec<BigRational> {
    numerators
        .into_iter()
        .map(|n| BigRational::new(n.into(), denominator.into()))
        .collect()
}

fn modes(group: PointGroup, fixed_atoms: &[u32]) -> Vec<(&'static str, u64, (bool, bool))> {
    let modes = group.table().vibrational_modes(fixed_atoms).unwrap();
    let dimension: u64 = modes
        .iter()
        .map(|mode| u64::from(mode.irrep.dimension()) * mode.multiplicity)
        .sum();
    assert_eq!(dimension, 3 * u64::from(fixed_atoms[0]) - 6);
    modes
        .into_iter()
        .map(|mode| {
            (
                mode.irrep.label(),
                mode.multiplicity,
                (mode.activity.infrared, mode.activity.raman),
            )
        })
        .collect()
}
