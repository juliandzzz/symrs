//! Molecular graph and Hückel integration regressions.

mod spectral;

use num_bigint::BigUint;
use num_rational::BigRational;
use symrs::math::combinatorics::polya::{CycleIndex, PolyaLimits};
use symrs_core::Symbol;

use super::*;

#[test]
fn interrupted_group_construction_is_not_a_partial_symmetry() {
    let benzene = graph(&[6; 6], ring_edges(0..6), BondOrder::Aromatic);
    symrs_core::with_timeout(std::time::Duration::ZERO, || {
        assert!(
            matches!(CyclohexaneFaces::new(), Err(MolGraphError::Group(BsgsError::Cancelled(e))) if e.is_timeout())
        );
        assert!(
            matches!(molecular_symmetry(&benzene, MolecularSymmetryLimits::default()), Err(MolGraphError::Group(BsgsError::Cancelled(e))) if e.is_timeout())
        );
    });
}

#[test]
fn aromatic_and_cage_automorphisms_give_classic_polya_counts() {
    let benzene = graph(&[6; 6], ring_edges(0..6), BondOrder::Aromatic);
    let symmetry = molecular_symmetry(&benzene, MolecularSymmetryLimits::default()).unwrap();
    assert_eq!(symmetry.group().order(), &12u8.into());
    let index = symmetry.cycle_index(PolyaLimits::default()).unwrap();
    assert_eq!(index.count_colorings(2), 13u8.into());
    assert_eq!(substitutions(&index, 2), ratio(3));
    assert_eq!(substitutions(&index, 3), ratio(3));

    let cube_edges = (0..8)
        .flat_map(|x| (0..3).map(move |d| (x, x ^ (1 << d))))
        .filter(|&(a, b)| a < b);
    let cubane = graph(&[6; 8], cube_edges, BondOrder::Single);
    let symmetry = molecular_symmetry(&cubane, MolecularSymmetryLimits::default()).unwrap();
    assert_eq!(symmetry.group().order(), &48u8.into());
    let index = symmetry.cycle_index(PolyaLimits::default()).unwrap();
    assert_eq!(index.count_colorings(2), 22u8.into());
    assert_eq!(substitutions(&index, 2), ratio(3));
}

#[test]
fn pendant_hydrogen_actions_give_alkane_and_cyclohexane_substitution_counts() {
    let propane = graph(
        &[6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1],
        [
            (0, 1),
            (1, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 6),
            (1, 7),
            (2, 8),
            (2, 9),
            (2, 10),
        ],
        BondOrder::Single,
    );
    let symmetry = molecular_symmetry(&propane, MolecularSymmetryLimits::default()).unwrap();
    assert_eq!(symmetry.group().order(), &144u8.into());
    let hydrogen = symmetry
        .substitution_cycle_index(&(3..11).collect::<Vec<_>>(), PolyaLimits::default())
        .unwrap();
    assert_eq!(substitutions(&hydrogen, 1), ratio(2));
    assert_eq!(substitutions(&hydrogen, 2), ratio(4));
    let restricted = symmetry
        .substitution_cycle_index(&[0, 1], PolyaLimits::default())
        .unwrap();
    assert_eq!(restricted.count_colorings(2), 4u8.into());

    let cyclohexane = graph(
        &[6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ring_edges(0..6).chain((0..6).flat_map(|i| [(i, 6 + 2 * i), (i, 7 + 2 * i)])),
        BondOrder::Single,
    );
    let symmetry = molecular_symmetry(&cyclohexane, MolecularSymmetryLimits::default()).unwrap();
    assert_eq!(symmetry.group().order(), &BigUint::from(768u16));
    let hydrogen = symmetry
        .substitution_cycle_index(&(6..18).collect::<Vec<_>>(), PolyaLimits::default())
        .unwrap();
    assert_eq!(substitutions(&hydrogen, 2), ratio(4));
    assert!(matches!(
        stereochemistry(
            &symmetry,
            vec![Stereocenter::Tetrahedral {
                atom: 0,
                ligands: [1, 5, 6, 7]
            }]
        ),
        Err(MolGraphError::UncertifiedStereocenter { .. })
    ));
}

#[test]
fn atom_and_bond_labels_are_exact_and_limits_fail_closed() {
    assert!(matches!(
        Atom::new(0),
        Err(MolGraphError::InvalidAtomicNumber(0))
    ));
    let atom = Atom::new(6).unwrap();
    let isotope = atom.with_isotope(13.try_into().unwrap());
    let charged = atom.with_formal_charge(1);
    let labels = MolecularGraph::new(
        vec![atom, isotope, charged],
        ring_edges(0..3).map(|(i, j)| Bond::new(i, j, BondOrder::Single)),
    )
    .unwrap();
    assert_eq!(
        molecular_symmetry(&labels, MolecularSymmetryLimits::default())
            .unwrap()
            .group()
            .order(),
        &1u8.into()
    );
    assert!(
        MolecularGraph::new(
            vec![atom; 2],
            [
                Bond::new(0, 1, BondOrder::Single),
                Bond::new(1, 0, BondOrder::Double)
            ]
        )
        .is_err()
    );
    assert!(MolecularGraph::new(vec![atom; 2], [Bond::new(0, 2, BondOrder::Single)]).is_err());
    assert!(MolecularGraph::new(vec![atom], [Bond::new(0, 0, BondOrder::Single)]).is_err());

    let mixed = MolecularGraph::new(
        vec![atom; 3],
        [
            Bond::new(0, 1, BondOrder::Single),
            Bond::new(1, 2, BondOrder::Double),
        ],
    )
    .unwrap();
    assert_eq!(
        molecular_symmetry(&mixed, MolecularSymmetryLimits::default())
            .unwrap()
            .group()
            .order(),
        &1u8.into()
    );

    let ring = graph(&[6; 6], ring_edges(0..6), BondOrder::Aromatic);
    let limits = MolecularSymmetryLimits::default();
    assert!(matches!(
        molecular_symmetry(&ring, limits.with_max_search_steps(1)),
        Err(MolGraphError::SymmetrySearchLimit(1))
    ));
    assert!(matches!(
        molecular_symmetry(&ring, limits.with_max_automorphisms(11)),
        Err(MolGraphError::AutomorphismLimit(11))
    ));
    assert!(matches!(
        molecular_symmetry(&ring, limits.with_max_atoms(5)),
        Err(MolGraphError::OrderLimit { .. })
    ));
    let symmetry = molecular_symmetry(&ring, limits).unwrap();
    assert!(matches!(
        symmetry.substitution_cycle_index(&[0, 0], PolyaLimits::default()),
        Err(MolGraphError::DuplicateSite(0))
    ));
    assert!(matches!(
        symmetry.substitution_cycle_index(&[6], PolyaLimits::default()),
        Err(MolGraphError::UnknownAtom { .. })
    ));
}

#[test]
fn tetrahedral_reference_parity_produces_the_meso_pair_symmetry() {
    use StereoConfiguration::{Inverted, Reference};
    let dichlorobutane = graph(
        &[6, 6, 6, 6, 17, 17, 1, 1],
        [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (1, 6), (2, 7)],
        BondOrder::Single,
    );
    let symmetry = molecular_symmetry(&dichlorobutane, MolecularSymmetryLimits::default()).unwrap();
    let a = Stereocenter::Tetrahedral {
        atom: 1,
        ligands: [0, 2, 4, 6],
    };
    let b = Stereocenter::Tetrahedral {
        atom: 2,
        ligands: [1, 3, 5, 7],
    };
    let stereo = stereochemistry(&symmetry, vec![a, b]).unwrap();
    assert_eq!(stereo.count_stereoisomers(), 3u8.into());
    assert!(
        stereo
            .equivalent(&[Reference, Reference], &[Inverted, Inverted])
            .unwrap()
    );
    assert!(
        !stereo
            .equivalent(&[Reference, Inverted], &[Inverted, Reference])
            .unwrap()
    );
    assert!(stereo.equivalent(&[Reference], &[Inverted]).is_err());
    assert!(stereochemistry(&symmetry, vec![a, a]).is_err());

    let achiral = graph(
        &[6, 1, 1, 9, 17],
        [(0, 1), (0, 2), (0, 3), (0, 4)],
        BondOrder::Single,
    );
    let symmetry = molecular_symmetry(&achiral, MolecularSymmetryLimits::default()).unwrap();
    assert!(matches!(
        stereochemistry(
            &symmetry,
            vec![Stereocenter::Tetrahedral {
                atom: 0,
                ligands: [1, 2, 3, 4]
            }]
        ),
        Err(MolGraphError::UncertifiedStereocenter { .. })
    ));
}

#[test]
fn swapped_alkene_ends_preserve_relative_geometry_and_equal_ligands_are_rejected() {
    use StereoConfiguration::{Inverted, Reference};
    let bonds = [
        (0, 1, BondOrder::Double),
        (0, 2, BondOrder::Single),
        (0, 3, BondOrder::Single),
        (1, 4, BondOrder::Single),
        (1, 5, BondOrder::Single),
    ];
    let build = |atoms: [u8; 6]| {
        MolecularGraph::new(
            atoms.into_iter().map(|z| Atom::new(z).unwrap()).collect(),
            bonds.map(|(i, j, bond)| Bond::new(i, j, bond)),
        )
        .unwrap()
    };
    let alkene = build([6, 6, 9, 1, 9, 1]);
    let symmetry = molecular_symmetry(&alkene, MolecularSymmetryLimits::default()).unwrap();
    assert_eq!(symmetry.group().order(), &2u8.into());
    let center = Stereocenter::Alkene {
        endpoints: [1, 0],
        ligands: [[4, 5], [3, 2]],
    };
    let stereo = stereochemistry(&symmetry, vec![center]).unwrap();
    assert_eq!(stereo.count_stereoisomers(), 2u8.into());
    assert!(!stereo.equivalent(&[Reference], &[Inverted]).unwrap());
    let nonstereo = build([6, 6, 1, 1, 9, 1]);
    assert!(matches!(
        stereochemistry(
            &molecular_symmetry(&nonstereo, MolecularSymmetryLimits::default()).unwrap(),
            vec![center]
        ),
        Err(MolGraphError::UncertifiedStereocenter { .. })
    ));
}

#[test]
fn cyclohexane_proper_rotations_distinguish_mirror_pairs_and_cis_trans() {
    use std::collections::BTreeSet;

    let schema = CyclohexaneFaces::new().unwrap();
    let index = schema.cycle_index(PolyaLimits::default()).unwrap();
    assert_eq!(substitutions(&index, 2), ratio(9));
    let mut by_distance: [BTreeSet<[bool; 12]>; 4] = std::array::from_fn(|_| BTreeSet::new());
    for a in 0..12usize {
        for b in a + 1..12 {
            let coloring = std::array::from_fn(|i| i == a || i == b);
            let distance = b / 2 - a / 2;
            let orbit = schema.orbit_representative(&coloring).unwrap();
            by_distance[distance.min(6 - distance)].insert(orbit);
        }
    }
    assert_eq!(by_distance.each_ref().map(BTreeSet::len), [1, 3, 3, 2]);
    let cis = std::array::from_fn(|i| i == 0 || i == 2);
    let trans = std::array::from_fn(|i| i == 0 || i == 3);
    let representative = |coloring| schema.orbit_representative(&coloring).unwrap();
    assert_ne!(representative(cis), representative(trans));
    assert_eq!(
        representative(cis),
        representative(CyclohexaneFaces::mirror(&cis))
    );
    assert_ne!(
        representative(trans),
        representative(CyclohexaneFaces::mirror(&trans))
    );
}

fn graph(
    atoms: &[u8],
    edges: impl IntoIterator<Item = (usize, usize)>,
    bond_order: BondOrder,
) -> MolecularGraph {
    MolecularGraph::new(
        atoms
            .iter()
            .map(|&number| Atom::new(number).unwrap())
            .collect(),
        edges.into_iter().map(|(a, b)| Bond::new(a, b, bond_order)),
    )
    .unwrap()
}

fn ring_edges(vertices: std::ops::Range<usize>) -> impl Iterator<Item = (usize, usize)> {
    let first = vertices.start;
    let end = vertices.end;
    vertices.map(move |a| (a, if a + 1 == end { first } else { a + 1 }))
}

fn ratio(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn substitutions(index: &CycleIndex, k: usize) -> BigRational {
    let inventory = index
        .inventory(
            &[Symbol::new("H"), Symbol::new("X")],
            PolyaLimits::default(),
        )
        .unwrap();
    let powers = [(index.degree() - k) as u32, k as u32];
    inventory
        .terms()
        .find_map(|(exp, c)| (exp == powers).then(|| c.clone()))
        .unwrap_or_default()
}
