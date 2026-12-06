use num_bigint::BigInt;

use crate::homology::integer_homology;

use super::*;

fn cell(degree: usize, index: usize) -> Cell {
    Cell { degree, index }
}

#[test]
fn rejects_nonincidence_reuse_out_of_range_and_cycle() {
    let circle = SimplicialComplex::new([vec![0, 1], vec![1, 2], vec![0, 2]]).unwrap();
    assert_eq!(
        MorseMatching::new(&circle, [(cell(0, 2), cell(1, 0))]).unwrap_err(),
        TopologyError::InvalidMorsePair,
    );
    assert_eq!(
        MorseMatching::new(
            &circle,
            [(cell(0, 0), cell(1, 0)), (cell(0, 0), cell(1, 1))]
        )
        .unwrap_err(),
        TopologyError::InvalidMorsePair,
    );
    assert_eq!(
        MorseMatching::new(&circle, [(cell(0, 3), cell(1, 0))]).unwrap_err(),
        TopologyError::InvalidCell {
            degree: 0,
            index: 3
        },
    );
    assert_eq!(
        MorseMatching::new(
            &circle,
            [
                (cell(0, 0), cell(1, 0)),
                (cell(0, 1), cell(1, 2)),
                (cell(0, 2), cell(1, 1)),
            ]
        )
        .unwrap_err(),
        TopologyError::MorseCycle,
    );
    for matching in [
        MorseMatching::greedy(&circle).unwrap(),
        MorseMatching::coreduction(&circle).unwrap(),
    ] {
        assert_eq!(matching.pairs().len(), 2);
        assert_eq!(matching.critical_cells(0).len(), 1);
        assert_eq!(matching.critical_cells(1).len(), 1);
        assert_eq!(
            matching
                .morse_complex()
                .unwrap()
                .boundary(1)
                .unwrap()
                .as_slice(),
            &[BigInt::zero()]
        );
    }
}

#[test]
fn signed_gradient_path_transfers_the_boundary_to_a_different_vertex() {
    let path = SimplicialComplex::new([vec![0, 1], vec![1, 2]]).unwrap();
    let matching = MorseMatching::new(&path, [(cell(0, 1), cell(1, 1))]).unwrap();
    assert_eq!(matching.critical_cells(0), &[cell(0, 0), cell(0, 2)]);
    assert_eq!(matching.critical_cells(1), &[cell(1, 0)]);
    let chains = matching.morse_complex().unwrap();
    assert_eq!(
        chains.boundary(1).unwrap().as_slice(),
        &[BigInt::from(-1), BigInt::from(1)]
    );
}

#[test]
fn preserves_integral_homology_including_projective_plane_torsion() {
    let projective_plane = SimplicialComplex::new(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 4],
            [0, 3, 5],
            [0, 4, 5],
            [1, 2, 5],
            [1, 3, 4],
            [1, 4, 5],
            [2, 3, 4],
            [2, 3, 5],
        ]
        .map(Vec::from),
    )
    .unwrap();
    let sphere =
        SimplicialComplex::new([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]].map(Vec::from))
            .unwrap();
    for complex in [&sphere, &projective_plane] {
        let original = complex.cellular_chains().unwrap();
        let empty_matching = MorseMatching::new(complex, [])
            .unwrap()
            .morse_complex()
            .unwrap();
        assert_eq!(original, empty_matching);
        for matching in [
            MorseMatching::greedy(complex).unwrap(),
            MorseMatching::coreduction(complex).unwrap(),
        ] {
            assert!(!matching.pairs().is_empty());
            let reduced = matching.morse_complex().unwrap();
            for degree in 0..=2 {
                assert_eq!(
                    integer_homology(&original, degree).unwrap(),
                    integer_homology(&reduced, degree).unwrap(),
                );
            }
        }
    }
    let reduced = MorseMatching::coreduction(&projective_plane)
        .unwrap()
        .morse_complex()
        .unwrap();
    assert_eq!(
        integer_homology(&reduced, 1).unwrap().torsion(),
        &[BigInt::from(2)]
    );
    let reduced = MorseMatching::coreduction(&sphere)
        .unwrap()
        .morse_complex()
        .unwrap();
    assert_eq!(reduced.cell_counts(), &[1, 0, 1]);
}

#[test]
fn empty_complex_has_no_critical_cells() {
    let empty = SimplicialComplex::new([]).unwrap();
    let matching = MorseMatching::coreduction(&empty).unwrap();
    assert!(matching.critical_cells(0).is_empty());
    assert!(matching.morse_complex().unwrap().cell_counts().is_empty());
}
