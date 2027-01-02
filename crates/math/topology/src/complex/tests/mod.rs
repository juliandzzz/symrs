use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::{CellularChains, CwComplex, DeltaComplex, OrientedEdge, SimplicialComplex};
use crate::TopologyError;

#[test]
fn cellular_chains_require_exact_shapes_and_zero_composition() {
    assert_eq!(
        CellularChains::new(vec![2, 1], vec![integer_matrix(1, 2, [1, -1])]),
        Err(TopologyError::BoundaryShape {
            degree: 1,
            expected: (2, 1),
            actual: (1, 2)
        })
    );
    assert_eq!(
        CellularChains::new(vec![2, 1], vec![]),
        Err(TopologyError::IncompatibleDimensions)
    );
    assert_eq!(
        CellularChains::new(
            vec![1, 1, 1],
            vec![integer_matrix(1, 1, [1]), integer_matrix(1, 1, [1])]
        ),
        Err(TopologyError::BoundarySquared { degree: 2 })
    );
    let a = BigInt::from(1u8) << 256usize;
    let left = DenseMatrix::new(1, 2, vec![a.clone(), -&a]).unwrap();
    let right = DenseMatrix::new(2, 1, vec![a.clone(), a]).unwrap();
    assert!(CellularChains::new(vec![1, 2, 1], vec![left, right]).is_ok());
    let gaps = CellularChains::new(
        vec![2, 0, 3],
        vec![integer_matrix(2, 0, []), integer_matrix(0, 3, [])],
    )
    .unwrap();
    assert_eq!(gaps.cell_counts(), &[2, 0, 3]);
    assert_eq!(gaps.boundary(2).unwrap().cols(), 3);
    assert!(gaps.boundary(0).is_none());
    assert!(gaps.boundary(3).is_none());
}

#[test]
fn cubical_chains_have_product_orientations_and_lazy_dense_views() {
    let square = CellularChains::cubical_grid(&[1, 0, 1]).unwrap();
    let expected = CellularChains::new(
        vec![4, 4, 1],
        vec![
            integer_matrix(4, 4, [-1, 0, -1, 0, 1, 0, 0, -1, 0, -1, 1, 0, 0, 1, 0, 1]),
            integer_matrix(4, 1, [1, -1, -1, 1]),
        ],
    )
    .unwrap();
    assert_eq!(
        square.boundary(2),
        Some(&integer_matrix(4, 1, [1, -1, -1, 1]))
    );
    assert_eq!(square, expected);
    assert_eq!(square, square.clone());
    for lengths in [&[][..], &[0, 0]] {
        assert_eq!(
            CellularChains::cubical_grid(lengths).unwrap().cell_counts(),
            &[1]
        );
    }
    for lengths in [&[usize::MAX][..], &[usize::MAX / 2, 1]] {
        assert_eq!(
            CellularChains::cubical_grid(lengths),
            Err(TopologyError::SizeOverflow)
        );
    }
}

#[test]
fn simplicial_closure_is_lexicographic_and_signed_by_vertex_order() {
    let k = SimplicialComplex::new([vec![7, 2, 4], vec![4, 2], vec![2, 4, 7]]).unwrap();
    assert_eq!(k.dimension(), Some(2));
    assert_eq!(k.simplices(0), &[vec![2], vec![4], vec![7]]);
    assert_eq!(k.simplices(1), &[vec![2, 4], vec![2, 7], vec![4, 7]]);
    assert_eq!(k.simplices(2), &[vec![2, 4, 7]]);
    assert!(k.simplices(3).is_empty());
    let chains = k.cellular_chains().unwrap();
    assert_eq!(
        chains.boundary(1),
        Some(&integer_matrix(3, 3, [-1, -1, 0, 1, 0, -1, 0, 1, 1]))
    );
    assert_eq!(chains.boundary(2), Some(&integer_matrix(3, 1, [1, -1, 1])));
    assert!(matches!(
        SimplicialComplex::new([vec![4, 4]]),
        Err(TopologyError::InvalidSimplex { .. })
    ));
    assert!(matches!(
        SimplicialComplex::new([vec![]]),
        Err(TopologyError::InvalidSimplex { .. })
    ));
    assert_eq!(
        SimplicialComplex::sphere(usize::MAX),
        Err(TopologyError::SizeOverflow)
    );
}

#[test]
fn star_link_subdivision_and_product_preserve_expected_combinatorics() {
    let k = SimplicialComplex::new([vec![0, 1, 2], vec![1, 3], vec![4]]).unwrap();
    assert_eq!(k.link(&[1]).unwrap().f_vector(), [3, 1]);
    assert!(k.link(&[2, 0, 1]).unwrap().dimension().is_none());
    assert_eq!(k.star(&[1]).unwrap().f_vector(), [4, 4, 1]);
    assert!(matches!(
        k.link(&[0, 3]),
        Err(TopologyError::InvalidSimplex { .. })
    ));
    let subdivided = k.barycentric_subdivision().unwrap();
    assert_eq!(subdivided.f_vector(), [10, 14, 6]);
    assert_eq!(subdivided.euler_characteristic(), k.euler_characteristic());
    assert_eq!(subdivided.simplices(2).first(), Some(&vec![0, 5, 9]));
    let edge = SimplicialComplex::new([vec![8, 41]]).unwrap();
    let square = edge.product(&edge).unwrap();
    assert_eq!(square.simplices(2), &[vec![0, 1, 3], vec![0, 2, 3]]);
    assert_eq!(square.f_vector(), [4, 5, 2]);
    let empty = SimplicialComplex::new([]).unwrap();
    assert_eq!(empty.product(&edge).unwrap(), empty);
    assert_eq!(empty.barycentric_subdivision().unwrap(), empty);
}

#[test]
fn delta_complex_checks_ordered_face_maps_not_just_incidence() {
    // All endpoints coincide and all three sides are identified; the sole
    // triangle has incidence 1 − 1 + 1 = 1 with the edge.
    let delta = DeltaComplex::new(1, vec![vec![vec![0, 0]], vec![vec![0, 0, 0]]]).unwrap();
    assert_eq!(delta.faces(2), &[vec![0, 0, 0]]);
    assert_eq!(
        delta.cellular_chains().boundary(1),
        Some(&integer_matrix(1, 1, [0]))
    );
    assert_eq!(
        delta.cellular_chains().boundary(2),
        Some(&integer_matrix(1, 1, [1]))
    );
    assert_eq!(
        DeltaComplex::new(2, vec![vec![vec![0, 0], vec![1, 1]], vec![vec![0, 1, 1]]]),
        Err(TopologyError::InvalidCell {
            degree: 2,
            index: 0
        })
    );
    assert_eq!(
        DeltaComplex::new(1, vec![vec![vec![1, 0]]]),
        Err(TopologyError::InvalidCell {
            degree: 0,
            index: 1
        })
    );
    assert_eq!(
        DeltaComplex::new(1, vec![vec![vec![0]]]),
        Err(TopologyError::InvalidCell {
            degree: 1,
            index: 0
        })
    );
}

#[test]
fn delta_complex_retains_the_two_triangles_of_the_torus() {
    let torus = DeltaComplex::new(
        1,
        vec![vec![vec![0, 0]; 3], vec![vec![0, 1, 2], vec![2, 1, 0]]],
    )
    .unwrap();
    assert_eq!(torus.faces(2), &[vec![0, 1, 2], vec![2, 1, 0]]);
    assert_eq!(torus.cellular_chains().cell_counts(), &[1, 3, 2]);
    for (degree, betti) in [1, 2, 1].into_iter().enumerate() {
        let homology = crate::homology::integer_homology(torus.cellular_chains(), degree).unwrap();
        assert_eq!(homology.betti(), betti);
        assert!(homology.torsion().is_empty());
    }
}

#[test]
fn cw_attaching_words_verify_endpoints_walks_and_signed_incidence() {
    let a = OrientedEdge {
        edge: 0,
        reversed: false,
    };
    let inv_b = OrientedEdge {
        edge: 1,
        reversed: true,
    };
    let edges = vec![[0, 1], [0, 1]];
    let chains = CellularChains::new(
        vec![2, 2, 1],
        vec![
            integer_matrix(2, 2, [-1, -1, 1, 1]),
            integer_matrix(2, 1, [1, -1]),
        ],
    )
    .unwrap();
    let cw = CwComplex::with_attaching_words(chains.clone(), edges.clone(), vec![vec![a, inv_b]])
        .unwrap();
    assert_eq!(cw.edges(), Some(edges.as_slice()));
    assert_eq!(cw.attaching_words().unwrap(), &[vec![a, inv_b]]);
    assert_eq!(cw.cellular_chains(), &chains);
    assert!(CwComplex::new(chains.clone()).edges().is_none());
    assert_eq!(
        CwComplex::with_attaching_words(chains.clone(), edges.clone(), vec![vec![a]]),
        Err(TopologyError::InvalidAttachingMap { cell: 0 })
    );
    assert_eq!(
        CwComplex::with_attaching_words(
            chains.clone(),
            edges,
            vec![vec![
                inv_b,
                OrientedEdge {
                    edge: 1,
                    reversed: false
                }
            ]]
        ),
        Err(TopologyError::InvalidAttachingMap { cell: 0 })
    );
    assert_eq!(
        CwComplex::with_attaching_words(chains, vec![[1, 0], [0, 1]], vec![vec![a, inv_b]]),
        Err(TopologyError::InvalidCell {
            degree: 1,
            index: 0
        })
    );
    for vertices in [0, 1] {
        let chains = CellularChains::new(
            vec![vertices, 0, 1],
            vec![integer_matrix(vertices, 0, []), integer_matrix(0, 1, [])],
        )
        .unwrap();
        let constant = CwComplex::with_attaching_words(chains, vec![], vec![vec![]]);
        assert_eq!(constant.is_ok(), vertices == 1);
    }
}

#[test]
fn canonical_triangulations_match_face_vectors_and_incidence() {
    for (complex, counts, euler) in [
        (SimplicialComplex::sphere(2).unwrap(), vec![4, 6, 4], 2),
        (SimplicialComplex::torus().unwrap(), vec![7, 21, 14], 0),
        (
            SimplicialComplex::klein_bottle().unwrap(),
            vec![8, 24, 16],
            0,
        ),
        (
            SimplicialComplex::real_projective_plane().unwrap(),
            vec![6, 15, 10],
            1,
        ),
        (
            SimplicialComplex::complex_projective_plane().unwrap(),
            vec![9, 36, 84, 90, 36],
            3,
        ),
    ] {
        assert_eq!(complex.f_vector(), counts);
        assert_eq!(complex.euler_characteristic(), euler);
        let chains = complex.cellular_chains().unwrap();
        let top = chains.boundary(complex.dimension().unwrap()).unwrap();
        assert!(
            (0..top.rows())
                .all(|i| (0..top.cols()).filter(|&j| !top[(i, j)].is_zero()).count() == 2)
        );
    }
    assert_eq!(SimplicialComplex::sphere(0).unwrap().f_vector(), [2]);
    let dunce = SimplicialComplex::dunce_hat().unwrap();
    assert_eq!(dunce.f_vector(), [8, 24, 17]);
    assert_eq!(dunce.euler_characteristic(), 1);
    let chains = dunce.cellular_chains().unwrap();
    let d2 = chains.boundary(2).unwrap();
    for (row, edge) in dunce.simplices(1).iter().enumerate() {
        let singular = matches!(edge.as_slice(), [0, 1] | [0, 2] | [1, 2]);
        assert_eq!(
            (0..d2.cols())
                .filter(|&col| !d2[(row, col)].is_zero())
                .count(),
            2 + usize::from(singular)
        );
    }
}

fn integer_matrix<const N: usize>(
    rows: usize,
    cols: usize,
    entries: [i32; N],
) -> DenseMatrix<BigInt> {
    DenseMatrix::new(rows, cols, entries.into_iter().map(BigInt::from).collect()).unwrap()
}
