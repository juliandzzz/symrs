mod sparse;

use num_bigint::BigInt;
use num_traits::Signed;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::complex::{CellularChains, SimplicialComplex};
use crate::field::{ExactField, RationalField, Zp64};

use super::{
    cyclic_homology, field_cohomology, field_cohomology_ring, integer_cohomology,
    integer_cohomology_ring, integer_homology, modular_homology,
};

#[test]
fn spheres_torus_and_complex_projective_plane_have_the_expected_betti_numbers() {
    for dimension in 0..=4 {
        let sphere = SimplicialComplex::sphere(dimension)
            .unwrap()
            .cellular_chains()
            .unwrap();
        for k in 0..=dimension + 1 {
            let group = integer_homology(&sphere, k).unwrap();
            assert_eq!(
                group.betti(),
                usize::from(k == 0) + usize::from(k == dimension)
            );
            assert!(group.torsion().is_empty());
            assert_eq!(group.betti(), modular_homology(&sphere, k, 5).unwrap());
        }
    }
    let samples = [
        (SimplicialComplex::torus().unwrap(), vec![1, 2, 1]),
        (
            SimplicialComplex::complex_projective_plane().unwrap(),
            vec![1, 0, 1, 0, 1],
        ),
        (SimplicialComplex::dunce_hat().unwrap(), vec![1, 0, 0]),
    ];
    for (complex, expected) in samples {
        let chains = complex.cellular_chains().unwrap();
        for (k, betti) in expected.into_iter().enumerate() {
            let group = integer_homology(&chains, k).unwrap();
            assert_eq!(group.betti(), betti);
            assert!(group.torsion().is_empty());
        }
    }
}

#[test]
fn projective_plane_and_klein_bottle_match_universal_coefficients() {
    for (complex, free_h1) in [
        (SimplicialComplex::real_projective_plane().unwrap(), 0),
        (SimplicialComplex::klein_bottle().unwrap(), 1),
    ] {
        let chains = complex.cellular_chains().unwrap();
        let h1 = integer_homology(&chains, 1).unwrap();
        assert_eq!(h1.betti(), free_h1);
        assert_eq!(h1.torsion(), &[BigInt::from(2)]);
        let h2 = integer_homology(&chains, 2).unwrap();
        assert_eq!(h2.betti(), 0);
        assert!(h2.torsion().is_empty());
        assert_eq!(integer_cohomology(&chains, 1).unwrap().betti(), free_h1);
        let h2_cohomology = integer_cohomology(&chains, 2).unwrap();
        assert_eq!(h2_cohomology.betti(), 0);
        assert_eq!(h2_cohomology.torsion(), h1.torsion());
        for prime in [2, 3, 5] {
            let field = Zp64::new(prime).unwrap();
            assert_eq!(
                modular_homology(&chains, 1, prime).unwrap(),
                free_h1 + usize::from(prime == 2)
            );
            assert_eq!(
                field_cohomology(&chains, 2, field).unwrap(),
                usize::from(prime == 2)
            );
        }
    }
}

#[test]
fn relative_chains_of_a_disk_pair_remove_the_boundary_simplices() {
    let disk = SimplicialComplex::new([vec![0, 1, 2]]).unwrap();
    let rim = SimplicialComplex::sphere(1).unwrap();
    let relative = disk.relative_chains(&rim).unwrap();
    assert_eq!(relative.cell_counts(), &[0, 0, 1]);
    assert_eq!(integer_homology(&relative, 2).unwrap().betti(), 1);

    let edge = SimplicialComplex::new([vec![0, 2]]).unwrap();
    let relative = disk.relative_chains(&edge).unwrap();
    assert_eq!(
        relative.boundary(2).unwrap(),
        &DenseMatrix::new(2, 1, vec![1.into(), 1.into()]).unwrap()
    );
    assert_eq!(integer_homology(&relative, 2).unwrap().betti(), 0);
    assert_eq!(
        disk.relative_chains(&SimplicialComplex::default()).unwrap(),
        disk.cellular_chains().unwrap()
    );
    assert!(rim.relative_chains(&disk).is_err());
}

#[test]
fn cyclic_homology_combines_torsion_from_both_adjacent_degrees() {
    let rp2 = SimplicialComplex::real_projective_plane()
        .unwrap()
        .cellular_chains()
        .unwrap();
    for degree in [1, 2] {
        let group = cyclic_homology(&rp2, degree, &4.into()).unwrap();
        assert_eq!(group.betti(), 0);
        assert_eq!(group.torsion(), &[BigInt::from(2)]);
        assert!(
            cyclic_homology(&rp2, degree, &3.into())
                .unwrap()
                .torsion()
                .is_empty()
        );
    }
    let complex = CellularChains::new(
        vec![1, 3, 1],
        vec![
            DenseMatrix::new(1, 3, vec![2.into(), 0.into(), 0.into()]).unwrap(),
            DenseMatrix::new(3, 1, vec![0.into(), 3.into(), 0.into()]).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        cyclic_homology(&complex, 1, &12.into()).unwrap().torsion(),
        &[6.into(), 12.into()]
    );
    assert!(
        cyclic_homology(&complex, 1, &1.into())
            .unwrap()
            .torsion()
            .is_empty()
    );
    assert!(cyclic_homology(&complex, 1, &0.into()).is_err());
}

#[test]
fn smith_factors_of_the_cycle_quotient_are_exact() {
    let boundary_one = DenseMatrix::new(1, 3, [2, 2, 0].map(BigInt::from).to_vec()).unwrap();
    let boundary_two =
        DenseMatrix::new(3, 2, [6, 0, -6, 0, 0, 10].map(BigInt::from).to_vec()).unwrap();
    let chains = CellularChains::new(vec![1, 3, 2], vec![boundary_one, boundary_two]).unwrap();
    let h1 = integer_homology(&chains, 1).unwrap();
    assert_eq!(h1.betti(), 0);
    assert_eq!(h1.torsion(), &[BigInt::from(2), BigInt::from(30)]);
    assert_eq!(integer_cohomology(&chains, 2).unwrap(), h1);
    assert_eq!(
        integer_cohomology(&chains, 1).unwrap().torsion(),
        &[BigInt::from(2)]
    );
    assert_eq!(modular_homology(&chains, 1, 2).unwrap(), 3);
    assert_eq!(modular_homology(&chains, 1, 3).unwrap(), 1);
    assert!(matches!(
        modular_homology(&chains, 1, 4),
        Err(crate::TopologyError::InvalidPrime(4))
    ));
}

#[test]
fn periodic_mesh_cup_pairing() {
    for (m, n, tail) in [(13, 17, 0), (29, 31, 11)] {
        let triangles = oriented_grid_torus(m, n);
        let path = (m * n..m * n + tail).map(|v| vec![v - 1, v]);
        let mesh =
            SimplicialComplex::new(triangles.iter().rev().map(|t| t.to_vec()).chain(path)).unwrap();
        let h1 = integer_homology(&mesh.cellular_chains().unwrap(), 1).unwrap();
        assert_eq!(h1.betti(), 2);
        assert!(h1.torsion().is_empty());
        let ring = integer_cohomology_ring(&mesh).unwrap();
        for (degree, count) in [1, 2, 1].into_iter().enumerate() {
            let representatives = ring.representatives(degree).unwrap();
            assert_eq!(representatives.rows(), mesh.simplices(degree).len());
            assert_eq!(representatives.cols(), count);
            assert!(ring.torsion(degree).is_empty());
        }
        let x = &ring.product(1, 0, 1, 1).unwrap()[0];
        assert_eq!(x.abs(), BigInt::from(1));
        assert_eq!(ring.product(1, 1, 1, 0).unwrap(), [-x]);
        assert_eq!(ring.product(1, 0, 1, 0).unwrap(), [BigInt::from(0)]);

        // Evaluate the reported representatives directly on the original mesh.
        let edges = ring.representatives(1).unwrap();
        let faces = ring.representatives(2).unwrap();
        let mut orientation = BigInt::from(0);
        let mut pairing = BigInt::from(0);
        for [a, b, c] in triangles {
            let sign = if (a > b) ^ (a > c) ^ (b > c) { -1 } else { 1 };
            let mut face = [a, b, c];
            face.sort_unstable();
            let index = mesh
                .simplices(2)
                .binary_search_by(|v| v.as_slice().cmp(&face))
                .unwrap();
            let mut boundary = mesh.facets_of(2, index).map(|(edge, _)| edge);
            let back = boundary.next().unwrap();
            let diagonal = boundary.next().unwrap();
            let front = boundary.next().unwrap();
            for col in 0..2 {
                assert_eq!(
                    &edges[(front, col)] + &edges[(back, col)],
                    edges[(diagonal, col)]
                );
            }
            orientation += &faces[(index, 0)] * sign;
            pairing += &edges[(front, 0)] * &edges[(back, 1)] * sign;
        }
        assert_eq!(orientation.abs(), BigInt::from(1));
        assert_eq!(pairing, x * orientation);
    }
}

fn oriented_grid_torus(m: usize, n: usize) -> Vec<[usize; 3]> {
    let vertex = |i: usize, j: usize| i % m * n + j % n;
    let mut triangles = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let a = vertex(i, j);
            let b = vertex(i + 1, j);
            let c = vertex(i + 1, j + 1);
            let d = vertex(i, j + 1);
            // Both diagonals preserve the orientation of the fundamental cycle.
            if (i + j) % 2 == 0 {
                triangles.extend([[a, b, c], [c, d, a]]);
            } else {
                triangles.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    triangles
}

#[test]
fn positive_degree_torsion_cup_survives_subdivision() {
    let circle = SimplicialComplex::sphere(1).unwrap();
    let mut surface = SimplicialComplex::real_projective_plane().unwrap();
    for _ in 0..2 {
        surface = surface.barycentric_subdivision().unwrap();
        let space = surface.product(&circle).unwrap();
        let ring = integer_cohomology_ring(&space).unwrap();
        // Künneth: the product of the two generators generates H³ = Z/2.
        assert_eq!(ring.torsion(2), [BigInt::from(2)]);
        assert_eq!(ring.torsion(3), [BigInt::from(2)]);
        assert_eq!(ring.product(1, 0, 2, 0).unwrap(), [BigInt::from(1)]);
        assert_eq!(ring.product(2, 0, 1, 0).unwrap(), [BigInt::from(1)]);
    }
}

#[test]
fn cup_reduction_respects_limits_and_cancellation() {
    use super::integer_cohomology_ring_with_limits;
    use crate::TopologyError;
    use symrs_algebra::linear::normal_forms::{NormalFormError, NormalFormLimits};

    let mesh = SimplicialComplex::torus()
        .unwrap()
        .barycentric_subdivision()
        .unwrap();
    let limits = NormalFormLimits::unbounded();
    let ring =
        integer_cohomology_ring_with_limits(&mesh, limits.with_max_matrix_entries(256)).unwrap();
    assert_eq!(ring.product(1, 0, 1, 1).unwrap()[0].abs(), BigInt::from(1));
    assert!(matches!(
        integer_cohomology_ring_with_limits(&mesh, limits.with_max_matrix_entries(0)),
        Err(TopologyError::NormalForm(NormalFormError::MatrixEntries {
            limit: 0
        }))
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            integer_cohomology_ring(&mesh),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            field_cohomology_ring(&mesh, RationalField),
            Err(TopologyError::Cancelled(_))
        ));
    });
}

#[test]
fn torus_cup_product_is_exterior_on_integral_degree_one() {
    let torus = SimplicialComplex::torus().unwrap();
    let ring = integer_cohomology_ring(&torus).unwrap();
    assert_eq!(ring.representatives(1).unwrap().cols(), 2);
    assert_eq!(ring.representatives(2).unwrap().cols(), 1);
    let alpha_beta = &ring.product(1, 0, 1, 1).unwrap()[0];
    let beta_alpha = &ring.product(1, 1, 1, 0).unwrap()[0];
    assert_eq!(alpha_beta.abs(), BigInt::from(1));
    assert_eq!(alpha_beta, &-beta_alpha);
    for index in 0..2 {
        assert_eq!(
            ring.product(1, index, 1, index),
            Some([BigInt::from(0)].as_slice())
        );
    }
    let rational_ring = field_cohomology_ring(&torus, RationalField).unwrap();
    assert_eq!(
        rational_ring.product(1, 0, 1, 0),
        Some([RationalField.zero()].as_slice())
    );
    assert_ne!(
        rational_ring.product(1, 0, 1, 1),
        Some([RationalField.zero()].as_slice())
    );
}

#[test]
fn projective_plane_mod_two_square_and_integral_torsion_product() {
    let plane = SimplicialComplex::real_projective_plane().unwrap();
    let mod_two = field_cohomology_ring(&plane, Zp64::new(2).unwrap()).unwrap();
    assert_eq!(mod_two.product(1, 0, 1, 0), Some([1].as_slice()));
    let integers = integer_cohomology_ring(&plane).unwrap();
    assert_eq!(integers.torsion(2), &[BigInt::from(2)]);
    assert_eq!(integers.representatives(1).unwrap().cols(), 0);
    assert_eq!(
        integers.product(0, 0, 2, 0),
        Some([BigInt::from(1)].as_slice())
    );
}

#[test]
fn complex_projective_plane_middle_generator_has_nonzero_square() {
    let plane = SimplicialComplex::complex_projective_plane().unwrap();
    let integral = integer_cohomology_ring(&plane).unwrap();
    assert_eq!(
        integral.product(2, 0, 2, 0).unwrap()[0].abs(),
        BigInt::from(1)
    );
    let ring = field_cohomology_ring(&plane, Zp64::new(3).unwrap()).unwrap();
    assert_eq!(ring.representatives(2).unwrap().cols(), 1);
    assert_eq!(ring.representatives(4).unwrap().cols(), 1);
    assert_ne!(ring.product(2, 0, 2, 0), Some([0].as_slice()));
}

#[test]
fn cw_projective_plane_cup_ring_keeps_the_repeated_attaching_edge() {
    use crate::complex::{CwComplex, OrientedEdge};

    let boundaries = vec![
        DenseMatrix::new(1, 1, vec![0.into()]).unwrap(),
        DenseMatrix::new(1, 1, vec![2.into()]).unwrap(),
    ];
    let chains = CellularChains::new(vec![1, 1, 1], boundaries).unwrap();
    assert!(
        CwComplex::new(chains.clone())
            .triangulate_two_dimensional()
            .is_err()
    );
    let edge = OrientedEdge {
        edge: 0,
        reversed: false,
    };
    let complex =
        CwComplex::with_attaching_words(chains, vec![[0, 0]], vec![vec![edge, edge]]).unwrap();
    let model = complex.triangulate_two_dimensional().unwrap();
    let ring = field_cohomology_ring(&model, Zp64::new(2).unwrap()).unwrap();
    assert_eq!(ring.product(1, 0, 1, 0).unwrap(), vec![1]);
}

#[test]
fn cw_triangulation_caps_constant_words_and_rejects_unspecified_higher_cells() {
    use crate::complex::CwComplex;

    let boundaries = vec![
        DenseMatrix::new(1, 0, vec![]).unwrap(),
        DenseMatrix::new(0, 1, vec![]).unwrap(),
    ];
    let cx = CellularChains::new(vec![1, 0, 1], boundaries.clone()).unwrap();
    let sphere = CwComplex::with_attaching_words(cx, vec![], vec![vec![]]).unwrap();
    let model = sphere.triangulate_two_dimensional().unwrap();
    assert_eq!(model.f_vector(), &[4, 6, 4]);

    let mut boundaries = boundaries;
    boundaries.push(DenseMatrix::new(1, 1, vec![1.into()]).unwrap());
    let cx = CellularChains::new(vec![1, 0, 1, 1], boundaries).unwrap();
    let complex = CwComplex::with_attaching_words(cx, vec![], vec![vec![]]).unwrap();
    assert!(matches!(
        complex.triangulate_two_dimensional(),
        Err(crate::TopologyError::UnsupportedCwTriangulation)
    ));
}
