use num_bigint::BigInt;
use num_traits::Signed;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::complex::{CellularChains, SimplicialComplex};
use crate::field::{ExactField, RationalField, Zp64};

use super::{
    field_cohomology, field_cohomology_ring, integer_cohomology, integer_cohomology_ring,
    integer_homology, modular_homology,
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
    let ring = field_cohomology_ring(&plane, Zp64::new(3).unwrap()).unwrap();
    assert_eq!(ring.representatives(2).unwrap().cols(), 1);
    assert_eq!(ring.representatives(4).unwrap().cols(), 1);
    assert_ne!(ring.product(2, 0, 2, 0), Some([0].as_slice()));
}
