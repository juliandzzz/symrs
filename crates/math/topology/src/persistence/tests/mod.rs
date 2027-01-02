use num_bigint::BigInt;
use num_traits::Zero;

use super::*;

#[test]
fn filtration_requires_unique_simplices_and_earlier_faces() {
    assert!(matches!(
        FilteredComplex::new([(vec![0, 0], 1.0)]),
        Err(TopologyError::InvalidSimplex { .. })
    ));
    assert!(matches!(
        FilteredComplex::new([(vec![0], 1.0), (vec![0], 2.0)]),
        Err(TopologyError::InvalidSimplex { .. })
    ));
    assert!(matches!(
        FilteredComplex::new([(vec![0], 0.0), (vec![0, 1], 1.0)]),
        Err(TopologyError::InvalidFiltration { simplex }) if simplex == [0, 1]
    ));
    assert!(matches!(
        FilteredComplex::new([(vec![1, 0], 1.0), (vec![0], 0.0), (vec![1], 1.5)]),
        Err(TopologyError::InvalidFiltration { simplex }) if simplex == [0, 1]
    ));
    assert!(matches!(
        FilteredComplex::new([(vec![0], f64::NAN)]),
        Err(TopologyError::InvalidFiltration { .. })
    ));
    assert!(matches!(
        FilteredComplex::new([(vec![0], BigRational::new_raw(1.into(), 0.into()))]),
        Err(TopologyError::InvalidFiltration { .. })
    ));
}

#[test]
fn circle_has_one_dominant_class_with_both_reductions() {
    let points: Vec<_> = (0..12)
        .map(|k| {
            let (sine, cosine) = (std::f64::consts::TAU * f64::from(k) / 12.0).sin_cos();
            vec![cosine, sine]
        })
        .collect();
    let complex = vietoris_rips(&points, 2, 2.1).unwrap();
    let diagram = both_reductions(&complex, 101);
    assert_eq!(diagram.in_degree(0).len(), 12);
    assert_eq!(
        diagram
            .in_degree(0)
            .iter()
            .filter(|bar| bar.death().is_none())
            .count(),
        1
    );
    let mut lifetimes: Vec<_> = diagram
        .in_degree(1)
        .iter()
        .map(|bar| bar.death().unwrap() - bar.birth())
        .collect();
    lifetimes.sort_unstable_by(|a, b| b.total_cmp(a));
    assert!(
        (lifetimes[0] - (3.0_f64.sqrt() - 2.0 * (std::f64::consts::PI / 12.0).sin())).abs() < 1e-14
    );
    assert!(lifetimes[1..].iter().all(|length| *length < 1e-14));
}

#[test]
fn rips_float_diameter_cutoff_is_closed_without_rounding_membership() {
    let points = [vec![0.0, 0.0, 0.0], vec![2.0, 2.0, 1.0]];
    for cutoff in [3.0, 4.0] {
        let filtration = vietoris_rips(&points, 1, cutoff).unwrap();
        assert_eq!(filtration.simplices().len(), 3);
        assert_eq!(filtration.simplices()[2].vertices(), &[0, 1]);
        assert_eq!(filtration.simplices()[2].birth(), &3.0);
        assert_eq!(
            both_reductions(&filtration, 2).in_degree(0)[0].death(),
            Some(&3.0)
        );
    }
    let below = vietoris_rips(&points, 1, 3.0_f64.next_down()).unwrap();
    assert_eq!(below.simplices().len(), 2);

    // Both these edge lengths round to 1, but only one satisfies the cutoff.
    let points = [vec![0.0, 0.0], vec![1.0, 0.0], vec![1.0, 1e-12]];
    let filtration = vietoris_rips(&points, 2, 1.0).unwrap();
    assert_eq!(filtration.simplices().len(), 5);
    assert_eq!(filtration.simplices()[4].vertices(), &[0, 1]);

    // A diameter can be representable even when its square is not.
    for length in [f64::from_bits(1), f64::MAX] {
        let filtration = vietoris_rips(&[vec![0.0], vec![length]], 1, length).unwrap();
        assert_eq!(filtration.simplices()[2].birth(), &length);
    }
    let too_far = vietoris_rips(&[vec![-f64::MAX], vec![f64::MAX]], 1, f64::MAX).unwrap();
    assert_eq!(too_far.simplices().len(), 2);
}

#[test]
fn rips_from_four_cycle_distances_retains_its_persistence_interval() {
    let distances = [
        vec![0.0, 1.0, 2.0, 1.0],
        vec![1.0, 0.0, 1.0, 2.0],
        vec![2.0, 1.0, 0.0, 1.0],
        vec![1.0, 2.0, 1.0, 0.0],
    ];
    let filtration = vietoris_rips_from_distances(&distances, 2, 2.0).unwrap();
    let diagram = both_reductions(&filtration, 2);
    let cycle = diagram.in_degree(1);
    assert_eq!(cycle.len(), 1);
    assert_eq!(cycle[0].birth(), &1.0);
    assert_eq!(cycle[0].death(), Some(&2.0));
}

#[test]
fn exact_filtration_retains_ticks_beyond_float_precision() {
    let n = 1_i64 << 53;
    let filtration = FilteredComplex::new([
        (vec![0], q(0, 1)),
        (vec![1], q(n, 1)),
        (vec![0, 1], q(n + 1, 1)),
    ])
    .unwrap();
    let diagram = both_reductions(&filtration, 2);
    let bars = diagram.in_degree(0);
    assert_eq!(bars.len(), 2);
    assert_eq!(bars[1].birth(), &q(n, 1));
    assert_eq!(bars[1].death(), Some(&q(n + 1, 1)));
}

#[test]
fn rational_builders_preserve_scale_and_exact_pairs() {
    let points = exact_points(&[[1, 0], [0, 1], [-1, 0], [0, -1]]);
    let rips = vietoris_rips_squared_exact(&points, 2, q(4, 1)).unwrap();
    let diagram = both_reductions(&rips, 3);
    assert_eq!(diagram.in_degree(1).len(), 1);
    let cycle = &diagram.in_degree(1)[0];
    assert_eq!(cycle.birth(), &q(2, 1));
    assert_eq!(cycle.death(), Some(&q(4, 1)));

    let fine = BigRational::new(1.into(), BigInt::from(1) << 80);
    let scale = q(1, 1) + &fine;
    let distances = [
        vec![BigRational::zero(), scale.clone()],
        vec![scale.clone(), BigRational::zero()],
    ];
    let connected = vietoris_rips_from_distances_exact(&distances, 1, scale.clone()).unwrap();
    let disconnected = vietoris_rips_from_distances_exact(&distances, 1, q(1, 1)).unwrap();
    assert_eq!(
        both_reductions(&connected, 2).in_degree(0)[0].death(),
        Some(&scale)
    );
    assert_eq!(
        both_reductions(&disconnected, 2)
            .in_degree(0)
            .iter()
            .filter(|bar| bar.death().is_none())
            .count(),
        2
    );
}

#[test]
fn projective_plane_detects_characteristic_and_orientation() {
    let facets = [
        [1, 2, 3],
        [1, 2, 4],
        [1, 3, 5],
        [1, 4, 6],
        [1, 5, 6],
        [2, 3, 6],
        [2, 4, 5],
        [2, 5, 6],
        [3, 4, 5],
        [3, 4, 6],
    ];
    let vertices = (1..=6).map(|i| (vec![i], 0.0));
    let edges = (1..=6).flat_map(|i| ((i + 1)..=6).map(move |j| (vec![i, j], 0.0)));
    let triangles = facets.into_iter().map(|t| (t.to_vec(), 0.0));
    let complex = FilteredComplex::new(vertices.chain(edges).chain(triangles)).unwrap();
    let mod_two = both_reductions(&complex, 2);
    assert_eq!(mod_two.in_degree(1).len(), 1);
    assert_eq!(mod_two.in_degree(2).len(), 1);
    assert_eq!(mod_two.in_degree(1)[0].death(), None);
    assert_eq!(mod_two.in_degree(2)[0].death(), None);
    let mod_odd = both_reductions(&complex, 18_446_744_073_709_551_557);
    assert!(mod_odd.in_degree(1).is_empty());
    assert!(mod_odd.in_degree(2).is_empty());
    assert!(matches!(
        complex.persistent_homology(15, PersistenceAlgorithm::Standard),
        Err(TopologyError::InvalidPrime(15))
    ));
}

#[test]
fn cech_distinguishes_pairwise_overlap_from_common_intersection() {
    let points = exact_points(&[[0, 0], [2, 0], [1, 2]]);
    let clipped = cech_squared_exact(&points, 2, q(3, 2)).unwrap();
    assert_eq!(clipped.simplices().len(), 6);
    assert_eq!(both_reductions(&clipped, 13).in_degree(1)[0].death(), None);
    let filled = cech_squared_exact(&points, 2, q(25, 16)).unwrap();
    let diagram = both_reductions(&filled, 13);
    let cycle = &diagram.in_degree(1)[0];
    assert_eq!(cycle.birth(), &q(5, 4));
    assert_eq!(cycle.death(), Some(&q(25, 16)));
}

#[test]
fn cech_supports_obtuse_degenerate_and_four_point_balls() {
    let points = exact_points(&[[0, 0], [4, 0], [1, 1], [1, 0], [1, 0]]);
    let obtuse = cech_squared_exact(&points, 4, q(4, 1)).unwrap();
    assert_eq!(obtuse.simplices().len(), 31);
    assert_eq!(obtuse.simplices().last().unwrap().birth(), &q(4, 1));
    let tetrahedron = exact_points(&[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]);
    let cech = cech_squared_exact(&tetrahedron, 3, q(3, 1)).unwrap();
    let diagram = both_reductions(&cech, 7);
    assert_eq!(diagram.in_degree(2).len(), 1);
    assert_eq!(diagram.in_degree(2)[0].birth(), &q(8, 3));
    assert_eq!(diagram.in_degree(2)[0].death(), Some(&q(3, 1)));
}

#[test]
fn cancelled_gram_factorization_is_not_an_invalid_distance_matrix() {
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            cech_from_squared_distances_exact(&[vec![q(0, 1)]], 0, q(0, 1)),
            Err(TopologyError::Cancelled(_))
        ));
    });
}

#[test]
fn exact_cech_distance_constructor_verifies_the_euclidean_gram_matrix() {
    let equilateral = vec![
        vec![q(0, 1), q(1, 1), q(1, 1)],
        vec![q(1, 1), q(0, 1), q(1, 1)],
        vec![q(1, 1), q(1, 1), q(0, 1)],
    ];
    let complex = cech_from_squared_distances_exact(&equilateral, 2, q(1, 3)).unwrap();
    assert_eq!(complex.simplices().last().unwrap().birth(), &q(1, 3));

    let points = exact_points(&[[1, 1, 1], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]);
    let distances: Vec<Vec<BigRational>> = points
        .iter()
        .map(|a| {
            points
                .iter()
                .map(|b| a.iter().zip(b).map(|(x, y)| (x - y).pow(2)).sum())
                .collect()
        })
        .collect();
    let from_points = cech_squared_exact(&points, 4, q(3, 1)).unwrap();
    let from_distances = cech_from_squared_distances_exact(&distances, 4, q(3, 1)).unwrap();
    assert_eq!(from_points, from_distances);

    for invalid in [
        [[0, 1, 16], [1, 0, 1], [16, 1, 0]],
        [[0, 0, 1], [0, 0, 4], [1, 4, 0]],
    ] {
        assert!(matches!(
            cech_from_squared_distances_exact(&exact_points(&invalid), 2, q(8, 1)),
            Err(TopologyError::InvalidDistanceMatrix)
        ));
    }
    assert!(matches!(
        cech_from_squared_distances_exact(&equilateral, 2, q(-1, 3)),
        Err(TopologyError::InvalidDistanceMatrix)
    ));
    assert!(
        cech_from_squared_distances_exact(&[], 3, q(1, 1))
            .unwrap()
            .simplices()
            .is_empty()
    );
}

#[test]
fn float_cech_distance_constructor_requires_an_exact_euclidean_matrix() {
    let points = [vec![0.0, 0.0], vec![2.0, 0.0], vec![1.0, 2.0]];
    let distances = [
        vec![0.0, 4.0, 5.0],
        vec![4.0, 0.0, 5.0],
        vec![5.0, 5.0, 0.0],
    ];
    let from_points = cech(&points, 2, 1.25).unwrap();
    let from_distances = cech_from_squared_distances(&distances, 2, 1.25).unwrap();
    assert_eq!(from_points, from_distances);
    let too_far = 4.0_f64.next_up();
    let distorted = [
        vec![0.0, 1.0, too_far],
        vec![1.0, 0.0, 1.0],
        vec![too_far, 1.0, 0.0],
    ];
    assert!(matches!(
        cech_from_squared_distances(&distorted, 2, 2.0),
        Err(TopologyError::InvalidDistanceMatrix)
    ));
    assert!(matches!(
        cech_from_squared_distances(&distances, 2, f64::INFINITY),
        Err(TopologyError::InvalidDistanceMatrix)
    ));
}

#[test]
fn float_cech_rounds_radius_without_overflow_or_underflow_of_its_square() {
    for radius in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)] {
        let points = [vec![-radius], vec![radius]];
        let complex = cech(&points, 1, radius).unwrap();
        assert_eq!(complex.simplices()[2].birth().to_bits(), radius.to_bits());
        let clipped = cech(&points, 1, f64::from_bits(radius.to_bits() - 1)).unwrap();
        assert_eq!(clipped.simplices().len(), 2);
    }
    let points = [vec![0.0], vec![f64::from_bits(1)]];
    let halfway = cech(&points, 1, f64::from_bits(1)).unwrap();
    assert_eq!(halfway.simplices()[2].birth().to_bits(), 0);
}

#[test]
fn metric_builders_reject_bad_inputs_and_support_empty_clouds() {
    for cutoff in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(matches!(
            vietoris_rips(&[], 3, cutoff),
            Err(TopologyError::InvalidPointCloud)
        ));
        assert!(matches!(
            cech(&[], 3, cutoff),
            Err(TopologyError::InvalidPointCloud)
        ));
    }
    assert!(matches!(
        cech(&[vec![1.0], vec![]], 1, 2.0),
        Err(TopologyError::InvalidPointCloud)
    ));
    assert!(matches!(
        vietoris_rips(&[vec![f64::INFINITY]], 0, 1.0),
        Err(TopologyError::InvalidPointCloud)
    ));
    for distances in [
        vec![vec![0.0], vec![1.0]],
        vec![vec![1.0]],
        vec![vec![0.0, 2.0], vec![1.0, 0.0]],
        vec![vec![0.0, -1.0], vec![-1.0, 0.0]],
        vec![vec![0.0, f64::INFINITY], vec![f64::INFINITY, 0.0]],
    ] {
        assert!(matches!(
            vietoris_rips_from_distances(&distances, 1, 4.0),
            Err(TopologyError::InvalidDistanceMatrix)
        ));
    }
    assert!(cech(&[], usize::MAX, 1.0).unwrap().simplices().is_empty());
    assert!(
        vietoris_rips_from_distances(&[], usize::MAX, 1.0)
            .unwrap()
            .simplices()
            .is_empty()
    );
}

#[test]
fn matching_respects_grade_and_trades_off_diagonal_costs() {
    let left = PersistenceDiagram::new([(1, 0.0, Some(4.0))]).unwrap();
    let right = PersistenceDiagram::new([(1, 3.0, Some(7.0))]).unwrap();
    assert_eq!(bottleneck_distance(&left, &right).unwrap(), 2.0);
    assert_eq!(wasserstein_distance(&left, &right, 1.0).unwrap(), 3.0);
    assert!((wasserstein_distance(&left, &right, 2.0).unwrap() - 8.0_f64.sqrt()).abs() < 1e-14);
    let other_degree = PersistenceDiagram::new([(0, 0.0, Some(4.0))]).unwrap();
    assert_eq!(bottleneck_distance(&left, &other_degree).unwrap(), 2.0);
    assert_eq!(
        wasserstein_distance(&left, &other_degree, 1.0).unwrap(),
        4.0
    );
    assert_eq!(bottleneck_distance(&left, &left).unwrap(), 0.0);
}

#[test]
fn essential_multiplicity_and_floating_distance_ranges() {
    let left = PersistenceDiagram::new([(0, 4.0, None), (0, 0.0, None)]).unwrap();
    let right = PersistenceDiagram::new([(0, 3.0, None), (0, 2.0, None)]).unwrap();
    assert_eq!(bottleneck_distance(&left, &right).unwrap(), 2.0);
    assert_eq!(wasserstein_distance(&left, &right, 1.0).unwrap(), 3.0);
    let different = PersistenceDiagram::new([(0, 4.0, None), (1, 0.0, None)]).unwrap();
    assert_eq!(
        bottleneck_distance(&left, &different).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        wasserstein_distance(&left, &different, 1.5).unwrap(),
        f64::INFINITY
    );
    assert!(matches!(
        wasserstein_distance(&left, &right, f64::NAN),
        Err(TopologyError::InvalidWassersteinOrder)
    ));
    assert!(matches!(
        PersistenceDiagram::new([(0, 0.0, Some(-1.0))]),
        Err(TopologyError::InvalidPersistenceInterval)
    ));
    assert!(matches!(
        PersistenceDiagram::new([(0, 0.0, Some(f64::INFINITY))]),
        Err(TopologyError::InvalidPersistenceInterval)
    ));
    let empty = PersistenceDiagram::new([]).unwrap();
    for radius in [f64::MAX, 1e200, 1e-200] {
        let one = PersistenceDiagram::new([(0, -radius, Some(radius))]).unwrap();
        assert_eq!(bottleneck_distance(&one, &empty).unwrap(), radius);
        assert_eq!(wasserstein_distance(&one, &empty, 2.0).unwrap(), radius);
    }
}

fn exact_points<const D: usize>(points: &[[i64; D]]) -> Vec<Vec<BigRational>> {
    points
        .iter()
        .map(|point| point.iter().map(|&x| q(x, 1)).collect())
        .collect()
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn both_reductions<F: FiltrationValue + std::fmt::Debug>(
    complex: &FilteredComplex<F>,
    prime: u64,
) -> PersistenceDiagram<F> {
    let standard = complex
        .persistent_homology(prime, PersistenceAlgorithm::Standard)
        .unwrap();
    let clearing = complex
        .persistent_homology(prime, PersistenceAlgorithm::Clearing)
        .unwrap();
    assert_eq!(standard, clearing);
    standard
}
