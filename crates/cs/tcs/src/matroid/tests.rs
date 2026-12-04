use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::modular::Zp64;
use symrs_algebra::{Monomial, UniPolynomial};

use super::*;
use crate::graph::UndirectedGraph;
use crate::spectral_graph::{WeightedGraph, chromatic_polynomial, tutte_polynomial};

#[test]
fn presentations_agree_and_return_canonical_labels() {
    let limits = TcsLimits::default();
    let ground = [20, 10, 30];
    let bases = [vec![30, 20], vec![10, 30], vec![10, 20]];
    let circuits = [vec![30, 20, 10]];
    let independent = [
        vec![],
        vec![10],
        vec![20],
        vec![30],
        vec![10, 20],
        vec![10, 30],
        vec![20, 30],
    ];
    let uniform = Matroid::from_rank_oracle(&ground, |subset| subset.len().min(2), limits).unwrap();
    assert_eq!(
        Matroid::from_bases(&ground, &bases, limits).unwrap(),
        uniform
    );
    assert_eq!(
        Matroid::from_independent_sets(&ground, &independent, limits).unwrap(),
        uniform
    );
    assert_eq!(
        Matroid::from_circuits(&ground, &circuits, limits).unwrap(),
        uniform
    );
    assert_eq!(uniform.ground_set(), &[10, 20, 30]);
    assert_eq!(
        uniform.flats(limits).unwrap(),
        [vec![], vec![10], vec![20], vec![30], vec![10, 20, 30]]
    );
    assert_eq!(uniform.closure(&[30, 10]).unwrap(), vec![10, 20, 30]);
    assert_eq!(
        uniform.bases(limits).unwrap(),
        [vec![10, 20], vec![10, 30], vec![20, 30]]
    );
    assert_eq!(uniform.circuits(limits).unwrap(), [vec![10, 20, 30]]);
    assert!(uniform.is_connected(limits).unwrap());
}

#[test]
fn invalid_inputs_and_resource_limits_are_not_matroids() {
    let limits = TcsLimits::default();
    let e = [0, 1, 2, 3];
    let invalid = [
        Matroid::from_bases(&e, &[], limits),
        Matroid::from_bases(&e, &[vec![0, 1], vec![2, 3]], limits),
        Matroid::from_bases(&e, &[vec![0], vec![0, 1]], limits),
        Matroid::from_independent_sets(&e, &[vec![], vec![0, 1]], limits),
        Matroid::from_independent_sets(
            &e,
            &[vec![], vec![0], vec![1], vec![2], vec![1, 2]],
            limits,
        ),
        Matroid::from_circuits(&e, &[vec![]], limits),
        Matroid::from_circuits(&e, &[vec![0], vec![0, 1]], limits),
        Matroid::from_circuits(&e, &[vec![0, 1], vec![1, 2]], limits),
        Matroid::from_circuits(&e, &[vec![0, 1], vec![1, 0]], limits),
        Matroid::from_rank_oracle(&[0, 0], |s| s.len(), limits),
        Matroid::from_rank_oracle(&e, |s| s.len() + 1, limits),
        Matroid::from_rank_oracle(&e, |s| usize::from(s.len() == 1), limits),
        Matroid::from_rank_oracle(&e, |s| usize::from(s.len() >= 2), limits),
        Matroid::from_graph_edges(2, &[(0, 2)], limits),
    ];
    for result in invalid {
        assert!(
            matches!(result, Err(TcsError::InvalidInput(_))),
            "{result:?}"
        );
    }
    let m = Matroid::from_circuits(&e, &[], limits).unwrap();
    assert!(m.rank(&[1, 1]).is_err());
    assert!(m.closure(&[4]).is_err());
    assert!(matches!(
        m.circuits(limits.with_max_states(15)),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        m.tutte_polynomial(limits.with_max_work(0)),
        Err(TcsError::LimitExceeded(_))
    ));
    let never_called =
        |_: &[usize]| -> usize { panic!("oracle called before checking resource limits") };
    assert!(matches!(
        Matroid::from_rank_oracle(&e, never_called, limits.with_max_states(15)),
        Err(TcsError::LimitExceeded(_))
    ));
    let wide: Vec<_> = (0..usize::BITS as usize).collect();
    assert!(matches!(
        Matroid::from_circuits(&wide, &[], limits),
        Err(TcsError::LimitExceeded(_))
    ));
}

#[test]
fn graphic_minors_track_parallel_edges_loops_and_labels() {
    let limits = TcsLimits::default();
    let m = Matroid::from_graph_edges(4, &[(2, 2), (0, 1), (1, 0), (1, 2)], limits).unwrap();
    assert_eq!(m.full_rank(), 2);
    assert_eq!(m.circuits(limits).unwrap(), [vec![0], vec![1, 2]]);
    assert_eq!(
        m.components(limits).unwrap(),
        [vec![0], vec![1, 2], vec![3]]
    );
    assert_eq!(m.closure(&[1]).unwrap(), vec![0, 1, 2]);
    assert_eq!(m.connectivity(&[1]).unwrap(), 1);
    assert_eq!(m.connectivity(&[0, 1, 2]).unwrap(), 0);
    assert_eq!(
        m.characteristic_polynomial(limits).unwrap(),
        UniPolynomial::zero()
    );
    let deletion = m.delete(&[2, 0], limits).unwrap();
    assert_eq!(deletion.ground_set(), &[1, 3]);
    assert_eq!(deletion.rank(&[3, 1]).unwrap(), 2);
    let contraction = m.contract(&[1], limits).unwrap();
    assert_eq!(contraction.ground_set(), &[0, 2, 3]);
    assert_eq!(contraction.circuits(limits).unwrap(), [vec![0], vec![2]]);
    let dual = m.dual(limits).unwrap();
    assert_eq!(dual.dual(limits).unwrap(), m);
    assert_eq!(
        dual.delete(&[1], limits).unwrap(),
        contraction.dual(limits).unwrap()
    );
    let empty = m.contract(&[0, 1, 2, 3], limits).unwrap();
    assert_eq!(empty.bases(limits).unwrap(), [Vec::<usize>::new()]);
    assert!(!empty.is_connected(limits).unwrap());
    assert_eq!(
        empty.characteristic_polynomial(limits).unwrap(),
        UniPolynomial::one()
    );
}

#[test]
fn k4_tutte_dual_and_chromatic_identity() {
    let limits = TcsLimits::default();
    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let graph = UndirectedGraph::new(5, &edges, limits).unwrap();
    let weighted = WeightedGraph::new(
        5,
        edges
            .into_iter()
            .map(|(u, v)| (u, v, BigRational::one()))
            .collect(),
    )
    .unwrap();
    let m = Matroid::from_graph(&graph, limits).unwrap();
    let tutte = m.tutte_polynomial(limits).unwrap();
    assert_eq!(
        tutte.terms.values().cloned().sum::<BigRational>(),
        integer(16)
    );
    assert_eq!(tutte, tutte_polynomial(&weighted, limits).unwrap());
    assert_eq!(m.bases(limits).unwrap().len(), 16);
    let characteristic = m.characteristic_polynomial(limits).unwrap();
    assert_eq!(characteristic.coefficients(), [-6, 11, -6, 1].map(integer));
    let q_squared = UniPolynomial::from_coefficients([0, 0, 1].map(integer));
    assert_eq!(
        characteristic.mul(&q_squared),
        chromatic_polynomial(&weighted, limits).unwrap()
    );

    // Use a non-self-dual example so swapping x and y is observable.
    let triangle = Matroid::from_graph_edges(3, &[(0, 1), (1, 2), (2, 0)], limits).unwrap();
    let original = triangle.tutte_polynomial(limits).unwrap();
    let dual = triangle
        .dual(limits)
        .unwrap()
        .tutte_polynomial(limits)
        .unwrap();
    assert_ne!(original, dual);
    assert_eq!(original.terms.len(), dual.terms.len());
    for (monomial, coefficient) in original.terms {
        assert_eq!(
            dual.terms[&Monomial(Box::new([monomial.0[1], monomial.0[0]]))],
            coefficient
        );
    }
}

#[test]
fn exact_representations_respect_order_and_field() {
    let limits = TcsLimits::default();
    let ground = [40, 20, 10, 30];
    let half = BigRational::new(1.into(), 2.into());
    let third = BigRational::new(1.into(), 3.into());
    let rows = [
        vec![half.clone(), third.clone(), integer(0), integer(0)],
        vec![integer(0), third, half, integer(0)],
    ];
    let q = Matroid::from_rational_matrix(&ground, &rows, limits).unwrap();
    let f2 = Zp64::new(2).unwrap();
    let p = Matroid::from_zp64_matrix(&ground, f2, &[vec![3, 3, 2, 0], vec![0, 3, 3, 0]], limits)
        .unwrap();
    assert_eq!(p, q);
    assert_eq!(q.circuits(limits).unwrap(), [vec![30], vec![10, 20, 40]]);
    assert_eq!(q.rank(&[20, 40]).unwrap(), 2);
    assert_eq!(q.rank(&[30, 40]).unwrap(), 1);
    assert!(Matroid::from_rational_matrix(&ground, &[vec![integer(1)]], limits).is_err());
    assert!(
        Matroid::from_rational_matrix(
            &[0],
            &[vec![BigRational::new_raw(1.into(), 0.into())]],
            limits
        )
        .is_err()
    );
    let raw = [vec![BigRational::new_raw((-2).into(), (-4).into())]];
    assert_eq!(
        Matroid::from_rational_matrix(&[0], &raw, limits)
            .unwrap()
            .full_rank(),
        1
    );
    assert!(matches!(
        Matroid::from_rational_matrix(&ground, &rows, limits.with_max_matrix_entries(7)),
        Err(TcsError::LimitExceeded(_))
    ));
    assert_eq!(
        Matroid::from_rational_matrix(&ground, &[], limits)
            .unwrap()
            .full_rank(),
        0
    );

    let two = [1, 0];
    let q = Matroid::from_rational_matrix(
        &two,
        &[vec![integer(1), integer(1)], vec![integer(1), integer(-1)]],
        limits,
    )
    .unwrap();
    let p = Matroid::from_zp64_matrix(&two, f2, &[vec![1, 1], vec![1, 1]], limits).unwrap();
    assert_eq!((q.full_rank(), p.full_rank()), (2, 1));
}

#[test]
fn intersection_uses_an_exchange_path_and_certifies_optimality() {
    let limits = TcsLimits::default();
    let e = [0, 1, 2];
    let first = Matroid::from_circuits(&e, &[vec![0, 1]], limits).unwrap();
    let second = Matroid::from_circuits(&e, &[vec![0, 2]], limits).unwrap();
    let certificate = matroid_intersection(&first, &second, limits).unwrap();
    assert_eq!(certificate.common_independent_set, [1, 2]);
    assert!(certificate.verify(&first, &second).unwrap());
    let mut tampered = certificate;
    tampered.common_independent_set.pop();
    assert!(!tampered.verify(&first, &second).unwrap());
    assert!(matches!(
        matroid_intersection(&first, &second, limits.with_max_work(0)),
        Err(TcsError::LimitExceeded(_))
    ));

    let left = Matroid::from_circuits(&e, &[vec![2]], limits).unwrap();
    let right = Matroid::from_circuits(&[2, 1, 0], &[vec![0]], limits).unwrap();
    let mut certificate = matroid_intersection(&left, &right, limits).unwrap();
    assert_eq!(certificate.common_independent_set, [1]);
    assert_eq!(certificate.rank_partition, [1, 2]);
    assert!(certificate.verify(&left, &right).unwrap());
    certificate.rank_partition.clear();
    assert!(!certificate.verify(&left, &right).unwrap());
    certificate.rank_partition = vec![1, 1];
    assert!(!certificate.verify(&left, &right).unwrap());
    let mismatched = Matroid::from_circuits(&[1, 2, 3], &[], limits).unwrap();
    assert!(certificate.verify(&left, &mismatched).is_err());
    assert!(matroid_intersection(&left, &mismatched, limits).is_err());
}

#[test]
fn intersection_matches_exhaustive_search_on_all_three_element_matroids() {
    let limits = TcsLimits::default();
    let ground = [3, 5, 9];
    let subsets: Vec<Vec<_>> = (0..8).map(|mask| labels(&ground, mask).collect()).collect();
    let matroids: Vec<_> = (0..256)
        .filter_map(|family| {
            let sets: Vec<_> = bits(family)
                .map(|bit| subsets[position(bit)].clone())
                .collect();
            Matroid::from_independent_sets(&ground, &sets, limits).ok()
        })
        .collect();
    assert_eq!(matroids.len(), 16);
    for first in &matroids {
        for second in &matroids {
            let expected = subsets
                .iter()
                .filter(|subset| {
                    first.is_independent(subset).unwrap() && second.is_independent(subset).unwrap()
                })
                .map(Vec::len)
                .max()
                .unwrap();
            let result = matroid_intersection(first, second, limits).unwrap();
            assert_eq!(result.common_independent_set.len(), expected);
            assert!(result.verify(first, second).unwrap());
        }
    }
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}
