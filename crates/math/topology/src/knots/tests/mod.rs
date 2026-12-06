use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;

use crate::TopologyError;

use super::{BraidWord, CrossingSign, KnotsLimits, LaurentPolynomial, LinkDiagram, PdCrossing};

#[test]
fn artin_relations_word_problem_and_markov_moves() {
    let limits = KnotsLimits::default();
    let a = BraidWord::new(4, [1, 2, 1, 3]).unwrap();
    let b = BraidWord::new(4, [2, 1, 2, 3]).unwrap();
    assert!(a.equivalent(&b, limits).unwrap());
    let a = BraidWord::new(4, [1, 3]).unwrap();
    let b = BraidWord::new(4, [3, 1]).unwrap();
    assert!(a.equivalent(&b, limits).unwrap());
    let c = BraidWord::new(4, [1, 2]).unwrap();
    let d = BraidWord::new(4, [2, 1]).unwrap();
    assert!(!c.equivalent(&d, limits).unwrap());
    let identity = BraidWord::new(4, []).unwrap();
    assert!(
        c.multiply(&c.inverse())
            .unwrap()
            .equivalent(&identity, limits)
            .unwrap()
    );
    assert!(matches!(
        BraidWord::new(2, [i32::MIN]),
        Err(TopologyError::InvalidBraidWord { .. })
    ));
    assert!(matches!(
        c.equivalent(&d, limits.with_max_artin_letters(1)),
        Err(TopologyError::KnotLimit { .. })
    ));

    let trefoil = BraidWord::new(2, [1; 3]).unwrap();
    let initial = trefoil.closure().unwrap();
    let jones = initial.jones(limits).unwrap();
    let kh = initial
        .khovanov(limits)
        .unwrap()
        .integral_homology()
        .unwrap();
    for sign in [CrossingSign::Positive, CrossingSign::Negative] {
        let stabilized = trefoil.stabilize(sign).unwrap();
        let conjugator = BraidWord::new(3, [1]).unwrap();
        let conjugate = conjugator
            .multiply(&stabilized)
            .unwrap()
            .multiply(&conjugator.inverse())
            .unwrap();
        for changed in [stabilized, conjugate] {
            let closure = changed.closure().unwrap();
            assert_eq!(closure.jones(limits).unwrap(), jones);
            assert_eq!(
                closure
                    .khovanov(limits)
                    .unwrap()
                    .integral_homology()
                    .unwrap(),
                kh
            );
        }
    }
}

#[test]
fn planar_data_round_trips_and_rejects_virtual_crossings() {
    let link = closure(3, [1, -2, 1, -2]);
    assert_eq!(
        closure(i32::MAX as usize, [1]).free_circles(),
        i32::MAX as usize - 2
    );
    assert_eq!(
        LinkDiagram::from_pd(&link.pd_code(), link.free_circles()).unwrap(),
        link
    );
    let positive = CrossingSign::Positive;
    assert_eq!(
        LinkDiagram::from_pd(&[PdCrossing::new(positive, [0, 0, 1, 1])], 0),
        Err(TopologyError::InvalidLinkDiagram)
    );
    assert_eq!(
        LinkDiagram::from_pd(&[PdCrossing::new(positive, [0, 1, 0, 1])], 0),
        Err(TopologyError::NonPlanarLinkDiagram)
    );
}

#[test]
fn unknot_and_hopf_link_have_exact_bracket_jones_and_homology() {
    let limits = KnotsLimits::default();
    let unknot = closure(1, []);
    assert_terms(&unknot.kauffman_bracket(limits).unwrap(), &[(0, 1)]);
    assert_terms(&unknot.jones(limits).unwrap(), &[(0, 1)]);
    let kh = unknot.khovanov(limits).unwrap();
    assert_eq!(
        kh.modular_homology(2).unwrap(),
        BTreeMap::from([((0, -1), 1), ((0, 1), 1)])
    );
    assert!(matches!(
        kh.modular_homology(6),
        Err(TopologyError::InvalidPrime(6))
    ));
    assert_terms(kh.euler_characteristic(), &[(-1, 1), (1, 1)]);

    let hopf = closure(2, [1, 1]);
    assert_eq!(hopf.writhe(), 2);
    assert_terms(
        &hopf.kauffman_bracket(limits).unwrap(),
        &[(-4, -1), (4, -1)],
    );
    assert_terms(&hopf.jones(limits).unwrap(), &[(1, -1), (5, -1)]);
    let kh = hopf.khovanov(limits).unwrap();
    assert_eq!(
        kh.modular_homology(3).unwrap(),
        BTreeMap::from([((0, 0), 1), ((0, 2), 1), ((2, 4), 1), ((2, 6), 1)])
    );
    assert_terms(kh.euler_characteristic(), &[(0, 1), (2, 1), (4, 1), (6, 1)]);
}

#[test]
fn trefoils_distinguished_by_jones_and_integral_khovanov_with_two_torsion() {
    let limits = KnotsLimits::default();
    let right = closure(2, [1; 3]);
    let left = closure(2, [-1; 3]);
    assert_terms(&right.jones(limits).unwrap(), &[(2, 1), (6, 1), (8, -1)]);
    assert_terms(&left.jones(limits).unwrap(), &[(-8, -1), (-6, 1), (-2, 1)]);
    let kh_right = right.khovanov(limits).unwrap();
    let kh_left = left.khovanov(limits).unwrap();
    let groups = kh_right.integral_homology().unwrap();
    let left_groups = kh_left.integral_homology().unwrap();
    let betti = [((0, 1), 1), ((0, 3), 1), ((2, 5), 1), ((3, 9), 1)];
    assert_eq!(kh_right.modular_homology(3).unwrap(), BTreeMap::from(betti));
    assert_eq!(groups.len(), 5);
    for (degree, rank) in betti {
        assert_eq!(groups[&degree].betti(), rank);
        assert_eq!(left_groups[&(-degree.0, -degree.1)].betti(), rank);
    }
    assert_eq!(groups[&(3, 7)].torsion(), &[BigInt::from(2)]);
    assert_eq!(left_groups[&(-2, -7)].torsion(), &[BigInt::from(2)]);
    let mod_two = kh_right.modular_homology(2).unwrap();
    assert_eq!(mod_two.len(), 6);
    assert_eq!(mod_two[&(3, 7)], 1);
    assert_eq!(mod_two[&(2, 7)], 1);
    let d0 = kh_right.differential(0, 3).unwrap();
    let d1 = kh_right.differential(1, 3).unwrap();
    assert!(
        d1.multiply(d0)
            .unwrap()
            .as_slice()
            .iter()
            .all(Zero::is_zero)
    );
}

#[test]
fn figure_eight_amphichirality_and_cinquefoil() {
    let limits = KnotsLimits::default();
    let diagram = closure(3, [1, -2, 1, -2]);
    assert_terms(
        &diagram.jones(limits).unwrap(),
        &[(-4, 1), (-2, -1), (0, 1), (2, -1), (4, 1)],
    );
    let kh = diagram.khovanov(limits).unwrap();
    assert_terms(kh.euler_characteristic(), &[(-5, 1), (5, 1)]);
    let dimensions = kh.modular_homology(2).unwrap();
    assert_eq!(dimensions.values().sum::<usize>(), 10);
    for (&(i, j), rank) in &dimensions {
        assert_eq!(&dimensions[&(-i, -j)], rank);
    }
    let cinquefoil = closure(2, [1; 5]);
    assert_terms(
        &cinquefoil.jones(limits).unwrap(),
        &[(4, 1), (8, 1), (10, -1), (12, 1), (14, -1)],
    );
    assert_terms(
        &cinquefoil.conway(limits).unwrap(),
        &[(0, 1), (2, 3), (4, 1)],
    );
    let kh = cinquefoil
        .khovanov(limits)
        .unwrap()
        .integral_homology()
        .unwrap();
    assert_eq!(kh.values().map(|g| g.betti()).sum::<usize>(), 6);
    assert_eq!(
        kh.values().flat_map(|g| g.torsion()).collect::<Vec<_>>(),
        vec![&2.into(), &2.into()]
    );
}

#[test]
fn exact_link_algorithms_reject_excess_work() {
    let limits = KnotsLimits::default();
    let link = closure(2, [1, 1, 1]);
    for result in [
        link.khovanov(limits.with_max_crossings(2)),
        link.khovanov(limits.with_max_khovanov_generators(3)),
        link.khovanov(limits.with_max_matrix_entries(0)),
    ] {
        assert!(matches!(result, Err(TopologyError::KnotLimit { .. })));
    }
    let unlink = LinkDiagram::from_pd(&[], 3).unwrap();
    assert!(matches!(
        unlink.kauffman_bracket(limits.with_max_polynomial_terms(2)),
        Err(TopologyError::KnotLimit { .. })
    ));
}

fn closure(strands: usize, letters: impl IntoIterator<Item = i32>) -> LinkDiagram {
    BraidWord::new(strands, letters).unwrap().closure().unwrap()
}

fn assert_terms(polynomial: &LaurentPolynomial<1>, expected: &[(i32, i32)]) {
    let expected = expected
        .iter()
        .map(|&(degree, coefficient)| ([degree], coefficient.into()))
        .collect();
    assert_eq!(polynomial.terms(), &expected);
}
