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

#[test]
fn knot_cancellation_and_unrepresentable_cubes_are_not_caller_limits() {
    let limits = KnotsLimits::unbounded().with_max_crossings(usize::MAX);
    let large = closure(2, vec![1; usize::BITS as usize]);
    assert!(matches!(
        large.kauffman_bracket(limits),
        Err(TopologyError::SizeOverflow)
    ));
    let link = closure(2, [1; 17]);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            link.kauffman_bracket(KnotsLimits::default()),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            link.homfly_pt(limits),
            Err(TopologyError::Cancelled(_))
        ));
    });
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

#[test]
fn sparse_khovanov_scales_through_odd_two_strand_torus_knots() {
    for crossings in [5, 7, 9] {
        let link = closure(2, vec![1; crossings]);
        // Every saddle has at most two nonzero images per source. Dense
        // storage already exceeds this budget by orders of magnitude at T(2,9).
        let budget = 2 * crossings * (3_usize.pow(crossings as u32) + 3);
        let limits = KnotsLimits::unbounded().with_max_matrix_entries(budget);
        let kh = link.khovanov(limits).unwrap();
        let groups = kh.integral_homology().unwrap();
        assert_eq!(
            groups.values().map(|g| g.betti()).sum::<usize>(),
            crossings + 1
        );
        let torsion: Vec<_> = groups.values().flat_map(|g| g.torsion()).cloned().collect();
        assert_eq!(torsion, vec![BigInt::from(2); crossings / 2]);
        for (prime, expected) in [(2, 2 * crossings), (3, crossings + 1)] {
            let ranks = kh.modular_homology(prime).unwrap();
            assert_eq!(ranks.values().sum::<usize>(), expected);
        }
        let jones = link.jones_in_khovanov_variable(limits).unwrap();
        let mut expected = LaurentPolynomial::default();
        for ([degree], value) in jones.terms() {
            expected.add_term([degree + 1], value.clone());
            expected.add_term([degree - 1], value.clone());
        }
        assert_eq!(kh.euler_characteristic(), &expected);
    }
}

#[test]
fn khovanov_sparse_storage_limits_and_lazy_signed_differential() {
    let link = closure(2, [1]);
    let limits = KnotsLimits::default();
    assert!(matches!(
        link.khovanov(limits.with_max_matrix_entries(2)),
        Err(TopologyError::KnotLimit {
            resource: "Khovanov matrix entries",
            limit: 2
        })
    ));
    let kh = link.khovanov(limits.with_max_matrix_entries(3)).unwrap();
    let before = kh.clone();
    let saddle = kh.differential(0, 1).unwrap();
    assert_eq!((saddle.rows(), saddle.cols()), (1, 2));
    assert_eq!(saddle.as_slice(), &[1.into(), 1.into()]);
    assert_eq!(kh, before);
    // A negative kink splits one circle. Two unaffected circles supply
    // four labelings, each with the three comultiplication incidences.
    let split = closure(4, [-1]);
    assert!(matches!(
        split.khovanov(limits.with_max_matrix_entries(11)),
        Err(TopologyError::KnotLimit {
            resource: "Khovanov matrix entries",
            limit: 11
        })
    ));
    split.khovanov(limits.with_max_matrix_entries(12)).unwrap();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            link.khovanov(limits),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            kh.integral_homology(),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            kh.modular_homology(2),
            Err(TopologyError::Cancelled(_))
        ));
    });
}

#[test]
fn binary_khovanov_scales_to_large_braids_and_respects_mirror_duality() {
    let limits = KnotsLimits::unbounded();
    for (strands, turns, dimension) in [(3, 5, 14), (3, 7, 18), (4, 5, 26)] {
        let generators: Vec<_> = (1..strands).collect();
        let link = closure(strands as usize, generators.repeat(turns as usize));
        let complex = link.khovanov(limits).unwrap();
        let ranks = complex.modular_homology(2).unwrap();
        assert_eq!(ranks.values().sum::<usize>(), dimension);
        // Closed torus-knot formula for (1 - q⁴)χ, independent of the
        // resolution and circle labeling used for both Jones and Khovanov.
        let mut numerator = LaurentPolynomial::default();
        for (&(i, j), &rank) in &ranks {
            let weight = BigInt::from(rank);
            let signed = if i % 2 == 0 { weight } else { -weight };
            numerator.add_term([j], signed.clone());
            numerator.add_term([j + 4], -signed);
        }
        let shift = (strands - 1) * (turns - 1);
        let mut expected = LaurentPolynomial::default();
        for (k, sign) in [
            (0, 1),
            (strands + 1, -1),
            (turns + 1, -1),
            (strands + turns, 1),
        ] {
            for offset in [-1, 1] {
                expected.add_term([shift + 2 * k + offset], sign.into());
            }
        }
        assert_eq!(numerator, expected);
    }

    let word = [1, -2].repeat(5).into_iter().chain([1, 1]);
    let alternating = closure(3, word.clone());
    let mut mirrored = closure(3, word.map(|x| -x)).pd_code();
    mirrored.rotate_left(5);
    let mirror = LinkDiagram::from_pd(&mirrored, 0).unwrap();
    let ranks = alternating
        .khovanov(limits)
        .unwrap()
        .modular_homology(2)
        .unwrap();
    let dual = mirror
        .khovanov(limits)
        .unwrap()
        .modular_homology(2)
        .unwrap();
    assert_eq!(ranks.values().sum::<usize>(), 462);
    assert_eq!(
        dual,
        ranks.into_iter().map(|((i, j), n)| ((-i, -j), n)).collect()
    );
}

#[test]
fn modular_clearing_agrees_with_integral_universal_coefficients() {
    for link in [
        closure(3, [1, 2, 1, 2, 1, 2, 1, 2]),
        closure(4, [1, -2, 1, -2, 1]),
        closure(3, [-1, -1, -1]),
        closure(4, []),
    ] {
        let complex = link.khovanov(KnotsLimits::unbounded()).unwrap();
        let integral = complex.integral_homology().unwrap();
        for prime in [2_u64, 3, 5] {
            let mut expected = BTreeMap::<_, usize>::new();
            for (&(i, j), group) in &integral {
                let torsion = group
                    .torsion()
                    .iter()
                    .filter(|n| (*n % prime).is_zero())
                    .count();
                if group.betti() + torsion != 0 {
                    *expected.entry((i, j)).or_default() += group.betti() + torsion;
                }
                if torsion != 0 {
                    *expected.entry((i - 1, j)).or_default() += torsion;
                }
            }
            assert_eq!(complex.modular_homology(prime).unwrap(), expected);
        }
    }
}
