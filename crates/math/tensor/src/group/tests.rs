use std::collections::BTreeSet;

use super::*;
use crate::model::TensorHead;

#[test]
fn signed_permutations_compose_on_the_left_and_invert() {
    let p = signed([1, 0, 2], Sign::Negative);
    let q = signed([1, 2, 0], Sign::Positive);
    let identity = SignedPermutation::identity(3);

    assert_eq!(p.compose(&q), signed([0, 2, 1], Sign::Negative));
    assert_eq!(q.compose(&p), signed([2, 1, 0], Sign::Negative));
    assert_eq!(p.compose(&p.inverse()), identity);
    assert_eq!(q.inverse().compose(&q), identity);
    assert_eq!(q.inverse(), signed([2, 0, 1], Sign::Positive));
}

#[test]
#[should_panic(expected = "signed permutation composition requires equal degrees")]
fn composition_rejects_mismatched_degrees() {
    SignedPermutation::identity(2).compose(&SignedPermutation::identity(3));
}

#[test]
fn symmetric_group_order_and_transversals_at_degree_64() {
    let degree = 64;
    let mut swap: Vec<_> = (0..degree).collect();
    swap.swap(0, 1);
    let cycle: Vec<_> = (1..degree).chain([0]).collect();
    let group = SignedPermutationGroup::new(
        degree,
        &[
            signed(swap.clone(), Sign::Negative),
            signed(cycle, Sign::Negative),
        ],
    )
    .unwrap();

    assert_eq!(group.base(), 0..degree);
    assert_eq!(group.order(), factorial(degree));
    assert!(!group.has_negative_identity());
    assert!(group.contains(&signed(swap.clone(), Sign::Negative)));
    assert!(!group.contains(&signed(swap, Sign::Positive)));
    assert!(!group.contains(&SignedPermutation::identity(degree - 1)));
    for level in group.base() {
        assert_eq!(group.transversal(level).len(), degree - level);
    }
}

#[test]
fn hyperoctahedral_group_order_at_degree_64() {
    let pairs = 32;
    let degree = 2 * pairs;
    let mut flip: Vec<_> = (0..degree).collect();
    flip.swap(0, 1);
    let mut pair_swap: Vec<_> = (0..degree).collect();
    pair_swap.swap(0, 2);
    pair_swap.swap(1, 3);
    let pair_cycle: Vec<_> = (2..degree).chain([0, 1]).collect();
    let generator = signed(flip, Sign::Negative);
    let group = SignedPermutationGroup::new(
        degree,
        &[
            generator.clone(),
            signed(pair_swap, Sign::Positive),
            signed(pair_cycle, Sign::Positive),
        ],
    )
    .unwrap();

    assert_eq!(group.order(), factorial(pairs) << pairs);
    assert!(!group.has_negative_identity());
    assert!(group.contains(&generator));
    for level in group.base() {
        let expected = if level % 2 == 0 { degree - level } else { 1 };
        assert_eq!(group.transversal(level).len(), expected);
    }
}

#[test]
fn riemann_group_has_order_eight_and_exact_chain() {
    let riemann = TensorHead::riemann("R");
    let generators = riemann.generators();
    let group = SignedPermutationGroup::new(4, generators).unwrap();

    assert_eq!(group.order(), BigUint::from(8u8));
    assert!(!group.has_negative_identity());
    assert!(!group.contains(&signed([1, 0, 2, 3], Sign::Positive)));
    assert!(!group.contains(&signed([0, 2, 1, 3], Sign::Positive)));
    assert_chain_matches_closure(&group, generators);
}

#[test]
fn schreier_residues_close_a_group_with_nontrivial_stabilizers() {
    let generators = [
        signed([1, 2, 0, 3, 4], Sign::Positive),
        signed([1, 0, 3, 2, 4], Sign::Positive),
        signed([0, 1, 2, 4, 3], Sign::Positive),
    ];
    let group = SignedPermutationGroup::new(5, &generators).unwrap();

    assert_chain_matches_closure(&group, &generators);
    assert!(
        group
            .strong_generators()
            .iter()
            .any(|g| !generators.contains(g))
    );
}

#[test]
fn odd_order_negative_generator_creates_the_sign_kernel() {
    let generators = [signed([1, 2, 0], Sign::Negative)];
    let group = SignedPermutationGroup::new(3, &generators).unwrap();
    let negative_id = signed([0, 1, 2], Sign::Negative);

    assert_eq!(group.order(), BigUint::from(6u8));
    assert!(group.has_negative_identity());
    assert!(group.contains(&negative_id));
    assert!(group.contains(&signed([1, 2, 0], Sign::Positive)));
    assert!(!group.contains(&signed([1, 0, 2], Sign::Positive)));
    assert_chain_matches_closure(&group, &generators);
}

#[test]
fn trivial_levels_and_degree_zero_handle_the_sign_kernel() {
    let group = SignedPermutationGroup::new(4, &[]).unwrap();
    let identity = SignedPermutation::identity(4);
    assert_eq!(group.order(), BigUint::from(1u8));
    assert_eq!(group.degree(), 4);
    for level in group.base() {
        assert!(group.transversal(level).eq([&identity]));
        assert_eq!(group.transporter(level, level), Some(&identity));
        assert_eq!(group.transporter(level, 4), None);
    }
    assert_eq!(group.transporter(group.degree(), 0), None);

    let empty_negative_id = signed([], Sign::Negative);
    let unsigned = SignedPermutationGroup::new(0, &[]).unwrap();
    let signed = SignedPermutationGroup::new(0, std::slice::from_ref(&empty_negative_id)).unwrap();
    assert_eq!(unsigned.order(), BigUint::from(1u8));
    assert_eq!(signed.order(), BigUint::from(2u8));
    assert!(!unsigned.contains(&empty_negative_id));
    assert!(signed.contains(&empty_negative_id));
    assert!(signed.contains(&SignedPermutation::identity(0)));
}

#[test]
fn group_construction_rejects_mismatched_generators() {
    assert!(matches!(
        SignedPermutationGroup::new(3, &[SignedPermutation::identity(2)]),
        Err(TensorError::GeneratorRank {
            expected: 3,
            actual: 2
        })
    ));
}

fn assert_chain_matches_closure(group: &SignedPermutationGroup, generators: &[SignedPermutation]) {
    let degree = group.degree();
    let brute = closure(degree, generators);
    assert_eq!(group.order(), BigUint::from(brute.len()));
    assert!(brute.iter().all(|p| group.contains(p)));

    let same_group = SignedPermutationGroup::new(degree, generators).unwrap();
    assert_eq!(group.strong_generators(), same_group.strong_generators());
    for level in 0..=degree {
        let expected: BTreeSet<_> = brute.iter().filter(|p| fixes(p, level)).cloned().collect();
        let strong: Vec<_> = group
            .strong_generators()
            .iter()
            .filter(|p| fixes(p, level))
            .cloned()
            .collect();
        assert_eq!(closure(degree, &strong), expected);
        if level == degree {
            break;
        }
        let orbit: BTreeSet<_> = expected.iter().map(|p| p.images()[level]).collect();
        let reps = group.transversal(level);
        assert_eq!(orbit.len(), reps.len());
        assert!(group.transversal(level).all(|p| expected.contains(p)));
        assert_eq!(orbit, reps.map(|p| p.images()[level]).collect());
        assert!(group.transversal(level).eq(same_group.transversal(level)));
        for point in 0..degree {
            let rep = group.transporter(level, point);
            assert_eq!(rep.is_some(), orbit.contains(&point));
            if let Some(rep) = rep {
                assert!(expected.contains(rep));
                assert_eq!(rep.images()[level], point);
            }
        }
    }
}

fn closure(degree: usize, generators: &[SignedPermutation]) -> BTreeSet<SignedPermutation> {
    let identity = SignedPermutation::identity(degree);
    let mut remaining = vec![identity.clone()];
    let mut seen = BTreeSet::from([identity]);
    while let Some(p) = remaining.pop() {
        for generator in generators {
            let product = generator.compose(&p);
            if seen.insert(product.clone()) {
                remaining.push(product);
            }
        }
    }
    seen
}

fn fixes(permutation: &SignedPermutation, prefix: usize) -> bool {
    permutation.images()[..prefix].iter().copied().eq(0..prefix)
}

fn factorial(n: usize) -> BigUint {
    (1..=n).fold(BigUint::from(1u8), |product, k| product * k)
}

fn signed(images: impl Into<Vec<usize>>, sign: Sign) -> SignedPermutation {
    SignedPermutation::new(images, sign).unwrap()
}
