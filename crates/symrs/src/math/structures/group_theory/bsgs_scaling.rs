//! Scaling regressions for exact permutation-group construction.

use std::collections::HashMap;

use super::BsgsGroup;
use crate::math::permutation_group::Permutation;

#[test]
fn cy6_monodromy_on_basis_orbits() {
    // The order mod 5 is 18,000,000 on the diagonal blocks times 5^6 translations.
    for (p, degree, order) in [
        (2, 13, 32u64),
        (3, 808, 25_509_168),
        (5, 18_196, 281_250_000_000),
    ] {
        let generators = cy6_action(p);
        assert_eq!(generators[0].degree(), degree);
        let group = BsgsGroup::new(degree, &generators).unwrap();
        assert_eq!(group.order(), &order.into());
        assert!(generators.iter().all(|g| group.contains(g)));
        assert!(group.contains(&generators[0].inverse()));
        if p == 5 {
            let mut orbit_sizes: Vec<_> = group.orbits().iter().map(Vec::len).collect();
            orbit_sizes.sort_unstable();
            assert_eq!(orbit_sizes, [1, 600, 625, 625, 720, 15_625]);
        }
    }
}

#[test]
fn long_cycles_require_exact_membership_on_every_point() {
    for n in [256, 4096, 65_536] {
        let shift = Permutation::new((1..n).chain([0]).collect::<Vec<_>>()).unwrap();
        let group = BsgsGroup::new(n, std::slice::from_ref(&shift)).unwrap();
        assert_eq!(group.order(), &n.into());
        let inverse = shift.inverse();
        assert!(group.contains(&inverse));
        let mut altered = inverse.images().to_vec();
        altered.swap(n - 1, n - 2);
        assert!(!group.contains(&Permutation::new(altered).unwrap()));
        let sample = group.random_element(|| u64::MAX);
        assert!(group.contains(&sample));
        assert_ne!(sample, Permutation::identity(n));
    }
}

#[test]
fn regular_translations_do_not_hide_point_stabilizers() {
    let n = 17;
    let shift = Permutation::new((1..n).chain([0]).collect::<Vec<_>>()).unwrap();
    let reflection = Permutation::new((0..n).map(|p| (n - p) % n).collect::<Vec<_>>()).unwrap();
    let group = BsgsGroup::new(n, &[shift, reflection.clone()]).unwrap();
    assert_eq!(group.order(), &(2 * n).into());
    let stabilizer = group.stabilizer(0).unwrap();
    assert_eq!(stabilizer.order(), &2u32.into());
    assert!(stabilizer.contains(&reflection));
    let elements = group.elements(2 * n).unwrap();
    assert_eq!(
        elements
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        2 * n
    );
    assert!(elements.iter().all(|element| group.contains(element)));
}

#[test]
fn dihedral_translations_are_compact_in_either_order_and_from_two_reflections() {
    for n in [2_000usize, 4_097, 8_192] {
        let shift = action(n, |i| (i + 1) % n);
        let reflection = action(n, |i| (n + 1 - i) % n);
        let shuffle = action(n, |i| i / 2 + (i % 2) * n.div_ceil(2));
        let relabel = |g| super::conjugate(&shuffle, g, &shuffle.inverse());
        for (t, f) in [(relabel(&shift), relabel(&reflection)), (shift, reflection)] {
            let ft = f.compose(&t).unwrap();
            for generators in [[&t, &f], [&f, &t], [&f, &ft], [&ft, &f]] {
                let inputs = generators.map(Permutation::clone);
                let group = BsgsGroup::new(n, &inputs).unwrap();
                assert_eq!(group.generators(), &inputs);
                assert_eq!(group.order(), &(2 * n).into());
                // One translation pair and the two-element point stabilizer.
                assert!(group.stored_transversal_pairs() <= 3);
                assert!(group.contains(&t));
                assert!(group.contains(&f));
                check_sample(&group);

                let point = t.images()[0];
                let stabilizer = group.stabilizer(point).unwrap();
                assert_eq!(stabilizer.order(), &2u32.into());
                assert!(stabilizer.contains(&t.compose(&f).unwrap()));
                assert!(!stabilizer.contains(&t));
                assert_eq!(stabilizer.stabilizer(0).unwrap().order(), &1u32.into());
            }
        }
    }
}

#[test]
fn affine_quotients_reveal_translations_without_involutions() {
    // k has order three modulo k² + k + 1. Only a quotient of the two
    // affine lifts has trivial linear part among mixed words of length two.
    let k = 50;
    let n = k * k + k + 1;
    let linear = action(n, |i| k * i % n);
    let affine = action(n, |i| (k * i + 1) % n);
    let shift = action(n, |i| (i + 1) % n);
    let group = BsgsGroup::new(n, &[affine, linear.clone()]).unwrap();
    assert_eq!(group.order(), &(3 * n).into());
    assert!(group.stored_transversal_pairs() <= 4);
    assert!(group.contains(&shift));
    assert!(group.stabilizer(0).unwrap().contains(&linear));
    check_sample(&group);
}

#[test]
fn shuffled_dihedral_and_cyclic_factors_share_a_regular_product_orbit() {
    for (n, m) in [(2_000, 4), (3_072, 6)] {
        let degree = n * m;
        let t = action(degree, |p| p / n * n + (p + 1) % n);
        let f = action(degree, |p| p / n * n + (n + 1 - p % n) % n);
        let u = action(degree, |p| (p + n) % degree);
        let ft = f.compose(&t).unwrap();
        for generators in [[&f, &u, &ft], [&u, &ft, &f], [&f, &t, &u]] {
            let group = BsgsGroup::new(degree, &generators.map(Permutation::clone)).unwrap();
            assert_eq!(group.order(), &(2 * degree).into());
            assert!(group.stored_transversal_pairs() <= 4);
            assert_eq!(group.orbit(0).unwrap().len(), degree);
            assert!(group.contains(&t.compose(&u).unwrap()));
            let stabilizer = group.stabilizer(n).unwrap();
            assert_eq!(stabilizer.order(), &2u32.into());
            assert!(stabilizer.contains(&ft));
            check_sample(&group);
        }
    }
}

#[test]
fn disjoint_dihedral_and_cyclic_orbits_both_keep_compact_transversals() {
    for (n, m) in [(2_000, 3_000), (4_096, 2_048)] {
        let degree = n + m;
        let t = action(degree, |p| if p < n { (p + 1) % n } else { p });
        let f = action(degree, |p| if p < n { (n + 1 - p) % n } else { p });
        let u = action(degree, |p| if p < n { p } else { n + (p + 1 - n) % m });
        let ft = f.compose(&t).unwrap();
        for generators in [[&u, &f, &t], [&f, &u, &ft]] {
            let group = BsgsGroup::new(degree, &generators.map(Permutation::clone)).unwrap();
            assert_eq!(group.order(), &(2 * n * m).into());
            assert!(group.stored_transversal_pairs() <= 4);
            assert!(group.contains(&t.compose(&u).unwrap()));
            check_sample(&group);
            let dihedral = group.stabilizer(n + 1).unwrap();
            assert_eq!(dihedral.order(), &(2 * n).into());
            assert!(dihedral.contains(&t));
            assert!(!dihedral.contains(&u));
            let stabilizer = group.stabilizer(0).unwrap();
            assert_eq!(stabilizer.order(), &(2 * m).into());
            assert!(stabilizer.contains(&u));
            assert_eq!(stabilizer.stabilizer(n).unwrap().order(), &2u32.into());
        }
    }
}

fn action(degree: usize, image: impl Fn(usize) -> usize) -> Permutation {
    Permutation::new((0..degree).map(image).collect::<Vec<_>>()).unwrap()
}

fn check_sample(group: &BsgsGroup) {
    let sample = group.random_element(|| u64::MAX);
    assert!(group.contains(&sample));
    assert!(group.contains(&sample.inverse()));
    let mut altered = sample.images().to_vec();
    altered.swap(group.degree() - 2, group.degree() - 1);
    assert!(!group.contains(&Permutation::new(altered).unwrap()));
}

fn cy6_action(p: i32) -> Vec<Permutation> {
    // Integral eight-line banana monodromy: one unipotent and four reflections
    // I - v f, with f = 2 v^T Q / (v^T Q v). Act on row vectors on the right.
    let unipotent = [
        [1, 4, 42, 280, 420, 168, 56],
        [0, 1, 21, 210, 420, 210, 84],
        [0, 0, 1, 20, 60, 40, 20],
        [0, 0, 0, 1, 6, 6, 4],
        [0, 0, 0, 0, 1, 2, 2],
        [0, 0, 0, 0, 0, 1, 2],
        [0, 0, 0, 0, 0, 0, 1],
    ];
    let reflections = [
        ([0, 0, 0, 0, 0, 0, 1], [1, 0, 7, 0, 28, 0, 2]),
        ([0, 0, 0, 0, 0, 1, 4], [2, -1, 14, -35, 56, -14, 4]),
        ([0, 0, 0, 0, 1, 7, 14], [2, -2, 17, -70, 86, -28, 8]),
        ([0, 0, 0, 2, 6, 21, 28], [2, -3, 23, -115, 146, -52, 16]),
    ];
    let identity: [[i32; 7]; 7] =
        std::array::from_fn(|i| std::array::from_fn(|j| i32::from(i == j)));
    let actions = std::iter::once(unipotent)
        .chain(reflections.map(|(v, f)| {
            std::array::from_fn(|i| std::array::from_fn(|j| identity[i][j] - v[i] * f[j]))
        }))
        .collect::<Vec<_>>();
    let mut points = identity.to_vec();
    let mut index: HashMap<_, _> = identity.into_iter().zip(0..).collect();
    let mut images = vec![Vec::new(); actions.len()];
    let mut point = 0;
    while point < points.len() {
        let x = points[point];
        for (matrix, row) in actions.iter().zip(&mut images) {
            let y = std::array::from_fn(|j| {
                x.iter()
                    .zip(matrix)
                    .map(|(a, r)| a * r[j])
                    .sum::<i32>()
                    .rem_euclid(p)
            });
            row.push(*index.entry(y).or_insert_with(|| {
                points.push(y);
                points.len() - 1
            }));
        }
        point += 1;
    }
    images
        .into_iter()
        .map(|row| Permutation::new(row).unwrap())
        .collect()
}
