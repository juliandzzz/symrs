use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{HubbardError, HubbardExpansion, HubbardOrder::*, half_filled_hubbard};

#[test]
fn dimer_matches_the_exact_singlet_energy_series() {
    let w = ratio(-3, 2);
    let dimer = half_filled_hubbard(2, &[(1, 0, w.clone())]).expect("valid dimer");
    assert_eq!(dimer.dimension(), 4);
    // The singlet couples to one symmetric doublon with matrix element −2w t.
    // Its exact energy (U − sqrt(U² + 16w²t²))/2 gives −4w² and +16w⁴;
    // every triplet stays at zero. The singlet projector is (I − P₀₁)/2.
    for ket in 0..4 {
        for bra in 0..4 {
            let singlet = -delta(bra, ket, 0, 1);
            assert_eq!(
                dimer.matrix_element(Second, bra, ket),
                Some(ratio(-4, 1) * w.pow(2) * &singlet)
            );
            assert_eq!(
                dimer.matrix_element(Fourth, bra, ket),
                Some(ratio(16, 1) * w.pow(4) * singlet)
            );
        }
        assert_eq!(dimer.column(Third, ket).expect("valid ket").len(), 0);
    }
    assert_eq!(dimer.column(Second, 4).map(|c| c.len()), None);
    assert_eq!(dimer.matrix_element(Fourth, 4, 0), None);
    assert_eq!(dimer.matrix_element(Fourth, 0, 4), None);
}

#[test]
fn three_site_chain_has_endpoint_exchange() {
    let a = ratio(3, 2);
    let b = ratio(-2, 3);
    let chain =
        half_filled_hubbard(3, &[(1, 0, a.clone()), (1, 2, b.clone())]).expect("valid chain");
    // For the w01²w12² monomial, no double-doublon is possible. Enumerating
    // two-edge walks without an early return to P gives permutation counts
    // 10 identity, 8 per edge swap, 2 endpoint swaps, 4 per three-cycle.
    // The fermionic permutation signs and the negative resolvent give
    // −10 I + 8(P01+P12) + 2 P02 − 4(P012+P021). The fold contributes
    // 4(2 I − 2(P01+P12) + P012+P021), leaving 2(P02−I) = 4 Δ02.
    for ket in 0..8 {
        for bra in 0..8 {
            let expected = ratio(-16, 1)
                * (a.pow(4) * delta(bra, ket, 0, 1) + b.pow(4) * delta(bra, ket, 1, 2))
                + ratio(4, 1) * a.pow(2) * b.pow(2) * delta(bra, ket, 0, 2);
            assert_eq!(
                chain.matrix_element(Fourth, bra, ket),
                Some(expected),
                "bra={bra}, ket={ket}"
            );
        }
    }
}

#[test]
fn plaquette_matches_the_complete_spin_operator() {
    let edges = [(0, 1), (1, 2), (2, 3), (0, 3)];
    let plaquette = half_filled_hubbard(4, &unit_bonds(&edges)).expect("valid plaquette");
    for ket in 0..16 {
        for bra in 0..16 {
            let nearest: BigRational = edges.iter().map(|&(i, j)| delta(bra, ket, i, j)).sum();
            let diagonal = delta(bra, ket, 0, 2) + delta(bra, ket, 1, 3);
            let ring = dot_product(bra, ket, (0, 1), (2, 3))
                + dot_product(bra, ket, (0, 3), (1, 2))
                - dot_product(bra, ket, (0, 2), (1, 3))
                - indicator(bra == ket) * ratio(1, 16);
            assert_eq!(
                plaquette.matrix_element(Second, bra, ket),
                Some(ratio(4, 1) * &nearest)
            );
            assert_eq!(
                plaquette.matrix_element(Fourth, bra, ket),
                Some(ratio(-20, 1) * nearest + ratio(4, 1) * diagonal + ratio(80, 1) * ring),
                "bra={bra}, ket={ket}"
            );
        }
    }
    assert_eq!(
        plaquette.matrix_element(Fourth, 0b0101, 0b1010),
        Some(ratio(40, 1))
    );
}

#[test]
fn flipping_one_bond_isolates_the_oriented_four_cycle_monomial() {
    let edges = [(0, 1), (1, 2), (2, 3), (0, 3)];
    let mut bonds = unit_bonds(&edges);
    let positive = half_filled_hubbard(4, &bonds).expect("valid plaquette");
    bonds[0].2 = -BigRational::one();
    let negative = half_filled_hubbard(4, &bonds).expect("valid signed plaquette");
    // The sign difference cancels all four-hop multisets except the cycle,
    // whose independently counted coefficient is derived in the module docs.
    for ket in 0..16 {
        let clockwise = ((ket << 1) | (ket >> 3)) & 0b1111;
        let counterclockwise = (ket >> 1) | ((ket & 1) << 3);
        for bra in 0..16 {
            let pair_swaps: BigRational = (0..4)
                .flat_map(|i| {
                    (i + 1..4).map(move |j| {
                        indicator(bra == swap_spins(ket, i, j)) - indicator(bra == ket)
                    })
                })
                .sum();
            let cycles = indicator(bra == clockwise) + indicator(bra == counterclockwise)
                - ratio(2, 1) * indicator(bra == ket);
            let expected = ratio(20, 1) * cycles - ratio(12, 1) * pair_swaps;
            assert_eq!(
                entry(&positive, bra, ket) - entry(&negative, bra, ket),
                ratio(2, 1) * expected,
                "bra={bra}, ket={ket}"
            );
        }
    }
}

#[test]
fn folded_terms_cancel_spurious_exchange_between_disconnected_dimers() {
    let disconnected =
        half_filled_hubbard(4, &unit_bonds(&[(0, 1), (2, 3)])).expect("valid dimers");
    for ket in 0..16 {
        for bra in 0..16 {
            let expected = ratio(-16, 1) * (delta(bra, ket, 0, 1) + delta(bra, ket, 2, 3));
            assert_eq!(
                entry(&disconnected, bra, ket),
                expected,
                "bra={bra}, ket={ket}"
            );
        }
    }
}

#[test]
fn odd_order_vanishes_even_without_a_bipartite_graph() {
    let triangle = half_filled_hubbard(
        3,
        &[
            (0, 1, ratio(1, 2)),
            (1, 2, ratio(2, 3)),
            (0, 2, ratio(-3, 4)),
        ],
    )
    .expect("valid triangle");
    for ket in 0..8 {
        assert_eq!(triangle.column(Third, ket).expect("valid ket").len(), 0);
    }
}

#[test]
fn parallel_expansion_is_deterministic_including_sparse_column_order() {
    let bonds = unit_bonds(&[(0, 3), (3, 7), (0, 7), (2, 4), (0, 2)]);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("valid pool")
            .install(|| half_filled_hubbard(8, &bonds).expect("valid cluster"))
    };
    let serial = run(1);
    let parallel = run(4);
    assert_eq!(serial, parallel);
    for order in [Second, Third, Fourth] {
        for ket in 0..parallel.dimension() {
            let column: Vec<_> = parallel.column(order, ket).expect("valid ket").collect();
            assert!(column.windows(2).all(|pair| pair[0].0 < pair[1].0));
            for (bra, value) in column {
                assert!(!value.is_zero());
                assert_eq!(bra.count_ones(), ket.count_ones());
                assert_eq!(
                    parallel.matrix_element(order, ket, bra).as_ref(),
                    Some(value)
                );
            }
        }
    }
}

#[test]
fn validates_simple_graph_and_cluster_size() {
    for sites in [0, 9, usize::MAX] {
        assert_eq!(
            half_filled_hubbard(sites, &[]),
            Err(HubbardError::SiteCount { sites })
        );
    }
    for (left, right) in [(0, 0), (0, 2)] {
        assert_eq!(
            half_filled_hubbard(2, &unit_bonds(&[(left, right)])),
            Err(HubbardError::InvalidBond {
                left,
                right,
                sites: 2
            })
        );
    }
    assert_eq!(
        half_filled_hubbard(2, &unit_bonds(&[(0, 1), (1, 0)])),
        Err(HubbardError::DuplicateBond { left: 0, right: 1 })
    );
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        half_filled_hubbard(2, &[(0, 1, invalid)]),
        Err(HubbardError::InvalidWeight { left: 0, right: 1 }),
    );
    let no_hopping =
        half_filled_hubbard(2, &[(0, 1, BigRational::zero())]).expect("valid zero weight");
    let no_bonds = half_filled_hubbard(2, &[]).expect("valid empty bond set");
    assert_eq!(no_hopping, no_bonds);
    for order in [Second, Third, Fourth] {
        for ket in 0..4 {
            assert_eq!(no_bonds.column(order, ket).expect("valid ket").len(), 0);
        }
    }
}

fn unit_bonds(edges: &[(usize, usize)]) -> Vec<(usize, usize, BigRational)> {
    edges
        .iter()
        .map(|&(i, j)| (i, j, BigRational::one()))
        .collect()
}

fn entry(expansion: &HubbardExpansion, bra: usize, ket: usize) -> BigRational {
    expansion
        .matrix_element(Fourth, bra, ket)
        .expect("valid spin basis indices")
}

fn dot_product(
    bra: usize,
    ket: usize,
    (i, j): (usize, usize),
    (k, l): (usize, usize),
) -> BigRational {
    let intermediate = swap_spins(ket, k, l);
    ratio(1, 2) * delta(bra, intermediate, i, j) - ratio(1, 4) * delta(bra, ket, i, j)
        + ratio(1, 4) * delta(bra, ket, k, l)
        + ratio(1, 16) * indicator(bra == ket)
}

fn delta(bra: usize, ket: usize, i: usize, j: usize) -> BigRational {
    // Δᵢⱼ = Sᵢ·Sⱼ − ¼ I = (Pᵢⱼ − I)/2 for spin ½.
    ratio(1, 2) * (indicator(bra == swap_spins(ket, i, j)) - indicator(bra == ket))
}

fn swap_spins(ket: usize, i: usize, j: usize) -> usize {
    if (ket >> i) & 1 == (ket >> j) & 1 {
        ket
    } else {
        ket ^ (1 << i) ^ (1 << j)
    }
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn indicator(condition: bool) -> BigRational {
    BigRational::from_integer(i64::from(condition).into())
}
