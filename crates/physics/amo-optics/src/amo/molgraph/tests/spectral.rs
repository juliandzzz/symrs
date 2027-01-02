use symrs::math::{RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource};
use symrs_algebra::{BinaryPrecision, ball::RealBall};
use symrs_core::Expr;

use super::{graph, ratio, ring_edges, *};

#[test]
fn conjugated_path_has_exact_polynomial_energy_and_bond_orders() {
    let path = graph(&[6; 4], [(0, 1), (1, 2), (2, 3)], BondOrder::Single);
    let limits = HuckelLimits::default();
    let adjacency = characteristic_polynomial(&path, limits).unwrap();
    assert_eq!(
        adjacency.coefficients(),
        &[ratio(1), ratio(0), ratio(-3), ratio(0), ratio(1)]
    );
    let matching = matching_numbers(&path, MatchingLimits::default()).unwrap();
    assert_eq!(matching.matching_polynomial(), adjacency);
    assert_eq!(matching.hosoya_index(), 5u8.into());
    assert_eq!(wiener_index(&path).unwrap(), 10u8.into());

    let alpha = Expr::symbol(Symbol::new("alpha"));
    let beta = Expr::symbol(Symbol::new("beta"));
    let matrix = huckel_hamiltonian(&path, &alpha, &beta, limits).unwrap();
    assert_eq!(matrix[(0, 0)], alpha);
    assert_eq!(matrix[(0, 1)], beta);
    assert_eq!(matrix[(1, 0)], beta);
    assert!(matrix[(0, 2)].is_zero());

    let spectrum = huckel_spectrum(&path, 4, limits).unwrap();
    assert_eq!(spectrum.pi_energy_beta_coefficient().terms().len(), 2);
    let energy = ball(&spectrum.pi_energy_beta_coefficient());
    assert!(&energy.lower() * energy.lower() < ratio(20));
    assert!(&energy.upper() * energy.upper() > ratio(20));
    for (a, b, square) in [
        (0, 1, fraction(4, 5)),
        (1, 2, fraction(1, 5)),
        (2, 3, fraction(4, 5)),
    ] {
        let bond = ball(&spectrum.coulson_bond_order(a, b).unwrap());
        assert!(bond.lower() > ratio(0));
        assert!(&bond.lower() * bond.lower() < square);
        assert!(&bond.upper() * bond.upper() > square);
    }
}

#[test]
fn cycle_filling_is_basis_independent_at_a_degenerate_fermi_shell() {
    let limits = HuckelLimits::default();
    for (n, expected_energy, expected_bond, hosoya, wiener) in [
        (4, Some(ratio(4)), fraction(1, 2), 7u8, 8u8),
        (6, Some(ratio(8)), fraction(2, 3), 18, 27),
        (8, None, fraction(0, 1), 47, 64),
    ] {
        let cycle = graph(&vec![6; n], ring_edges(0..n), BondOrder::Aromatic);
        assert_eq!(
            matching_numbers(&cycle, MatchingLimits::default())
                .unwrap()
                .hosoya_index(),
            hosoya.into()
        );
        assert_eq!(wiener_index(&cycle).unwrap(), wiener.into());
        let spectrum = huckel_spectrum(&cycle, n, limits).unwrap();
        let energy = ball(&spectrum.pi_energy_beta_coefficient());
        if let Some(exact) = expected_energy {
            assert!(energy.contains(&exact));
        } else {
            let shifted_lower = energy.lower() - ratio(4);
            let shifted_upper = energy.upper() - ratio(4);
            assert!(&shifted_lower * &shifted_lower < ratio(32));
            assert!(&shifted_upper * &shifted_upper > ratio(32));
        }
        let zero = spectrum
            .levels()
            .iter()
            .find(|level| level.eigenvalue().is_zero());
        if n % 4 == 0 {
            let shell = zero.unwrap();
            assert_eq!(shell.multiplicity(), 2);
            assert_eq!(shell.occupation(), &ratio(1));
            let cation = huckel_spectrum(&cycle, n - 1, limits).unwrap();
            assert_eq!(
                cation
                    .levels()
                    .iter()
                    .find(|level| level.eigenvalue().is_zero())
                    .unwrap()
                    .occupation(),
                &fraction(1, 2)
            );
        } else {
            let delocalization = spectrum.delocalization_beta_coefficient().unwrap();
            assert_eq!(delocalization.constant(), &ratio(-6));
            assert!(ball(&delocalization).contains(&ratio(2)));
            let homo = spectrum
                .levels()
                .iter()
                .rfind(|level| level.occupation() == &ratio(2))
                .unwrap();
            let lumo = spectrum
                .levels()
                .iter()
                .find(|level| level.occupation() == &ratio(0))
                .unwrap();
            assert_eq!(
                homo.eigenvalue()
                    .compare_rational_with_limits(&ratio(1), Default::default())
                    .unwrap(),
                std::cmp::Ordering::Equal
            );
            assert_eq!(
                lumo.eigenvalue()
                    .compare_rational_with_limits(&ratio(-1), Default::default())
                    .unwrap(),
                std::cmp::Ordering::Equal
            );
            assert!(zero.is_none());
        }
        let order = ball(&spectrum.coulson_bond_order(0, 1).unwrap());
        if n == 8 {
            let shifted_lower = ratio(4) * order.lower() - ratio(1);
            let shifted_upper = ratio(4) * order.upper() - ratio(1);
            assert!(&shifted_lower * &shifted_lower < ratio(2));
            assert!(&shifted_upper * &shifted_upper > ratio(2));
        } else {
            assert!(order.contains(&expected_bond));
        }
        assert!(ball(&spectrum.coulson_bond_order(0, 0).unwrap()).contains(&ratio(1)));
    }
}

#[test]
fn naphthalene_and_azulene_have_distinct_exact_spectra_and_density() {
    let limits = HuckelLimits::default();
    for (first, polynomial, hosoya, energy_distance, fusion_order) in [
        (
            6,
            [-9, 0, 43, 0, -65, 0, 41, 0, -11, 0, 1],
            148u16,
            13_683_238,
            518_233,
        ),
        (
            5,
            [-4, -2, 31, 6, -61, -2, 41, 0, -11, 0, 1],
            147,
            13_363_517,
            400_944,
        ),
    ] {
        let fused = graph(
            &[6; 10],
            ring_edges(0..first).chain(
                std::iter::once((1, first))
                    .chain((first..9).map(|a| (a, a + 1)))
                    .chain(std::iter::once((9, 0))),
            ),
            BondOrder::Aromatic,
        );
        assert_eq!(
            characteristic_polynomial(&fused, limits)
                .unwrap()
                .coefficients(),
            &polynomial.map(ratio)
        );
        assert_eq!(
            matching_numbers(&fused, MatchingLimits::default())
                .unwrap()
                .hosoya_index(),
            hosoya.into()
        );
        let spectrum = huckel_spectrum(&fused, 10, limits).unwrap();
        assert!(
            spectrum
                .levels()
                .iter()
                .all(|level| level.multiplicity() == 1)
        );
        inside(
            &ball(&spectrum.pi_energy_beta_coefficient()),
            energy_distance,
        );
        inside(
            &ball(&spectrum.coulson_bond_order(0, 1).unwrap()),
            fusion_order,
        );
        let p01 = spectrum.coulson_bond_order(0, 1).unwrap();
        let p10 = spectrum.coulson_bond_order(1, 0).unwrap();
        assert_eq!(p01.numerator(), p10.numerator());
        assert_eq!(p01.denominator(), p10.denominator());
    }
}

#[test]
fn large_graph_limits_reach_the_full_vertex_set() {
    let path = graph(&[6; 129], (0..128).map(|i| (i, i + 1)), BondOrder::Single);
    let matching = matching_numbers(
        &path,
        MatchingLimits::unbounded()
            .with_max_atoms(129)
            .with_max_states(129),
    )
    .unwrap();
    assert_eq!(matching.coefficients()[1], 128u8.into());
    assert_eq!(matching.coefficients()[64], 65u8.into());
    assert!(matches!(
        matching_numbers(&path, MatchingLimits::default().with_max_states(128)),
        Err(MolGraphError::MatchingLimit(128))
    ));
    let matrix = huckel_hamiltonian(
        &path,
        &Expr::integer(0),
        &Expr::integer(1),
        HuckelLimits::unbounded().with_max_sites(129),
    )
    .unwrap();
    assert_eq!(matrix[(127, 128)], Expr::integer(1));
    let symmetry = molecular_symmetry(
        &path,
        MolecularSymmetryLimits::unbounded().with_max_atoms(129),
    )
    .unwrap();
    assert_eq!(symmetry.group().order(), &2u8.into());
}

#[test]
fn automorphism_search_honors_limits_above_fifty_thousand() {
    let isolated = graph(&[6; 9], [], BondOrder::Single);
    let limits = MolecularSymmetryLimits::default().with_max_automorphisms(50_001);
    assert!(matches!(
        molecular_symmetry(&isolated, limits),
        Err(MolGraphError::AutomorphismLimit(50_001))
    ));
}

#[test]
fn empty_graph_and_budget_exhaustion_have_distinct_outcomes() {
    let empty = graph(&[], [], BondOrder::Single);
    let limits = HuckelLimits::default();
    assert_eq!(
        characteristic_polynomial(&empty, limits)
            .unwrap()
            .coefficients(),
        &[ratio(1)]
    );
    assert!(
        huckel_spectrum(&empty, 0, limits)
            .unwrap()
            .levels()
            .is_empty()
    );
    assert_eq!(wiener_index(&empty).unwrap(), 0u8.into());
    assert_eq!(
        matching_numbers(&empty, MatchingLimits::default().with_max_states(0))
            .unwrap()
            .hosoya_index(),
        1u8.into()
    );
    let disconnected = graph(&[6; 2], [], BondOrder::Single);
    assert!(matches!(
        wiener_index(&disconnected),
        Err(MolGraphError::DisconnectedGraph)
    ));
    assert!(matches!(
        matching_numbers(&disconnected, MatchingLimits::default().with_max_states(0)),
        Err(MolGraphError::MatchingLimit(0))
    ));
    assert!(matches!(
        huckel_spectrum(&disconnected, 5, limits),
        Err(MolGraphError::ElectronCapacity { .. })
    ));
    assert!(matches!(
        huckel_spectrum(&disconnected, 0, limits.with_max_sites(1)),
        Err(MolGraphError::OrderLimit { .. })
    ));
    let root_budget = RealAlgebraicLimits::default().with_max_degree(1);
    assert!(matches!(
        huckel_spectrum(&disconnected, 0, limits.with_real_algebraic(root_budget)),
        Err(MolGraphError::AlgebraicRoot(
            RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                limit: 1,
            }
        ))
    ));
    let bond = graph(&[6; 2], [(0, 1)], BondOrder::Single);
    let spectrum = huckel_spectrum(&bond, 2, limits).unwrap();
    let observable = spectrum.coulson_bond_order(0, 1).unwrap();
    assert!(matches!(
        observable.enclosure(
            &fraction(1, 1_000),
            BinaryPrecision::new(96).unwrap(),
            limits.with_max_refinement_rounds(0)
        ),
        Err(MolGraphError::EnclosureLimit(0))
    ));
}

fn ball(observable: &SpectralSum<'_>) -> RealBall {
    observable
        .enclosure(
            &fraction(1, 1_000_000_000),
            BinaryPrecision::new(96).unwrap(),
            HuckelLimits::default(),
        )
        .unwrap()
}

fn fraction(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn inside(value: &RealBall, lower_millionths: i64) {
    assert!(value.lower() > fraction(lower_millionths, 1_000_000));
    assert!(value.upper() < fraction(lower_millionths + 1, 1_000_000));
}
