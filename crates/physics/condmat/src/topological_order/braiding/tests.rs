use num_rational::BigRational;
use symrs::{Expr, sqrt};

use super::*;
use crate::topological_order::error::TopologicalOrderLimits;
use crate::topological_order::fusion::{FSymbolKey, FSymbols, VertexGauge, catalog as fusion};

#[test]
fn standard_catalog_has_exact_modular_data() {
    let cases = [
        (
            semion_category().unwrap(),
            vec![phase(0, 1), phase(1, 4)],
            (1, 1),
        ),
        (
            antisemion_category().unwrap(),
            vec![phase(0, 1), phase(-1, 4)],
            (7, 1),
        ),
        (
            toric_code_mtc().unwrap(),
            vec![phase(0, 1), phase(0, 1), phase(0, 1), phase(1, 2)],
            (0, 1),
        ),
        (
            double_semion_mtc().unwrap(),
            vec![phase(0, 1), phase(1, 4), phase(-1, 4), phase(0, 1)],
            (0, 1),
        ),
        (
            fibonacci_mtc().unwrap(),
            vec![phase(0, 1), phase(2, 5)],
            (14, 5),
        ),
        (
            ising_mtc().unwrap(),
            vec![phase(0, 1), phase(1, 16), phase(1, 2)],
            (1, 2),
        ),
    ];
    for (category, expected_twists, (numerator, denominator)) in cases {
        let data = assert_modular(&category, numerator, denominator);
        assert_eq!(data.t_diagonal().len(), expected_twists.len());
        for (actual, expected) in data.t_diagonal().iter().zip(expected_twists) {
            assert_exact(actual, expected);
        }
    }
}

#[test]
fn catalog_hopf_link_entries_and_exchange_coefficients() {
    let toric = toric_code_mtc().unwrap().modular_data().unwrap();
    let expected = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]];
    for (row, expected_row) in toric.s_matrix().iter().zip(expected) {
        for (actual, expected) in row.iter().zip(expected_row) {
            assert_exact(actual, Expr::rational(expected, 2).unwrap());
        }
    }

    let ising = ising_mtc().unwrap();
    assert_exact(&ising.r_symbol(1, 1, 0), phase(-1, 16));
    assert_exact(&ising.r_symbol(1, 1, 2), phase(3, 16));
    assert_exact(&ising.r_symbol(1, 2, 1), phase(-1, 4));
    assert_exact(&ising.r_symbol(2, 1, 1), phase(-1, 4));
    let data = ising.modular_data().unwrap();
    let one = Expr::integer(1);
    let root = sqrt(Expr::integer(2));
    let expected = [
        [one.clone(), root.clone(), one.clone()],
        [root.clone(), Expr::integer(0), -&root],
        [one.clone(), -root, one],
    ];
    for (row, expected_row) in data.s_matrix().iter().zip(expected) {
        for (actual, expected) in row.iter().zip(expected_row) {
            assert_exact(actual, expected * Expr::rational(1, 2).unwrap());
        }
    }

    let fib = fibonacci_mtc().unwrap();
    assert_exact(&fib.r_symbol(1, 1, 0), phase(-2, 5));
    assert_exact(&fib.r_symbol(1, 1, 1), phase(3, 10));
    let data = fib.modular_data().unwrap();
    let golden = (Expr::integer(1) + sqrt(Expr::integer(5))) * Expr::rational(1, 2).unwrap();
    let expected = [
        [Expr::integer(1), golden.clone()],
        [golden, Expr::integer(-1)],
    ];
    for (row, expected_row) in data.s_matrix().iter().zip(expected) {
        for (actual, expected) in row.iter().zip(expected_row) {
            assert_exact(&(actual * data.total_quantum_dimension()), expected);
        }
    }
}

#[test]
fn su2_racah_gauge_and_non_self_dual_cyclic_convention() {
    for k in 1..=4 {
        let category = su2_k_mtc(k).unwrap();
        assert_modular(&category, 3 * k as i64, k as i64 + 2);
        assert_exact(
            &category.topological_twist(1).unwrap(),
            phase(3, 4 * (k + 2)),
        );
    }
    let cyclic = zn_modular_category(3, 1).unwrap();
    let data = assert_modular(&cyclic, 2, 1);
    assert_eq!(cyclic.ring().dual(1), 2);
    assert_exact(
        &(&data.s_matrix()[1][1] * data.total_quantum_dimension()),
        phase(1, 3),
    );
    assert_modular(&zn_modular_category(4, 1).unwrap(), 1, 1);
}

#[test]
fn svec_has_full_mueger_center_and_singular_s() {
    let category = svec_category().unwrap();
    assert!(category.verify_hexagon().unwrap().is_valid());
    assert!(category.verify_balancing().unwrap());
    assert!(category.verify_unitarity().unwrap());
    assert!(category.is_symmetric().unwrap());
    assert!(!category.is_modular().unwrap());
    assert_eq!(category.mueger_center().unwrap(), [0, 1]);
    let data = category.modular_data().unwrap();
    assert!(!data.is_modular());
    assert!(!data.verify_verlinde());
    assert_eq!(data.chiral_central_charge_mod_8(), None);
    assert_exact(data.gauss_sum_plus(), Expr::integer(0));
}

#[test]
fn hexagon_uses_the_inverse_not_the_adjoint_in_a_nonunitary_gauge() {
    let fib = fibonacci_mtc().unwrap();
    let gauge = VertexGauge::from([((1, 1, 1), Expr::integer(2))]);
    let fusion = fib.fusion_category().apply_gauge(&gauge).unwrap();
    let transformed = BraidedCategory::new_verified(fusion, fib.braiding.clone()).unwrap();
    assert!(!transformed.verify_unitarity().unwrap());
    assert!(transformed.verify_balancing().unwrap());
    assert!(transformed.verify_hexagon().unwrap().is_valid());
}

#[test]
fn invalid_r_symbols_and_singular_associators_fail_at_the_boundary() {
    let fusion = fusion::zn_category(2).unwrap();
    let key = RSymbolKey { a: 1, b: 1, c: 0 };
    for symbols in [
        RSymbols::new(),
        RSymbols::from([(key, Expr::integer(0))]),
        RSymbols::from([
            (key, phase(1, 4)),
            (RSymbolKey { a: 0, b: 1, c: 1 }, Expr::integer(2)),
        ]),
        RSymbols::from([
            (key, phase(1, 4)),
            (RSymbolKey { a: 2, b: 1, c: 1 }, Expr::integer(1)),
        ]),
    ] {
        assert!(matches!(
            BraidedCategory::new(fusion.clone(), symbols),
            Err(TopologicalOrderError::InvalidRSymbol { .. })
        ));
    }
    let r = RSymbols::from([(key, phase(1, 4))]);
    let invalid = BraidedCategory::new(fusion.clone(), r.clone()).unwrap();
    let report = invalid.verify_hexagon().unwrap();
    assert_eq!(report.checked_count(), 16);
    assert_eq!(report.residuals().len(), 2);
    assert_eq!(report.residuals()[0].indices(), [1, 1, 1, 1, 0, 0]);
    assert!(BraidedCategory::new_verified(fusion.clone(), r.clone()).is_err());
    let key = FSymbolKey {
        a: 1,
        b: 1,
        c: 1,
        d: 1,
        e: 0,
        f: 0,
    };
    let symbols = FSymbols::from([(key, Expr::symbol("unknown_associator"))]);
    assert!(matches!(
        FusionCategory::new_verified(fusion.ring().clone(), symbols.clone()),
        Err(TopologicalOrderError::InconclusivePivot)
    ));
    let unknown = FusionCategory::new(fusion.ring().clone(), symbols).unwrap();
    assert!(matches!(
        BraidedCategory::new_verified(unknown.clone(), r.clone()),
        Err(TopologicalOrderError::InconclusivePivot)
    ));
    assert!(matches!(
        BraidedCategory::new(unknown, r.clone())
            .unwrap()
            .verify_hexagon(),
        Err(TopologicalOrderError::InconclusivePivot)
    ));
    let singular = FusionCategory::new(
        fusion.ring().clone(),
        FSymbols::from([(key, Expr::integer(0))]),
    )
    .unwrap();
    assert!(matches!(
        BraidedCategory::new(singular, r).unwrap().verify_hexagon(),
        Err(TopologicalOrderError::InvalidFSymbol { .. })
    ));
}

#[test]
fn exact_hexagon_elimination_returns_both_fibonacci_chiralities() {
    let fusion = fusion::fibonacci_category().unwrap();
    let solutions = solve_hexagon(&fusion, TopologicalOrderLimits::default()).unwrap();
    assert_eq!(solutions.len(), 2);
    for (turns, central) in [(-2, 14), (2, 26)] {
        let solution = solutions
            .iter()
            .find(|solution| expr_is_zero(&(solution.r_symbol(1, 1, 0) - phase(turns, 5))))
            .expect("Fibonacci handedness");
        assert_modular(solution, central, 5);
    }
}

#[test]
fn exact_hexagon_elimination_for_pointed_and_ising_inputs() {
    let limits = TopologicalOrderLimits::default();
    for (category, count) in [
        (fusion::zn_category(2).unwrap(), 2),
        (fusion::zn_twisted_category(2, 1).unwrap(), 2),
        (fusion::zn_category(3).unwrap(), 3),
        (double_semion_mtc().unwrap().fusion_category().clone(), 16),
        (fusion::ising_category().unwrap(), 4),
    ] {
        let answers = solve_hexagon(&category, limits).unwrap();
        assert_eq!(
            answers.len(),
            count,
            "{}",
            category.ring().labels().join(", ")
        );
        assert!(
            answers
                .iter()
                .all(|solution| solution.verify_hexagon().unwrap().is_valid())
        );
    }
}

#[test]
fn deligne_products_add_chiral_charge_and_multiply_genus_degeneracies() {
    let fib = fibonacci_mtc().unwrap();
    let semion = semion_category().unwrap();
    let product = deligne_product(&fib, &semion).unwrap();
    let data = assert_modular(&product, 19, 5);
    for (genus, expected) in [(0, 1), (1, 4), (2, 20), (3, 120)] {
        assert_exact(
            &data.ground_state_degeneracy(genus).unwrap(),
            Expr::integer(expected),
        );
    }
    let anti = antisemion_category().unwrap();
    let product = deligne_product(&semion, &anti).unwrap();
    assert_modular(&product, 0, 1);
}

#[test]
fn central_charge_is_recognized_from_radical_braiding_coefficients() {
    let root = sqrt(Expr::integer(5));
    let one = Expr::integer(1);
    let real_vacuum = -(&one + &root);
    let real_tau = &one - &root;
    let twice_root = Expr::integer(2) * root;
    let quarter = Expr::rational(1, 4).unwrap();
    let imag = phase(1, 4);
    let vacuum = (&real_vacuum - &imag * sqrt(Expr::integer(10) - &twice_root)) * &quarter;
    let tau = (&real_tau + &imag * sqrt(Expr::integer(10) + &twice_root)) * quarter;
    let symbols = RSymbols::from([
        (RSymbolKey { a: 1, b: 1, c: 0 }, vacuum),
        (RSymbolKey { a: 1, b: 1, c: 1 }, tau),
    ]);
    assert_modular(
        &BraidedCategory::new(fusion::fibonacci_category().unwrap(), symbols).unwrap(),
        14,
        5,
    );
}

fn assert_modular(category: &BraidedCategory, numerator: i64, denominator: i64) -> ModularData {
    let name = category.ring().labels().join(", ");
    let hexagon = category.verify_hexagon().unwrap();
    assert!(hexagon.is_valid(), "{name}: {hexagon:?}");
    assert!(category.verify_balancing().unwrap(), "{name}: balancing");
    assert!(
        category.verify_unitarity().unwrap(),
        "{name}: F/R unitarity"
    );
    assert!(category.is_modular().unwrap(), "{name}: Müger center");
    let data = category.modular_data().unwrap();
    assert!(data.verify_s_symmetry(), "{name}: S transpose");
    assert!(data.verify_s_unitarity(), "{name}: S unitarity");
    assert!(
        data.verify_s_squared_is_charge_conjugation(),
        "{name}: S squared"
    );
    assert!(data.verify_verlinde(), "{name}: Verlinde");
    assert!(data.verify_modular_st_relation(), "{name}: ST relation");
    assert_eq!(
        data.chiral_central_charge_mod_8(),
        Some(BigRational::new(numerator.into(), denominator.into())),
        "{name}: Gauss sum {}",
        data.gauss_sum_plus()
    );
    assert_exact(
        &(data.gauss_sum_plus() * data.gauss_sum_minus()),
        Expr::integer(1),
    );
    data
}

fn assert_exact(actual: &Expr, expected: Expr) {
    assert!(
        expr_is_zero(&(actual - &expected)),
        "{actual} != {expected}"
    );
}
