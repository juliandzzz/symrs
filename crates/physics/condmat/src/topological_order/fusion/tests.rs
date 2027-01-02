use symrs::{Expr, exp, ln, pi, sqrt};
use symrs_algebra::AlgebraicRoot;
use symrs_core::ExactConstant;

use super::*;

#[test]
fn catalog_associators_are_coherent_and_unitary() {
    for category in [
        toric_code_category(),
        double_semion_category(),
        fibonacci_category(),
        ising_category(),
        vec_s3_category(),
        rep_s3_category(),
        su2_k_category(1),
        su2_k_category(2),
        su2_k_category(3),
        su2_k_category(4),
    ] {
        assert_coherent_unitary(&category.unwrap());
    }
    assert_eq!(
        zn_twisted_category(5, usize::MAX).unwrap(),
        zn_twisted_category(5, usize::MAX % 5).unwrap()
    );
    for n in 1..=6 {
        for twist in 0..n {
            let category = zn_twisted_category(n, twist).unwrap();
            assert_coherent_unitary(&category);
            assert_eq!(
                category.verify_pentagon().unwrap().checked_count(),
                n.pow(4)
            );
        }
    }
}

#[test]
fn exact_quantum_dimensions_and_algebraic_roots() {
    let phi = (Expr::integer(1) + sqrt(Expr::integer(5))) * half();
    let fib = fibonacci_ring().unwrap();
    assert_dims(&fib, &[Expr::integer(1), phi.clone()]);
    assert_equal(
        &fib.total_quantum_dimension_squared().unwrap(),
        &(Expr::integer(1) + &phi * &phi),
    );
    assert_equal(
        &fib.total_quantum_dimension().unwrap(),
        &sqrt(Expr::integer(1) + &phi * &phi),
    );

    let ising = ising_ring().unwrap();
    assert_dims(
        &ising,
        &[Expr::integer(1), sqrt(Expr::integer(2)), Expr::integer(1)],
    );
    assert_equal(
        &ising.total_quantum_dimension_squared().unwrap(),
        &Expr::integer(4),
    );
    assert_equal(&ising.total_quantum_dimension().unwrap(), &Expr::integer(2));
    assert_eq!(
        ising.topological_entanglement_entropy().unwrap(),
        ln(Expr::integer(2))
    );

    let rep_s3 = rep_s3_ring().unwrap();
    assert_dims(
        &rep_s3,
        &[Expr::integer(1), Expr::integer(1), Expr::integer(2)],
    );
    assert_equal(
        &rep_s3.total_quantum_dimension_squared().unwrap(),
        &Expr::integer(6),
    );
    let su2_3 = su2_k_ring(3).unwrap();
    assert_dims(
        &su2_3,
        &[Expr::integer(1), phi.clone(), phi, Expr::integer(1)],
    );
    assert_equal(
        &su2_3.total_quantum_dimension_squared().unwrap(),
        &(Expr::integer(5) + sqrt(Expr::integer(5))),
    );
    assert_equal(
        &su2_k_ring(4)
            .unwrap()
            .total_quantum_dimension_squared()
            .unwrap(),
        &Expr::integer(12),
    );
    let cubic = AlgebraicRoot::new(
        [1, -2, -1, 1].map(|c| num_rational::BigRational::from_integer(c.into())),
        2,
    )
    .unwrap();
    assert_eq!(
        su2_k_ring(5).unwrap().quantum_dimensions().unwrap()[1],
        cubic.to_expr()
    );
}

#[test]
fn ring_queries_respect_noncommutative_and_dual_products() {
    let s3 = vec_s3_category().unwrap();
    let ring = s3.ring();
    assert!(ring.is_pointed());
    assert!(ring.is_multiplicity_free());
    assert!(!ring.is_abelian());
    assert!(!ring.is_commutative());
    assert_eq!(ring.label(ring.vacuum()), "1");
    for (a, b, c) in ring.admissible_triples() {
        assert_eq!(ring.index_of(ring.label(a)), Some(a));
        assert_eq!(ring.n(ring.dual(b), ring.dual(a), ring.dual(c)), 1);
    }
    let f = fibonacci_category().unwrap();
    let block = f.f_matrix(1, 1, 1, 1).unwrap();
    assert_eq!(block.left_channels(), &[0, 1]);
    assert_eq!(block.right_channels(), &[0, 1]);
    assert_eq!(block.entries()[0][0], f.f_symbol(1, 1, 1, 1, 0, 0));
    assert_eq!(
        f.f_matrix(1, 0, 0, 0).unwrap().entries(),
        &[] as &[Vec<Expr>]
    );
    assert!(matches!(
        f.f_matrix(2, 0, 0, 0),
        Err(TopologicalOrderError::InvalidObjectIndex { index: 2, rank: 2 })
    ));
    let pointed_dimensions = std::array::from_fn::<_, 6, _>(|_| Expr::integer(1));
    assert_dims(ring, &pointed_dimensions);
}

#[test]
fn exact_gauges_have_witnesses_and_preserve_pentagons() {
    let fib = fibonacci_category().unwrap();
    let gauge = VertexGauge::from([((1, 1, 0), Expr::integer(3)), ((1, 1, 1), Expr::integer(2))]);
    let transformed = fib.apply_gauge(&gauge).unwrap();
    assert!(transformed.verify_pentagon().unwrap().is_valid());
    assert!(!transformed.verify_unitarity().unwrap().is_valid());
    let verdict = fib.check_gauge_equivalence(&transformed).unwrap();
    let witness = verdict
        .gauge_factors()
        .unwrap_or_else(|| panic!("{verdict:?}"));
    let actual = fib.apply_gauge(witness).unwrap();
    for (key, value) in &transformed.f_symbols {
        assert_equal(value, &actual.f_symbols[key]);
    }

    let ising = ising_category().unwrap();
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let phase = exp(i * pi() * Expr::rational(2, 7).unwrap());
    let twisted = ising
        .apply_gauge(&VertexGauge::from([((1, 2, 1), phase)]))
        .unwrap();
    assert_coherent_unitary(&twisted);
    assert!(
        ising
            .check_gauge_equivalence(&twisted)
            .unwrap()
            .is_equivalent()
    );

    let z3 = zn_category(3).unwrap();
    let z3_twist = zn_twisted_category(3, 1).unwrap();
    assert!(matches!(
        z3.check_gauge_equivalence(&z3_twist).unwrap(),
        GaugeEquivalenceResult::Inequivalent(_)
    ));

    let untwisted = toric_code_category().unwrap();
    let twisted = double_semion_category().unwrap();
    assert!(matches!(
        untwisted.check_gauge_equivalence(&twisted).unwrap(),
        GaugeEquivalenceResult::Inequivalent(_)
    ));
    assert_equal(
        &untwisted.frobenius_schur_indicator(1).unwrap(),
        &Expr::integer(1),
    );
    assert_equal(
        &twisted.frobenius_schur_indicator(1).unwrap(),
        &Expr::integer(-1),
    );
}

#[test]
fn pentagon_solver_returns_exact_coherent_categories() {
    let limits = TopologicalOrderLimits::default();
    let z2 = solve_pentagon(&zn_fusion_ring(2).unwrap(), limits).unwrap();
    assert_eq!(z2.len(), 2);
    for sign in [1, -1] {
        assert!(z2.iter().any(|category| expr_is_zero(
            &(category.f_symbol(1, 1, 1, 1, 0, 0) - Expr::integer(sign))
        )));
    }
    let z3 = solve_pentagon(&zn_fusion_ring(3).unwrap(), limits).unwrap();
    assert_eq!(z3.len(), 3);
    for category in z2.iter().chain(&z3) {
        assert_coherent_unitary(category);
    }

    let options = PentagonSolveOptions::default().with_include_nonunitary(false);
    let fib = solve_pentagon_with_options(&fibonacci_ring().unwrap(), options).unwrap();
    assert_eq!(fib.len(), 1);
    let tau_inverse = (sqrt(Expr::integer(5)) - Expr::integer(1)) * half();
    assert_equal(&fib[0].f_symbol(1, 1, 1, 1, 0, 0), &tau_inverse);
    assert_coherent_unitary(&fib[0]);
    let all_fib = solve_pentagon(&fibonacci_ring().unwrap(), limits).unwrap();
    assert_eq!(all_fib.len(), 2);
    assert_eq!(
        all_fib
            .iter()
            .filter(|c| c.verify_unitarity().unwrap().is_valid())
            .count(),
        1
    );
    assert!(
        all_fib
            .iter()
            .all(|c| c.verify_pentagon().unwrap().is_valid())
    );
    let ising = solve_pentagon(&ising_ring().unwrap(), limits).unwrap();
    assert_eq!(ising.len(), 2);
    for category in &ising {
        assert_coherent_unitary(category);
    }
}

#[test]
fn ring_validation_reports_each_axiom_and_accepts_large_multiplicities() {
    let make = |rules| FusionRing::new(labels(3), vec![0, 1, 2], rules);
    let unit_rules = || {
        vec![
            vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
            vec![vec![0, 1, 0], vec![1, 0, 0], vec![0, 0, 0]],
            vec![vec![0, 0, 1], vec![0, 0, 0], vec![1, 0, 0]],
        ]
    };
    assert!(
        matches!(make(unit_rules()),Err(TopologicalOrderError::FusionViolation { detail }) if detail.contains("associativity"))
    );
    let mut bad = unit_rules();
    bad[0][1] = vec![1, 0, 0];
    assert!(matches!(
        make(bad),
        Err(TopologicalOrderError::InvalidVacuum { .. })
    ));
    let mut bad = unit_rules();
    bad[1][1][0] = 0;
    assert!(matches!(
        make(bad),
        Err(TopologicalOrderError::InvalidDual { .. })
    ));
    let mut bad = unit_rules();
    bad[1][2][2] = 1;
    assert!(
        matches!(make(bad),Err(TopologicalOrderError::FusionViolation { detail }) if detail.contains("reciprocity"))
    );
    assert!(matches!(
        FusionRing::new(labels(3), vec![0, 2, 2], unit_rules()),
        Err(TopologicalOrderError::InvalidDual { .. })
    ));
    assert!(
        matches!(FusionRing::new(vec!["x".into();3],vec![0,1,2],unit_rules()),Err(TopologicalOrderError::DuplicateObjectLabel(label)) if label == "x")
    );
    assert!(matches!(
        FusionRing::new(vec![], vec![], vec![]),
        Err(TopologicalOrderError::EmptyObjects)
    ));
    assert!(matches!(
        FusionRing::new(labels(3), vec![0, 1, 2], vec![]),
        Err(TopologicalOrderError::FusionViolation { .. })
    ));
    assert!(matches!(
        FusionRing::from_tensor_with_limits(
            labels(3),
            vec![0, 1, 2],
            unit_rules(),
            TopologicalOrderLimits::default().with_max_rank(2)
        ),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_rank",
            limit: 2
        })
    ));
    let large = FusionRing::new(
        labels(2),
        vec![0, 1],
        vec![
            vec![vec![1, 0], vec![0, 1]],
            vec![vec![0, 1], vec![1, usize::MAX]],
        ],
    )
    .unwrap();
    assert_eq!(large.n(1, 1, 1), usize::MAX);
    assert!(matches!(
        FusionCategory::new(large, FSymbols::new()),
        Err(TopologicalOrderError::MultiplicityUnsupported { .. })
    ));
}

#[test]
fn category_validation_distinguishes_structure_and_coherence() {
    let ring = zn_fusion_ring(2).unwrap();
    assert!(matches!(
        FusionCategory::new(ring.clone(), FSymbols::new()),
        Err(TopologicalOrderError::InvalidFSymbol { .. })
    ));
    let nontrivial = FSymbolKey {
        a: 1,
        b: 1,
        c: 1,
        d: 1,
        e: 0,
        f: 0,
    };
    let bad_pentagon = FSymbols::from([(nontrivial, Expr::integer(2))]);
    let category = FusionCategory::new(ring.clone(), bad_pentagon.clone()).unwrap();
    let report = category.verify_pentagon().unwrap();
    assert_eq!(report.checked_count(), 16);
    assert_eq!(report.residuals()[0].indices(), [1, 1, 1, 1, 0, 0, 1, 0, 1]);
    assert!(!report.is_valid());
    assert!(matches!(
        FusionCategory::new_verified(ring.clone(), bad_pentagon),
        Err(TopologicalOrderError::InvalidFSymbol { .. })
    ));
    let bad_unit = FSymbols::from([
        (nontrivial, Expr::integer(1)),
        (
            FSymbolKey {
                a: 0,
                b: 0,
                c: 0,
                d: 0,
                e: 0,
                f: 0,
            },
            Expr::integer(0),
        ),
    ]);
    assert!(matches!(
        FusionCategory::new(ring, bad_unit),
        Err(TopologicalOrderError::InvalidFSymbol { .. })
    ));
}

#[test]
fn coherence_rejects_oversized_shared_entries_before_symbolic_checks() {
    let ring = zn_fusion_ring(2).unwrap();
    let dag = (0..40).fold(Expr::symbol("x"), |x, _| Expr::apply("f", [x.clone(), x]));
    let key = FSymbolKey {
        a: 1,
        b: 1,
        c: 1,
        d: 1,
        e: 0,
        f: 0,
    };
    let mut symbols = FSymbols::from([(key, dag.clone())]);
    let category = FusionCategory::new(ring.clone(), symbols.clone()).unwrap();
    assert!(matches!(
        category.verify_pentagon(),
        Err(TopologicalOrderError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FusionCategory::new_verified(ring.clone(), symbols.clone()),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "associator entry nodes",
            ..
        })
    ));
    symbols.insert(
        FSymbolKey {
            a: 0,
            b: 0,
            c: 0,
            d: 0,
            ..key
        },
        dag,
    );
    assert!(matches!(
        FusionCategory::new(ring, symbols),
        Err(TopologicalOrderError::LimitExceeded { .. })
    ));
}

fn assert_coherent_unitary(category: &FusionCategory) {
    assert!(category.verify_triangle().unwrap());
    let pentagon = category.verify_pentagon().unwrap();
    assert!(
        pentagon.is_valid(),
        "pentagon {:?}: {:?}",
        category.ring().labels(),
        pentagon.residuals().first()
    );
    let unitary = category.verify_unitarity().unwrap();
    assert!(
        unitary.is_valid(),
        "unitarity {:?}: {:?}",
        category.ring().labels(),
        unitary.residuals().first()
    );
}

fn assert_dims(ring: &FusionRing, expected: &[Expr]) {
    let dims = ring.quantum_dimensions().unwrap();
    assert_eq!(dims.len(), expected.len());
    for (actual, expected) in dims.iter().zip(expected) {
        assert_equal(actual, expected);
    }
}

fn assert_equal(actual: &Expr, expected: &Expr) {
    assert!(expr_is_zero(&(actual - expected)), "{actual} != {expected}");
}

fn labels(rank: usize) -> Vec<String> {
    (0..rank).map(|a| a.to_string()).collect()
}

fn half() -> Expr {
    Expr::rational(1, 2).unwrap()
}
