//! Independent checks of exact H-infinity and strict bounded-real certificates.

use symrs::real_geometry::{CadLimits, formula::RealFormula, qe::eliminate_quantifiers};
use symrs::{DomainCondition, Expr, Polynomial, Symbol, SymbolicExprMatrix, free_symbols};
use symrs_control::hinf::{
    HinfError, hinf_family, hinf_hamiltonian, solve_bounded_real, solve_hinf,
};

#[test]
fn symbolic_bounded_real_region_is_exactly_gamma_greater_than_one() {
    let a = ints([[-1]]);
    let no_control = SymbolicExprMatrix::zeros(1, 0).unwrap();
    let b = ints([[1]]);
    let gamma = Expr::symbol("gamma");
    let family = hinf_family(&a, &no_control, &b, &b, &gamma).unwrap();
    let candidate = family.candidate().unwrap();
    assert_eq!(candidate.feedback_gain().shape(), (0, 1));
    let p = candidate.riccati_matrix().entry(0, 0).unwrap();
    assert_eq!(free_symbols(&p), free_symbols(&gamma));

    // The projected lifted Gram polynomials exceed the default Sylvester bound.
    let limits = CadLimits::default().with_elimination_limits(symrs::math::EliminationLimits {
        max_sylvester_dimension: 32,
        ..Default::default()
    });
    let region = family.attenuation_region(limits).unwrap();
    let gamma_minus_one = Expr::add([gamma, Expr::integer(-1)]);
    let expected = RealFormula::gt(
        &Polynomial::from_expr(&gamma_minus_one).unwrap(),
        &Polynomial::zero(),
    );
    let differs = RealFormula::Or(vec![
        RealFormula::And(vec![
            region.clone(),
            RealFormula::Not(Box::new(expected.clone())),
        ]),
        RealFormula::And(vec![expected, RealFormula::Not(Box::new(region))]),
    ]);
    let disagrees = RealFormula::Exists(Symbol::new("gamma"), Box::new(differs));
    assert_eq!(
        eliminate_quantifiers(&disagrees, limits).unwrap(),
        RealFormula::False
    );
}

#[test]
fn hamiltonian_inspection_reports_axis_boundary_without_attempting_a_solve() {
    let a = ints([[-2]]);
    let no_control = SymbolicExprMatrix::zeros(1, 0).unwrap();
    let b = ints([[1]]);
    let at_boundary =
        hinf_hamiltonian(&a, &no_control, &b, &b, &Expr::rational(1, 2).unwrap()).unwrap();
    assert_eq!(*at_boundary.matrix(), ints([[-2, 4], [-1, 2]]));
    assert!(at_boundary.has_imaginary_axis_eigenvalue());

    let above = hinf_hamiltonian(&a, &no_control, &b, &b, &Expr::integer(1)).unwrap();
    assert!(!above.has_imaginary_axis_eigenvalue());
}

#[test]
fn scalar_feedback_stabilizes_an_unstable_plant_with_zero_residual() {
    let a = ints([[1]]);
    let b = ints([[1]]);
    let q = ints([[4]]);
    let solution = solve_hinf(&a, &b, &b, &q, &Expr::integer(2)).unwrap();
    let p = solution.riccati_matrix();
    assert_eq!(*p, ints([[4]]));
    assert_eq!(*solution.feedback_gain(), ints([[4]]));
    let g = rows([[Expr::rational(3, 4).unwrap()]]);
    assert_zero_residual(&a, &q, &g, p);

    // F = -3; the squared transfer norm is (Q + K²) / F² = 20/9 < 4.
    let f = ints([[-3]]);
    let performance = ints([[20]]);
    assert!(solve_bounded_real(&f, &b, &performance, &Expr::integer(2)).is_ok());
}

#[test]
fn coupled_two_state_feedback_certifies_the_exact_graph_and_gain() {
    let a = ints([[-2, 1], [-1, -2]]);
    let b = ints([[1, 0], [0, 1]]);
    let q = rows([
        [
            Expr::rational(15, 2).unwrap(),
            Expr::rational(29, 4).unwrap(),
        ],
        [
            Expr::rational(29, 4).unwrap(),
            Expr::rational(39, 4).unwrap(),
        ],
    ]);
    let solution = solve_hinf(&a, &b, &b, &q, &Expr::integer(2)).unwrap();
    let p = solution.riccati_matrix();
    assert_eq!(*p, ints([[1, 1], [1, 2]]));
    assert_eq!(solution.feedback_gain(), p);
    let three_fourths = Expr::rational(3, 4).unwrap();
    let g = rows([
        [three_fourths.clone(), Expr::integer(0)],
        [Expr::integer(0), three_fourths],
    ]);
    assert_zero_residual(&a, &q, &g, p);
}

#[test]
fn rectangular_channels_allow_an_indefinite_game_weight() {
    let a = ints([[-3, 1], [-1, -3]]);
    let b_control = ints([[1], [0]]);
    let b_disturbance = ints([[0], [2]]);
    let q = ints([[8, 6], [6, 7]]);
    let solution = solve_hinf(&a, &b_control, &b_disturbance, &q, &Expr::integer(2)).unwrap();
    assert_eq!(*solution.riccati_matrix(), ints([[1, 1], [1, 2]]));
    assert_eq!(*solution.feedback_gain(), ints([[1, 1]]));
    let g = ints([[1, 0], [0, -1]]);
    assert_zero_residual(&a, &q, &g, solution.riccati_matrix());
}

#[test]
fn repeated_defective_hurwitz_modes_are_allowed() {
    let a = ints([[-1, 1], [0, -1]]);
    let b = SymbolicExprMatrix::zeros(2, 0).unwrap();
    let q = ints([[1, 0], [0, 1]]);
    let p = solve_bounded_real(&a, &b, &q, &Expr::integer(1)).unwrap();
    let quarter = Expr::rational(1, 4).unwrap();
    assert_eq!(
        p,
        rows([
            [Expr::rational(1, 2).unwrap(), quarter.clone()],
            [quarter, Expr::rational(3, 4).unwrap()],
        ])
    );
    assert_zero_residual(&a, &q, &ints([[0, 0], [0, 0]]), &p);
}

#[test]
fn scalar_attenuation_rejects_dc_equality_and_nonzero_axis_roots_below_bound() {
    let a = ints([[-2]]);
    let b = ints([[1]]);
    let q = ints([[1]]);
    let p = solve_bounded_real(&a, &b, &q, &Expr::rational(5, 8).unwrap()).unwrap();
    assert_eq!(p, rows([[Expr::rational(5, 16).unwrap()]]));
    let g = rows([[Expr::rational(-64, 25).unwrap()]]);
    assert_zero_residual(&a, &q, &g, &p);
    for gamma in [Expr::rational(1, 2).unwrap(), Expr::rational(1, 3).unwrap()] {
        assert!(matches!(
            solve_bounded_real(&a, &b, &q, &gamma),
            Err(HinfError::ImaginaryAxis)
        ));
    }
}

#[test]
fn bounded_real_materializes_an_irrational_stabilizing_root_exactly() {
    let a = ints([[-2]]);
    let b = ints([[1]]);
    let p = solve_bounded_real(&a, &b, &b, &Expr::integer(1)).unwrap();
    let half = num_rational::BigRational::new(1.into(), 2.into());
    let sqrt_three = Expr::pow_rational(Expr::integer(3), half).unwrap();
    assert_eq!(
        p.entry(0, 0).unwrap(),
        Expr::add([Expr::integer(2), Expr::mul([Expr::integer(-1), sqrt_three])]),
    );
}

#[test]
fn oscillator_attenuation_rejects_repeated_nonzero_boundary_frequency() {
    let a = ints([[-1, 2], [-2, -1]]);
    let identity = ints([[1, 0], [0, 1]]);
    // The peak is at ω=2 and equals 1. At equality the axis polynomial is (y−4)².
    let p = solve_bounded_real(&a, &identity, &identity, &Expr::rational(5, 4).unwrap()).unwrap();
    let five_eighths = Expr::rational(5, 8).unwrap();
    assert_eq!(
        p,
        rows([
            [five_eighths.clone(), Expr::integer(0)],
            [Expr::integer(0), five_eighths],
        ])
    );
    for gamma in [Expr::integer(1), Expr::rational(1, 2).unwrap()] {
        assert!(matches!(
            solve_bounded_real(&a, &identity, &identity, &gamma),
            Err(HinfError::ImaginaryAxis)
        ));
    }
}

#[test]
fn axis_avoidance_does_not_certify_an_unstable_hidden_mode() {
    let a = ints([[1]]);
    let b = ints([[1]]);
    let q = ints([[0]]);
    let gamma = Expr::integer(1);
    // There are no imaginary-axis roots, but the stabilizing graph has P = -2.
    assert!(matches!(
        solve_bounded_real(&a, &b, &q, &gamma),
        Err(HinfError::NoStabilizingSolution)
    ));
    // A stable hidden mode, in contrast, makes zero the valid PSD solution.
    assert_eq!(
        solve_bounded_real(&ints([[-1]]), &b, &q, &gamma).unwrap(),
        q
    );
}

#[test]
fn normalized_control_and_disturbance_can_cancel_in_the_riccati_term() {
    let a = ints([[-1]]);
    let b = ints([[1]]);
    let q = ints([[2]]);
    let solution = solve_hinf(&a, &b, &b, &q, &Expr::integer(1)).unwrap();
    assert_eq!(*solution.riccati_matrix(), ints([[1]]));
    assert_eq!(*solution.feedback_gain(), ints([[1]]));
    assert_zero_residual(&a, &q, &ints([[0]]), solution.riccati_matrix());
}

#[test]
fn rejects_invalid_weight_gamma_symbolic_data_and_unsupported_order() {
    let a = ints([[-1]]);
    let b = ints([[1]]);
    let gamma = Expr::integer(1);
    for invalid_gamma in [Expr::integer(0), Expr::integer(-1), Expr::symbol("bound")] {
        assert!(matches!(
            solve_bounded_real(&a, &b, &b, &invalid_gamma),
            Err(HinfError::InvalidGamma)
        ));
    }
    assert!(matches!(
        solve_bounded_real(&a, &b, &a, &gamma),
        Err(HinfError::InvalidStateWeight)
    ));
    let symbolic = rows([[Expr::symbol("a")]]);
    assert!(matches!(
        solve_bounded_real(&symbolic, &b, &b, &gamma),
        Err(HinfError::NonRationalInput("A"))
    ));
    let large = SymbolicExprMatrix::identity(3).unwrap();
    assert!(matches!(
        solve_bounded_real(&large, &large, &large, &gamma),
        Err(HinfError::UnsupportedOrder(3))
    ));
}

#[test]
fn source_guards_are_not_discarded_in_specialized_certificates() {
    let a = ints([[-1]]);
    let b = ints([[1]]);
    let restricted = Expr::integer(2).with_conditions([DomainCondition::NonZero(Expr::integer(0))]);
    assert!(matches!(
        solve_bounded_real(&a, &b, &b, &restricted),
        Err(HinfError::OutsideInputDomain("gamma"))
    ));
}

fn assert_zero_residual(
    a: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    g: &SymbolicExprMatrix,
    p: &SymbolicExprMatrix,
) {
    let pgp = p.mul(g).unwrap().mul(p).unwrap();
    let negative_pgp = SymbolicExprMatrix::from_triplets(
        p.rows(),
        p.columns(),
        pgp.iter_stored()
            .map(|(i, j, value)| (i, j, Expr::mul([Expr::integer(-1), value.clone()]))),
    )
    .unwrap();
    let residual = a
        .transpose()
        .unwrap()
        .mul(p)
        .unwrap()
        .add(&p.mul(a).unwrap())
        .unwrap()
        .add(q)
        .unwrap()
        .add(&negative_pgp)
        .unwrap();
    assert_eq!(residual.stored_entries(), 0);
}

fn ints<const N: usize, const M: usize>(values: [[i64; M]; N]) -> SymbolicExprMatrix {
    rows(values.map(|row| row.map(Expr::integer)))
}

fn rows<const N: usize, const M: usize>(values: [[Expr; M]; N]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(values.into_iter().map(Vec::from).collect()).unwrap()
}
