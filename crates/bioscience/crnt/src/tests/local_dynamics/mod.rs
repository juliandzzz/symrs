use std::collections::HashMap;

use num_traits::Signed;
use symrs::real_geometry::formula::RealFormula;
use symrs::real_geometry::qe::decide_real_sentence;
use symrs::{RealAlgebraic, differentiate};
use symrs_algebra::ideal::commutative::ideal_saturation;
use symrs_algebra::ideal::ideals::PolynomialIdeal;
use symrs_core::substitute;

use crate::dynamics::HurwitzAnalysis;

use super::*;

#[test]
fn schlogl_has_three_positive_steady_states_with_two_attractors() {
    let network = schlogl([6, 1, 6, 11].map(Expr::integer));
    let limits = SymbolicMatrixLimits::default();
    let structural = DeficiencyAnalysis::new(&network, limits).unwrap();
    assert_eq!(structural.deficiency(), 1);
    assert!(structural.is_weakly_reversible());
    assert!(
        structural
            .linkage_classes()
            .all(|class| class.deficiency() == 0)
    );
    let state = SteadyStateSystem::new(&network, limits).unwrap();
    let cubic = state.equations().next().unwrap().to_expr();
    let factors = [1, 2, 3].map(|root| Expr::add([Expr::symbol("X"), Expr::integer(-root)]));
    assert_same_polynomial(&cubic, &scaled(-1, Expr::mul(factors)));
    let cad = CadLimits::default();
    assert_eq!(state.count_positive_steady_states(cad).unwrap(), 3);
    assert!(state.decide_multistationarity(cad).unwrap().is_true());
    assert_eq!(
        reduced_determinant_sign(&network, limits, cad).unwrap(),
        DeterminantSign::ChangesSign
    );
    let derivative = differentiate(&cubic, &Symbol::new("X")).unwrap();
    for (root, slope) in [(1, -2), (2, 1), (3, -2)] {
        assert_eq!(
            substitute(
                &derivative,
                &HashMap::from([(Expr::symbol("X"), Expr::integer(root))])
            )
            .unwrap(),
            Expr::integer(slope)
        );
    }
}

#[test]
fn determinant_sign_handles_independent_and_fixed_rates_without_assuming_mixed_means_bistable() {
    let matrix_limits = SymbolicMatrixLimits::default();
    let parameterized = schlogl(["a", "b", "c", "d"].map(Expr::symbol));
    let no_cad = CadLimits::default().with_max_variables(0);
    assert_eq!(
        reduced_determinant_sign(&parameterized, matrix_limits, no_cad).unwrap(),
        DeterminantSign::ChangesSign
    );
    let fixed = schlogl([3, 1, 1, 3].map(Expr::integer));
    assert!(matches!(
        reduced_determinant_sign(&fixed, matrix_limits, no_cad),
        Err(CrntError::Geometry(_))
    ));
    let cad = CadLimits::default();
    assert_eq!(
        reduced_determinant_sign(&fixed, matrix_limits, cad).unwrap(),
        DeterminantSign::Nonnegative
    );
    let state = SteadyStateSystem::new(&fixed, matrix_limits).unwrap();
    assert_eq!(state.count_positive_steady_states(cad).unwrap(), 1);
    assert!(!state.decide_multistationarity(cad).unwrap().is_true());
    let on_boundary = network([("X->2X", Expr::integer(1)), ("2X->X", Expr::integer(1))]);
    let state = SteadyStateSystem::new(&on_boundary, matrix_limits).unwrap();
    assert_eq!(state.count_positive_steady_states(cad).unwrap(), 1);
}

#[test]
fn brusselator_hopf_locus_has_exact_threshold_and_transversal_crossing() {
    // Chemostat A and B, and omit the external sink species D and E.
    let network = network([
        ("0 -> X", Expr::symbol("A")),
        ("X -> Y", Expr::symbol("B")),
        ("2X+Y -> 3X", Expr::integer(1)),
        ("X -> 0", Expr::integer(1)),
    ]);
    let limits = SymbolicMatrixLimits::default();
    let state = SteadyStateSystem::new(&network, limits).unwrap();
    let ideal = state.ideal(&[], ModuleIdealLimits::default()).unwrap();
    let saturated = ideal_saturation(&ideal, &polynomial(Expr::symbol("A"))).unwrap();
    let jacobian = reduced_jacobian(&network, limits).unwrap();
    let analysis =
        HurwitzAnalysis::from_jacobian(&jacobian, &Symbol::new("lambda"), limits).unwrap();
    let delta = analysis.determinants().next().unwrap().to_expr();
    let threshold = Expr::add([
        Expr::integer(1),
        power("A", 2),
        scaled(-1, Expr::symbol("B")),
    ]);
    let constant = analysis.coefficients().last().unwrap().to_expr();
    assert!(
        saturated
            .contains(&polynomial(Expr::add([
                delta,
                scaled(-1, threshold.clone())
            ])))
            .unwrap()
    );
    assert!(
        saturated
            .contains(&polynomial(Expr::add([
                constant,
                scaled(-1, power("A", 2))
            ])))
            .unwrap()
    );
    assert_eq!(
        differentiate(&threshold, &Symbol::new("B")).unwrap(),
        Expr::integer(-1)
    );
    let locus = RealFormula::And(vec![
        state.positive_locus(&[]).unwrap(),
        analysis.spectral_hopf_conditions().unwrap(),
    ]);
    for (b, satisfies) in [(5, true), (6, false)] {
        let sample = [
            ("A", ratio(2, 1)),
            ("B", ratio(b, 1)),
            ("X", ratio(2, 1)),
            ("Y", ratio(b, 2)),
        ]
        .map(|(name, value)| {
            (
                Symbol::new(name),
                RealAlgebraic::from_rational(value).unwrap(),
            )
        });
        assert_eq!(
            locus.evaluate(&sample, CadLimits::default()).unwrap(),
            satisfies
        );
    }
    check_brusselator_nondegeneracy(&network);
}

#[test]
fn cubic_hurwitz_formula_detects_imaginary_pair_and_negative_real_root() {
    let matrix = SymbolicExprMatrix::from_rows(
        vec![vec![0, -2, 0], vec![1, 0, 0], vec![0, 0, -3]]
            .into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap();
    let lambda = Symbol::new("lambda");
    let limits = SymbolicMatrixLimits::default();
    let analysis = HurwitzAnalysis::from_jacobian(&matrix, &lambda, limits).unwrap();
    let determinants: Vec<_> = analysis.determinants().map(Polynomial::to_expr).collect();
    assert_eq!(determinants, [Expr::integer(3), Expr::integer(0)]);
    assert!(
        decide_real_sentence(
            &analysis.spectral_hopf_conditions().unwrap(),
            CadLimits::default()
        )
        .unwrap()
        .is_true()
    );
    assert!(matches!(
        HurwitzAnalysis::from_jacobian(
            &matrix,
            &lambda,
            SymbolicMatrixLimits {
                max_determinant_dimension: 2,
                ..limits
            }
        ),
        Err(CrntError::Matrix(SymbolicMatrixError::ResourceLimit { .. }))
    ));
}

fn check_brusselator_nondegeneracy(network: &ReactionNetwork) {
    // At B = 1+A², u = X-A and w = -A(X-A + Y-B/A) give
    // u' = -A w + F(u,w), w' = A u. Keep A F polynomial in the calculation.
    let [a, b, x, y, u, w] = ["A", "B", "X", "Y", "u", "w"].map(Expr::symbol);
    let ode = network.mass_action_odes().unwrap();
    let transform = PolynomialIdeal::new(
        [
            polynomial(Expr::add([
                x.clone(),
                scaled(-1, a.clone()),
                scaled(-1, u.clone()),
            ])),
            polynomial(Expr::add([
                Expr::mul([a.clone(), y]),
                scaled(-1, b.clone()),
                Expr::mul([a.clone(), u.clone()]),
                w.clone(),
            ])),
            polynomial(Expr::add([b, Expr::integer(-1), scaled(-1, power("A", 2))])),
        ],
        ["A", "B", "X", "Y", "u", "w"].map(Symbol::new),
    )
    .unwrap();
    let scaled_f = Expr::add([
        Expr::mul([
            Expr::add([Expr::integer(1), scaled(-1, power("A", 2))]),
            power("u", 2),
        ]),
        scaled(-2, Expr::mul([a.clone(), u.clone(), w.clone()])),
        scaled(-1, Expr::mul([a.clone(), power("u", 3)])),
        scaled(-1, Expr::mul([power("u", 2), w.clone()])),
    ]);
    assert!(
        transform
            .contains(&polynomial(Expr::add([
                Expr::mul([a.clone(), ode[0].clone()]),
                Expr::mul([power("A", 2), w.clone()]),
                scaled(-1, scaled_f.clone())
            ])))
            .unwrap()
    );
    assert!(
        transform
            .contains(&polynomial(Expr::add([
                Expr::mul([a.clone(), Expr::add(ode)]),
                Expr::mul([a, u.clone()])
            ])))
            .unwrap()
    );
    let f_uu = differentiate(
        &differentiate(&scaled_f, &Symbol::new("u")).unwrap(),
        &Symbol::new("u"),
    )
    .unwrap();
    let f_uuu = differentiate(&f_uu, &Symbol::new("u")).unwrap();
    let f_uw = differentiate(
        &differentiate(&scaled_f, &Symbol::new("u")).unwrap(),
        &Symbol::new("w"),
    )
    .unwrap();
    // The planar Lyapunov coefficient l1, multiplied by 16 A³, is strictly negative.
    let lyapunov = Expr::add([Expr::mul([power("A", 2), f_uuu]), Expr::mul([f_uw, f_uu])]);
    let lyapunov = substitute(
        &lyapunov,
        &HashMap::from([(u, Expr::integer(0)), (w, Expr::integer(0))]),
    )
    .unwrap();
    let lyapunov = polynomial(lyapunov);
    assert_same_polynomial(
        &lyapunov.to_expr(),
        &Expr::add([scaled(-2, power("A", 3)), scaled(-4, Expr::symbol("A"))]),
    );
    assert!(
        lyapunov
            .terms()
            .all(|(_, coefficient)| coefficient.is_negative())
    );
}

fn schlogl(rates: [Expr; 4]) -> ReactionNetwork {
    network(
        ["2X -> 3X", "3X -> 2X", "0 -> X", "X -> 0"]
            .into_iter()
            .zip(rates),
    )
}
