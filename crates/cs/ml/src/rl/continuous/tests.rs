use super::*;
use symrs::Polynomial;

#[test]
fn hjb_adds_time_once_and_uses_the_ito_generator_for_stratonovich_actions() {
    let x = Expr::symbol("x");
    let t = Expr::symbol("t");
    let x_squared = x.pow_i64(2).unwrap();
    let value = t.pow_i64(2).unwrap() + &x_squared;
    let model = scalar_hjb(vec![HjbAction::new(
        SdeConvention::Stratonovich,
        vec![t.clone()],
        matrix([[x.clone()]]),
        n(3),
    )]);
    let residual = model.residual(&value).unwrap();
    // The drift correction contributes x² and the second derivative contributes x².
    let expected_action = 3 + 2 * &t * &x + 2 * &x_squared;
    let [action] = residual.action_candidates() else {
        panic!("expected one action");
    };
    assert!(
        Polynomial::from_expr(&(action - expected_action))
            .unwrap()
            .is_zero()
    );
    let expected = 3 + 2 * &t * &x + 2 * &t - 2 * t.pow_i64(2).unwrap();
    assert!(
        Polynomial::from_expr(&(residual.hard() - &expected))
            .unwrap()
            .is_zero()
    );
    assert!(
        Polynomial::from_expr(&(residual.soft(rate(5)).unwrap() - expected))
            .unwrap()
            .is_zero()
    );
    assert!(matches!(
        residual.soft(rate(0)),
        Err(ContinuousRlError::NonPositiveRate("temperature"))
    ));
}

#[test]
fn hard_and_shannon_soft_hjb_combine_the_same_ordered_actions() {
    let x = Expr::symbol("x");
    let t = Expr::symbol("t");
    let left = x.clone();
    let right = 1 - &x;
    let model = scalar_hjb(vec![stationary(left.clone()), stationary(right.clone())]);
    let residual = model.residual(&t).unwrap();
    assert_eq!(residual.action_candidates(), &[left.clone(), right.clone()]);
    let common = 1 - 2 * &t;
    assert_eq!(
        residual.hard(),
        &common + frac(1, 2) * (1 + abs(&x - (1 - &x)))
    );
    assert_eq!(
        residual.soft(rate(2)).unwrap(),
        common + 2 * ln(exp(frac(1, 2) * &left) + exp(frac(1, 2) * &right))
    );
}

#[test]
fn shannon_bonus_counts_distinct_actions_even_if_their_scores_tie() {
    let model = scalar_hjb(vec![stationary(n(5)), stationary(n(5)), stationary(n(5))]);
    let residual = model.residual(&n(0)).unwrap();
    assert_eq!(residual.soft(rate(2)).unwrap(), 2 * ln(3 * exp(frac(5, 2))));
}

#[test]
fn hjb_rejects_empty_actions_invalid_discount_and_incompatible_sde_shapes() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    assert!(matches!(
        FiniteActionHjb::new(std::slice::from_ref(&x), t.clone(), rate(1), vec![]),
        Err(ContinuousRlError::EmptyActions)
    ));
    assert!(matches!(
        FiniteActionHjb::new(
            std::slice::from_ref(&x),
            t.clone(),
            BigRational::new_raw(1.into(), 0.into()),
            vec![stationary(n(0))],
        ),
        Err(ContinuousRlError::NonPositiveRate("discount"))
    ));
    assert!(matches!(
        FiniteActionHjb::new(
            &[x],
            t,
            rate(1),
            vec![HjbAction::new(
                SdeConvention::Ito,
                vec![],
                ints([[0]]),
                n(0)
            )],
        ),
        Err(ContinuousRlError::Sde(SdeError::Shape { .. }))
    ));
}

#[test]
fn scalar_lqr_uses_discount_shift_gaussian_factors_and_additive_noise_trace() {
    // A=4 and ρ=6 give A_shift=1, with P=3 and K=3. The physical drift
    // A-BK is positive; only the shifted closed loop is certified Hurwitz.
    let sigma = Expr::symbol("sigma");
    let (a, b, q, r, noise) = (
        ints([[4]]),
        ints([[1]]),
        ints([[3]]),
        ints([[1]]),
        matrix([[sigma.clone(), n(1)]]),
    );
    let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(6), rate(3)).unwrap();
    let solution = problem.solve().unwrap();
    assert_eq!(solution.riccati_matrix(), &ints([[3]]));
    let x = Expr::symbol("x");
    assert_eq!(
        solution.mean(&matrix([[x.clone()]])).unwrap(),
        matrix([[-3 * x]])
    );
    assert_eq!(solution.control_covariance(), &matrix([[frac(3, 2)]]));
    let expected_noise = 3 * (sigma.pow_i64(2).unwrap() + 1);
    let expected_offset = frac(1, 6) * (expected_noise - frac(3, 2) * ln(3 * pi()));
    assert_eq!(solution.value_offset(), &expected_offset);
    assert!(matches!(
        problem.certify_candidate(&ints([[-1]])),
        Err(ContinuousRlError::UncertifiedRiccatiMatrix)
    ));
    assert!(matches!(
        solution.mean(&ints([[1, 2]])),
        Err(ContinuousRlError::Shape("state"))
    ));
}

#[test]
fn certified_higher_order_lqr_uses_the_control_dimension_in_the_normalizer() {
    let (a, b, q, r, noise) = (
        SymbolicExprMatrix::identity(3).unwrap(),
        ints([[2, 0], [0, 4], [0, 0]]),
        ints([[4, 0, 0], [0, 4, 0], [0, 0, 2]]),
        ints([[2, 0], [0, 8]]),
        SymbolicExprMatrix::zeros(3, 0).unwrap(),
    );
    let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(4), rate(4)).unwrap();
    assert!(matches!(
        problem.solve(),
        Err(ContinuousRlError::Control(ControlError::ClosedFormOrder))
    ));
    let solution = problem.certify_candidate(&a).unwrap();
    assert_eq!(solution.riccati_matrix(), &a);
    assert_eq!(
        solution.mean(&ints([[3], [4], [5]])).unwrap(),
        ints([[-3], [-2]])
    );
    assert_eq!(
        solution.control_covariance(),
        &matrix([[n(1), n(0)], [n(0), frac(1, 4)]])
    );
    let expected_offset = frac(-1, 2) * ln(frac(1, 16) * (4 * pi()).pow_i64(2).unwrap());
    assert_eq!(solution.value_offset(), &expected_offset);
}

#[test]
fn lqr_does_not_promote_a_conditional_care_certificate_to_a_solution() {
    let (a, b, q, r, noise) = (
        ints([[0]]),
        ints([[0]]),
        matrix([[2 * Expr::symbol("q_parameter")]]),
        ints([[1]]),
        ints([[0]]),
    );
    let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(2), rate(1)).unwrap();
    assert!(matches!(
        problem.certify_candidate(&matrix([[Expr::symbol("q_parameter")]])),
        Err(ContinuousRlError::UncertifiedRiccatiMatrix)
    ));
}

#[test]
fn lqr_validates_rates_noise_rows_and_control_dimensions() {
    let a = ints([[1]]);
    assert!(matches!(
        EntropyLqr::new(&a, &a, &a, &a, &a, rate(0), rate(1)),
        Err(ContinuousRlError::NonPositiveRate("discount"))
    ));
    assert!(matches!(
        EntropyLqr::new(&a, &a, &a, &a, &a, rate(1), rate(-1)),
        Err(ContinuousRlError::NonPositiveRate("temperature"))
    ));
    assert!(matches!(
        EntropyLqr::new(&a, &a, &a, &a, &ints([[1], [1]]), rate(1), rate(1)),
        Err(ContinuousRlError::Shape("noise"))
    ));
    let bad_b = ints([[1], [1]]);
    let problem = EntropyLqr::new(&a, &bad_b, &a, &a, &a, rate(1), rate(1)).unwrap();
    assert!(matches!(
        problem.solve(),
        Err(ContinuousRlError::Control(ControlError::Shape("B")))
    ));
}

fn scalar_hjb(actions: Vec<HjbAction>) -> FiniteActionHjb {
    FiniteActionHjb::new(&[Symbol::new("x")], Symbol::new("t"), rate(2), actions).unwrap()
}

fn stationary(reward: Expr) -> HjbAction {
    HjbAction::new(SdeConvention::Ito, vec![n(0)], ints([[0]]), reward)
}

fn rate(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn n(value: i32) -> Expr {
    Expr::integer(value)
}

fn frac(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn ints<const M: usize, const N: usize>(entries: [[i32; N]; M]) -> SymbolicExprMatrix {
    matrix(entries.map(|row| row.map(n)))
}

fn matrix<const M: usize, const N: usize>(entries: [[Expr; N]; M]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
}
