//! Fixed-rate projections and exact equilibrium fibers.

use super::*;
use num_traits::{One, Signed};

#[test]
fn reversible_paths_preserve_the_unique_state_and_stable_spectrum() {
    for variant in ["unit", "reverse", "relabel", "split"] {
        check_path(4, variant);
    }
}

#[test]
fn rational_rates_and_longer_paths() {
    check_path(4, "scaled");
    check_path(7, "unit");
    check_path(10, "unit");
    check_path(10, "scaled");
}

#[test]
fn positive_powers_on_mixed_order_paths() {
    check_path(4, "quadratic");
    check_path(10, "quadratic");
}

fn check_path(n: usize, variant: &str) {
    let mut names = (1..=n).map(|i| format!("X{i}")).collect::<Vec<_>>();
    if variant == "relabel" {
        names = names
            .iter()
            .skip(1)
            .step_by(2)
            .chain(names.iter().step_by(2))
            .cloned()
            .collect();
    }
    let mut reactions = Vec::new();
    let mut weights = Vec::new();
    for (i, pair) in names.windows(2).enumerate() {
        let power = if variant == "quadratic" && i % 3 == 1 {
            2
        } else {
            1
        };
        let rate = if variant == "scaled" {
            BigRational::new((i + 2).into(), (i + 3).into())
        } else {
            BigRational::one()
        };
        weights.push(&rate * BigRational::from_integer((power * power).into()));
        for (a, b) in [(&pair[0], &pair[1]), (&pair[1], &pair[0])] {
            let rule = format!("{power}*{a} -> {power}*{b}");
            if variant == "split" && reactions.is_empty() {
                for part in [1, 2] {
                    reactions
                        .push(Reaction::parse(&rule, Expr::rational(part, 3).unwrap()).unwrap());
                }
            } else {
                reactions.push(
                    Reaction::parse(&rule, Expr::from_normalized_rational(rate.clone())).unwrap(),
                );
            }
        }
    }
    if variant == "reverse" {
        reactions.reverse();
    }
    let model = ReactionNetwork::new(reactions).unwrap();
    let limits = BifurcationLimits::default().with_cad(CadLimits::default().with_max_variables(0));
    let totals = [Expr::integer(n)];
    let params = BTreeMap::new();
    let PositiveSteadyStates::Finite(states) =
        positive_steady_states(&model, &totals, &params, limits).unwrap()
    else {
        panic!("expected a finite fiber")
    };
    assert_eq!(states.len(), 1);
    let state = &states[0];
    assert_eq!(state.len(), n);
    for value in state.values() {
        assert_eq!(value.compare(&algebraic(1)).unwrap(), Ordering::Equal);
    }
    assert_positive_state(&model, &totals, &params, state);
    let multi = multistationarity_region(&model, &totals, limits).unwrap();
    assert!(!evaluate(
        &multi.quantifier_free(limits.cad).unwrap(),
        &params
    ));
    if n == 4 || variant != "quadratic" {
        let jacobian = reduced_jacobian(&model, limits.matrix).unwrap();
        let h = HurwitzAnalysis::from_jacobian(&jacobian, &Symbol::new("lambda"), limits.matrix)
            .unwrap();
        let ones = state
            .keys()
            .cloned()
            .map(|x| (x, BigRational::one()))
            .collect();
        let coefficients = h
            .coefficients()
            .map(|p| p.evaluate_rational(&ones).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(coefficients.len(), n);
        assert_eq!(
            coefficients[1],
            weights.iter().sum::<BigRational>() * BigRational::from_integer(2.into())
        );
        assert_eq!(
            coefficients[n - 1],
            weights.iter().product::<BigRational>() * BigRational::from_integer(n.into())
        );
        assert!(
            h.determinants()
                .all(|p| p.evaluate_rational(&ones).unwrap().is_positive())
        );
        let hopf = spectral_hopf_region(&model, &totals, limits).unwrap();
        assert!(!evaluate(
            &hopf.quantifier_free(limits.cad).unwrap(),
            &params
        ));
    }
}

#[test]
fn unequal_quadratic_rates_leave_one_nonlinear_coordinate() {
    let model = network([
        ("A -> B", Expr::integer(2)),
        ("B -> A", Expr::integer(1)),
        ("2B -> 2C", Expr::symbol("k")),
        ("2C -> 2B", Expr::integer(1)),
    ]);
    let totals = [Expr::symbol("T")];
    let limits = BifurcationLimits::default().with_cad(CadLimits::default().with_max_variables(1));
    for (k, total, expected) in [(4, 7, [1, 2, 4]), (9, 18, [2, 4, 12])] {
        let point = parameters([("k", k), ("T", total)]);
        let PositiveSteadyStates::Finite(states) =
            positive_steady_states(&model, &totals, &point, limits).unwrap()
        else {
            panic!("expected a finite fiber")
        };
        assert_eq!(states.len(), 1);
        assert_positive_state(&model, &totals, &point, &states[0]);
        for (x, value) in ["A", "B", "C"].into_iter().zip(expected) {
            assert_eq!(
                states[0][&Symbol::new(x)]
                    .compare(&algebraic(value))
                    .unwrap(),
                Ordering::Equal
            );
        }
    }
    for point in [
        parameters([("k", -1), ("T", 7)]),
        parameters([("k", 4), ("T", -7)]),
    ] {
        let result = positive_steady_states(&model, &totals, &point, limits).unwrap();
        assert!(matches!(result, PositiveSteadyStates::Finite(states) if states.is_empty()));
    }
}
