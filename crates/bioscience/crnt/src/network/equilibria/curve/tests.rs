use super::*;
use crate::network::{Reaction, ReactionNetwork};
use symrs::Expr;

fn reaction(rule: &str, rate: i32) -> Reaction {
    Reaction::parse(rule, Expr::integer(rate)).unwrap()
}

#[test]
fn multistationarity_eliminates_long_reversible_chains_in_one_block() {
    for length in [8, 32, 80] {
        let mut reactions = Vec::new();
        for i in 0..length {
            let next = i + 1;
            reactions.push(reaction(&format!("X{i} -> X{next}"), 2));
            reactions.push(reaction(&format!("X{next} -> X{i}"), 1));
        }
        let state = ReactionNetwork::new(reactions)
            .unwrap()
            .steady_state_system()
            .unwrap();
        let curve = state.parameterize_steady_states().unwrap().unwrap();
        for ode in state.equations() {
            assert!(
                RationalFunction::from_polynomial(ode.clone())
                    .substitute(&curve.values)
                    .unwrap()
                    .is_zero()
            );
        }
        let no_cad = CadLimits::default().with_max_variables(0);
        assert!(state.decide_multistationarity(no_cad).unwrap().is_false());
    }
}

#[test]
fn multistationarity_preserves_the_edelstein_curve_across_linear_reservoirs() {
    for length in [4, 20, 72] {
        let mut reactions = vec![
            reaction("A -> 2A", 31),
            reaction("2A -> A", 1),
            reaction("A+B -> C", 1),
            reaction("C -> A+B", 1),
            reaction("C -> B", 1),
            reaction("B -> C", 1),
        ];
        let mut previous = "A".to_owned();
        for i in 0..length {
            let next = format!("X{i}");
            reactions.push(reaction(&format!("{previous} -> {next}"), 1));
            reactions.push(reaction(&format!("{next} -> {previous}"), 1));
            previous = next;
        }
        let state = ReactionNetwork::new(reactions)
            .unwrap()
            .steady_state_system()
            .unwrap();
        let decision = state
            .decide_multistationarity(CadLimits::default().with_max_variables(2))
            .unwrap();
        assert!(decision.is_true());
        assert_eq!(decision.evidence().unwrap().len(), 2);
    }
}

#[test]
fn multistationarity_does_not_discard_a_positive_exceptional_component() {
    // dA = A(A-1)(B-1), dB = 0. Cancelling A-1 in a pivot for B would
    // discard positive equilibria at A=1 and arbitrary B.
    let state = ReactionNetwork::new(
        ["2A+B -> 3A+B", "2A -> A", "A+B -> B", "A -> 2A"].map(|rule| reaction(rule, 1)),
    )
    .unwrap()
    .steady_state_system()
    .unwrap();
    assert!(state.parameterize_steady_states().unwrap().is_none());
    let decision = state
        .decide_multistationarity(CadLimits::default())
        .unwrap();
    assert!(decision.is_true());
    assert!(
        state
            .multistationarity_locus()
            .unwrap()
            .evaluate(decision.evidence().unwrap(), CadLimits::default())
            .unwrap()
    );
}
