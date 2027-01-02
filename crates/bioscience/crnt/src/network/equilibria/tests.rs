use super::*;
use crate::network::{Reaction, ReactionNetwork};

#[test]
fn boundary_linear_equilibria_scale_with_the_positive_face_without_cad() {
    let no_cad = CadLimits::default().with_max_variables(0);
    for count in [8, 24, 64] {
        let mut reactions = vec![Reaction::parse("A -> X1", Expr::integer(1)).unwrap()];
        for i in 1..count {
            let next = i + 1;
            reactions.push(Reaction::parse(&format!("X{i} -> X{next}"), Expr::integer(2)).unwrap());
            reactions.push(Reaction::parse(&format!("X{next} -> X{i}"), Expr::integer(1)).unwrap());
        }
        let state = ReactionNetwork::new(reactions)
            .unwrap()
            .steady_state_system()
            .unwrap();
        let zeros = [Species::new("A").unwrap()];
        for (total, expected) in [
            (Expr::integer(1), true),
            (Expr::integer(0), false),
            (Expr::symbol("T"), true),
        ] {
            assert_eq!(
                state
                    .decide_boundary_steady_state(&[total], &zeros, no_cad)
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn boundary_nonlinear_equations_still_observe_cad_limits() {
    let network = ReactionNetwork::new(
        ["A -> 0", "0 -> 2X", "2X -> 0"]
            .map(|rule| Reaction::parse(rule, Expr::integer(1)).unwrap()),
    )
    .unwrap();
    let state = network.steady_state_system().unwrap();
    let zeros = [Species::new("A").unwrap()];
    let no_cad = CadLimits::default().with_max_variables(0);
    assert!(matches!(
        state.decide_boundary_steady_state(&[], &zeros, no_cad),
        Err(CrntError::Geometry(_))
    ));
    assert!(
        state
            .decide_boundary_steady_state(&[], &zeros, CadLimits::default())
            .unwrap()
    );
}

#[test]
fn multistationarity_respects_independent_totals_and_shared_inflows_without_cad() {
    let no_cad = CadLimits::default().with_max_variables(0);
    for pools in [4, 16, 48] {
        let mut reactions = vec![
            Reaction::parse("0 -> Z", Expr::symbol("u")).unwrap(),
            Reaction::parse("Z -> 0", Expr::integer(2)).unwrap(),
        ];
        for i in 0..pools {
            reactions.push(Reaction::parse(&format!("A{i} -> B{i}"), Expr::integer(1)).unwrap());
            reactions.push(Reaction::parse(&format!("B{i} -> A{i}"), Expr::integer(2)).unwrap());
        }
        let state = ReactionNetwork::new(reactions)
            .unwrap()
            .steady_state_system()
            .unwrap();
        assert_eq!(state.conservation_forms().len(), pools);
        assert!(state.decide_multistationarity(no_cad).unwrap().is_false());
    }
}
