use super::*;
use crate::expressions::{add, complement, div, int, is_zero, neg, one, rat, sub, zero};

#[test]
fn symbolic_discrete_stationarity_passage_and_kemeny() {
    let p = Expr::symbol("p");
    let q = Expr::symbol("q");
    let matrix = rows([
        [complement(p.clone()), p.clone()],
        [q.clone(), complement(q.clone())],
    ]);
    let chain = DiscreteMarkovChain::new(matrix).unwrap();
    assert!(chain.structure().is_irreducible());
    assert_eq!(chain.structure().classes()[0].period(), Some(1));
    let pi = chain.stationary_distribution().unwrap();
    assert_same(add(pi.clone()), one());
    let sum = add([p.clone(), q.clone()]);
    assert_same(pi[0].clone(), div(q.clone(), sum.clone()));
    assert_same(pi[1].clone(), div(p.clone(), sum.clone()));
    assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
    let h = chain.expected_hitting_times(1).unwrap();
    assert_same(finite(&h[0]), div(one(), p.clone()));
    assert_same(finite(&h[1]), zero());
    let m = chain.mean_first_passage_times().unwrap();
    assert_same(finite(&m[0][0]), div(one(), pi[0].clone()));
    assert_same(finite(&m[1][0]), div(one(), q));
    assert_same(chain.kemeny_constant().unwrap(), div(one(), sum.clone()));
    assert_eq!(
        chain
            .spectral_gap(&Symbol::new("r"))
            .unwrap()
            .without_conditions(),
        complement(crate::expressions::abs(complement(sum)))
    );
}

#[test]
fn symbolic_continuous_stationarity_and_hitting_over_three_states() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let q = rows([
        [neg(a.clone()), a.clone(), zero()],
        [b.clone(), neg(add([b.clone(), c.clone()])), c.clone()],
        [zero(), d.clone(), neg(d.clone())],
    ]);
    let chain = ContinuousMarkovChain::new(q).unwrap();
    let pi = chain.stationary_distribution().unwrap();
    assert_same(add(pi.clone()), one());
    for j in 0..3 {
        let flux = add(pi
            .iter()
            .enumerate()
            .map(|(i, weight)| weight * &chain.matrix().entry(i, j).unwrap()));
        assert_same(flux, zero());
    }
    assert_same(div(pi[1].clone(), pi[0].clone()), div(a.clone(), b.clone()));
    assert_same(div(pi[2].clone(), pi[1].clone()), div(c.clone(), d));
    assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
    let h = chain.expected_hitting_times(2).unwrap();
    assert_same(
        finite(&h[0]),
        div(add([a.clone(), b.clone(), c.clone()]), &a * &c),
    );
    assert_same(finite(&h[1]), div(add([a.clone(), b]), &a * &c));
    let m = chain.mean_first_passage_times().unwrap();
    assert_same(finite(&m[0][0]), div(one(), a * pi[0].clone()));
}

#[test]
fn absorption_matrices_condition_on_fixed_support_in_both_time_models() {
    let [p, q] = ["p", "q"].map(Expr::symbol);
    let total = add([p.clone(), q.clone()]);
    let p_matrix = rows([
        [complement(total.clone()), p.clone(), q.clone()],
        [zero(), one(), zero()],
        [zero(), zero(), one()],
    ]);
    let q_matrix = rows([
        [neg(total.clone()), p.clone(), q.clone()],
        [zero(), zero(), zero()],
        [zero(), zero(), zero()],
    ]);
    let dt = DiscreteMarkovChain::new(p_matrix).unwrap();
    let ct = ContinuousMarkovChain::new(q_matrix).unwrap();
    assert_eq!(
        dt.structure().transient_states().collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        dt.structure().absorbing_states().collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert!(matches!(
        dt.stationary_distribution(),
        Err(MarkovError::NonUniqueStationaryLaw)
    ));
    let classes = ct.stationary_distributions().unwrap();
    assert_same(classes[0][1].clone(), one());
    assert_same(classes[1][2].clone(), one());
    for fundamental in [
        dt.fundamental_matrix().unwrap(),
        ct.fundamental_matrix().unwrap(),
    ] {
        assert_same(fundamental.entry(0, 0).unwrap(), div(one(), total.clone()));
    }
    for absorption in [
        dt.absorption_probabilities().unwrap(),
        ct.absorption_probabilities().unwrap(),
    ] {
        assert_eq!(absorption.transient_states, [0]);
        assert_eq!(absorption.absorbing_states, [1, 2]);
        assert_same(
            absorption.probabilities.entry(0, 0).unwrap(),
            div(p.clone(), total.clone()),
        );
        assert_same(
            absorption.probabilities.entry(0, 1).unwrap(),
            div(q.clone(), total.clone()),
        );
    }
    assert_eq!(dt.expected_hitting_times(1).unwrap()[0], MeanTime::Infinite);
    assert_eq!(
        ct.mean_first_passage_times().unwrap()[2][2],
        MeanTime::Infinite
    );
    let all_absorbing = DiscreteMarkovChain::new(SymbolicExprMatrix::identity(2).unwrap()).unwrap();
    assert_eq!(
        all_absorbing
            .absorption_probabilities()
            .unwrap()
            .probabilities
            .shape(),
        (0, 2)
    );
}

#[test]
fn killing_at_the_target_removes_paths_to_other_closed_classes() {
    let p = DiscreteMarkovChain::new(rows([[0, 1, 0], [0, 0, 1], [0, 0, 1]].map(|r| r.map(int))))
        .unwrap();
    let times = p.expected_hitting_times(1).unwrap();
    assert_same(finite(&times[0]), one());
    assert_eq!(times[2], MeanTime::Infinite);
    assert_eq!(
        p.mean_first_passage_times().unwrap()[1][1],
        MeanTime::Infinite
    );
    let pi = p.stationary_distribution().unwrap();
    assert_same(pi[2].clone(), one());
}

#[test]
fn graph_period_is_the_gcd_of_all_return_lengths() {
    let flip = DiscreteMarkovChain::new(rows([[0, 1], [1, 0]].map(|r| r.map(int)))).unwrap();
    assert_eq!(flip.structure().classes()[0].period(), Some(2));
    assert_same(flip.spectral_gap(&Symbol::new("r")).unwrap(), zero());
    assert!(matches!(
        flip.mixing_time_bounds(0.1),
        Err(MarkovError::Periodic)
    ));
    let mixed = DiscreteMarkovChain::new(rows([
        [zero(), one(), zero()],
        [rat(1, 2), zero(), rat(1, 2)],
        [one(), zero(), zero()],
    ]))
    .unwrap();
    assert_eq!(mixed.structure().classes()[0].period(), Some(1));
    assert_eq!(mixed.reversibility().unwrap(), Reversibility::NotReversible);
}

#[test]
fn validates_shapes_signs_normalization_and_unresolved_row_guards() {
    let empty = SymbolicExprMatrix::zeros(0, 0).unwrap();
    assert!(matches!(
        DiscreteMarkovChain::new(empty),
        Err(MarkovError::Shape { .. })
    ));
    assert!(matches!(
        DiscreteMarkovChain::new(rows([[zero()]])),
        Err(MarkovError::RowSum { .. })
    ));
    assert!(matches!(
        ContinuousMarkovChain::new(rows([[one()]])),
        Err(MarkovError::Entry { .. })
    ));
    let p = Expr::symbol("p");
    let chain = DiscreteMarkovChain::new(rows([[p.clone()]])).unwrap();
    assert!(chain.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate {name, args} if name.as_ref().ends_with("row_sum") && args.as_ref() == [p.clone(),one()])));
    assert!(
        !chain.stationary_distribution().unwrap()[0]
            .domain_conditions()
            .is_empty()
    );
    let nontrivial = ContinuousMarkovChain::new(rows([[zero(), p], [zero(), zero()]]));
    assert!(matches!(
        nontrivial,
        Err(MarkovError::RowSum {
            row: 0,
            expected: 0
        })
    ));
}

#[test]
fn reversible_spectra_and_numeric_mixing_bounds() {
    let dt = DiscreteMarkovChain::new(rows([
        [rat(3, 4), rat(1, 4), zero()],
        [rat(1, 4), rat(1, 2), rat(1, 4)],
        [zero(), rat(1, 4), rat(3, 4)],
    ]))
    .unwrap();
    let lambda = Symbol::new("r");
    assert_same(dt.spectral_gap(&lambda).unwrap(), rat(1, 4));
    let gap = dt.numeric_spectral_gap().unwrap();
    let quarter = rat(1, 4);
    assert!(gap.lower <= *quarter.as_rational().unwrap());
    assert!(gap.upper >= *quarter.as_rational().unwrap());
    let cheeger = dt.cheeger_bounds().unwrap();
    assert_eq!(&cheeger.conductance, quarter.as_rational().unwrap());
    assert_eq!(cheeger.gap.lower, rat(1, 32).as_rational().unwrap().clone());
    let (low, high) = dt.mixing_time_bounds(0.1).unwrap().approximate().unwrap();
    assert!((4.8..4.9).contains(&low), "{low}");
    assert!((9.6..9.7).contains(&high), "{high}");
    let (symbolic_lower, symbolic_upper) = dt
        .symbolic_mixing_time_bounds(&lambda, rat(1, 10))
        .unwrap()
        .approximate()
        .unwrap();
    assert!((4.8..4.9).contains(&symbolic_lower));
    assert!((9.6..9.7).contains(&symbolic_upper));
    let ct = ContinuousMarkovChain::new(rows(
        [[-1, 1, 0], [1, -2, 1], [0, 1, -1]].map(|r| r.map(int)),
    ))
    .unwrap();
    assert_same(ct.spectral_gap(&lambda).unwrap(), one());
    let (low, high) = ct.mixing_time_bounds(0.1).unwrap().approximate().unwrap();
    assert!((1.60..1.62).contains(&low));
    assert!((2.15..2.17).contains(&high));
}

#[test]
fn canonical_birth_death_poisson_and_queue_models() {
    let law = birth_death_stationary(&[int(2), int(3)], &[int(4), int(6)]).unwrap();
    assert_same(law[0].clone(), rat(4, 7));
    assert_same(law[1].clone(), rat(2, 7));
    assert_same(law[2].clone(), rat(1, 7));
    let arrivals = PoissonProcess::new(int(2)).unwrap();
    assert_same(arrivals.generator_entry(7, 8), int(2));
    let stopped = ContinuousMarkovChain::new(arrivals.stopped_generator(2).unwrap()).unwrap();
    assert_same(
        finite(&stopped.expected_hitting_times(2).unwrap()[0]),
        one(),
    );
    let mm1 = MmQueue::new(1, one(), int(2)).unwrap();
    assert_same(mm1.stationary_probability(4).unwrap(), rat(1, 32));
    assert_same(mm1.erlang_c(), rat(1, 2));
    assert_same(mm1.metrics().mean_system_size, one());
    let mm2 = MmQueue::new(2, int(2), int(2)).unwrap();
    assert_same(mm2.stationary_probability(0).unwrap(), rat(1, 3));
    assert_same(mm2.stationary_probability(3).unwrap(), rat(1, 12));
    assert_same(mm2.erlang_c(), rat(1, 3));
    let metrics = mm2.metrics();
    assert_same(metrics.mean_system_size, rat(4, 3));
    assert_same(metrics.mean_queue_size, rat(1, 3));
    assert_same(metrics.mean_system_time, rat(2, 3));
    assert_same(metrics.mean_waiting_time, rat(1, 6));
    assert_same(erlang_b(2, one()).unwrap(), rat(1, 5));
    assert!(MmQueue::new(2, int(4), int(2)).is_err());
    let idle = MmQueue::new(2, zero(), int(2)).unwrap();
    assert_same(idle.metrics().mean_waiting_time, zero());
    assert_same(idle.metrics().mean_system_time, rat(1, 2));
}

#[test]
fn unresolved_row_equalities_produce_exact_stationary_fluxes() {
    let [a, b, d0, d1] = ["a", "b", "d0", "d1"].map(Expr::symbol);
    let chain = DiscreteMarkovChain::new(rows([[d0, a.clone()], [b.clone(), d1]])).unwrap();
    let pi = chain.stationary_distribution().unwrap();
    assert_same(pi[0].clone(), div(b.clone(), add([a.clone(), b.clone()])));
    assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
    assert_same(
        finite(&chain.expected_hitting_times(1).unwrap()[0]),
        div(one(), a),
    );
    let no_loop =
        DiscreteMarkovChain::new(rows([[Expr::symbol("u"), one()], [one(), zero()]])).unwrap();
    assert_eq!(no_loop.structure().classes()[0].period(), Some(2));
}

#[test]
fn normalization_rejects_an_over_budget_symbolic_power() {
    let d = Expr::pow(add([Expr::symbol("u"), Expr::symbol("v")]), 2048).unwrap();
    let chain = DiscreteMarkovChain::new(rows([[d]]));
    assert!(
        matches!(chain, Err(MarkovError::Normalization(error)) if matches!(*error, symrs::TransformError::ResourceLimited(_)))
    );
}

#[test]
fn absolute_gap_accounts_for_negative_nonstationary_modes() {
    let chain =
        DiscreteMarkovChain::new(rows([[rat(1, 10), rat(9, 10)], [rat(9, 10), rat(1, 10)]]))
            .unwrap();
    assert_same(chain.spectral_gap(&Symbol::new("r")).unwrap(), rat(1, 5));
    let gap = chain.numeric_spectral_gap().unwrap();
    assert_eq!(&gap.lower, rat(1, 5).as_rational().unwrap());
    assert_eq!(gap.lower, gap.upper);
    let cheeger = chain.cheeger_bounds().unwrap();
    assert_eq!(&cheeger.gap.upper, rat(9, 5).as_rational().unwrap());
}

fn rows<const R: usize, const C: usize>(entries: [[Expr; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
}

fn finite(value: &MeanTime) -> Expr {
    let MeanTime::Finite(value) = value else {
        panic!("expected a finite hitting time");
    };
    value.clone()
}

fn assert_same(actual: Expr, expected: Expr) {
    let residual = algebra::normalize(&sub(actual.clone(), expected.clone())).unwrap();
    assert!(
        is_zero(&residual),
        "{actual} differs from {expected}: {residual}"
    );
}
