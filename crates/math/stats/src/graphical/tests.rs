use symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
use symrs_core::{ExactConstant, Expr};

use super::{DomainCondition, Factor, FactorError, FactorGraph, VariableId};

#[test]
fn wet_grass_posterior_agrees_across_orders() {
    const C: VariableId = 12;
    const S: VariableId = 6;
    const R: VariableId = 30;
    const W: VariableId = 1;
    let graph = FactorGraph::new(vec![
        table(&[(C, 2)], &[1, 1], 2),
        table(&[(C, 2), (S, 2)], &[5, 5, 9, 1], 10),
        table(&[(C, 2), (R, 2)], &[4, 1, 1, 4], 5),
        table(
            &[(S, 2), (R, 2), (W, 2)],
            &[100, 0, 10, 90, 10, 90, 1, 99],
            100,
        ),
    ])
    .unwrap();

    for order in [[C, S], [S, C]] {
        let (rain, partition) = graph.eliminate(&[R], &[(W, 1)], &order).unwrap();
        assert_eq!(rain, table(&[(R, 2)], &[210, 509], 719));
        assert_eq!(partition, q(6471, 10000));
    }
    let (posterior, partition) = graph.eliminate(&[], &[(W, 1)], &[R, S, C]).unwrap();
    assert_eq!(posterior, table(&[], &[1], 1));
    assert_eq!(partition, q(6471, 10000));
}

#[test]
fn four_node_alarm_returns_joint_in_query_order() {
    const B: VariableId = 0;
    const E: VariableId = 1;
    const A: VariableId = 2;
    const CALL: VariableId = 3;
    let graph = FactorGraph::new(vec![
        table(&[(B, 2)], &[999, 1], 1000),
        table(&[(E, 2)], &[998, 2], 1000),
        table(
            &[(B, 2), (E, 2), (A, 2)],
            &[999, 1, 710, 290, 60, 940, 50, 950],
            1000,
        ),
        table(&[(A, 2), (CALL, 2)], &[19, 1, 2, 18], 20),
    ])
    .unwrap();

    let (posterior, partition) = graph.eliminate(&[E, B], &[(CALL, 1)], &[A]).unwrap();
    assert_eq!(
        posterior,
        table(
            &[(E, 2), (B, 2)],
            &[506975517, 8473020, 5924070, 17150],
            521389757
        ),
    );
    assert_eq!(partition, q(521389757, 10000000000));
}

#[test]
fn three_state_hmm_filters_three_observations() {
    let graph = FactorGraph::new(vec![
        table(&[(0, 3)], &[2, 3, 5], 10),
        table(&[(0, 3), (1, 3)], &[5, 3, 2, 1, 7, 2, 2, 2, 6], 10),
        table(&[(1, 3), (2, 3)], &[5, 3, 2, 1, 7, 2, 2, 2, 6], 10),
        table(&[(0, 3), (3, 2)], &[8, 2, 5, 5, 2, 8], 10),
        table(&[(1, 3), (4, 2)], &[8, 2, 5, 5, 2, 8], 10),
        table(&[(2, 3), (5, 2)], &[8, 2, 5, 5, 2, 8], 10),
    ])
    .unwrap();

    let (posterior, partition) = graph
        .eliminate(&[2], &[(3, 1), (4, 0), (5, 1)], &[0, 1])
        .unwrap();
    assert_eq!(posterior, table(&[(2, 3)], &[13394, 53835, 57168], 124397));
    assert_eq!(partition, q(124397, 1000000));
}

#[test]
fn symbolic_normalization_requires_nonzero_partition() {
    let (p, r) = (Expr::symbol("p"), Expr::symbol("r"));
    let graph = FactorGraph::new(vec![
        Factor::new(vec![(0, 2)], vec![p.clone(), r.clone()]).unwrap(),
    ])
    .unwrap();

    let (posterior, partition) = graph.eliminate(&[0], &[], &[]).unwrap();
    let z = Expr::add([p.clone(), r.clone()]);
    let inverse = Expr::pow(z.clone(), -1).unwrap();
    assert_eq!(
        partition,
        z.with_conditions([nonnegative(&p), nonnegative(&r)])
    );
    for (weight, value) in [p, r].into_iter().zip(posterior.values()) {
        assert_eq!(
            value.without_conditions(),
            Expr::mul([weight, inverse.clone()]).without_conditions()
        );
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::NonZero(z.clone()))
        );
        assert!(
            partition
                .domain_conditions()
                .iter()
                .all(|guard| value.domain_conditions().contains(guard))
        );
    }
}

#[test]
fn scalar_posterior_preserves_model_domain_even_for_unselected_rows() {
    let (p, r) = (Expr::symbol("p"), Expr::symbol("r"));
    let source_guard = DomainCondition::NonZero(r);
    let graph = FactorGraph::new(vec![
        Factor::new(
            vec![(7, 2)],
            vec![
                Expr::integer(1).with_domain_condition(source_guard.clone()),
                p.clone(),
            ],
        )
        .unwrap(),
    ])
    .unwrap();

    let (posterior, partition) = graph.eliminate(&[], &[(7, 1)], &[]).unwrap();
    assert_eq!(
        partition,
        p.with_conditions([source_guard.clone(), nonnegative(&p)])
    );
    assert_eq!(posterior.scope().len(), 0);
    assert_eq!(
        posterior.values(),
        &[Expr::integer(1).with_conditions([
            source_guard,
            nonnegative(&p),
            DomainCondition::NonZero(p.clone())
        ])],
    );
}

#[test]
fn impossible_evidence_and_unit_graph_are_distinct() {
    let graph = FactorGraph::new(vec![table(&[(2, 2), (9, 2)], &[1, 0, 3, 0], 1)]).unwrap();
    assert_eq!(
        graph.eliminate(&[2], &[(9, 1)], &[]),
        Err(FactorError::ImpossibleEvidence)
    );
    assert_eq!(
        graph.eliminate(&[], &[(9, 1)], &[2]),
        Err(FactorError::ImpossibleEvidence)
    );
    assert_eq!(
        FactorGraph::new(vec![])
            .unwrap()
            .eliminate(&[], &[], &[])
            .unwrap(),
        (table(&[], &[1], 1), Expr::integer(1)),
    );
}

#[test]
fn symbolic_zero_partition_is_rejected_when_provable() {
    let x = Expr::symbol("x");
    let twice_x = Expr::mul([Expr::integer(2), x.clone()]);
    let expanded = Expr::add([Expr::mul([x.clone(), x.clone()]), twice_x, Expr::integer(1)]);
    let square = Expr::pow(Expr::add([x, Expr::integer(1)]), 2).unwrap();
    let zero = Expr::add([square, Expr::mul([Expr::integer(-1), expanded])]);
    assert!(!zero.is_zero());
    let graph = FactorGraph::new(vec![Factor::new(vec![], vec![zero]).unwrap()]).unwrap();
    assert_eq!(
        graph.eliminate(&[], &[], &[]),
        Err(FactorError::ImpossibleEvidence)
    );
}

#[test]
fn factor_validates_dense_layout_and_exact_weight_domain() {
    assert_eq!(
        Factor::new(vec![(0, 2), (0, 2)], vec![]),
        Err(FactorError::DuplicateScopeVariable(0))
    );
    assert_eq!(
        Factor::new(vec![(0, 0)], vec![]),
        Err(FactorError::ZeroCardinality(0))
    );
    assert_eq!(
        Factor::new(vec![(0, 2), (1, 3)], vec![]),
        Err(FactorError::TableLength {
            expected: 6,
            actual: 0
        })
    );
    assert_eq!(
        Factor::new(vec![], vec![]),
        Err(FactorError::TableLength {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        Factor::new(vec![(0, usize::MAX), (1, 2)], vec![]),
        Err(FactorError::TableSizeOverflow)
    );
    assert_eq!(
        Factor::new(vec![], vec![q(-1, 3)]),
        Err(FactorError::InvalidWeight(0))
    );
    assert_eq!(
        Factor::new(
            vec![],
            vec![Expr::exact_constant(ExactConstant::ImaginaryUnit)]
        ),
        Err(FactorError::InvalidWeight(0))
    );
    assert_eq!(
        FactorGraph::new(vec![
            table(&[(0, 2)], &[1; 2], 1),
            table(&[(0, 3)], &[1; 3], 1)
        ])
        .unwrap_err(),
        FactorError::CardinalityMismatch {
            variable: 0,
            expected: 2,
            actual: 3
        },
    );
}

#[test]
fn inference_validates_query_evidence_and_complete_order() {
    let graph = FactorGraph::new(vec![table(&[(0, 2), (1, 3), (2, 1)], &[1; 6], 1)]).unwrap();
    assert_eq!(
        graph.eliminate(&[9], &[], &[]),
        Err(FactorError::UnknownVariable(9))
    );
    assert_eq!(
        graph.eliminate(&[0, 0], &[], &[]),
        Err(FactorError::DuplicateQueryVariable(0))
    );
    assert_eq!(
        graph.eliminate(&[], &[(9, 0)], &[]),
        Err(FactorError::UnknownVariable(9))
    );
    assert_eq!(
        graph.eliminate(&[0], &[(0, 0)], &[]),
        Err(FactorError::ObservedQueryVariable(0))
    );
    assert_eq!(
        graph.eliminate(&[], &[(1, 0), (1, 0)], &[]),
        Err(FactorError::DuplicateEvidenceVariable(1))
    );
    assert_eq!(
        graph.eliminate(&[], &[(1, 3)], &[]),
        Err(FactorError::EvidenceState {
            variable: 1,
            state: 3,
            cardinality: 3
        })
    );
    for order in [[9, 2], [0, 2], [1, 2], [2, 2]] {
        assert_eq!(
            graph.eliminate(&[0], &[(1, 0)], &order),
            Err(FactorError::UnexpectedOrderVariable(if order[0] == 2 {
                order[1]
            } else {
                order[0]
            }))
        );
    }
    assert_eq!(
        graph.eliminate(&[0], &[(1, 0)], &[]),
        Err(FactorError::MissingOrderVariable(2))
    );
    let (posterior, partition) = graph.eliminate(&[0], &[(1, 2)], &[2]).unwrap();
    assert_eq!(posterior, table(&[(0, 2)], &[1, 1], 2));
    assert_eq!(partition, Expr::integer(2));
}

#[test]
fn disconnected_factors_can_overflow_the_final_dense_product() {
    let variables: Vec<_> = (0..usize::BITS as usize).collect();
    let factors = variables
        .iter()
        .map(|&id| table(&[(id, 2)], &[1; 2], 1))
        .collect();
    let graph = FactorGraph::new(factors).unwrap();
    assert_eq!(
        graph.eliminate(&variables, &[], &[]),
        Err(FactorError::TableSizeOverflow)
    );
}

fn table(scope: &[(VariableId, usize)], numerators: &[i64], denominator: i64) -> Factor {
    Factor::new(
        scope.to_vec(),
        numerators.iter().map(|&n| q(n, denominator)).collect(),
    )
    .unwrap()
}

fn q(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn nonnegative(value: &Expr) -> DomainCondition {
    DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [value.clone()])
}
