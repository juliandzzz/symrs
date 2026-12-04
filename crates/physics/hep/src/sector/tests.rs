use std::collections::BTreeMap;

use symrs_core::{Expr, Symbol};

use super::*;
use crate::graph::FeynmanGraph;

#[test]
fn higher_endpoint_powers_and_propagator_factorial() {
    // The beta-function continuation is Γ(2+ε) Γ(1−ε) Γ(−1−ε)
    // / [Γ(3) Γ(−2ε)] = −1 + O(ε) at Euclidean invariant 1.
    let graph = FeynmanGraph::massless_bubble(Expr::integer(-1));
    let expansion = SectorDecomposition::from_graph(
        &graph,
        |_| Expr::integer(0),
        &[3, 1],
        4,
        SectorOptions::default(),
    )
    .unwrap()
    .laurent(0)
    .unwrap();
    let values = expansion.evaluate(&BTreeMap::new(), 24).unwrap();
    assert!(
        values.get(&-1).copied().unwrap_or_default().abs() < 1e-12,
        "{values:?}"
    );
    assert!((values[&0] + 1.0).abs() < 1e-9, "{values:?}");
}

#[test]
fn second_order_taylor_remainder_contributes_to_finite_part() {
    // At zero momentum and masses squared (1, 0), the beta integral with
    // powers (1, 3) is e^(γ_E ε) Γ(1+ε) / [ε(1−ε)].
    let graph = FeynmanGraph::bubble([Expr::integer(1), Expr::integer(0)], Expr::integer(0));
    let expansion = SectorDecomposition::from_graph(
        &graph,
        |_| Expr::integer(0),
        &[1, 3],
        4,
        SectorOptions::default(),
    )
    .unwrap()
    .laurent(0)
    .unwrap();
    assert!(
        expansion.coefficients()[&0]
            .iter()
            .any(|term| term.variables().len() == 2)
    );
    let values = expansion.evaluate(&BTreeMap::new(), 32).unwrap();
    assert!((values[&-1] - 1.0).abs() < 1e-12, "{values:?}");
    assert!((values[&0] - 1.0).abs() < 1e-9, "{values:?}");
}

#[test]
fn tadpole_without_cube_coordinates_and_odd_dimension() {
    let graph = FeynmanGraph::tadpole(Expr::integer(4));
    let integral = |dimension| {
        SectorDecomposition::from_graph(
            &graph,
            |_| Expr::integer(0),
            &[1],
            dimension,
            SectorOptions::default(),
        )
        .unwrap()
        .laurent(0)
        .unwrap()
        .evaluate(&BTreeMap::new(), 2)
        .unwrap()
    };
    let even = integral(4);
    assert!((even[&-1] + 4.0).abs() < 1e-12);
    assert!((even[&0] - 4.0 * (4_f64.ln() - 1.0)).abs() < 1e-12);
    let odd = integral(3);
    assert!((odd[&0] + 4.0 * std::f64::consts::PI.sqrt()).abs() < 1e-12);
}

#[test]
fn numerical_specialization_rejects_missing_or_vanishing_constants() {
    let graph = FeynmanGraph::massless_bubble(Expr::mul([Expr::integer(-1), Expr::symbol("s")]));
    let expansion = SectorDecomposition::from_graph(
        &graph,
        |_| Expr::integer(0),
        &[1, 1],
        4,
        SectorOptions::default(),
    )
    .unwrap()
    .laurent(0)
    .unwrap();
    assert!(matches!(
        expansion.evaluate(&BTreeMap::new(), 16),
        Err(SectorError::MissingKinematics(_))
    ));
    let s = Symbol::new("s");
    assert!(matches!(
        expansion.evaluate(&BTreeMap::from([(s.clone(), 0.0)]), 16),
        Err(SectorError::NonEuclidean)
    ));
    let values = expansion.evaluate(&BTreeMap::from([(s, 2.0)]), 24).unwrap();
    assert!((values[&-1] - 1.0).abs() < 1e-12, "{values:?}");
    assert!((values[&0] - (2.0 - 2_f64.ln())).abs() < 1e-8, "{values:?}");
}

#[test]
fn scaleless_graph_represents_zero() {
    let graph = FeynmanGraph::massless_bubble(Expr::integer(0));
    let decomposition = SectorDecomposition::from_graph(
        &graph,
        |_| Expr::integer(0),
        &[1, 1],
        4,
        SectorOptions::default(),
    )
    .unwrap();
    assert!(decomposition.sectors().is_empty());
    assert!(decomposition.laurent(0).unwrap().coefficients().is_empty());
}
