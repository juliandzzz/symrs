//! Projective sector decomposition and Laurent expansion of scalar Feynman integrals.
//!
//! With positive Euclidean `F`, propagator powers `νᵢ`, `ν = Σνᵢ`, and
//! `d = dimension − 2ε`, the convention is
//! `exp(γ_E L ε) Γ(ν − Ld/2) / ΠΓ(νᵢ)` times the simplex integral of
//! `Πxᵢ^(νᵢ−1) U^(ν−(L+1)d/2) F^(Ld/2−ν)`. There is no additional
//! scale, Minkowski sign, or loop-measure factor.
//!
//! A primary chart divides all parameters by their largest member. By
//! homogeneity, integrating the simplex constraint then just sets that
//! member to one; each other coordinate runs over the unit interval.
//! This module targets the real Euclidean region, not contour deformation.

mod decomposition;
mod laurent;
mod numerics;

pub use decomposition::{EndpointExponent, Sector, SectorDecomposition, SectorOptions};
pub use laurent::{SectorIntegrand, SectorLaurent};

use symrs_core::{ExprError, Symbol};
use thiserror::Error;

use crate::graph::GraphError;

/// A chart could not be constructed, Laurent-expanded, or evaluated.
#[derive(Debug, Error)]
pub enum SectorError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error("expected {expected} positive propagator powers for the graph, got {actual}")]
    PropagatorCount { expected: usize, actual: usize },
    #[error("propagator {index} has zero power")]
    ZeroPropagatorPower { index: usize },
    #[error("the integral must have at least one propagator and a nonzero homogeneous U")]
    InvalidSymanzik,
    #[error("sector decomposition exceeded maximal blowup depth {0}")]
    DepthLimit(usize),
    #[error("sector arithmetic overflow")]
    Overflow,
    #[error("sector resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("dimensional regularization does not regulate an endpoint pole in {}", .0.name())]
    UnregulatedEndpoint(Symbol),
    #[error("missing kinematic value for {}", .0.name())]
    MissingKinematics(Symbol),
    #[error(
        "numerical integration requires nonnegative residual coefficients and a positive constant"
    )]
    NonEuclidean,
    #[error("quadrature order must be at least 2, got {0}")]
    InvalidQuadratureOrder(usize),
    #[error("non-finite numerical sector evaluation")]
    NonFinite,
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use symrs_core::{Expr, Symbol};

    use super::*;
    use crate::graph::FeynmanGraph;

    #[test]
    fn sector_budgets_are_explicit_and_cooperative() {
        let graph = FeynmanGraph::massless_bubble(Expr::integer(-1));
        let decompose = |options| {
            SectorDecomposition::from_graph(&graph, |_| Expr::integer(0), &[1, 1], 4, options)
        };
        const OPEN: SectorOptions = SectorOptions::unbounded();
        assert!(matches!(
            decompose(OPEN.with_max_charts(1)),
            Err(SectorError::ResourceLimit("chart count"))
        ));
        let limited = decompose(OPEN.with_max_quadrature_points(1))
            .unwrap()
            .laurent(-1)
            .unwrap();
        assert!(matches!(
            limited.evaluate(&BTreeMap::new(), 2),
            Err(SectorError::ResourceLimit(_))
        ));
        let decomposition = decompose(OPEN).unwrap();
        let expansion = decomposition.laurent(-1).unwrap();
        let values = expansion.evaluate(&BTreeMap::new(), 257).unwrap();
        assert!((values[&-1] - 1.0).abs() < 1e-12);
        let timeout =
            symrs_core::with_timeout(std::time::Duration::ZERO, || decomposition.laurent(100));
        assert!(matches!(timeout, Err(SectorError::Cancelled(error)) if error.is_timeout()));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let cancelled = symrs_core::with_cancellation(&token, || {
            expansion.evaluate(&BTreeMap::new(), usize::MAX)
        });
        assert!(matches!(cancelled, Err(SectorError::Cancelled(error)) if error.is_requested()));
        assert!(matches!(
            decomposition.laurent(i32::MAX),
            Err(SectorError::ResourceLimit(_))
        ));
    }

    #[test]
    fn laurent_expansion_exceeds_sixteen_orders() {
        let graph = FeynmanGraph::tadpole(Expr::integer(1));
        let expansion = SectorDecomposition::from_graph(
            &graph,
            |_| Expr::integer(0),
            &[1],
            1,
            SectorOptions::default(),
        )
        .unwrap()
        .laurent(17)
        .unwrap();
        assert!(expansion.coefficients().contains_key(&17));
    }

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
        let graph =
            FeynmanGraph::massless_bubble(Expr::mul([Expr::integer(-1), Expr::symbol("s")]));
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
}
