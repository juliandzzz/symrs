//! Public controls and failure modes for exact Euclidean integration.

use symrs_algebra::RationalFunctionError;
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

use super::HyperlogLimits;
use crate::graph::{ExternalLeg, GraphError};
use crate::hyperlog::fibration::FibrationError;
use crate::hyperlog::fubini::{LinearOrder, LinearReducibilityError, LinearReducibilityOptions};
use crate::hyperlog::rational::RationalKernelError;
use crate::hyperlog::rationalize::RationalizationError;

/// Controls exact integration in each affine chart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrationSettings {
    /// Maximum active hyperlog weight; each integration stage reserves one
    /// slot for a possible logarithmic primitive. Frozen coefficients are excluded.
    pub max_weight: usize,
    /// Reject uncanceled power or logarithmic divergences at either endpoint.
    /// Cancellation is exact in the word basis, with rational-function logarithm
    /// identities and selected special values. Unresolved identities can still
    /// be reported as divergences when no independent convergence proof exists.
    /// If disabled, return the difference of the two regularized finite parts.
    pub check_divergences: bool,
    /// Try a single contour-certified quadratic coordinate change when reduction
    /// or fibration is obstructed. A transformed search uses the same limits
    /// per trial chart; a change never certifies linear reducibility by itself.
    pub rationalize: bool,
}

impl Default for IntegrationSettings {
    fn default() -> Self {
        Self {
            max_weight: 10,
            check_divergences: true,
            rationalize: false,
        }
    }
}

/// Integrate in the supplied order by default, or search for a certified order.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ParametricIntegrateOptions {
    pub(super) settings: IntegrationSettings,
    pub(super) search: Option<LinearReducibilityOptions>,
}

impl ParametricIntegrateOptions {
    /// Use these controls for every integration stage.
    #[must_use]
    pub const fn with_settings(mut self, settings: IntegrationSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Search for a linearly reducible order after fixing the final variable.
    /// The order certificate does not certify convergence or the integration contour.
    #[must_use]
    pub const fn with_search(mut self, search: LinearReducibilityOptions) -> Self {
        self.search = Some(search);
        self
    }
}

/// Options for scalar unit-power Schwinger integrals in even space-time dimension.
#[derive(Clone, Copy, Debug)]
pub struct GraphPeriodOptions<K = fn(&[&ExternalLeg]) -> Expr> {
    /// Positive even space-time dimension (4 by default).
    pub dimension: u32,
    /// Integration controls shared by all charts.
    pub integration: IntegrationSettings,
    /// Order-search budget per chart.
    pub linear_reducibility: LinearReducibilityOptions,
    /// Bounds for convergence proofs.
    pub limits: HyperlogLimits,
    /// Minkowski cut invariants for constructing the Symanzik polynomials.
    pub kinematics: K,
}

impl Default for GraphPeriodOptions {
    fn default() -> Self {
        Self {
            dimension: 4,
            integration: IntegrationSettings::default(),
            linear_reducibility: LinearReducibilityOptions::default(),
            limits: HyperlogLimits::default(),
            kinematics: super::super::fubini::symbolic_cut_invariant,
        }
    }
}

impl<K> GraphPeriodOptions<K> {
    /// Supply the squared incoming momentum for multi-leg cuts of the graph.
    #[must_use]
    pub fn with_kinematics<F>(self, kinematics: F) -> GraphPeriodOptions<F>
    where
        F: Fn(&[&ExternalLeg]) -> Expr,
    {
        GraphPeriodOptions {
            dimension: self.dimension,
            integration: self.integration,
            linear_reducibility: self.linear_reducibility,
            limits: self.limits,
            kinematics,
        }
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IntegrationError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expr(#[from] ExprError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Kernel(#[from] RationalKernelError),
    #[error(transparent)]
    Fibration(#[from] FibrationError),
    #[error(transparent)]
    LinearReducibility(#[from] LinearReducibilityError),
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Rationalization(#[from] RationalizationError),
    #[error("no linearly reducible order in this projective chart: {0:?}")]
    ObstructedOrder(LinearOrder),
    #[error(
        "graph periods require a positive even dimension and nonnegative Schwinger scale power"
    )]
    UnsupportedGraphDimension,
    #[error("Cheng–Wu projection needs a nonempty list of distinct variables")]
    InvalidProjection,
    #[error("cannot rebase {expression} as hyperlogarithms in {variable:?}")]
    UnsupportedDependence { variable: Symbol, expression: Expr },
    #[error("positive real pole {0} lies on the integration path")]
    InteriorPole(Expr),
    #[error("real logarithm has nonpositive argument near zero: {0}")]
    NonpositiveLogarithm(Expr),
    #[error("hyperlogarithm weight exceeds the configured limit")]
    WeightLimit,
    #[error("uncanceled t^{power} log(t)^{log_power} coefficient at {endpoint} in {variable:?}")]
    Divergence {
        variable: Symbol,
        endpoint: &'static str,
        power: i32,
        log_power: usize,
    },
}

impl IntegrationError {
    pub(super) fn unsupported(expression: &Expr, variable: &Symbol) -> Self {
        Self::UnsupportedDependence {
            variable: variable.clone(),
            expression: expression.clone(),
        }
    }
}
