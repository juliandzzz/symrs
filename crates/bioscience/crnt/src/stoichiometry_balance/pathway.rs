use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::integer_search::{IntegerDomain, IntegerMinimum, minimize_integer_sum};
use super::{IntegerSearchLimits, StoichiometricInteger};
use crate::{
    CrntError,
    network::{ReactionNetwork, change},
};

/// Search budget and optional upper bound on the number of reaction uses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PathwayLimits {
    max_reaction_uses: Option<u64>,
    integer_search: IntegerSearchLimits,
}

impl PathwayLimits {
    /// Bounds the total reaction count, or omits that bound with `None`.
    #[must_use]
    pub const fn with_max_reaction_uses(mut self, limit: Option<u64>) -> Self {
        self.max_reaction_uses = limit;
        self
    }

    /// Sets the limits on exact integer search.
    #[must_use]
    pub const fn with_integer_search_limits(mut self, limits: IntegerSearchLimits) -> Self {
        self.integer_search = limits;
        self
    }
}

/// Reaction counts attaining a target net change with the fewest uses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetPathway {
    reaction_uses: Vec<StoichiometricInteger>,
    total_uses: StoichiometricInteger,
}

impl NetPathway {
    /// Nonnegative multiplicities in the order of [`ReactionNetwork::reactions`].
    pub fn reaction_uses(&self) -> &[StoichiometricInteger] {
        &self.reaction_uses
    }

    /// Sum of the reaction multiplicities.
    pub const fn total_uses(&self) -> &StoichiometricInteger {
        &self.total_uses
    }
}

/// An exact outcome of minimizing the number of directed reaction uses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PathwayOutcome {
    /// A globally minimum net pathway; ties may return any minimum.
    Minimum(NetPathway),
    /// No integer net pathway exists, even without a reaction-count cap.
    Infeasible,
    /// No net pathway uses at most `max_reaction_uses` reactions.
    /// A pathway using more reactions may exist.
    InfeasibleWithinLimit { max_reaction_uses: u64 },
}

/// Finds a shortest net pathway with the default search budget and no use cap.
///
/// # Errors
/// See [`minimum_net_pathway_with_limits`] for error conditions.
pub fn minimum_net_pathway(
    network: &ReactionNetwork,
    target: &[StoichiometricInteger],
) -> Result<PathwayOutcome, CrntError> {
    minimum_net_pathway_with_limits(network, target, PathwayLimits::default())
}

/// Minimizes the total uses of the given directed reactions over nonnegative integers.
///
/// The target is a **net** product-minus-reactant change, in the order of
/// [`ReactionNetwork::species`]. The function solves `N x = target`, where
/// `N` is the network stoichiometric matrix, without using rate constants.
/// It does not impose a firing order, check availability of reactants
/// or catalysts during a sequence, or take an initial inventory. Each
/// direction of a reversible reaction must be supplied separately.
///
/// # Errors
/// Returns an error for a mismatched target or if an exact LP or search
/// bound is exhausted. An error is not evidence that a pathway is absent.
pub fn minimum_net_pathway_with_limits(
    network: &ReactionNetwork,
    target: &[StoichiometricInteger],
    limits: PathwayLimits,
) -> Result<PathwayOutcome, CrntError> {
    let species = network.species();
    let reactions = network.reactions();
    if target.len() != species.len() {
        return Err(CrntError::InvalidStoichiometryBalance {
            reason: "pathway target length must equal the network species count",
        });
    }
    limits
        .integer_search
        .check_model_size(species.len(), reactions.len())?;
    let species: Vec<_> = species.collect();
    let reactions: Vec<_> = reactions.collect();
    let matrix = DenseMatrix::from_fn(species.len(), reactions.len(), |row, col| {
        StoichiometricInteger::from(change(reactions[col], species[row]))
    })
    .expect("matrix dimensions checked before allocation");
    let domain = IntegerDomain::Nonnegative {
        max_sum: limits.max_reaction_uses,
    };
    Ok(
        match minimize_integer_sum(&matrix, target, domain, limits.integer_search)? {
            IntegerMinimum::Optimal { point, sum } => PathwayOutcome::Minimum(NetPathway {
                reaction_uses: point,
                total_uses: sum,
            }),
            IntegerMinimum::Infeasible => PathwayOutcome::Infeasible,
            IntegerMinimum::InfeasibleWithinLimit { max_sum } => {
                PathwayOutcome::InfeasibleWithinLimit {
                    max_reaction_uses: max_sum,
                }
            }
        },
    )
}
