use std::sync::Arc;

use num_bigint::BigUint;
pub use symrs::tensor_ir::ContractionTree;
use symrs::tensor_ir::{ContractionPlanner, DimExpr, PlanningError};
use symrs_core::WorkGuard;

use super::super::{Orbital, TensorEquation};
use super::schema::{self, Term};
use super::{ContractionError, ContractionLimits, OrbitalPolynomial};

/// A tree and its exact dense-loop arithmetic and scratch costs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContractionPlan {
    tree: Arc<ContractionTree>,
    flops: OrbitalPolynomial,
    peak_scratch: Vec<OrbitalPolynomial>,
}

impl ContractionPlan {
    #[must_use]
    pub fn tree(&self) -> &ContractionTree {
        &self.tree
    }

    /// Multiplications and additions in the contraction and final scaled output update.
    /// Does not count address arithmetic, delta comparisons, copies, stores, or coefficient setup.
    #[must_use]
    pub const fn flops(&self) -> &OrbitalPolynomial {
        &self.flops
    }

    /// Peak scratch in elements is the pointwise maximum of these polynomials (empty means zero).
    /// This excludes inputs, output and scalar loop variables.
    #[must_use]
    pub fn peak_scratch(&self) -> &[OrbitalPolynomial] {
        &self.peak_scratch
    }

    /// Evaluate peak scratch exactly at specific orbital dimensions.
    #[must_use]
    pub fn scratch_at(&self, n_occupied: usize, n_virtual: usize) -> BigUint {
        self.peak_scratch
            .iter()
            .map(|p| p.evaluate(n_occupied, n_virtual))
            .max()
            .unwrap_or_default()
    }

    /// Choose the asymptotically best plan when both orbital dimensions equal `n`.
    ///
    /// As `n` grows, minimize FLOPs first and then peak scratch, comparing exact
    /// coefficients in descending degree order. Ties retain the first plan.
    #[must_use]
    pub fn select_balanced(plans: &[Self]) -> Option<&Self> {
        plans.iter().min_by_key(|plan| {
            let flops = plan.flops.balanced_coefficients();
            let scratch = plan
                .peak_scratch
                .iter()
                .map(OrbitalPolynomial::balanced_coefficients)
                .max()
                .unwrap_or_default();
            (flops, scratch)
        })
    }
}

/// Enumerate nondominated schedules for each term in equation order.
///
/// The subset DP compares exact FLOPs coefficientwise and scratch envelopes by
/// coefficientwise upper bounds. It preserves incomparable bivariate powers.
/// This conservative dominance test can retain redundant schedules, but it never
/// removes the optimum at any concrete dimensions for FLOPs and then scratch, or
/// for any other objective monotone in those two costs.
///
/// # Errors
/// Returns an error on inconsistent equation metadata or if a search bound is exceeded.
pub fn plan_contractions(
    equation: &TensorEquation,
    limits: ContractionLimits,
) -> Result<Vec<Vec<ContractionPlan>>, ContractionError> {
    plan_validated(&schema::validate(equation, limits)?, limits)
}

pub(super) fn plan_validated(
    terms: &[Term<'_>],
    limits: ContractionLimits,
) -> Result<Vec<Vec<ContractionPlan>>, ContractionError> {
    let mut budget = WorkGuard::with_limit(Some(limits.max_candidates));
    terms
        .iter()
        .map(|term| plan_term(term, &mut budget))
        .collect()
}
fn plan_term(
    term: &Term<'_>,
    budget: &mut WorkGuard,
) -> Result<Vec<ContractionPlan>, ContractionError> {
    let update =
        OrbitalPolynomial::monomial(schema::powers(term.equation_output().iter().copied()), 2);
    let input = term.tensor_term();
    let dimensions = term
        .equation_output()
        .iter()
        .chain(&input.dummy_spaces)
        .map(|space| match space {
            Orbital::Occupied => DimExpr::named("occupied"),
            Orbital::Virtual => DimExpr::named("virtual"),
        })
        .collect();
    let labels = input
        .factors
        .iter()
        .map(|factor| factor.axes.clone())
        .collect();
    let planner = ContractionPlanner::new(dimensions, term.equation_output().len(), labels)
        .expect("validated orbital labels");
    let plans = planner.pareto(budget).map_err(|error| match error {
        PlanningError::SubsetOverflow { factors } => ContractionError::SubsetOverflow { factors },
        PlanningError::Budget(error) => {
            error.into_error(|limit| ContractionError::SearchLimit { limit })
        }
    })?;
    Ok(plans
        .into_iter()
        .map(|plan| ContractionPlan {
            tree: plan.tree,
            flops: plan
                .flops
                .as_ref()
                .map(orbital_cost)
                .unwrap_or_default()
                .add(&update),
            peak_scratch: plan.peak_scratch.iter().map(orbital_cost).collect(),
        })
        .collect())
}

fn orbital_cost(cost: &DimExpr) -> OrbitalPolynomial {
    cost.terms()
        .fold(OrbitalPolynomial::default(), |sum, (count, factors)| {
            let degree = factors.len();
            let occupied = factors.filter(|&name| name == "occupied").count();
            // At most two operations per node of a bitmask-sized binary tree.
            let coefficient = usize::try_from(count).expect("bounded orbital multiplicity");
            sum.add(&OrbitalPolynomial::monomial(
                [occupied, degree - occupied],
                coefficient,
            ))
        })
}
