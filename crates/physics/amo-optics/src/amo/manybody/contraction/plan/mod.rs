use std::sync::Arc;

use num_bigint::BigUint;

use super::super::TensorEquation;
use super::cost::{envelope_bounded_by, insert_envelope};
use super::schema::{self, Term};
use super::{ContractionError, ContractionLimits, OrbitalPolynomial};

/// A binary schedule. A node retains its exposed axes and sums over its reduced axes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ContractionTree {
    /// The empty product, which evaluates to one.
    Unit,
    /// Read one factor in the input term, possibly reducing leaf-local axes.
    Factor {
        factor: usize,
        kept: Vec<usize>,
        reduced: Vec<usize>,
    },
    /// Evaluate left, then right, and multiply and reduce the two child results.
    Contract {
        left: Arc<Self>,
        right: Arc<Self>,
        kept: Vec<usize>,
        reduced: Vec<usize>,
    },
}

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

    fn bounded_by(&self, other: &Self) -> bool {
        self.flops.bounded_by(&other.flops)
            && envelope_bounded_by(&self.peak_scratch, &other.peak_scratch)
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
    let mut budget = Budget {
        remaining: limits.max_candidates,
        limit: limits.max_candidates,
    };
    terms
        .iter()
        .map(|term| plan_term(term, &mut budget))
        .collect()
}

fn plan_term(
    term: &Term<'_>,
    budget: &mut Budget,
) -> Result<Vec<ContractionPlan>, ContractionError> {
    let update =
        OrbitalPolynomial::monomial(schema::powers(term.equation_output().iter().copied()), 2);
    let count = term.tensor_term().factors.len();
    if count == 0 {
        return Ok(vec![ContractionPlan {
            tree: Arc::new(ContractionTree::Unit),
            flops: update,
            peak_scratch: Vec::new(),
        }]);
    }

    let mut table = (0..1 << count)
        .map(|_| Subset::default())
        .collect::<Vec<_>>();
    for mask in 1..table.len() {
        let (previous, next) = table.split_at_mut(mask);
        let current = &mut next[0];
        let (kept, reduced) = term.subset_axes(mask);
        if mask.is_power_of_two() {
            *current = leaf(term, mask.trailing_zeros() as usize, kept, reduced);
            continue;
        }
        let live = OrbitalPolynomial::monomial(term.powers(&kept), 1);
        let mut plans = Vec::new();
        let mut right = (mask - 1) & mask;
        while right != 0 {
            let left = mask ^ right;
            if left < right {
                merge(
                    term,
                    &mut plans,
                    (&previous[left], &previous[right]),
                    &kept,
                    &live,
                    budget,
                )?;
            }
            right = (right - 1) & mask;
        }
        *current = Subset { kept, live, plans };
    }
    let mut plans = table.pop().expect("nonempty subset table").plans;
    for candidate in &mut plans {
        candidate.flops = std::mem::take(&mut candidate.flops).add(&update);
    }
    Ok(plans)
}

#[derive(Default)]
struct Subset {
    kept: Vec<usize>,
    live: OrbitalPolynomial,
    plans: Vec<ContractionPlan>,
}

fn leaf(term: &Term<'_>, factor: usize, kept: Vec<usize>, reduced: Vec<usize>) -> Subset {
    let (flops, live, peak_scratch) = if reduced.is_empty() {
        (
            OrbitalPolynomial::default(),
            OrbitalPolynomial::default(),
            Vec::new(),
        )
    } else {
        let work = term.powers(&kept);
        let live = OrbitalPolynomial::monomial(work, 1);
        let flops = OrbitalPolynomial::monomial(add_powers(work, term.powers(&reduced)), 1);
        (flops, live.clone(), vec![live])
    };
    let tree = Arc::new(ContractionTree::Factor {
        factor,
        kept: kept.clone(),
        reduced,
    });
    Subset {
        kept,
        live,
        plans: vec![ContractionPlan {
            tree,
            flops,
            peak_scratch,
        }],
    }
}

fn merge(
    term: &Term<'_>,
    frontier: &mut Vec<ContractionPlan>,
    (first, second): (&Subset, &Subset),
    kept: &[usize],
    live: &OrbitalPolynomial,
    budget: &mut Budget,
) -> Result<(), ContractionError> {
    let reduced = first
        .kept
        .iter()
        .copied()
        .filter(|axis| second.kept.binary_search(axis).is_ok() && kept.binary_search(axis).is_err())
        .collect::<Vec<_>>();
    let points = add_powers(term.powers(kept), term.powers(&reduced));
    let flops_here = OrbitalPolynomial::monomial(points, 1 + usize::from(!reduced.is_empty()));
    let live_peak = live.clone().add(&first.live).add(&second.live);
    for a in &first.plans {
        for b in &second.plans {
            let flops = flops_here.clone().add(&a.flops).add(&b.flops);
            for ((left, left_live), right) in [((a, &first.live), b), ((b, &second.live), a)] {
                budget.consume()?;
                let mut peak_scratch = left.peak_scratch.clone();
                for p in &right.peak_scratch {
                    insert_envelope(&mut peak_scratch, p.clone().add(left_live));
                }
                insert_envelope(&mut peak_scratch, live_peak.clone());
                let tree = Arc::new(ContractionTree::Contract {
                    left: left.tree.clone(),
                    right: right.tree.clone(),
                    kept: kept.into(),
                    reduced: reduced.clone(),
                });
                let candidate = ContractionPlan {
                    tree,
                    flops: flops.clone(),
                    peak_scratch,
                };
                if frontier.iter().any(|other| other.bounded_by(&candidate)) {
                    continue;
                }
                frontier.retain(|other| !candidate.bounded_by(other));
                frontier.push(candidate);
            }
        }
    }
    Ok(())
}

fn add_powers([xo, xv]: [usize; 2], [yo, yv]: [usize; 2]) -> [usize; 2] {
    [xo + yo, xv + yv]
}

struct Budget {
    remaining: usize,
    limit: usize,
}

impl Budget {
    fn consume(&mut self) -> Result<(), ContractionError> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(ContractionError::SearchLimit { limit: self.limit })?;
        Ok(())
    }
}
