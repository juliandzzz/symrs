//! Exact complete Wick contractions of ordered Grassmann polynomials.
//!
//! The normalized Gaussian has ⟨qᵢ q̄ⱼ⟩ = Sᵢⱼ, with no anomalous or mixed-flavor
//! propagators. The sink word precedes the source word without implicit conjugation.
//! Bound indices are local to a monomial on each side and separate by index space.
//! Graph labels annotate fields; they are not used in the fermion parity calculation.

mod canonical;
mod input;
mod network;
mod pairing;
#[cfg(test)]
mod tests;
mod topology;

use std::collections::BTreeMap;

use symrs_core::Expr;
use thiserror::Error;

use canonical::Network;
pub use input::{IndexSpace, WickField, WickIndex, WickMonomial, WickOperator, WickTensor};
use network::Factor;
use pairing::Expansion;
pub use topology::{PropagatorFlavor, Side, Topology, Vertex};

pub const MAX_PAIRINGS: usize = 100_000;
const MAX_CANONICAL_LABELINGS: usize = 200_000;
const MAX_MONOMIAL_PRODUCTS: usize = 100_000;
const MAX_FIELDS: usize = 64;
const MAX_TENSORS: usize = 64;

#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum WickError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("{0} label must be nonempty and contain no control characters")]
    InvalidLabel(&'static str),
    #[error("color epsilon component {0} is outside 0..3")]
    EpsilonComponent(u32),
    #[error("a Wick product exceeds {MAX_FIELDS} fields or {MAX_TENSORS} tensors")]
    TermSize,
    #[error("the operator product exceeds {MAX_MONOMIAL_PRODUCTS} monomials")]
    ProductSize,
    #[error("max_pairings must be positive")]
    PairingLimitOutOfRange,
    #[error("Wick expansion exceeds the pairing budget of {0}")]
    PairingLimit(usize),
    #[error("Wick canonicalization exceeds {MAX_CANONICAL_LABELINGS} bound-index labelings")]
    CanonicalLimit,
}

/// Bound the number of complete flavor-correct contractions visited per call.
#[derive(Debug, Clone, Copy)]
pub struct WickLimits {
    max_pairings: usize,
}

impl Default for WickLimits {
    fn default() -> Self {
        Self {
            max_pairings: MAX_PAIRINGS,
        }
    }
}

impl WickLimits {
    #[must_use]
    pub const fn with_max_pairings(mut self, max_pairings: usize) -> Self {
        self.max_pairings = max_pairings;
        self
    }
}

/// Reduced linear combination of indexed tensor networks, in canonical order.
#[derive(Debug, Clone)]
pub struct WickResult {
    terms: Vec<WickTerm>,
    pairings: usize,
}

impl WickResult {
    pub fn terms(&self) -> &[WickTerm] {
        &self.terms
    }

    /// Number of complete flavor-correct pairings before canonical consolidation.
    /// Monomial products with a zero scalar or identically zero component tensor are omitted.
    pub fn pairings(&self) -> usize {
        self.pairings
    }

    /// Forget vertex annotations and return the formal tensor expression.
    pub fn as_expr(&self) -> Expr {
        Expr::add(self.terms.iter().map(WickTerm::as_expr))
    }
}

/// Coefficient and canonical indexed product for one graph-annotated term.
#[derive(Debug, Clone)]
pub struct WickTerm {
    coefficient: Expr,
    factors: Network,
    topology: Topology,
    summed: bool,
}

impl WickTerm {
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }
    pub fn topology(&self) -> Topology {
        self.topology
    }
    pub fn connected(&self) -> bool {
        self.topology.connected()
    }

    /// Directed edges `(quark vertex, antiquark vertex, propagator flavor)`; parallel edges survive.
    pub fn edges(&self) -> impl Iterator<Item = (&Vertex, &Vertex, &PropagatorFlavor)> {
        edges(&self.factors)
    }

    /// Formal indexed expression. `WickSum(product)` sums all typed `Wick*Dummy`
    /// indices in its argument; spin dimension is not specified by the engine.
    pub fn as_expr(&self) -> Expr {
        let product = Expr::mul(self.factors.iter().map(Factor::as_expr));
        let network = if self.summed {
            Expr::apply("WickSum", [product])
        } else {
            product
        };
        Expr::mul([self.coefficient.clone(), network])
    }
}

/// Expand exact Gaussian pairings. `isospin` identifies the `u` and `d` propagator
/// symbols only after flavor-diagonal matching. Other flavors are unaffected.
pub fn wick_contract(
    sink: &WickOperator,
    source: Option<&WickOperator>,
    isospin: bool,
    limits: WickLimits,
) -> Result<WickResult, WickError> {
    let max = limits.max_pairings;
    if max == 0 {
        return Err(WickError::PairingLimitOutOfRange);
    }
    let source_len = source.map_or(1, |op| op.terms().len());
    check_product_size(sink.terms().len(), source_len)?;
    let mut expansion = Expansion {
        terms: BTreeMap::new(),
        pairings: 0,
        canonical_remaining: MAX_CANONICAL_LABELINGS,
        max,
        isospin,
    };
    for lhs in sink.terms() {
        if let Some(source) = source {
            for rhs in source.terms() {
                expansion.contract(lhs, Some(rhs))?;
            }
        } else {
            expansion.contract(lhs, None)?;
        }
    }
    let terms = expansion
        .terms
        .into_iter()
        .filter_map(|((factors, summed), weights)| {
            let coefficient = Expr::add(weights);
            if coefficient.is_zero() {
                return None;
            }
            let topology = topology::classify(edges(&factors));
            Some(WickTerm {
                coefficient,
                factors,
                topology,
                summed,
            })
        })
        .collect();
    Ok(WickResult {
        terms,
        pairings: expansion.pairings,
    })
}

fn edges(factors: &Network) -> impl Iterator<Item = (&Vertex, &Vertex, &PropagatorFlavor)> {
    factors.iter().filter_map(|factor| match factor {
        Factor::Propagator(flavor, q, bar) => Some((&q.vertex, &bar.vertex, flavor)),
        Factor::Tensor(_) => None,
    })
}

fn check_term_size(fields: usize, tensors: usize) -> Result<(), WickError> {
    if fields > MAX_FIELDS || tensors > MAX_TENSORS {
        Err(WickError::TermSize)
    } else {
        Ok(())
    }
}

fn check_product_size(left: usize, right: usize) -> Result<(), WickError> {
    if left.saturating_mul(right) > MAX_MONOMIAL_PRODUCTS {
        Err(WickError::ProductSize)
    } else {
        Ok(())
    }
}

fn factorial_product(counts: impl IntoIterator<Item = usize>, max: usize) -> Option<usize> {
    if max == 0 {
        return None;
    }
    counts
        .into_iter()
        .flat_map(|count| 2..=count)
        .try_fold(1usize, |product, k| {
            product.checked_mul(k).filter(|n| *n <= max)
        })
}

#[test]
fn caller_pairing_budget_may_exceed_the_default() {
    let term = WickMonomial::new(Expr::integer(1), vec![], vec![]).unwrap();
    let operator = WickOperator::new(vec![term]).unwrap();
    let contract = |max| {
        let limits = WickLimits::default().with_max_pairings(max);
        wick_contract(&operator, None, false, limits)
    };
    assert_eq!(contract(usize::MAX).unwrap().pairings(), 1);
    assert_eq!(contract(0).unwrap_err(), WickError::PairingLimitOutOfRange);
}
