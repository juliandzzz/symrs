//! Exact King–Altman laws for conserved finite enzyme-state mechanisms.
//!
//! # Mechanism examples
//!
//! Model each directed arrow as a [`Transition`]; write reversible binding as
//! two arrows. Keep turnover as a separate arrow even when it shares both state
//! endpoints with dissociation. Pass signed yields in the same order as the
//! transitions, giving pure binding yield zero.
//!
//! **Michaelis–Menten.** In states `E`, `ES`, use binding `E → ES` at
//! `u = k_on*S`, dissociation `ES → E` at `b = k_off`, and turnover `ES → E`
//! at `k = k_cat` with unit yield. The result is `Et*k*u/(b + k + u)`.
//!
//! ```
//! use symrs::Expr;
//! use symrs_bio::systems::enzyme::{KingAltman, Transition};
//!
//! let mechanism = [
//!     Transition::new(0, 1, Expr::integer(2)), // binding
//!     Transition::new(1, 0, Expr::integer(3)), // dissociation
//!     Transition::new(1, 0, Expr::integer(2)), // turnover
//! ];
//! let steady = KingAltman::derive(2, &mechanism, 100)?;
//! let rate = steady.rate_law(Expr::integer(21), &[0, 0, 1])?;
//! assert_eq!(rate, Expr::integer(12));
//! # Ok::<(), symrs_bio::systems::enzyme::KingAltmanError>(())
//! ```
//!
//! **Competitive, uncompetitive, and mixed inhibition.** To the preceding
//! mechanism add the inactive binding pair `E ↔ EI` at forward/backward rates
//! `(w, c)` for competitive inhibition, or `ES ↔ ESI` at `(x, y)` for
//! uncompetitive inhibition. Add both for mixed inhibition. With positive off
//! rates, put `r = u/(b+k)` and use `Et*k*r/(1 + w/c + r*(1+x/y))`, omitting
//! the ratio for each absent binding pair. This reduction assumes no additional
//! routes or turnover from the inhibited states; the graph law itself does not.
//!
//! **Concerted Hill model.** If the only occupancies are empty `E` and fully
//! occupied `ES_n`, use an all-or-none binding arrow `E → ES_n` at `a*S^n`
//! with integer `n ≥ 1`, and keep the off and turnover arrows as above. The
//! exact law for this two-state model when `a > 0` is `Et*k*S^n/(K + S^n)`, where
//! `K = (b+k)/a`. This is not a reduction of arbitrary allosteric mechanisms:
//! include partially occupied conformations as states when they are present.
//!
//! **Ordered sequential Bi–Bi.** Use `E ↔ EA ↔ EAB` with binding pairs
//! `(u, b)` and `(v, d)`, where `u` and `v` include the respective substrate
//! concentrations. Add `EAB → E` at `k` with unit yield for each product:
//! `Et*k*u*v/((b+u)*(d+k) + v*(k+u))`. The final step lumps product release;
//! use separate product-bound states if release is resolved.
//!
//! **Ping–pong Bi–Bi.** Begin with `E ↔ EA` at `(u, b)`, then add `EA → F`
//! at `k` with first-product yield one, `F ↔ FB` at `(v, d)`, and `FB → E`
//! at `h` with second-product yield one. The two steady fluxes coincide and
//! each is `Et*u*v*k*h/((b+k)*v*h + (d+h)*u*k + u*v*(h+k))`.

use std::collections::HashMap;

use symrs::{Expr, ExprError, Symbol};
use symrs_algebra::linear::{
    CanonicalRing, DenseMatrix, MatrixShapeError, exact_field::FieldError,
    fraction_free::solve_metered,
};
use symrs_algebra::{Polynomial, PolynomialError, RationalFunctionError};
use symrs_core::{Cancelled, WorkGuard, check_cancelled, traversal::substitute_symbols};
use thiserror::Error;

use crate::ScalarDomain;

/// One directed transition. Rates are pseudo-first-order in the enzyme state;
/// fixed ligand concentrations and any symbolic dependence belong in `rate`.
#[derive(Clone, Debug)]
pub struct Transition {
    from: usize,
    to: usize,
    rate: Expr,
}

impl Transition {
    pub fn new(from: usize, to: usize, rate: Expr) -> Self {
        Self { from, to, rate }
    }
}

/// King–Altman rooted-tree weights and their common normalizer.
#[derive(Clone, Debug)]
pub struct KingAltman {
    weights: Vec<Expr>,
    inverse_normalizer: Expr,
    transition_weights: Vec<Expr>,
}

#[derive(Debug, Error)]
pub enum KingAltmanError {
    #[error("invalid or unrepresentable state count {0}")]
    StateCount(usize),
    #[error("transition {index} has an endpoint outside the enzyme state set")]
    TransitionEndpoint { index: usize },
    #[error("transition {index} requires a real nonnegative rate")]
    InvalidRate { index: usize },
    #[error("total enzyme must be real and nonnegative")]
    InvalidTotalEnzyme,
    #[error("no stationary state of unique normalized weight exists (tree sum is zero)")]
    ZeroNormalizer,
    #[error("King–Altman cofactor calculation reached its work limit of {limit} steps")]
    WorkLimit { limit: usize },
    #[error("expected {expected} signed yields, received {actual}")]
    YieldCount { expected: usize, actual: usize },
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Cofactor(#[from] FieldError<RationalFunctionError>),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl KingAltman {
    /// Computes directed matrix-tree cofactors for arborescences **into** each
    /// root. State indices are `0..state_count`; parallel edges add and
    /// self-transitions affect flux but not the state balance.
    ///
    /// The output expressions are guarded by real nonnegative rates and a
    /// nonzero tree sum, the condition for a unique stationary probability
    /// on a finite nonnegative-rate graph. `max_steps` bounds edge inspections
    /// and the workspace and arithmetic steps of the fraction-free solve.
    pub fn derive(
        state_count: usize,
        transitions: &[Transition],
        max_steps: usize,
    ) -> Result<Self, KingAltmanError> {
        if state_count == 0 {
            return Err(KingAltmanError::StateCount(state_count));
        }
        let mut work = WorkGuard::with_limit(Some(max_steps));
        let mut conditions = Vec::new();
        let mut edges = Vec::new();
        for (index, edge) in transitions.iter().enumerate() {
            work.tick()
                .map_err(|error| error.into_error(|limit| KingAltmanError::WorkLimit { limit }))?;
            if edge.from >= state_count || edge.to >= state_count {
                return Err(KingAltmanError::TransitionEndpoint { index });
            }
            let rate = ScalarDomain::Nonnegative
                .restrict(&edge.rate)
                .ok_or(KingAltmanError::InvalidRate { index })?;
            conditions.extend(rate.domain_conditions().iter().cloned());
            if edge.from != edge.to && !edge.rate.is_zero() {
                edges.push(edge);
            }
        }
        let weights = tree_cofactors(state_count, &edges, &mut work)?;
        let normalizer = Expr::add(weights.iter().cloned());
        if normalizer.is_zero() {
            return Err(KingAltmanError::ZeroNormalizer);
        }
        conditions.extend(normalizer.domain_conditions().iter().cloned());
        let inverse_normalizer =
            Expr::pow(normalizer.without_conditions(), -1)?.with_conditions(conditions);
        let transition_weights = transitions
            .iter()
            .map(|edge| Expr::mul([edge.rate.clone(), weights[edge.from].clone()]))
            .collect();
        Ok(Self {
            weights,
            inverse_normalizer,
            transition_weights,
        })
    }

    /// Returns unnormalized weights in state order; these are tree sums, not
    /// probabilities.
    pub fn tree_weights(&self) -> &[Expr] {
        &self.weights
    }

    /// Returns stationary occupancy fractions in state order.
    pub fn fractions(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
        self.weights
            .iter()
            .map(|weight| Expr::mul([weight.clone(), self.inverse_normalizer.clone()]))
    }

    /// Derives a net production rate. Each signed yield specifies the product
    /// change per firing of the corresponding input transition.
    pub fn rate_law(&self, total_enzyme: Expr, yields: &[i32]) -> Result<Expr, KingAltmanError> {
        let total_enzyme = ScalarDomain::Nonnegative
            .restrict(&total_enzyme)
            .ok_or(KingAltmanError::InvalidTotalEnzyme)?;
        if yields.len() != self.transition_weights.len() {
            return Err(KingAltmanError::YieldCount {
                expected: self.transition_weights.len(),
                actual: yields.len(),
            });
        }
        let numerator = Expr::add(
            self.transition_weights
                .iter()
                .zip(yields)
                .filter(|&(_, &yield_)| yield_ != 0)
                .map(|(weight, &yield_)| Expr::mul([Expr::integer(yield_), weight.clone()])),
        );
        Ok(Expr::mul([
            total_enzyme,
            numerator,
            self.inverse_normalizer.clone(),
        ]))
    }
}

// Replacing the last row of the column Laplacian by ones makes its determinant
// the tree sum. Cramer numerators for the last unit RHS are *all* principal
// cofactors: column sums of the original Laplacian vanish. Bareiss returns those
// numerators without dividing out common factors or introducing pivot guards.
fn tree_cofactors(
    n: usize,
    edges: &[&Transition],
    work: &mut WorkGuard,
) -> Result<Vec<Expr>, KingAltmanError> {
    check_cancelled()?;
    let last = n - 1;
    if edges.len() < last {
        return Err(KingAltmanError::ZeroNormalizer);
    }
    let cells = n.checked_mul(n).ok_or(KingAltmanError::StateCount(n))?;
    if let Some(remaining) = work.remaining()
        && cells > remaining
    {
        return Err(KingAltmanError::WorkLimit {
            limit: work.used() + remaining,
        });
    }

    // Treat whole symbolic rates as indeterminates. This leaves even opaque or
    // guarded rates unexpanded. Simultaneous substitution cannot capture names
    // inside a rate because no source symbol enters the formal polynomial.
    let mut atoms: Vec<_> = edges
        .iter()
        .filter(|edge| {
            edge.rate.as_rational().is_none() || !edge.rate.domain_conditions().is_empty()
        })
        .map(|edge| &edge.rate)
        .collect();
    atoms.sort_unstable();
    atoms.dedup();
    let symbols: Vec<_> = (0..atoms.len())
        .map(|i| Symbol::new(format!("__ka_{i}")))
        .collect();
    let normalization_row = |row, _| {
        if row == last {
            Polynomial::one()
        } else {
            Polynomial::zero()
        }
    };
    let mut matrix = DenseMatrix::from_fn(n, n, normalization_row)?;
    for edge in edges {
        check_cancelled()?;
        let rate = match atoms.binary_search(&&edge.rate) {
            Ok(index) => Polynomial::from_expr(&Expr::from(&symbols[index]))?,
            Err(_) => Polynomial::from_expr(&edge.rate)?,
        };
        if edge.from != last {
            matrix[(edge.from, edge.from)] += &rate;
        }
        if edge.to != last {
            matrix[(edge.to, edge.from)] -= rate;
        }
    }
    let rhs = DenseMatrix::from_fn(n, 1, normalization_row)?;
    let numerators = cofactor_column(&matrix, &rhs, work)?;
    let rates: HashMap<_, _> = symbols
        .into_iter()
        .zip(atoms.into_iter().cloned())
        .collect();
    numerators
        .as_slice()
        .iter()
        .map(|value| {
            check_cancelled()?;
            Ok(substitute_symbols(
                &value.to_expr(),
                &rates,
                |name, args| Ok(Expr::apply(name, args)),
            )?)
        })
        .collect()
}

fn cofactor_column(
    matrix: &DenseMatrix<Polynomial>,
    rhs: &DenseMatrix<Polynomial>,
    work: &mut WorkGuard,
) -> Result<DenseMatrix<Polynomial>, KingAltmanError> {
    let mut failure = None;
    // WorkMeter can only signal cancellation. Preserve the actual failed charge.
    let result = solve_metered(&CanonicalRing, matrix, rhs, &mut |units| {
        work.charge(units).map_err(|error| {
            failure = Some(error.into_error(|limit| KingAltmanError::WorkLimit { limit }));
            Cancelled::requested()
        })
    });
    let solution = result
        .map_err(|error| match error {
            FieldError::Cancelled(reason) => failure.unwrap_or_else(|| reason.into()),
            other => other.into(),
        })?
        .ok_or(KingAltmanError::ZeroNormalizer)?;
    Ok(solution.numerator)
}

#[cfg(test)]
mod tests {
    use symrs::{DomainCondition, RationalFunction};

    use super::*;

    #[test]
    fn complete_graph_cofactors_follow_cayley_at_increasing_orders() {
        for n in [8usize, 16, 24] {
            let edges = (0..n)
                .flat_map(|u| {
                    (0..n)
                        .filter(move |&v| u != v)
                        .map(move |v| Transition::new(u, v, Expr::integer(1)))
                })
                .collect::<Vec<_>>();
            let model = KingAltman::derive(n, &edges, 4 * n.pow(3)).unwrap();
            let expected =
                Expr::integer(num_bigint::BigInt::from(n).pow(u32::try_from(n - 2).unwrap()));
            assert_eq!(model.tree_weights(), vec![expected; n]);
        }
    }

    #[test]
    fn weighted_cycles_keep_absolute_cofactors_beyond_a_machine_word() {
        for n in [17usize, 33, 65] {
            let edges = (0..n)
                .map(|u| Transition::new(u, (u + 1) % n, Expr::integer(if u == 0 { 3 } else { 2 })))
                .collect::<Vec<_>>();
            let model = KingAltman::derive(n, &edges, 10 * n * n).unwrap();
            let product = num_bigint::BigInt::from(1) << (n - 2);
            assert_eq!(model.tree_weights()[0], Expr::integer(&product * 2));
            assert_eq!(
                &model.tree_weights()[1..],
                vec![Expr::integer(product * 3); n - 1]
            );
        }
    }

    #[test]
    fn opaque_parallel_edges_survive_formal_elimination_without_pivot_guards() {
        let x = Expr::symbol("__ka_0");
        let f = Expr::apply("f", [x.clone()]);
        let edges = [
            Transition::new(0, 1, f.clone()),
            Transition::new(0, 1, x.clone()),
            Transition::new(1, 2, Expr::integer(2)),
            Transition::new(2, 1, Expr::integer(3)),
        ];
        let model = KingAltman::derive(3, &edges, 100).unwrap();
        assert_eq!(
            model.tree_weights(),
            &[
                Expr::integer(0),
                3 * f.clone() + 3 * x.clone(),
                2 * f + 2 * x
            ]
        );
    }

    #[test]
    fn a_guarded_constant_keeps_its_condition_only_on_dependent_cofactors() {
        let guard = DomainCondition::NonZero(Expr::symbol("u"));
        let guarded = Expr::rational(2, 3).unwrap().with_domain_condition(guard);
        let edges = [
            Transition::new(0, 1, guarded.clone()),
            Transition::new(1, 0, Expr::integer(1)),
        ];
        let model = KingAltman::derive(2, &edges, 20).unwrap();
        assert_eq!(model.tree_weights(), &[Expr::integer(1), guarded]);
    }

    #[test]
    fn cancellation_and_elimination_budget_are_distinct() {
        let edges = [
            Transition::new(0, 1, Expr::integer(1)),
            Transition::new(1, 0, Expr::integer(1)),
        ];
        assert!(matches!(
            KingAltman::derive(2, &edges, 12),
            Err(KingAltmanError::WorkLimit { limit: 12 })
        ));
        assert!(matches!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || KingAltman::derive(
                2, &edges, 20
            )),
            Err(KingAltmanError::Cancelled(_))
        ));
        assert_eq!(
            KingAltman::derive(2, &edges, 20).unwrap().tree_weights(),
            &[Expr::integer(1), Expr::integer(1)]
        );
    }

    #[test]
    fn competitive_inhibition_leaves_the_saturating_rate_unchanged() {
        let [u, b, k, w, c, e] = ["u", "b", "k", "w", "c", "Et"].map(Expr::symbol);
        let model = KingAltman::derive(
            3,
            &[
                Transition::new(0, 1, u.clone()),
                Transition::new(1, 0, b.clone()),
                Transition::new(1, 0, k.clone()),
                Transition::new(0, 2, w.clone()),
                Transition::new(2, 0, c.clone()),
            ],
            1000,
        )
        .unwrap();
        // ES/E = u/(b+k), EI/E = w/c from their individual balances.
        let bound = ratio(u, b + k.clone());
        let expected = ratio(
            e.clone() * k * bound.clone(),
            Expr::integer(1) + bound + ratio(w, c),
        );
        assert_rational_eq(model.rate_law(e, &[0, 0, 1, 0, 0]).unwrap(), expected);
    }

    #[test]
    fn inactive_substrate_bound_state_gives_uncompetitive_and_mixed_laws() {
        let [u, b, k, w, c, x, y, et] = ["u", "b", "k", "w", "c", "x", "y", "Et"].map(Expr::symbol);
        let mut arrows = vec![
            Transition::new(0, 1, u.clone()),
            Transition::new(1, 0, b.clone()),
            Transition::new(1, 0, k.clone()),
            Transition::new(1, 2, x.clone()),
            Transition::new(2, 1, y.clone()),
        ];
        let only_bound = KingAltman::derive(3, &arrows, 1000).unwrap();
        let one = Expr::integer(1);
        // In a steady state the isolated inhibited branches have zero net flux.
        let r = ratio(u, b + k.clone());
        let bound_coefficient = r.clone() * (one.clone() + ratio(x, y));
        let numerator = et.clone() * k * r;
        assert_rational_eq(
            only_bound.rate_law(et.clone(), &[0, 0, 1, 0, 0]).unwrap(),
            ratio(numerator.clone(), one.clone() + bound_coefficient.clone()),
        );
        arrows.extend([
            Transition::new(0, 3, w.clone()),
            Transition::new(3, 0, c.clone()),
        ]);
        let both = KingAltman::derive(4, &arrows, 1000).unwrap();
        assert_rational_eq(
            both.rate_law(et, &[0, 0, 1, 0, 0, 0, 0]).unwrap(),
            ratio(numerator, one + bound_coefficient + ratio(w, c)),
        );
    }

    #[test]
    fn two_state_concerted_binding_has_exact_cubic_hill_saturation() {
        let [a, s, b, k, et] = ["a", "s", "b", "k", "Et"].map(Expr::symbol);
        let occupied = Expr::pow(s, 3).unwrap();
        let model = KingAltman::derive(
            2,
            &[
                Transition::new(0, 1, a.clone() * occupied.clone()),
                Transition::new(1, 0, b.clone()),
                Transition::new(1, 0, k.clone()),
            ],
            100,
        )
        .unwrap();
        let midpoint_cubed = ratio(b + k.clone(), a);
        assert_rational_eq(
            model.rate_law(et.clone(), &[0, 0, 1]).unwrap(),
            ratio(et * k * occupied.clone(), midpoint_cubed + occupied),
        );
    }

    #[test]
    fn allosteric_square_with_self_event_matches_detailed_balance() {
        // Two conformers, each with a distinct ligand affinity. Equilibrium
        // weights from the four reversible pairs are 1, 3, 2s, 12s.
        let s = Expr::symbol("s");
        let k = Expr::symbol("k");
        let i = Expr::integer;
        let model = KingAltman::derive(
            4,
            &[
                Transition::new(0, 1, i(3)),
                Transition::new(1, 0, i(1)),
                Transition::new(0, 2, i(2) * s.clone()),
                Transition::new(2, 0, i(1)),
                Transition::new(1, 3, i(4) * s.clone()),
                Transition::new(3, 1, i(1)),
                Transition::new(2, 3, i(6)),
                Transition::new(3, 2, i(1)),
                Transition::new(3, 3, k.clone()),
            ],
            1000,
        )
        .unwrap();
        let sum = i(4) + i(14) * s.clone();
        for (actual, expected) in
            model
                .fractions()
                .zip([i(1), i(3), i(2) * s.clone(), i(12) * s.clone()])
        {
            assert_rational_eq(actual, ratio(expected, sum.clone()));
        }
        assert_rational_eq(
            model.rate_law(i(1), &[0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap(),
            ratio(i(12) * s * k, sum),
        );
    }

    #[test]
    fn ordered_sequential_law_matches_eliminating_complex_balances() {
        let [u, b, v, d, k, et] = ["u", "b", "v", "d", "k", "Et"].map(Expr::symbol);
        let model = KingAltman::derive(
            3,
            &[
                Transition::new(0, 1, u.clone()),
                Transition::new(1, 0, b.clone()),
                Transition::new(1, 2, v.clone()),
                Transition::new(2, 1, d.clone()),
                Transition::new(2, 0, k.clone()),
            ],
            1000,
        )
        .unwrap();
        // EAB/EA = v/(d+k); E/EA = (b + k*EAB/EA)/u.
        let ternary = ratio(v, d + k.clone());
        let free = ratio(b + k.clone() * ternary.clone(), u);
        let expected = ratio(
            et.clone() * k * ternary.clone(),
            free + Expr::integer(1) + ternary,
        );
        assert_rational_eq(model.rate_law(et, &[0, 0, 0, 0, 1]).unwrap(), expected);
    }

    #[test]
    fn ping_pong_law_matches_common_product_flux() {
        let [u, b, k, v, d, h, et] = ["u", "b", "k", "v", "d", "h", "Et"].map(Expr::symbol);
        let model = KingAltman::derive(
            4,
            &[
                Transition::new(0, 1, u.clone()),
                Transition::new(1, 0, b.clone()),
                Transition::new(1, 2, k.clone()),
                Transition::new(2, 3, v.clone()),
                Transition::new(3, 2, d.clone()),
                Transition::new(3, 0, h.clone()),
            ],
            1000,
        )
        .unwrap();
        // k[EA] = h[FB] = J, and the sum of all occupancies is Et.
        let one = Expr::integer(1);
        let total_per_flux = ratio(b + k.clone(), u * k.clone())
            + ratio(one.clone(), k)
            + ratio(d + h.clone(), v * h.clone())
            + ratio(one, h);
        let law = model.rate_law(et.clone(), &[0, 0, 1, 0, 0, 0]).unwrap();
        assert_rational_eq(law.clone(), ratio(et.clone(), total_per_flux));
        assert_rational_eq(
            law,
            model.rate_law(et.clone(), &[0, 0, 0, 0, 0, 1]).unwrap(),
        );
        assert!(model.rate_law(et, &[0, 0, 1, 0, 0, -1]).unwrap().is_zero());
    }

    #[test]
    fn reducible_mechanism_retains_the_uniqueness_guard_and_self_edge_guard() {
        let k = Expr::symbol("k");
        let q = Expr::symbol("q");
        let model = KingAltman::derive(
            2,
            &[
                Transition::new(0, 1, k.clone()),
                Transition::new(0, 0, Expr::pow(q.clone(), -1).unwrap()),
            ],
            100,
        )
        .unwrap();
        assert_eq!(model.tree_weights(), &[Expr::integer(0), k.clone()]);
        let fractions = model.fractions().collect::<Vec<_>>();
        assert!(fractions[0].is_zero());
        assert_eq!(fractions[1].as_rational(), Expr::integer(1).as_rational());
        assert_eq!(fractions[1].domain_conditions().len(), 4);
        let nonnegative = symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
        assert!(
            fractions[1]
                .domain_conditions()
                .contains(&DomainCondition::predicate(nonnegative, [k.clone()]))
        );
        let self_rate = Expr::pow(q.clone(), -1).unwrap().without_conditions();
        assert!(
            fractions[1]
                .domain_conditions()
                .contains(&DomainCondition::predicate(nonnegative, [self_rate]))
        );
        assert!(
            fractions[1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(k))
        );
        assert!(
            fractions[1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(q))
        );
    }

    #[test]
    fn invalid_inputs_or_exhaustion_cannot_return_a_rate_law() {
        assert!(matches!(
            KingAltman::derive(2, &[], 100),
            Err(KingAltmanError::ZeroNormalizer)
        ));
        assert!(matches!(
            KingAltman::derive(1, &[], 0),
            Err(KingAltmanError::WorkLimit { limit: 0 })
        ));
        let edge = |from, to, k| Transition::new(from, to, Expr::integer(k));
        assert!(matches!(
            KingAltman::derive(1, &[edge(0, 1, 1)], 10),
            Err(KingAltmanError::TransitionEndpoint { index: 0 })
        ));
        assert!(matches!(
            KingAltman::derive(1, &[edge(0, 0, -1)], 10),
            Err(KingAltmanError::InvalidRate { index: 0 })
        ));
        let model = KingAltman::derive(1, &[], 10).unwrap();
        assert!(matches!(
            model.rate_law(Expr::integer(-1), &[]),
            Err(KingAltmanError::InvalidTotalEnzyme)
        ));
        assert!(matches!(
            model.rate_law(Expr::integer(1), &[1]),
            Err(KingAltmanError::YieldCount {
                expected: 0,
                actual: 1
            })
        ));
    }

    #[test]
    fn state_preserving_turnover_contributes_signed_yield_without_a_tree_edge() {
        let i = Expr::integer;
        let model = KingAltman::derive(
            1,
            &[Transition::new(0, 0, i(7)), Transition::new(0, 0, i(3))],
            10,
        )
        .unwrap();
        assert_eq!(model.tree_weights(), [i(1)]);
        assert_eq!(model.rate_law(i(5), &[2, -3]).unwrap(), i(25));
    }

    fn ratio(numerator: Expr, denominator: Expr) -> Expr {
        numerator * Expr::pow(denominator, -1).unwrap()
    }

    fn assert_rational_eq(actual: Expr, expected: Expr) {
        let difference =
            RationalFunction::from_expr_algebraic(&(actual.clone() - expected.clone())).unwrap();
        assert!(difference.is_zero(), "{actual} != {expected}");
    }
}
