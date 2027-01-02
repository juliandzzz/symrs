//! Exact Chernoff, local-lemma, and second-moment probability bounds.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
use symrs::{exp, ln};
use symrs_core::{DomainCondition, Expr};

use crate::{TcsError, TcsLimits};

/// The inclusive event to bound: `X >= threshold` or `X <= threshold`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tail {
    Upper,
    Lower,
}

/// The tilt minimizing the Chernoff objective, or the limit giving its infimum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChernoffTilt {
    Finite(Expr),
    NegativeInfinity,
    PositiveInfinity,
}

/// Optimized MGF upper bound. This is not in general the exact tail probability.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChernoffBound {
    pub tilt: ChernoffTilt,
    pub probability_upper_bound: Expr,
}

/// The outcome of checking strict Shearer positivity for a dependency graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShearerCheck {
    Positive {
        /// A lower bound on the probability that none of the events occur.
        avoidance_lower_bound: BigRational,
    },
    NonPositive {
        /// A subset of vertex indices whose induced polynomial is nonpositive.
        vertices: Vec<usize>,
        polynomial: BigRational,
    },
}

/// Optimizes `exp(-t * threshold) (1 - p + p exp(t))^trials` for an i.i.d.
/// Bernoulli sum, using `t >= 0` for an upper tail and `t <= 0` for a lower tail.
/// A rational threshold is used as given (no lattice rounding).
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for malformed rationals or `p` outside `[0, 1]`.
pub fn bernoulli_chernoff(
    trials: usize,
    p: &BigRational,
    threshold: &BigRational,
    tail: Tail,
) -> Result<ChernoffBound, TcsError> {
    let p = probability(p)?;
    let threshold = rational(threshold)?;
    Ok(binomial_chernoff(&integer(trials), &p, &threshold, 1, tail))
}

/// Optimizes the exact MGF bound for a sum of independent, fair `-1/+1` signs.
/// The output tilt is for the sign sum, not its associated Bernoulli count.
/// A rational threshold is used as given (no lattice rounding).
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for a malformed rational threshold.
pub fn rademacher_chernoff(
    terms: usize,
    threshold: &BigRational,
    tail: Tail,
) -> Result<ChernoffBound, TcsError> {
    let terms = integer(terms);
    let threshold = (rational(threshold)? + &terms) / BigInt::from(2);
    let half = BigRational::new(1.into(), 2.into());
    Ok(binomial_chernoff(&terms, &half, &threshold, 2, tail))
}

/// Optimizes the exact MGF bound for a Poisson variable or a sum of independent
/// Poisson variables of total intensity `rate`. No lattice rounding is applied.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for a negative rate or malformed rationals.
pub fn poisson_chernoff(
    rate: &BigRational,
    threshold: &BigRational,
    tail: Tail,
) -> Result<ChernoffBound, TcsError> {
    let rate = rational(rate)?;
    let threshold = rational(threshold)?;
    if rate.is_negative() {
        return Err(TcsError::InvalidInput(
            "Poisson intensity must be nonnegative",
        ));
    }
    if !tail.is_beyond(&threshold, &rate) {
        return Ok(trivial_bound());
    }
    if rate.is_zero() || threshold.is_negative() {
        return Ok(limiting_bound(tail, Expr::integer(0)));
    }
    if threshold.is_zero() {
        return Ok(limiting_bound(tail, exp(Expr::from(-rate))));
    }
    let tilt = ln(Expr::from(&threshold / &rate));
    let log_bound = Expr::add([
        Expr::from(&threshold - rate),
        Expr::mul([Expr::from(-threshold), tilt.clone()]),
    ]);
    Ok(finite_bound(tilt, exp(log_bound)))
}

/// Optimizes the quadratic MGF envelope of a centered sub-Gaussian sum.
/// `variance_proxy` is the total `v` in `E exp(t X) <= exp(v t^2/2)` for
/// all real `t` (for example, the sum of independent terms' proxies).
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for a negative proxy or malformed rationals.
pub fn sub_gaussian_chernoff(
    variance_proxy: &BigRational,
    threshold: &BigRational,
    tail: Tail,
) -> Result<ChernoffBound, TcsError> {
    let variance_proxy = rational(variance_proxy)?;
    let threshold = rational(threshold)?;
    if variance_proxy.is_negative() {
        return Err(TcsError::InvalidInput("variance proxy must be nonnegative"));
    }
    if !tail.is_beyond(&threshold, &BigRational::zero()) {
        return Ok(trivial_bound());
    }
    if variance_proxy.is_zero() {
        return Ok(limiting_bound(tail, Expr::integer(0)));
    }
    let tilt = &threshold / variance_proxy;
    let log_bound = -(&threshold * &tilt) / BigInt::from(2);
    Ok(finite_bound(Expr::from(tilt), exp(Expr::from(log_bound))))
}

/// Tests the sufficient symmetric Lovász local lemma criterion
/// `e * p * (max_degree + 1) <= 1` for the supplied probability and degree bounds.
/// The comparison with `1/e` uses certified rational brackets, not floats.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for an invalid probability and
/// [`TcsError::LimitExceeded`] if the brackets do not decide within the work budget.
pub fn symmetric_local_lemma(
    p: &BigRational,
    max_degree: usize,
    limits: &TcsLimits,
) -> Result<bool, TcsError> {
    let scaled = probability(p)? * (BigInt::from(max_degree) + 1u32);
    if scaled.is_zero() {
        return Ok(true);
    }
    compare_to_inverse_e(&scaled, limits)
}

/// Verifies `p_i <= x_i * product(1 - x_j, j adjacent to i)` exactly.
/// Vertices are indexed by `probabilities`; edges are undirected and duplicates
/// have no effect. Returns `false` for a well-formed witness failing an inequality.
/// The caller must supply valid probability upper bounds and a dependency graph.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for malformed edges or rationals, a mismatched
/// witness length, probabilities outside `[0, 1]`, or witnesses outside `[0, 1)`.
/// Returns [`TcsError::LimitExceeded`] if the graph computation exceeds the limits.
pub fn asymmetric_local_lemma(
    probabilities: &[BigRational],
    edges: &[(usize, usize)],
    witness: &[BigRational],
    limits: &TcsLimits,
) -> Result<bool, TcsError> {
    let n = probabilities.len();
    if witness.len() != n {
        return Err(TcsError::InvalidInput(
            "one LLL witness value is required per vertex",
        ));
    }
    limits.require_states(n)?;
    let sort_and_products_per_edge =
        3 + usize::BITS as usize - edges.len().leading_zeros() as usize;
    require_graph_work(n, edges.len(), sort_and_products_per_edge, limits)?;
    validate_dependency_edges(n, edges)?;
    let neighbors = unique_edges(edges);
    let rhs = asymmetric_rhs(witness, &neighbors)?;
    let mut valid = true;
    for (p, value) in probabilities.iter().zip(rhs) {
        valid &= probability(p)? <= value;
    }
    Ok(valid)
}

/// Tests strict positivity of the exact Shearer polynomial on every induced
/// subgraph using the signed independent-set recurrence. Vertices are indexed
/// by `probabilities`; edges are undirected and duplicates have no effect.
/// The caller must supply valid probability upper bounds and a dependency graph.
/// A nonpositive result is an obstruction to the criterion, not a claim that
/// avoidance is impossible for a particular event family.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for malformed edges or invalid probabilities,
/// and [`TcsError::LimitExceeded`] if the subset table exceeds the limits.
pub fn shearer_check(
    probabilities: &[BigRational],
    edges: &[(usize, usize)],
    limits: &TcsLimits,
) -> Result<ShearerCheck, TcsError> {
    let n = probabilities.len();
    let states = u32::try_from(n)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .ok_or(TcsError::LimitExceeded("Shearer subset table size"))?;
    limits.require_states(states)?;
    require_graph_work(states, edges.len(), 2, limits)?;
    validate_dependency_edges(n, edges)?;
    let probabilities = probabilities
        .iter()
        .map(probability)
        .collect::<Result<Vec<_>, _>>()?;
    let mut neighbors = vec![0usize; n];
    for &(u, v) in edges {
        neighbors[u] |= 1 << v;
        neighbors[v] |= 1 << u;
    }
    shearer_recurrence(&probabilities, &neighbors, states)
}

/// Returns the Paley–Zygmund lower bound on `Pr(X > theta * E[X])`,
/// given symbolic moments of a nonnegative random variable with finite second
/// moment and positive mean. `theta = 0` gives the second-moment bound on
/// `Pr(X > 0)`. Unresolved moment conditions are attached to the result.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for a malformed `theta` or one outside `[0, 1]`,
/// or when exact moment arithmetic proves a nonpositive mean/second moment or
/// a second moment smaller than the square of the mean.
pub fn paley_zygmund_bound(
    mean: &Expr,
    second_moment: &Expr,
    theta: &BigRational,
) -> Result<Expr, TcsError> {
    let complement = BigRational::one() - probability(theta)?;
    let mean_squared =
        Expr::pow(mean.clone(), 2).map_err(|_| TcsError::InvalidInput("invalid mean"))?;
    let variance = Expr::add([
        second_moment.clone(),
        Expr::mul([Expr::integer(-1), mean_squared.clone()]),
    ]);
    let mut guards = Vec::new();
    require_positive_moment(mean, &mut guards)?;
    if second_moment
        .as_rational()
        .is_some_and(|moment| !moment.is_positive())
    {
        return Err(TcsError::InvalidInput("second moment must be positive"));
    }
    match variance.as_rational() {
        Some(value) if value.is_negative() => {
            return Err(TcsError::InvalidInput(
                "second moment is smaller than the squared mean",
            ));
        }
        Some(_) => {}
        None => guards.push(DomainCondition::predicate(
            REAL_NONNEGATIVE_DOMAIN_PREDICATE,
            [variance],
        )),
    }
    let inverse = Expr::pow(second_moment.clone(), -1)
        .map_err(|_| TcsError::InvalidInput("invalid second moment"))?;
    Ok(
        Expr::mul([Expr::from(&complement * &complement), mean_squared, inverse])
            .with_conditions(guards),
    )
}

impl Tail {
    fn is_beyond(self, threshold: &BigRational, point: &BigRational) -> bool {
        match self {
            Self::Upper => threshold > point,
            Self::Lower => threshold < point,
        }
    }
}

fn binomial_chernoff(
    trials: &BigRational,
    p: &BigRational,
    threshold: &BigRational,
    tilt_scale: i32,
    tail: Tail,
) -> ChernoffBound {
    if !tail.is_beyond(threshold, &(trials * p)) {
        return trivial_bound();
    }
    if trials.is_zero()
        || p.is_zero()
        || p.is_one()
        || threshold.is_negative()
        || threshold > trials
    {
        return limiting_bound(tail, Expr::integer(0));
    }
    let not_p = BigRational::one() - p;
    if threshold == trials {
        return binomial_endpoint(tail, trials, p.clone());
    }
    if threshold.is_zero() {
        return binomial_endpoint(tail, trials, not_p);
    }

    let q = threshold / trials;
    let not_q = BigRational::one() - &q;
    let odds_ratio = (&q * &not_p) / (p * &not_q);
    let tilt = Expr::mul([
        Expr::from(BigRational::new(1.into(), tilt_scale.into())),
        ln(Expr::from(odds_ratio)),
    ]);
    let log_bound = Expr::add([
        Expr::mul([Expr::from(-threshold), ln(Expr::from(q / p))]),
        Expr::mul([
            Expr::from(threshold - trials),
            ln(Expr::from(not_q / not_p)),
        ]),
    ]);
    finite_bound(tilt, exp(log_bound))
}

fn binomial_endpoint(tail: Tail, trials: &BigRational, mass: BigRational) -> ChernoffBound {
    // Keep the exact mass^trials compact even when trials fits in u32.
    limiting_bound(
        tail,
        exp(Expr::mul([
            Expr::from(trials.clone()),
            ln(Expr::from(mass)),
        ])),
    )
}

fn finite_bound(tilt: Expr, probability_upper_bound: Expr) -> ChernoffBound {
    ChernoffBound {
        tilt: ChernoffTilt::Finite(tilt),
        probability_upper_bound,
    }
}

fn trivial_bound() -> ChernoffBound {
    finite_bound(Expr::integer(0), Expr::integer(1))
}

fn limiting_bound(tail: Tail, probability_upper_bound: Expr) -> ChernoffBound {
    let tilt = match tail {
        Tail::Upper => ChernoffTilt::PositiveInfinity,
        Tail::Lower => ChernoffTilt::NegativeInfinity,
    };
    ChernoffBound {
        tilt,
        probability_upper_bound,
    }
}

fn compare_to_inverse_e(scaled: &BigRational, limits: &TcsLimits) -> Result<bool, TcsError> {
    // At k=1, the scaled partial sum of the alternating series for exp(-1) is 0.
    let mut numerator = BigInt::zero();
    let mut factorial = BigInt::one();
    for k in 2usize..=limits.max_work {
        symrs_core::check_cancelled()?;
        let multiplier = BigInt::from(k);
        factorial *= &multiplier;
        numerator *= multiplier;
        let even = k.is_multiple_of(2);
        numerator += if even { 1 } else { -1 };
        let lhs = scaled.numer() * &factorial;
        let rhs = scaled.denom() * &numerator;
        if even && lhs >= rhs {
            return Ok(false);
        }
        if !even && lhs <= rhs {
            return Ok(true);
        }
    }
    Err(TcsError::LimitExceeded(
        "symmetric LLL exponential comparison",
    ))
}

fn require_graph_work(
    base: usize,
    edge_count: usize,
    per_edge: usize,
    limits: &TcsLimits,
) -> Result<(), TcsError> {
    let work = edge_count
        .checked_mul(per_edge)
        .and_then(|edges_work| base.checked_add(edges_work))
        .ok_or(TcsError::LimitExceeded("dependency graph work size"))?;
    limits.require_work(work)
}

fn validate_dependency_edges(n: usize, edges: &[(usize, usize)]) -> Result<(), TcsError> {
    for &(u, v) in edges {
        if u >= n || v >= n {
            return Err(TcsError::InvalidInput(
                "dependency edge vertex is out of range",
            ));
        }
        if u == v {
            return Err(TcsError::InvalidInput(
                "dependency graph contains a self-loop",
            ));
        }
    }
    Ok(())
}

fn unique_edges(edges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut canonical: Vec<_> = edges.iter().map(|&(u, v)| (u.min(v), u.max(v))).collect();
    canonical.sort_unstable();
    canonical.dedup();
    canonical
}

fn asymmetric_rhs(
    witness: &[BigRational],
    edges: &[(usize, usize)],
) -> Result<Vec<BigRational>, TcsError> {
    let mut rhs = witness
        .iter()
        .map(probability)
        .collect::<Result<Vec<_>, _>>()?;
    let mut complement = Vec::with_capacity(rhs.len());
    for value in &rhs {
        if value.is_one() {
            return Err(TcsError::InvalidInput(
                "LLL witnesses must be less than one",
            ));
        }
        complement.push(BigRational::one() - value);
    }
    for &(u, v) in edges {
        rhs[u] *= &complement[v];
        rhs[v] *= &complement[u];
    }
    Ok(rhs)
}

fn shearer_recurrence(
    probabilities: &[BigRational],
    neighbors: &[usize],
    states: usize,
) -> Result<ShearerCheck, TcsError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(states)
        .map_err(|_| TcsError::LimitExceeded("Shearer subset table allocation"))?;
    values.push(BigRational::one());
    for mask in 1..states {
        symrs_core::check_cancelled()?;
        let vertex = mask.trailing_zeros() as usize;
        let rest = mask & (mask - 1);
        // Partition independent sets according to whether they contain vertex.
        let polynomial =
            &values[rest] - &probabilities[vertex] * &values[rest & !neighbors[vertex]];
        if !polynomial.is_positive() {
            let vertices = (0..probabilities.len())
                .filter(|v| mask & (1 << v) != 0)
                .collect();
            return Ok(ShearerCheck::NonPositive {
                vertices,
                polynomial,
            });
        }
        values.push(polynomial);
    }
    Ok(ShearerCheck::Positive {
        avoidance_lower_bound: values.swap_remove(states - 1),
    })
}

fn require_positive_moment(mean: &Expr, guards: &mut Vec<DomainCondition>) -> Result<(), TcsError> {
    match mean.as_rational() {
        Some(value) if !value.is_positive() => Err(TcsError::InvalidInput("mean must be positive")),
        Some(_) => Ok(()),
        None => {
            guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [mean.clone()],
            ));
            Ok(())
        }
    }
}

fn probability(value: &BigRational) -> Result<BigRational, TcsError> {
    let value = rational(value)?;
    if value.is_negative() || value > BigRational::one() {
        return Err(TcsError::InvalidInput("probability must be in [0, 1]"));
    }
    Ok(value)
}

fn rational(value: &BigRational) -> Result<BigRational, TcsError> {
    if value.denom().is_zero() {
        return Err(TcsError::InvalidInput(
            "rational denominator must be nonzero",
        ));
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn integer(value: usize) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_optimizer_matches_the_log_likelihood_ratio() {
        let result = bernoulli_chernoff(4, &q(1, 4), &q(2, 1), Tail::Upper).unwrap();
        // The tilt makes successes and failures equiprobable. The two factors
        // in the likelihood ratio are then (1/2)^2 and (3/2)^2.
        assert_eq!(result.tilt, ChernoffTilt::Finite(log(3, 1)));
        assert_eq!(
            result.probability_upper_bound,
            exp(Expr::add([
                Expr::mul([Expr::integer(-2), log(2, 1)]),
                Expr::mul([Expr::integer(-2), log(2, 3)]),
            ]))
        );

        let below_mean = bernoulli_chernoff(4, &q(3, 4), &q(2, 1), Tail::Lower).unwrap();
        assert_eq!(below_mean.tilt, ChernoffTilt::Finite(log(1, 3)));
        assert_eq!(
            below_mean.probability_upper_bound,
            result.probability_upper_bound
        );
    }

    #[test]
    fn bernoulli_preserves_support_endpoint_masses_and_impossible_events() {
        let p = q(1, 3);
        let upper = bernoulli_chernoff(4, &p, &q(4, 1), Tail::Upper).unwrap();
        let lower = bernoulli_chernoff(4, &p, &q(0, 1), Tail::Lower).unwrap();
        assert_eq!(upper.tilt, ChernoffTilt::PositiveInfinity);
        assert_eq!(
            upper.probability_upper_bound,
            exp(Expr::mul([Expr::integer(4), log(1, 3)]))
        );
        assert_eq!(lower.tilt, ChernoffTilt::NegativeInfinity);
        assert_eq!(
            lower.probability_upper_bound,
            exp(Expr::mul([Expr::integer(4), log(2, 3)]))
        );

        let impossible = bernoulli_chernoff(4, &p, &q(9, 2), Tail::Upper).unwrap();
        assert_eq!(impossible.tilt, ChernoffTilt::PositiveInfinity);
        assert_eq!(impossible.probability_upper_bound, Expr::integer(0));

        let deterministic = bernoulli_chernoff(4, &q(1, 1), &q(4, 1), Tail::Upper).unwrap();
        assert_eq!(deterministic.tilt, ChernoffTilt::Finite(Expr::integer(0)));
        assert_eq!(deterministic.probability_upper_bound, Expr::integer(1));
        assert_eq!(
            bernoulli_chernoff(0, &p, &q(-1, 1), Tail::Lower)
                .unwrap()
                .probability_upper_bound,
            Expr::integer(0)
        );
    }

    #[test]
    fn rademacher_uses_the_tilt_for_the_signed_sum() {
        let result = rademacher_chernoff(4, &q(2, 1), Tail::Upper).unwrap();
        // The first-order equation is tanh(t) = 1/2, so exp(2t) = 3.
        assert_eq!(
            result.tilt,
            ChernoffTilt::Finite(Expr::mul([Expr::from(q(1, 2)), log(3, 1)]))
        );
        assert_eq!(
            result.probability_upper_bound,
            exp(Expr::add([
                Expr::mul([Expr::integer(-3), log(3, 2)]),
                Expr::mul([Expr::integer(-1), log(1, 2)]),
            ]))
        );
        let endpoint = rademacher_chernoff(4, &q(-4, 1), Tail::Lower).unwrap();
        assert_eq!(endpoint.tilt, ChernoffTilt::NegativeInfinity);
        assert_eq!(
            endpoint.probability_upper_bound,
            exp(Expr::mul([Expr::integer(4), log(1, 2)]))
        );
    }

    #[test]
    fn poisson_uses_tilted_intensity_and_preserves_zero_mass_endpoint() {
        let rate = q(2, 1);
        let result = poisson_chernoff(&rate, &q(1, 1), Tail::Lower).unwrap();
        assert_eq!(result.tilt, ChernoffTilt::Finite(log(1, 2)));
        assert_eq!(
            result.probability_upper_bound,
            exp(Expr::add([
                Expr::integer(-1),
                Expr::mul([Expr::integer(-1), log(1, 2)]),
            ]))
        );
        let at_zero = poisson_chernoff(&rate, &q(0, 1), Tail::Lower).unwrap();
        assert_eq!(at_zero.tilt, ChernoffTilt::NegativeInfinity);
        assert_eq!(at_zero.probability_upper_bound, exp(Expr::integer(-2)));
        let below_zero = poisson_chernoff(&rate, &q(-1, 3), Tail::Lower).unwrap();
        assert_eq!(below_zero.probability_upper_bound, Expr::integer(0));
        assert_eq!(
            poisson_chernoff(&q(0, 1), &q(1, 1), Tail::Upper)
                .unwrap()
                .probability_upper_bound,
            Expr::integer(0)
        );
    }

    #[test]
    fn sub_gaussian_minimizes_the_quadratic_envelope_on_the_tail_half_line() {
        let result = sub_gaussian_chernoff(&q(3, 1), &q(-6, 1), Tail::Lower).unwrap();
        assert_eq!(result.tilt, ChernoffTilt::Finite(Expr::integer(-2)));
        assert_eq!(result.probability_upper_bound, exp(Expr::integer(-6)));
        let opposite_tail = sub_gaussian_chernoff(&q(3, 1), &q(-6, 1), Tail::Upper).unwrap();
        assert_eq!(opposite_tail.tilt, ChernoffTilt::Finite(Expr::integer(0)));
        assert_eq!(opposite_tail.probability_upper_bound, Expr::integer(1));
        let zero_proxy = sub_gaussian_chernoff(&q(0, 1), &q(-6, 1), Tail::Lower).unwrap();
        assert_eq!(zero_proxy.tilt, ChernoffTilt::NegativeInfinity);
        assert_eq!(zero_proxy.probability_upper_bound, Expr::integer(0));
    }

    #[test]
    fn chernoff_validates_the_exact_input_domain() {
        let raw = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            rademacher_chernoff(4, &raw, Tail::Upper),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            bernoulli_chernoff(4, &q(5, 4), &q(4, 1), Tail::Upper),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            poisson_chernoff(&q(-2, 1), &q(4, 1), Tail::Upper),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            sub_gaussian_chernoff(&q(-2, 1), &q(4, 1), Tail::Upper),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn symmetric_local_lemma_certifies_both_sides_of_the_euler_threshold() {
        let limits = TcsLimits::default();
        // The ninth and tenth partial sums bracket 1/e between
        // 133496/362880 and 1334961/3628800, inside this interval.
        assert!(symmetric_local_lemma(&q(367_879, 3_000_000), 2, &limits).unwrap());
        assert!(!symmetric_local_lemma(&q(367_880, 3_000_000), 2, &limits).unwrap());
        assert!(symmetric_local_lemma(&q(0, 1), usize::MAX, &limits).unwrap());
        assert!(!symmetric_local_lemma(&q(1, 1), usize::MAX, &limits).unwrap());
        let too_few_terms = TcsLimits {
            max_work: 3,
            ..limits
        };
        assert!(matches!(
            symmetric_local_lemma(&q(3, 8), 0, &too_few_terms),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    #[test]
    fn asymmetric_local_lemma_checks_each_vertex_and_ignores_duplicate_edges() {
        let limits = TcsLimits::default();
        let witness = [q(1, 3), q(1, 4)];
        let edges = [(0, 1), (1, 0), (0, 1)];
        // RHS is (1/3)(3/4) = 1/4 at 0 and (1/4)(2/3) = 1/6 at 1.
        assert!(asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &edges, &witness, &limits).unwrap());
        assert!(!asymmetric_local_lemma(&[q(1, 4), q(1, 5)], &edges, &witness, &limits).unwrap());
        assert!(asymmetric_local_lemma(&[q(0, 1)], &[], &[q(0, 1)], &limits).unwrap());
        for bad_edges in [[(0, 0)], [(0, 2)]] {
            assert!(matches!(
                asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &bad_edges, &witness, &limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
        for bad_witness in [&witness[..1], &[q(1, 3), q(1, 1)]] {
            assert!(matches!(
                asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &edges, bad_witness, &limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn shearer_returns_the_exact_independent_set_polynomial_of_a_path() {
        let limits = TcsLimits::default();
        let path = [(0, 1), (1, 2)];
        // 1 - (1/5 + 1/3 + 2/5) + (1/5)(2/5) = 11/75.
        assert_eq!(
            shearer_check(&[q(1, 5), q(1, 3), q(2, 5)], &path, &limits).unwrap(),
            ShearerCheck::Positive {
                avoidance_lower_bound: q(11, 75)
            }
        );
        assert_eq!(
            shearer_check(&[], &[], &limits).unwrap(),
            ShearerCheck::Positive {
                avoidance_lower_bound: q(1, 1)
            }
        );
    }

    #[test]
    fn shearer_rejects_nonpositive_induced_subsets_even_if_the_full_polynomial_is_positive() {
        let limits = TcsLimits::default();
        // Two disjoint edges each give -1/2; the full polynomial is their product, 1/4.
        let probabilities: [_; 4] = std::array::from_fn(|_| q(3, 4));
        assert_eq!(
            shearer_check(&probabilities, &[(0, 1), (2, 3)], &limits).unwrap(),
            ShearerCheck::NonPositive {
                vertices: vec![0, 1],
                polynomial: q(-1, 2)
            }
        );
        assert_eq!(
            shearer_check(&[q(1, 2), q(1, 2)], &[(0, 1)], &limits).unwrap(),
            ShearerCheck::NonPositive {
                vertices: vec![0, 1],
                polynomial: q(0, 1)
            }
        );
    }

    #[test]
    fn shearer_agrees_with_direct_independent_set_enumeration() {
        const POSSIBLE_EDGES: [(usize, usize); 6] =
            [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let probabilities = [q(1, 10), q(1, 5), q(2, 5), q(1, 2)];
        let limits = TcsLimits::default();
        for graph in 0..(1 << POSSIBLE_EDGES.len()) {
            let edges: Vec<_> = POSSIBLE_EDGES
                .iter()
                .enumerate()
                .filter_map(|(i, &edge)| (graph & (1 << i) != 0).then_some(edge))
                .collect();
            let subset_count = 1 << probabilities.len();
            let direct: Vec<_> = (0..subset_count)
                .map(|induced| {
                    (0usize..subset_count)
                        .filter(|&s| {
                            s & !induced == 0
                                && edges
                                    .iter()
                                    .all(|&(u, v)| s & (1 << u) == 0 || s & (1 << v) == 0)
                        })
                        .map(|set| {
                            let product: BigRational = probabilities
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| set & (1 << i) != 0)
                                .map(|(_, p)| p)
                                .product();
                            if set.count_ones().is_multiple_of(2) {
                                product
                            } else {
                                -product
                            }
                        })
                        .sum::<BigRational>()
                })
                .collect();
            match shearer_check(&probabilities, &edges, &limits).unwrap() {
                ShearerCheck::Positive {
                    avoidance_lower_bound,
                } => {
                    assert!(direct.iter().all(Signed::is_positive));
                    assert_eq!(avoidance_lower_bound, direct[subset_count - 1]);
                }
                ShearerCheck::NonPositive {
                    vertices,
                    polynomial,
                } => {
                    let mask = vertices.into_iter().fold(0usize, |set, v| set | (1 << v));
                    assert!(!polynomial.is_positive());
                    assert_eq!(polynomial, direct[mask]);
                }
            }
        }
    }

    #[test]
    fn shearer_checks_budget_before_building_the_subset_table() {
        let limits = TcsLimits::default();
        let too_many = vec![q(0, 1); usize::BITS as usize];
        assert!(matches!(
            shearer_check(&too_many, &[], &limits),
            Err(TcsError::LimitExceeded(_))
        ));
        let small = TcsLimits {
            max_states: 7,
            ..limits
        };
        assert!(matches!(
            shearer_check(&too_many[..3], &[], &small),
            Err(TcsError::LimitExceeded(_))
        ));
        let small = TcsLimits {
            max_work: 7,
            ..limits
        };
        assert!(matches!(
            shearer_check(&too_many[..3], &[], &small),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            shearer_check(&too_many[..3], &[(2, 3)], &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn paley_zygmund_reduces_to_the_second_moment_bound_and_checks_known_moments() {
        // If X is 2 with probability 1/3 and otherwise 0, E[X]=2/3 and E[X^2]=4/3.
        let mean = Expr::from(q(2, 3));
        let second = Expr::from(q(4, 3));
        assert_eq!(
            paley_zygmund_bound(&mean, &second, &q(0, 1)).unwrap(),
            Expr::from(q(1, 3))
        );
        assert_eq!(
            paley_zygmund_bound(&mean, &second, &q(1, 2)).unwrap(),
            Expr::from(q(1, 12))
        );
        assert_eq!(
            paley_zygmund_bound(&mean, &second, &q(1, 1)).unwrap(),
            Expr::integer(0)
        );
        assert!(matches!(
            paley_zygmund_bound(&mean, &second, &q(3, 2)),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            paley_zygmund_bound(&Expr::integer(2), &Expr::integer(3), &q(0, 1)),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn paley_zygmund_keeps_conditions_for_symbolic_moments() {
        let mean = Expr::symbol("mu");
        let second = Expr::symbol("m2");
        let formula = paley_zygmund_bound(&mean, &second, &q(1, 2)).unwrap();
        let variance = second.clone() - Expr::pow(mean.clone(), 2).unwrap();
        assert!(
            formula
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [mean.clone()]
                ))
        );
        assert!(
            formula
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [variance]
                ))
        );
        assert_eq!(
            formula.without_conditions(),
            Expr::mul([
                Expr::from(q(1, 4)),
                Expr::pow(mean, 2).unwrap(),
                Expr::pow(second, -1).unwrap(),
            ])
            .without_conditions()
        );
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn log(n: i64, d: i64) -> Expr {
        ln(Expr::from(q(n, d)))
    }
}
