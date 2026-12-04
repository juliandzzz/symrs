//! Exact Chernoff, local-lemma, and second-moment probability bounds.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, exp, ln};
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
mod tests;
