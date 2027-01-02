//! Noncrossing partial matchings on an ordered set, independent of sequence.

use std::cmp::Ordering;

use num_bigint::BigUint;
use num_rational::BigRational;
use symrs::math::{
    RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource, real_roots_with_limits,
};
use symrs::{Expr, ExprError, RealAlgebraic, Symbol, UniPolynomial, pi};
use thiserror::Error;

use super::{half_power, ratio};

/// Exact matched/unmatched configurations on `length` positions, with at least
/// `minimum_interior` positions (not necessarily unpaired) strictly inside each
/// arc. Crossings and repeated endpoints are forbidden; all arcs are untyped.
///
/// Splitting at the leftmost position gives `a_n = a_(n-1) +` the sum of
/// `a_j * a_(n-2-j)` over allowed interior sizes `j`. Uses `O(length²)` exact
/// arithmetic operations and `O(length)` arbitrary-precision integers.
#[must_use]
pub fn noncrossing_matching_count(length: usize, minimum_interior: usize) -> BigUint {
    let mut counts = vec![BigUint::from(1u8)];
    for n in 1..=length {
        let mut count = counts[n - 1].clone();
        if n >= 2 {
            for j in minimum_interior..=n - 2 {
                count += &counts[j] * &counts[n - 2 - j];
            }
        }
        counts.push(count);
    }
    counts.pop().expect("the empty matching is always counted")
}

/// Exact Catalan count of perfect noncrossing matchings on `2 * pairs`
/// ordered vertices, with no minimum arc interior. The empty matching counts.
#[must_use]
pub fn noncrossing_perfect_matching_count(pairs: usize) -> BigUint {
    let p = BigUint::from(pairs);
    let one = BigUint::from(1u8);
    let mut binomial = one.clone();
    for k in 1..=pairs {
        binomial *= &p + k;
        binomial /= k;
    }
    binomial / (p + one)
}

/// Ordinary generating function of [`noncrossing_matching_count`], analytic
/// at the origin with value 1. For `p = 1+z+…+z^(m-1)` (zero when `m=0`),
/// the recurrence gives `M = 1 + z M + z² M (M-p)`. The quadratic branch
/// with constant coefficient 1 is rationalized to avoid a `0/0` at the origin.
///
/// # Errors
/// Propagates exact expression-construction errors.
pub fn noncrossing_matching_ogf(
    minimum_interior: usize,
    variable: &Symbol,
) -> Result<Expr, ExprError> {
    let z = Expr::symbol(variable.name());
    let one = Expr::integer(1);
    let mut a = &one - &z;
    let z_squared = &z * &z;
    if minimum_interior != 0 {
        let short_interiors = ratio(&one - Expr::pow(z.clone(), minimum_interior)?, &one - &z)?;
        a += &z_squared * short_interiors;
    }
    let discriminant = &a * &a - Expr::integer(4) * z_squared;
    ratio(Expr::integer(2), a + half_power(discriminant, 1)?)
}

/// Maximum cardinality of a noncrossing matching in an ordered graph.
/// `edge(i,j)` indicates whether the graph contains the arc on two vertices
/// `i < j`; endpoints cannot be reused. An arc must contain at least
/// `minimum_interior` vertices strictly inside it.
///
/// The unweighted interval DP (Nussinov recurrence) uses `O(length³)` time
/// and `O(length²)` space. No biological alphabet or pairing rules are assumed.
#[must_use]
pub fn maximum_noncrossing_matching(
    length: usize,
    minimum_interior: usize,
    edge: impl Fn(usize, usize) -> bool,
) -> usize {
    if length <= 1 {
        return 0;
    }
    let mut scores = vec![vec![0; length]; length];
    for i in (0..length - 1).rev() {
        let endpoints: Vec<_> = (i + 1..length)
            .filter(|&j| j - i > minimum_interior && edge(i, j))
            .collect();
        for end in i + 1..length {
            let mut best = scores[i + 1][end];
            for &j in endpoints.iter().take_while(|&&j| j <= end) {
                let inner = if j > i + 1 { scores[i + 1][j - 1] } else { 0 };
                let rest = if j < end { scores[j + 1][end] } else { 0 };
                best = best.max(1 + inner + rest);
            }
            scores[i][end] = best;
        }
    }
    scores[0][length - 1]
}

/// The exact leading coefficient law `a_n = A ρ^(-n) n^(-3/2) (1+O(1/n))`
/// for fixed minimum interior. `A` is an exact expression in the root
/// variable, bound to the certified algebraic value `ρ`.
#[derive(Clone, Debug)]
pub struct MatchingAsymptotic {
    variable: Symbol,
    singularity: RealAlgebraic,
    amplitude: Expr,
}

impl MatchingAsymptotic {
    /// The unique dominant singularity `ρ`, defined by an isolating interval.
    #[must_use]
    pub fn singularity(&self) -> &RealAlgebraic {
        &self.singularity
    }

    /// The exact amplitude `A` and its sole variable, whose value is `ρ`.
    #[must_use]
    pub fn amplitude(&self) -> (&Expr, &Symbol) {
        (&self.amplitude, &self.variable)
    }
}

/// Failures while constructing the exact leading coefficient law.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MatchingAsymptoticError {
    /// An algebraic proof or resource bound failed.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    /// The symbolic amplitude could not be constructed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Isolates the dominant root and constructs the square-root transfer
/// amplitude for the abstract matching recurrence.
///
/// # Errors
/// Returns the exact root isolation error if the requested interior exceeds
/// the algebraic work limits.
pub fn noncrossing_matching_asymptotic(
    minimum_interior: usize,
    variable: &Symbol,
    limits: RealAlgebraicLimits,
) -> Result<MatchingAsymptotic, MatchingAsymptoticError> {
    // B(z)=1-3z+z²+...+z^(m+1); (1-z)B(z)=(1-2z)^2-z^(m+2).
    // On |z|≤ρ<1/2, |1-2z|≥1-2|z|≥|z|^((m+2)/2), with both
    // equalities only at z=ρ. The other discriminant factor has roots of unity.
    let exceed_degree = || RealAlgebraicError::ResourceLimit {
        resource: RealAlgebraicResource::Degree,
        limit: limits.max_degree as u64,
    };
    let degree = minimum_interior
        .checked_add(1)
        .filter(|&degree| degree <= limits.max_degree)
        .ok_or_else(exceed_degree)?;
    let size = degree.checked_add(1).ok_or_else(exceed_degree)?;
    let coefficients = (0..size).map(|k| integer(if k == 1 { -3 } else { 1 }));
    let b = UniPolynomial::from_coefficients(coefficients);
    let singularity = dominant_root(&b, variable, limits)?;
    let amplitude = transfer_amplitude(variable, minimum_interior)?;
    Ok(MatchingAsymptotic {
        variable: variable.clone(),
        singularity,
        amplitude,
    })
}

fn dominant_root(
    polynomial: &UniPolynomial,
    variable: &Symbol,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    let zero = RealAlgebraic::from_rational_with_limits(integer(0), limits)?;
    let half =
        RealAlgebraic::from_rational_with_limits(BigRational::new(1.into(), 2.into()), limits)?;
    for root in real_roots_with_limits(&polynomial.to_polynomial(variable), limits)? {
        if root.compare_with_limits(&zero, limits)? == Ordering::Greater
            && root.compare_with_limits(&half, limits)? == Ordering::Less
        {
            return Ok(root);
        }
    }
    Err(RealAlgebraicError::InvariantViolation(
        "matching discriminant root in (0, 1/2)",
    ))
}

fn transfer_amplitude(variable: &Symbol, minimum_interior: usize) -> Result<Expr, ExprError> {
    // The discriminant is B(z)(B(z)+4z), and the quadratic denominator
    // is 2z². Thus A² π = -B'(ρ)/(4ρ²); eliminate ρ^(m+2) using B(ρ)=0.
    let rho = Expr::symbol(variable.name());
    let one_minus_twice = Expr::integer(1) - Expr::integer(2) * &rho;
    let m_plus_two = Expr::integer(minimum_interior) + Expr::integer(2);
    let numerator = &one_minus_twice * (Expr::integer(4) * &rho + m_plus_two * &one_minus_twice);
    let denominator =
        Expr::integer(4) * Expr::pow(rho.clone(), 3)? * (Expr::integer(1) - rho) * pi();
    half_power(ratio(numerator, denominator)?, 1)
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}
