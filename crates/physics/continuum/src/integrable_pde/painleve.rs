//! Exact Painlevé screening of autonomous scalar evolution equations
//! `u_t + P(u, u_x, …) = 0`, for a movable Kruskal manifold `φ = x − ξ(t)`.
//!
//! This is a necessary test for a generic right Laurent expansion, not a proof
//! of integrability or of the Painlevé property. Only ordinary dominant
//! balances between distinct weights and nonzero rational leading coefficients
//! are resolved. Characteristic manifolds, balances arising solely by internal
//! cancellation within one weight, and nonrational leading coefficients are not
//! analyzed. Fractional leading powers are reported but not expanded.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::DifferentiationError;
use symrs_algebra::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResourceLimit,
    FactorizationUnsupported, Polynomial, PolynomialError, factor_univariate_polynomial,
};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

mod recurrence;

const RESONANCE_VARIABLE: &str = "r";

/// One term `c ∏ᵢ ∂_x^{kᵢ} u` in the spatial part of the equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialMonomial {
    coefficient: BigRational,
    orders: Vec<u32>,
}

/// A candidate leading power in `u ∼ a φ^p` with its exact balance equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KruskalBalance {
    powers: BalancePowers,
    leading_polynomial: Polynomial,
    nonrational_amplitudes: bool,
    branches: Vec<KruskalBranch>,
}

/// A nonzero rational leading coefficient and its linearized branch data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KruskalBranch {
    amplitude: BigRational,
    spectrum: ResonanceSpectrum,
    compatibility: LaurentCompatibility,
}

/// Exact outcome of the forward Laurent recurrence on one branch.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LaurentCompatibility {
    /// The recurrence is consistent through the last positive resonance.
    Compatible {
        /// Coefficients of `φ^(p+j)`, indexed by `j`, starting with `a`.
        /// `xi[k]` and `aN[k]` denote the `k`th time derivatives of the
        /// manifold `ξ` and the arbitrary coefficient at resonance `N`.
        coefficients: Vec<Expr>,
    },
    /// At this resonance the unconstrained earlier jets yield a nonzero residual.
    Obstructed {
        /// Index at which the coefficient of the new unknown is zero.
        resonance: usize,
        /// Exact polynomial condition on earlier jets; the same symbol convention
        /// as in [`Self::Compatible`] applies. This would have to vanish identically.
        residual: Expr,
    },
    /// No forward recurrence was run for this branch.
    NotChecked(RecurrenceExclusion),
}

/// Reasons a forward principal Laurent recurrence was not run.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RecurrenceExclusion {
    /// The leading power is not an integer.
    FractionalLeadingPower,
    /// At least one resonance is not an integer (possibly not rational).
    NonintegerResonance,
    /// The indicial polynomial vanishes identically or the spectrum is not
    /// one `−1` plus distinct positive resonances, one root per spatial order.
    NonprincipalSpectrum,
    /// The highest positive resonance exceeds the caller's recurrence limit.
    IndexLimit { highest: BigInt, limit: usize },
}

/// Invalid input or an arithmetic backend that could not complete its work.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PainleveError {
    #[error("a differential monomial needs an unguarded rational coefficient")]
    NonrationalCoefficient,
    #[error("Kruskal screening requires a nonzero spatial derivative of order at least two")]
    SpatialOrderTooLow,
    #[error("differential monomial degree and derivative orders must not exceed {limit}")]
    InputDegreeLimit { limit: usize },
    #[error("exact factorization reached its {:?} limit ({})", .0.resource, .0.limit)]
    FactorizationLimit(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    FactorizationUnsupported(#[from] FactorizationUnsupported),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

impl DifferentialMonomial {
    /// Constructs a monomial. An order of `0` denotes `u`, duplicate orders
    /// denote repeated factors, and an empty slice gives a constant term.
    ///
    /// # Errors
    /// The coefficient must be an unguarded exact rational number.
    pub fn new(coefficient: &Expr, derivative_orders: &[u32]) -> Result<Self, PainleveError> {
        let coefficient = coefficient
            .as_rational()
            .filter(|_| coefficient.domain_conditions().is_empty())
            .ok_or(PainleveError::NonrationalCoefficient)?
            .clone();
        let mut orders = derivative_orders.to_vec();
        orders.sort_unstable();
        Ok(Self {
            coefficient,
            orders,
        })
    }

    /// Exact rational prefactor in the spatial monomial.
    #[must_use]
    pub fn coefficient(&self) -> &BigRational {
        &self.coefficient
    }

    /// Sorted derivative orders, with one entry per factor.
    #[must_use]
    pub fn derivative_orders(&self) -> &[u32] {
        &self.orders
    }
}

impl KruskalBalance {
    /// Candidate negative exponent `p`.
    pub fn power(&self) -> &BigRational {
        &self.powers.leading
    }

    /// Lowest spatial exponent before cancellation, `q = min(dp − w)`.
    pub fn dominant_exponent(&self) -> &BigRational {
        &self.powers.dominant
    }

    /// Polynomial in `a` that must vanish at `φ^q`. An identically zero
    /// polynomial denotes an unresolved degenerate balance.
    pub fn leading_polynomial(&self) -> &Polynomial {
        &self.leading_polynomial
    }

    /// Whether factorization found roots outside the rationals, for which no
    /// branches are returned. False for an identically zero polynomial.
    pub fn has_nonrational_amplitudes(&self) -> bool {
        self.nonrational_amplitudes
    }

    /// Analyzed nonzero rational roots of the balance equation, in order.
    pub fn branches(&self) -> &[KruskalBranch] {
        &self.branches
    }
}

impl KruskalBranch {
    /// Leading coefficient `a` in `u ∼ a φ^p`.
    pub fn amplitude(&self) -> &BigRational {
        &self.amplitude
    }

    /// Coefficient of `ε φ^(q+r)` after substituting
    /// `u = a φ^p + ε φ^(p+r)` and linearizing in `ε`.
    pub fn resonance_polynomial(&self) -> &Polynomial {
        &self.spectrum.polynomial
    }

    /// Sorted rational resonances, with multiplicity. For a zero indicial
    /// polynomial the root set is undetermined and this slice is empty.
    pub fn rational_resonances(&self) -> &[BigRational] {
        &self.spectrum.rational_roots
    }

    /// Whether factorization found roots outside the rationals. False for
    /// an identically zero indicial polynomial (undetermined spectrum).
    pub fn has_nonrational_resonances(&self) -> bool {
        self.spectrum.nonrational_roots
    }

    /// Compatibility of the right Laurent recurrence, where applicable.
    pub fn compatibility(&self) -> &LaurentCompatibility {
        &self.compatibility
    }
}

/// Finds candidates by tying distinct weights `(d,w)` (number of factors,
/// total spatial derivative order) at the lowest power `dp − w`.
///
/// The time term `u_t` is included in the recurrence but is strictly
/// subleading at every `p < 0`: the spatial polynomial must contain a
/// nonzero term with a derivative of order at least two. The recurrence runs
/// only on integer poles with a simple principal spectrum and max positive
/// resonance at most `recurrence_limit`; a limit of zero skips it.
///
/// # Errors
/// Returns an error for unsupported spatial order, input above the default
/// univariate factorization degree limit, or incomplete exact arithmetic.
pub fn analyze_kruskal_poles(
    terms: &[DifferentialMonomial],
    recurrence_limit: usize,
) -> Result<Vec<KruskalBalance>, PainleveError> {
    let (terms, spatial_order) = canonicalize(terms)?;
    candidate_powers(&terms)
        .into_iter()
        .filter_map(|power| {
            analyze_balance(&terms, power, spatial_order, recurrence_limit).transpose()
        })
        .collect()
}

fn canonicalize(
    terms: &[DifferentialMonomial],
) -> Result<(Vec<SpatialTerm<'_>>, u32), PainleveError> {
    let mut coefficients = BTreeMap::<&[u32], BigRational>::new();
    for term in terms {
        *coefficients.entry(&term.orders).or_default() += &term.coefficient;
    }
    coefficients.retain(|_, coefficient| !coefficient.is_zero());
    let spatial_order = coefficients
        .keys()
        .filter_map(|orders| orders.last().copied())
        .max()
        .filter(|order| *order >= 2)
        .ok_or(PainleveError::SpatialOrderTooLow)?;
    let limit = FactorizationLimits::default().max_degree;
    if u64::from(spatial_order) > limit as u64 || coefficients.keys().any(|k| k.len() > limit) {
        return Err(PainleveError::InputDegreeLimit { limit });
    }
    let terms = coefficients
        .into_iter()
        .map(|(orders, coefficient)| SpatialTerm {
            coefficient,
            orders,
            weight: Weight {
                degree: BigInt::from(orders.len()),
                order: orders.iter().copied().map(BigInt::from).sum(),
            },
        })
        .collect();
    Ok((terms, spatial_order))
}

fn candidate_powers(terms: &[SpatialTerm<'_>]) -> BTreeSet<BigRational> {
    let weights: Vec<_> = terms
        .iter()
        .map(|term| &term.weight)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut candidates = BTreeSet::new();
    for (i, left) in weights.iter().enumerate() {
        for right in &weights[i + 1..] {
            if left.degree != right.degree {
                let p = BigRational::new(&left.order - &right.order, &left.degree - &right.degree);
                if p.is_negative() {
                    candidates.insert(p);
                }
            }
        }
    }
    candidates
}

fn analyze_balance(
    terms: &[SpatialTerm<'_>],
    power: BigRational,
    spatial_order: u32,
    recurrence_limit: usize,
) -> Result<Option<KruskalBalance>, PainleveError> {
    let exponents: Vec<_> = terms.iter().map(|term| term.exponent(&power)).collect();
    let dominant = exponents
        .iter()
        .min()
        .expect("a candidate has spatial terms");
    let dominant_terms: Vec<_> = terms
        .iter()
        .zip(&exponents)
        .filter_map(|(term, exponent)| (exponent == dominant).then_some(term))
        .collect();
    if dominant_terms
        .iter()
        .all(|term| term.weight == dominant_terms[0].weight)
    {
        return Ok(None);
    }

    let powers = BalancePowers {
        leading: power,
        dominant: dominant.clone(),
    };
    let leading_terms: Vec<_> = dominant_terms
        .into_iter()
        .map(|term| {
            let scalar = term
                .orders
                .iter()
                .fold(term.coefficient.clone(), |acc, &order| {
                    acc * falling(&powers.leading, order)
                });
            (term, scalar)
        })
        .collect();
    let leading_polynomial = leading_polynomial(&leading_terms)?;
    let (amplitudes, nonrational_amplitudes) = rational_roots(&leading_polynomial)?;
    let mut branches = Vec::new();
    for amplitude in amplitudes
        .into_iter()
        .filter(|a| !a.is_zero())
        .collect::<BTreeSet<_>>()
    {
        let spectrum = resonance_spectrum(&leading_terms, &powers.leading, &amplitude)?;
        let compatibility = recurrence::check(
            terms,
            &powers,
            &amplitude,
            &spectrum,
            spatial_order,
            recurrence_limit,
        )?;
        branches.push(KruskalBranch {
            amplitude,
            spectrum,
            compatibility,
        });
    }
    Ok(Some(KruskalBalance {
        powers,
        leading_polynomial,
        nonrational_amplitudes,
        branches,
    }))
}

fn leading_polynomial(
    terms: &[(&SpatialTerm<'_>, BigRational)],
) -> Result<Polynomial, PainleveError> {
    let a = Expr::symbol("a");
    let summands = terms
        .iter()
        .map(|(term, scalar)| {
            Ok(rational_expr(scalar.clone()) * Expr::pow(a.clone(), term.weight.degree.clone())?)
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(Polynomial::from_expr(&Expr::add(summands))?)
}

fn resonance_spectrum(
    terms: &[(&SpatialTerm<'_>, BigRational)],
    power: &BigRational,
    amplitude: &BigRational,
) -> Result<ResonanceSpectrum, PainleveError> {
    let shifted_power = Expr::symbol(RESONANCE_VARIABLE) + rational_expr(power.clone());
    let mut summands = Vec::new();
    for (term, scalar) in terms {
        let scale = term
            .orders
            .iter()
            .skip(1)
            .fold(scalar.clone(), |acc, _| acc * amplitude);
        for group in term.orders.chunk_by(|a, b| a == b) {
            let order = group[0];
            // p < 0, so its falling factorial is nonzero. Replace exactly one
            // leading derivative factor and count the identical choices.
            let scalar = &scale * BigInt::from(group.len()) / falling(power, order);
            let shifted_falling = Expr::mul(
                (0..order).map(|i| &shifted_power - crate::symbolic::integer(i64::from(i))),
            );
            summands.push(rational_expr(scalar) * shifted_falling);
        }
    }
    let polynomial = Polynomial::from_expr(&Expr::add(summands))?;
    let (rational_roots, nonrational_roots) = rational_roots(&polynomial)?;
    Ok(ResonanceSpectrum {
        polynomial,
        rational_roots,
        nonrational_roots,
    })
}

fn rational_roots(polynomial: &Polynomial) -> Result<(Vec<BigRational>, bool), PainleveError> {
    let factored = match factor_univariate_polynomial(polynomial)? {
        FactorizationOutcome::Complete(factored) => factored,
        FactorizationOutcome::Zero => return Ok((Vec::new(), false)),
        FactorizationOutcome::Unsupported(error) => return Err(error.into()),
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(PainleveError::FactorizationLimit(limit));
        }
    };
    let mut roots = Vec::new();
    let mut has_nonrational_roots = false;
    for factor in factored.factors() {
        let poly = factor.polynomial();
        if poly.terms().any(|(exponents, _)| exponents == [1])
            && poly.terms().all(|(exponents, _)| exponents[0] <= 1)
        {
            let root = poly
                .terms()
                .find(|(exponents, _)| exponents == &[0])
                .map_or_else(BigRational::zero, |(_, constant)| -constant);
            roots.extend((0..factor.multiplicity()).map(|_| root.clone()));
        } else {
            has_nonrational_roots = true;
        }
    }
    roots.sort_unstable();
    Ok((roots, has_nonrational_roots))
}

fn falling(power: &BigRational, order: u32) -> BigRational {
    (0..order).fold(BigRational::one(), |acc, i| acc * (power - BigInt::from(i)))
}

fn rational_expr(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct BalancePowers {
    leading: BigRational,
    dominant: BigRational,
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct Weight {
    degree: BigInt,
    order: BigInt,
}

struct SpatialTerm<'a> {
    coefficient: BigRational,
    orders: &'a [u32],
    weight: Weight,
}

impl SpatialTerm<'_> {
    fn exponent(&self, power: &BigRational) -> BigRational {
        power * &self.weight.degree - &self.weight.order
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ResonanceSpectrum {
    polynomial: Polynomial,
    rational_roots: Vec<BigRational>,
    nonrational_roots: bool,
}

#[cfg(test)]
mod tests;
