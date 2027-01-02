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
use symrs::math::DifferentiationError;
use symrs_algebra::polynomial::{NewtonPolygon, NewtonSegment};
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
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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
    let polygon = NewtonPolygon::from_terms(terms.iter().map(|term| {
        (
            term.weight.degree.clone(),
            BigRational::from_integer(-&term.weight.order),
            term,
        )
    }))?;
    // Lower-hull slopes increase; pole powers are their negatives.
    let mut balances = Vec::new();
    for face in polygon.segments().rev() {
        let power = face.root_valuation();
        if !power.is_negative() {
            break;
        }
        let powers = BalancePowers {
            leading: power,
            dominant: face.intercept(),
        };
        balances.push(analyze_balance(
            &terms,
            face,
            powers,
            spatial_order,
            recurrence_limit,
        )?);
    }
    Ok(balances)
}

fn canonicalize(
    terms: &[DifferentialMonomial],
) -> Result<(Vec<SpatialTerm<'_>>, u32), PainleveError> {
    let mut coefficients = BTreeMap::<&[u32], BigRational>::new();
    for term in terms {
        symrs_core::check_cancelled()?;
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

fn analyze_balance(
    terms: &[SpatialTerm<'_>],
    face: NewtonSegment<'_, BigInt, &SpatialTerm<'_>>,
    powers: BalancePowers,
    spatial_order: u32,
    recurrence_limit: usize,
) -> Result<KruskalBalance, PainleveError> {
    let leading_terms: Vec<_> = face
        .payloads()
        .copied()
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
    Ok(KruskalBalance {
        powers,
        leading_polynomial,
        nonrational_amplitudes,
        branches,
    })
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
mod tests {
    use num_rational::BigRational;
    use symrs_algebra::Polynomial;
    use symrs_core::Expr;

    use super::{
        DifferentialMonomial, LaurentCompatibility, PainleveError, RecurrenceExclusion,
        analyze_kruskal_poles,
    };
    use crate::symbolic::{integer, ratio};

    #[test]
    fn kdv_dominant_balance_and_laurent_compatibility() {
        let terms = [monomial(6, &[0, 1]), monomial(1, &[3])];
        let balances = analyze_kruskal_poles(&terms, 6).expect("KdV analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        assert_eq!(balance.power(), &rational(-2));
        assert_eq!(balance.dominant_exponent(), &rational(-5));
        assert!(!balance.has_nonrational_amplitudes());
        let a = Expr::symbol("a");
        assert_polynomial(
            balance.leading_polynomial(),
            -integer(12) * &a * (&a + integer(2)),
        );
        let [branch] = balance.branches() else {
            panic!("expected one nonzero branch")
        };
        assert_eq!(branch.amplitude(), &rational(-2));
        let r = Expr::symbol("r");
        assert_polynomial(
            branch.resonance_polynomial(),
            (&r + integer(1)) * (&r - integer(4)) * (&r - integer(6)),
        );
        assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
        assert!(!branch.has_nonrational_resonances());
        let LaurentCompatibility::Compatible { coefficients } = branch.compatibility() else {
            panic!(
                "expected compatibility through both resonances: {:?}",
                branch.compatibility()
            );
        };
        assert_eq!(
            coefficients,
            &[
                integer(-2),
                integer(0),
                ratio(1, 6) * Expr::symbol("xi[1]"),
                integer(0),
                Expr::symbol("a4[0]"),
                ratio(1, 36) * Expr::symbol("xi[2]"),
                Expr::symbol("a6[0]"),
            ]
        );
    }

    #[test]
    fn kdv_burgers_viscosity_obstructs_the_sixth_resonance() {
        let terms = [monomial(6, &[1, 0]), monomial(1, &[3]), monomial(1, &[2])];
        let balances = analyze_kruskal_poles(&terms, 6).expect("KdV–Burgers analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        let [branch] = balance.branches() else {
            panic!("expected one branch")
        };
        assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
        let LaurentCompatibility::Obstructed {
            resonance,
            residual,
        } = branch.compatibility()
        else {
            panic!(
                "expected failed compatibility: {:?}",
                branch.compatibility()
            );
        };
        assert_eq!(*resonance, 6);
        let expected = integer(8) * Expr::symbol("a4[0]")
            + ratio(3, 10) * Expr::symbol("xi[2]")
            + ratio(1, 9375);
        assert_eq!(polynomial(residual), polynomial(&expected));
    }

    #[test]
    fn nonlinear_perturbation_has_certified_irrational_resonances() {
        let terms = [
            monomial(-5, &[0, 0, 1]),
            monomial(1, &[1, 1]),
            monomial(1, &[3]),
        ];
        let balances = analyze_kruskal_poles(&terms, 12).expect("exact analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        assert_eq!(balance.power(), &rational(-1));
        let [negative, positive] = balance.branches() else {
            panic!("expected two branches")
        };
        assert_eq!(
            negative.amplitude(),
            &BigRational::new((-6).into(), 5.into())
        );
        assert_eq!(positive.amplitude(), &rational(1));
        let r = Expr::symbol("r");
        assert_polynomial(
            positive.resonance_polynomial(),
            (&r + integer(1)) * (&r * &r - integer(7) * &r + integer(11)),
        );
        assert_eq!(positive.rational_resonances(), &[rational(-1)]);
        assert!(positive.has_nonrational_resonances());
        assert_eq!(
            positive.compatibility(),
            &LaurentCompatibility::NotChecked(RecurrenceExclusion::NonintegerResonance)
        );
    }

    #[test]
    fn exact_rational_input_merges_identical_terms_before_balancing() {
        let terms = [
            DifferentialMonomial::new(&ratio(3, 2), &[0, 1]).expect("rational term"),
            DifferentialMonomial::new(&ratio(1, 2), &[1, 0]).expect("rational term"),
            monomial(1, &[3]),
            monomial(1, &[4]),
            monomial(-1, &[4]),
        ];
        let balances = analyze_kruskal_poles(&terms, 5).expect("exact analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        let [branch] = balance.branches() else {
            panic!("expected one branch")
        };
        assert_eq!(branch.amplitude(), &rational(-6));
        assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
        assert_eq!(
            branch.compatibility(),
            &LaurentCompatibility::NotChecked(RecurrenceExclusion::IndexLimit {
                highest: 6.into(),
                limit: 5
            })
        );
    }

    #[test]
    fn fractional_leading_power_is_reported_without_a_laurent_recurrence() {
        let terms = [monomial(105, &[0, 0, 0]), monomial(8, &[3])];
        let balances = analyze_kruskal_poles(&terms, 8).expect("fractional balance");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        assert_eq!(balance.power(), &BigRational::new((-3).into(), 2.into()));
        let [negative, positive] = balance.branches() else {
            panic!("expected two branches")
        };
        assert_eq!(negative.amplitude(), &rational(-1));
        assert_eq!(positive.amplitude(), &rational(1));
        for branch in [negative, positive] {
            assert_eq!(
                branch.compatibility(),
                &LaurentCompatibility::NotChecked(RecurrenceExclusion::FractionalLeadingPower)
            );
        }
    }

    #[test]
    fn reports_irrational_leading_amplitudes_without_substituting_them() {
        let balances = analyze_kruskal_poles(&[monomial(-3, &[0, 0, 1]), monomial(1, &[3])], 6)
            .expect("exact analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        assert_eq!(balance.power(), &rational(-1));
        assert!(balance.has_nonrational_amplitudes());
        assert!(balance.branches().is_empty());
    }

    #[test]
    fn reports_only_lower_faces_in_increasing_power_order() {
        let terms = [
            monomial(1, &[4]),
            monomial(1, &[0, 3]),
            monomial(1, &[0, 0, 0]),
        ];
        let balances = analyze_kruskal_poles(&terms, 0).unwrap();
        let powers: Vec<_> = balances
            .iter()
            .map(|balance| balance.power().clone())
            .collect();
        assert_eq!(powers, [rational(-3), rational(-1)]);
    }

    #[test]
    fn collinear_balance_keeps_both_terms_of_the_interior_weight() {
        // At p = -2, u u_xx and u_x² both contribute to the a² coefficient.
        let terms = [
            monomial(1, &[4]),
            monomial(1, &[0, 2]),
            monomial(1, &[1, 1]),
            monomial(1, &[0, 0, 0]),
        ];
        let balances = analyze_kruskal_poles(&terms, 0).unwrap();
        assert_eq!(balances.len(), 1);
        let balance = &balances[0];
        assert_eq!(balance.power(), &rational(-2));
        assert_eq!(balance.dominant_exponent(), &rational(-6));
        let a = Expr::symbol("a");
        assert_polynomial(balance.leading_polynomial(), &a * (120 + 10 * &a + &a * &a));
    }

    #[test]
    fn a_multiple_leading_root_can_have_an_indeterminate_resonance_spectrum() {
        // u_t + (u_xx + u^2)^2 = 0. Its spatial linearization vanishes on the leading branch.
        let terms = [
            monomial(1, &[2, 2]),
            monomial(2, &[0, 0, 2]),
            monomial(1, &[0, 0, 0, 0]),
        ];
        let balances = analyze_kruskal_poles(&terms, 8).expect("exact analysis");
        let [balance] = balances.as_slice() else {
            panic!("expected one balance")
        };
        assert_eq!(balance.power(), &rational(-2));
        let [branch] = balance.branches() else {
            panic!("expected one branch")
        };
        assert_eq!(branch.amplitude(), &rational(-6));
        assert!(branch.resonance_polynomial().is_zero());
        assert!(branch.rational_resonances().is_empty());
        assert_eq!(
            branch.compatibility(),
            &LaurentCompatibility::NotChecked(RecurrenceExclusion::NonprincipalSpectrum)
        );
    }

    #[test]
    fn rejects_out_of_scope_coefficients_and_spatial_order() {
        assert!(matches!(
            DifferentialMonomial::new(&Expr::symbol("c"), &[3]),
            Err(PainleveError::NonrationalCoefficient)
        ));
        assert!(matches!(
            analyze_kruskal_poles(&[monomial(1, &[0, 1])], 8),
            Err(PainleveError::SpatialOrderTooLow)
        ));
    }

    fn monomial(coefficient: i64, orders: &[u32]) -> DifferentialMonomial {
        DifferentialMonomial::new(&integer(coefficient), orders).expect("integer term")
    }

    fn rational(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn assert_polynomial(actual: &Polynomial, expected: Expr) {
        assert_eq!(actual, &polynomial(&expected));
    }

    fn polynomial(expression: &Expr) -> Polynomial {
        Polynomial::from_expr(expression).expect("exact polynomial")
    }
}
