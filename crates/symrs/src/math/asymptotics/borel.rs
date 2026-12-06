//! Exact formal Borel coefficients, Padé approximants, and directional Laplace integrals.

use std::{cmp::Ordering, collections::BTreeMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{
    GaussianRational, PolynomialConversionError, RationalFunction, UniPolynomial,
    square_free_factorization,
};
use symrs_core::Symbol;

use crate::math::approximation::pade::{PadeError, pade_from_rationals};
use crate::math::{RealAlgebraic, RootOf, real_roots};

use super::{AsymptoticsError, Result, check_order};

const MAX_ORDER: usize = 64;
const MAX_SECTORS: usize = 32;

/// Maps a nonempty coefficient prefix `a[n]` to `a[n] / n!`, preserving its length.
/// This is the formal transform for which the Laplace kernel is `exp(-t/x) / x`.
/// A finite prefix does not certify Gevrey growth or analytic continuation.
///
/// # Errors
/// Rejects invalid rational coefficients and prefixes exceeding degree 64.
pub fn borel_transform(coefficients: &[BigRational]) -> Result<Vec<BigRational>> {
    check_order(prefix_order(coefficients)?, MAX_ORDER)?;
    let mut factorial = BigInt::one();
    coefficients
        .iter()
        .enumerate()
        .map(|(n, coefficient)| {
            if n > 0 {
                factorial *= n;
            }
            Ok(canonical_rational(coefficient)? / &factorial)
        })
        .collect()
}

/// Returns the reduced `[m/n]` Padé approximant at zero, using degrees at most `m` and `n`.
/// Only coefficients through `m + n` are used. Matching this prefix alone does not establish
/// that the approximant is the analytic continuation of the input series.
///
/// # Errors
/// Rejects an incomplete or invalid coefficient prefix, order above 64, or a Padé system
/// without a denominator having nonzero constant coefficient.
pub fn pade(
    coefficients: &[BigRational],
    variable: &Symbol,
    m: usize,
    n: usize,
) -> Result<RationalFunction> {
    let order = m.saturating_add(n);
    check_order(order, MAX_ORDER)?;
    if prefix_order(coefficients)? < order {
        return Err(AsymptoticsError::InvalidInput(
            "Padé requires coefficients through degree m+n",
        ));
    }
    let c = coefficients[..=order]
        .iter()
        .map(canonical_rational)
        .collect::<Result<Vec<_>>>()?;
    let approx = pade_from_rationals(&c, m, n).map_err(|error| match error {
        PadeError::NoRegularDenominator => {
            AsymptoticsError::Degenerate("Padé requires a denominator with Q(0) != 0")
        }
        PadeError::InvalidRational { .. } => {
            AsymptoticsError::InvalidInput("rational coefficient must have nonzero denominator")
        }
        _ => AsymptoticsError::Unverified("exact Padé reduction"),
    })?;
    approx
        .to_rational_function(variable)
        .map_err(|_| AsymptoticsError::Unverified("exact Padé reduction"))
}

/// One pole of the reduced Borel transform on the requested open ray `d * s`, `s > 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RayPole {
    /// The exact real algebraic ray parameter `s`, not the complex pole position `d * s`.
    pub parameter: RootOf,
    /// The pole order after cancellation of common factors.
    pub multiplicity: u32,
}

/// Certifies all poles of a reduced univariate rational Borel germ on the given
/// Gaussian-rational ray. An empty result certifies that *this ray* is not a Stokes
/// direction for the rational transform; no assertion is made about other rays.
///
/// # Errors
/// Rejects the zero direction, nonunivariate inputs, a pole at zero, degree above 64,
/// and exhaustion or failure of exact pole isolation.
pub fn poles_on_ray(
    transform: &RationalFunction,
    variable: &Symbol,
    direction: &GaussianRational,
) -> Result<Vec<RayPole>> {
    if direction.is_zero() {
        return Err(AsymptoticsError::InvalidInput(
            "Borel ray direction must be nonzero",
        ));
    }
    let numerator_degree = UniPolynomial::sparse_degree(transform.numerator(), variable)
        .map_err(|_| AsymptoticsError::Unsupported("expected a Borel transform in one variable"))?;
    check_order(numerator_degree.unwrap_or(0), MAX_ORDER)?;
    let denominator = UniPolynomial::from_polynomial(transform.denominator(), variable, MAX_ORDER)
        .map_err(|error| match error {
            PolynomialConversionError::DegreeLimit { degree, maximum } => {
                AsymptoticsError::OrderTooLarge {
                    order: degree,
                    maximum,
                }
            }
            PolynomialConversionError::VariableMismatch(_) => {
                AsymptoticsError::Unsupported("expected a Borel transform in one variable")
            }
        })?;
    if denominator.coefficient(0).is_zero() {
        return Err(AsymptoticsError::Degenerate(
            "Borel transform has a pole at the origin",
        ));
    }
    let ray_denominator = ray_denominator(&denominator, direction).to_polynomial(variable);
    let factors = square_free_factorization(&ray_denominator, variable)
        .map_err(|_| AsymptoticsError::Unverified("square-free Borel pole factors"))?;
    let zero =
        RealAlgebraic::from_rational(BigRational::zero()).expect("zero has an exact certificate");
    let mut poles = Vec::new();
    for factor in factors.factors {
        let roots = real_roots(&factor.factor).map_err(|_| {
            AsymptoticsError::Unverified("complete Borel pole isolation on the ray")
        })?;
        for parameter in roots {
            if parameter
                .compare(&zero)
                .map_err(|_| AsymptoticsError::Unverified("Borel pole position on the ray"))?
                == Ordering::Greater
            {
                poles.push(RayPole {
                    parameter: parameter.to_root_of(),
                    multiplicity: factor.multiplicity,
                });
            }
        }
    }
    Ok(poles)
}

/// The integration contour relative to the ray through the chosen direction `d`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaplaceSide {
    /// The straight ray itself, accepted only when it has no poles.
    Direct,
    /// The limiting straight ray through `d * exp(i * delta)`, as `delta` decreases to zero.
    Counterclockwise,
    /// The limiting straight ray through `d * exp(-i * delta)`, as `delta` decreases to zero.
    Clockwise,
}

/// The unevaluated integral `1/x * integral_C exp(-t/x) B(t) dt`, oriented from zero to
/// infinity. Its domain is `Re(d/x) > 0`, where `d` is the specified ray direction.
/// Rational growth ensures exponential convergence at infinity, also on nearby rays.
/// If `B` is a Padé approximant, this represents a Padé–Borel sum, not a certificate
/// that the original series is Borel summable or that approximants converge to its sum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BorelLaplace {
    transform: RationalFunction,
    variable: Symbol,
    direction: GaussianRational,
    side: LaplaceSide,
    poles: Vec<RayPole>,
}

impl BorelLaplace {
    /// The rational kernel `B(t)` and its integration variable.
    pub fn kernel(&self) -> (&RationalFunction, &Symbol) {
        (&self.transform, &self.variable)
    }

    /// The ray direction and precise lateral prescription, if any.
    pub fn contour(&self) -> (&GaussianRational, LaplaceSide) {
        (&self.direction, self.side)
    }

    /// Certified poles of `B` on the reference ray (before lateral displacement).
    pub fn poles(&self) -> &[RayPole] {
        &self.poles
    }
}

/// Constructs a certified contour representation for the Laplace integral of a rational germ.
///
/// # Errors
/// Propagates pole isolation failures and rejects a direct contour crossing any pole.
pub fn borel_laplace(
    transform: &RationalFunction,
    variable: &Symbol,
    direction: GaussianRational,
    side: LaplaceSide,
) -> Result<BorelLaplace> {
    let poles = poles_on_ray(transform, variable, &direction)?;
    if side == LaplaceSide::Direct && !poles.is_empty() {
        return Err(AsymptoticsError::Degenerate(
            "Laplace ray hits a Borel pole; select a lateral contour",
        ));
    }
    Ok(BorelLaplace {
        transform: transform.clone(),
        variable: variable.clone(),
        direction,
        side,
        poles,
    })
}

/// A formal Gevrey-1-sector jet: coefficients of `exp(-a/x) x^n` for rational
/// `0 <= a <= max_action`, `0 <= n <= order`. Missing terms inside the window are zero;
/// terms outside it are unknown. This does not certify growth of an infinite completion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GevreyTransseries {
    order: usize,
    max_action: BigRational,
    sectors: BTreeMap<BigRational, UniPolynomial>,
}

impl GevreyTransseries {
    /// Combines sectors with equal actions and projects into the inclusive truncation window.
    ///
    /// # Errors
    /// Rejects negative actions, malformed rationals, order above 64 or more than 32 retained sectors.
    pub fn new(
        order: usize,
        max_action: BigRational,
        sectors: impl IntoIterator<Item = (BigRational, UniPolynomial)>,
    ) -> Result<Self> {
        check_order(order, MAX_ORDER)?;
        let max_action = nonnegative_action(&max_action)?;
        let mut retained = BTreeMap::new();
        for (action, series) in sectors {
            let action = nonnegative_action(&action)?;
            if action <= max_action {
                let coefficients = series
                    .coefficients()
                    .iter()
                    .take(order + 1)
                    .map(canonical_rational)
                    .collect::<Result<Vec<_>>>()?;
                accumulate_sector(
                    &mut retained,
                    action,
                    UniPolynomial::from_coefficients(coefficients),
                );
            }
        }
        check_sector_count(&retained)?;
        Ok(Self {
            order,
            max_action,
            sectors: retained,
        })
    }

    /// Inclusive power order and exponential action cutoff of the retained window.
    pub fn truncation(&self) -> (usize, &BigRational) {
        (self.order, &self.max_action)
    }

    /// Nonzero retained sectors, keyed by exponential action `a` in `exp(-a/x)`.
    pub fn sectors(&self) -> &BTreeMap<BigRational, UniPolynomial> {
        &self.sectors
    }

    /// Adds jets and retains their common truncation window.
    ///
    /// # Errors
    /// Rejects a result with more than 32 retained sectors.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        let order = self.order.min(rhs.order);
        let max_action = self.max_action.clone().min(rhs.max_action.clone());
        let mut sectors = BTreeMap::new();
        for (action, series) in self.sectors.iter().chain(&rhs.sectors) {
            if action <= &max_action {
                accumulate_sector(&mut sectors, action.clone(), truncate_series(series, order));
            }
        }
        check_sector_count(&sectors)?;
        Ok(Self {
            order,
            max_action,
            sectors,
        })
    }

    /// Multiplies jets and retains their common truncation window. Actions add under
    /// multiplication; their nonnegativity prevents omitted sectors from leaking back in.
    ///
    /// # Errors
    /// Rejects a result with more than 32 retained sectors.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let order = self.order.min(rhs.order);
        let max_action = self.max_action.clone().min(rhs.max_action.clone());
        let mut sectors = BTreeMap::new();
        for (a, left) in &self.sectors {
            for (b, right) in &rhs.sectors {
                let action = a + b;
                if action > max_action {
                    break;
                }
                let product = left.mul(right);
                accumulate_sector(&mut sectors, action, truncate_series(&product, order));
            }
        }
        check_sector_count(&sectors)?;
        Ok(Self {
            order,
            max_action,
            sectors,
        })
    }
}

fn prefix_order(coefficients: &[BigRational]) -> Result<usize> {
    coefficients
        .len()
        .checked_sub(1)
        .ok_or(AsymptoticsError::InvalidInput("empty coefficient prefix"))
}

fn canonical_rational(value: &BigRational) -> Result<BigRational> {
    if value.denom().is_zero() {
        return Err(AsymptoticsError::InvalidInput(
            "rational coefficient or action has zero denominator",
        ));
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn ray_denominator(denominator: &UniPolynomial, direction: &GaussianRational) -> UniPolynomial {
    let mut power = GaussianRational::one();
    let (real, imaginary): (Vec<_>, Vec<_>) = denominator
        .coefficients()
        .iter()
        .map(|coefficient| {
            let parts = (
                coefficient * power.real_part(),
                coefficient * power.imaginary_part(),
            );
            power = power.clone() * direction.clone();
            parts
        })
        .unzip();
    // On real s, Q(d*s) vanishes exactly when both parts vanish. The GCD preserves the
    // zero multiplicity, the smaller multiplicity in its real and imaginary parts.
    UniPolynomial::from_coefficients(real).gcd(&UniPolynomial::from_coefficients(imaginary))
}

fn nonnegative_action(value: &BigRational) -> Result<BigRational> {
    let value = canonical_rational(value)?;
    if value.is_negative() {
        return Err(AsymptoticsError::InvalidInput(
            "transseries actions must be nonnegative",
        ));
    }
    Ok(value)
}

fn truncate_series(series: &UniPolynomial, order: usize) -> UniPolynomial {
    UniPolynomial::from_coefficients(series.coefficients().iter().take(order + 1).cloned())
}

fn accumulate_sector(
    sectors: &mut BTreeMap<BigRational, UniPolynomial>,
    action: BigRational,
    series: UniPolynomial,
) {
    let series = match sectors.remove(&action) {
        Some(current) => current.add(&series),
        None => series,
    };
    if !series.is_zero() {
        sectors.insert(action, series);
    }
}

fn check_sector_count(sectors: &BTreeMap<BigRational, UniPolynomial>) -> Result<()> {
    if sectors.len() > MAX_SECTORS {
        return Err(AsymptoticsError::Unsupported(
            "transseries exceeds the 32-sector limit",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn polynomial(values: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(values.iter().copied().map(q))
    }

    #[test]
    fn euler_series_detects_stokes_pole_and_distinguishes_laterals() {
        let t = Symbol::new("t");
        let series = [1, 1, 2, 6, 24].map(q);
        let borel = borel_transform(&series).unwrap();
        assert_eq!(borel, vec![q(1); series.len()]);
        let transform = pade(&borel, &t, 2, 2).unwrap();
        assert_eq!(
            transform,
            polynomial(&[1])
                .to_rational_function(&polynomial(&[1, -1]), &t)
                .unwrap()
        );
        let d = GaussianRational::one();
        let pole = poles_on_ray(&transform, &t, &d).unwrap().pop().unwrap();
        assert!(pole.parameter.isolating_interval().contains(&q(1)));
        assert_eq!(
            pole.parameter.polynomial(),
            &polynomial(&[-1, 1]).to_polynomial(&t)
        );
        assert_eq!(pole.multiplicity, 1);
        assert!(matches!(
            borel_laplace(&transform, &t, d.clone(), LaplaceSide::Direct),
            Err(AsymptoticsError::Degenerate(_))
        ));
        let upper =
            borel_laplace(&transform, &t, d.clone(), LaplaceSide::Counterclockwise).unwrap();
        let lower = borel_laplace(&transform, &t, d, LaplaceSide::Clockwise).unwrap();
        assert_eq!(upper.poles(), &[pole]);
        assert_ne!(upper.contour(), lower.contour());
        let opposite = GaussianRational::from_integer(-1);
        let direct = borel_laplace(&transform, &t, opposite, LaplaceSide::Direct).unwrap();
        assert!(direct.poles().is_empty());
    }

    #[test]
    fn pade_rejects_a_system_without_a_regular_denominator() {
        assert!(matches!(
            pade(&[q(0), q(1)], &Symbol::new("t"), 0, 1),
            Err(AsymptoticsError::Degenerate(_))
        ));
    }

    #[test]
    fn ray_isolation_cancels_holes_and_keeps_algebraic_pole_order() {
        let t = Symbol::new("t");
        let removable = polynomial(&[-1, 1]);
        let base = polynomial(&[2, 0, 1]);
        let transform = removable
            .to_rational_function(&removable.mul(&base).mul(&base), &t)
            .unwrap();
        assert!(
            poles_on_ray(&transform, &t, &GaussianRational::one())
                .unwrap()
                .is_empty()
        );
        let poles = poles_on_ray(&transform, &t, &GaussianRational::imaginary_unit()).unwrap();
        assert_eq!(poles.len(), 1);
        assert_eq!(poles[0].multiplicity, 2);
        let root = &poles[0].parameter;
        assert_eq!(
            root.polynomial(),
            &polynomial(&[-2, 0, 1]).to_polynomial(&t)
        );
    }

    #[test]
    fn transseries_arithmetic_intersects_precisions_and_cancels_sectors() {
        let a = GevreyTransseries::new(
            2,
            q(3),
            [
                (q(0), polynomial(&[1, 2, 3])),
                (q(1), polynomial(&[2])),
                (q(3), polynomial(&[9])),
            ],
        )
        .unwrap();
        let b = GevreyTransseries::new(
            1,
            q(1),
            [(q(0), polynomial(&[3, 4])), (q(1), polynomial(&[-2]))],
        )
        .unwrap();
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.truncation(), (1, &q(1)));
        assert_eq!(
            sum.sectors(),
            &BTreeMap::from([(q(0), polynomial(&[4, 6]))])
        );
        let product = a.mul(&b).unwrap();
        assert_eq!(product.truncation(), (1, &q(1)));
        assert_eq!(
            product.sectors(),
            &BTreeMap::from([(q(0), polynomial(&[3, 10])), (q(1), polynomial(&[4, 4]))])
        );
    }
}
