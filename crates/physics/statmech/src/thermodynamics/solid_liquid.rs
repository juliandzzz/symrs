//! Binary solid–liquid equilibrium with two immiscible pure solids.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::ball::{self, BallEvalLimits, RealBall, evaluate_expr, interval_newton_step};
use symrs::high_precision::BinaryPrecision;
use symrs::{
    DifferentiationError, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    differentiate, ln,
};
use symrs_core::{DomainCondition, Expr, ExprError, Symbol};
use thiserror::Error;

/// Pure-component fusion data at the pressure of interest. Both values are in kelvin.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FusionProperties {
    melting_temperature: BigRational,
    fusion_enthalpy_over_r: BigRational,
}

impl FusionProperties {
    /// Creates fusion data from `T_m` and `ΔH_fus/R` (constant over the range of interest).
    ///
    /// # Errors
    /// Both values must be finite, strictly positive rationals.
    pub fn new(
        melting_temperature: BigRational,
        fusion_enthalpy_over_r: BigRational,
    ) -> Result<Self, SolidLiquidError> {
        fn positive(value: BigRational) -> Result<BigRational, SolidLiquidError> {
            if value.denom().is_zero() || !value.is_positive() {
                return Err(SolidLiquidError::InvalidFusionProperties);
            }
            Ok(value.reduced())
        }

        Ok(Self {
            melting_temperature: positive(melting_temperature)?,
            fusion_enthalpy_over_r: positive(fusion_enthalpy_over_r)?,
        })
    }

    pub fn melting_temperature(&self) -> &BigRational {
        &self.melting_temperature
    }

    pub fn fusion_enthalpy_over_r(&self) -> &BigRational {
        &self.fusion_enthalpy_over_r
    }
}

/// Exact liquid activities and pure-solid saturation equations, in component order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SolidLiquidEquilibrium {
    /// `ln(x_i γ_i)` for `x_1 = x`, `x_2 = 1 − x`.
    pub log_activities: [Expr; 2],
    /// `ln(x_i γ_i) + (ΔH_fus,i/R)(1/T − 1/T_m,i)`; zero for each solid present.
    pub residuals: [Expr; 2],
}

/// Outward enclosures and strict sign witnesses for a stable binary eutectic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EutecticCertificate {
    isolator: RealBall,
    mole_fraction: RealBall,
    temperature: RealBall,
    endpoint_residuals: [RealBall; 2],
    residual_derivative: RealBall,
    liquid_curvature_lower_bound: BigRational,
}

impl EutecticCertificate {
    /// Original closed interval used to verify the strict endpoint sign change.
    pub fn isolator(&self) -> &RealBall {
        &self.isolator
    }

    /// Enclosure of component 1’s eutectic liquid mole fraction.
    pub fn mole_fraction(&self) -> &RealBall {
        &self.mole_fraction
    }

    /// Enclosure of the eutectic temperature, in kelvin.
    pub fn temperature(&self) -> &RealBall {
        &self.temperature
    }

    /// Enclosures of `F = U_2 − U_1` at the two isolator endpoints, respectively
    /// strictly negative and strictly positive; `U_i = 1/T_m,i − ln(x_i γ_i)/(ΔH_fus,i/R)`.
    pub fn endpoint_residuals(&self) -> &[RealBall; 2] {
        &self.endpoint_residuals
    }

    /// Strictly positive enclosure of `dF/dx` on the entire original isolator.
    pub fn residual_derivative(&self) -> &RealBall {
        &self.residual_derivative
    }

    /// Strictly positive lower bound on `(G_mix/RT)″` throughout `0 < x < 1`.
    pub fn liquid_curvature_lower_bound(&self) -> &BigRational {
        &self.liquid_curvature_lower_bound
    }
}

/// Invalid model data or an inconclusive solid–liquid proof.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SolidLiquidError {
    #[error("melting temperature and fusion enthalpy divided by R must be positive rationals")]
    InvalidFusionProperties,
    #[error("absolute temperature must be positive and independent of the composition")]
    InvalidTemperature,
    #[error("the isolator must have distinct endpoints strictly between zero and one")]
    InvalidIsolator,
    #[error("unbound excess Gibbs parameter: {0}")]
    UnboundParameter(Symbol),
    #[error("could not establish zero excess Gibbs energy at both pure liquid endpoints")]
    UncertifiedStandardState,
    #[error("could not prove strict liquid convexity throughout the composition simplex")]
    UncertifiedLiquidStability,
    #[error("could not prove a strictly increasing saturation crossing on the isolator")]
    UncertifiedCrossing,
    #[error("could not enclose the temperature strictly between zero and both melting points")]
    UncertifiedTemperature,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Interval(#[from] ball::Error),
}

/// Builds exact Schröder–van Laar equations with constant fusion enthalpies,
/// no heat-capacity correction, and no solid solution.
///
/// Supply `G^E/(RT)`, not an energy. Its temperature and other parameters are
/// held fixed in the composition derivative. The equations apply to a real
/// liquid with pure-liquid standard states, `0 < x < 1` and `T > 0`, and do not
/// on their own establish phase stability.
///
/// # Errors
/// Rejects a composition-dependent or known nonpositive rational temperature,
/// or a model that cannot be differentiated symbolically.
pub fn binary_solid_liquid_equilibrium(
    fusion: &[FusionProperties; 2],
    composition: &Symbol,
    temperature: &Expr,
    excess_gibbs_over_rt: &Expr,
) -> Result<SolidLiquidEquilibrium, SolidLiquidError> {
    let exact_temperature = temperature.as_rational();
    if temperature.contains_symbol(composition)
        || exact_temperature.is_some_and(|t| !t.is_positive())
    {
        return Err(SolidLiquidError::InvalidTemperature);
    }
    let x = Expr::from(composition);
    let composition_guard =
        DomainCondition::predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [x.clone()]);
    let slope = differentiate(excess_gibbs_over_rt, composition)?;
    let log_activities = liquid_log_activities(&x, excess_gibbs_over_rt, &slope)
        .map(|activity| activity.with_domain_condition(composition_guard.clone()));
    let inverse_temperatures = saturation_inverse_temperatures(fusion, &log_activities);
    let mut inverse_temperature = Expr::pow(temperature.clone(), -1)?;
    if exact_temperature.is_none() {
        inverse_temperature = inverse_temperature.with_domain_condition(
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [temperature.clone()]),
        );
    }
    let residuals = std::array::from_fn(|i| {
        Expr::from(fusion[i].fusion_enthalpy_over_r.clone())
            * (&inverse_temperature - &inverse_temperatures[i])
    });
    Ok(SolidLiquidEquilibrium {
        log_activities,
        residuals,
    })
}

/// Certifies the unique eutectic for a temperature-independent `f(x) = G^E/(RT)`.
///
/// The supplied isolator sets the precision. Strict endpoint signs and an
/// outward positive derivative bound for `F = U₂ − U₁`, the difference of
/// inverse saturation temperatures, certify a unique root; interval Newton
/// narrows it. The resulting temperature lies below both melting points.
///
/// Strict global liquid convexity makes the common tangent supporting and
/// gives global uniqueness with `F′ = ((1−x)R/ΔH₁ + xR/ΔH₂)(G_mix/RT)″`.
/// The model has two pure solids and no other solid phases. `f` must be C²
/// and vanish at both pure endpoints. Ideal, Margules and NRTL with fixed
/// dimensionless parameters are supported; a fixed energy divided by `RT`
/// is temperature-dependent. Inconclusive interval bounds return an error.
pub fn certify_binary_eutectic(
    fusion: &[FusionProperties; 2],
    composition: &Symbol,
    excess_gibbs_over_rt: &Expr,
    isolator: &RealBall,
) -> Result<EutecticCertificate, SolidLiquidError> {
    let (lo, hi) = (isolator.lower(), isolator.upper());
    if !lo.is_positive() || hi >= BigRational::one() || lo >= hi {
        return Err(SolidLiquidError::InvalidIsolator);
    }
    if let Some(symbol) = excess_gibbs_over_rt
        .free_symbols_iter()
        .find(|&s| s != composition)
    {
        return Err(SolidLiquidError::UnboundParameter(symbol.clone()));
    }

    let precision = isolator.precision();
    let point = |x: &BigRational| RealBall::from_rational(x, precision);
    let evaluate = |expr: &Expr, region: &RealBall| evaluate_on(expr, composition, region);
    let slope = differentiate(excess_gibbs_over_rt, composition)?;
    let second = differentiate(&slope, composition)?;
    let activities = liquid_log_activities(&Expr::from(composition), excess_gibbs_over_rt, &slope);
    let [u1, u2] = saturation_inverse_temperatures(fusion, &activities);
    let residual = &u2 - &u1;
    let curvature = ideal_curvature_bounds(isolator)?.add(&evaluate(&second, isolator)?);
    let w1 = point(&fusion[0].fusion_enthalpy_over_r.recip());
    let w2 = point(&fusion[1].fusion_enthalpy_over_r.recip());
    let residual_derivative = w1
        .mul(&RealBall::one(precision).sub(isolator))
        .add(&w2.mul(isolator))
        .mul(&curvature);
    let (mole_fraction, endpoint_residuals) =
        certify_increasing_crossing(isolator, &residual_derivative, |x| evaluate(&residual, x))?;
    let inverse_temperature = evaluate(&u1, &mole_fraction)?
        .intersect(&evaluate(&u2, &mole_fraction)?)
        .ok_or(SolidLiquidError::UncertifiedTemperature)?;
    if !inverse_temperature.is_strictly_positive() {
        return Err(SolidLiquidError::UncertifiedTemperature);
    }
    let temperature = inverse_temperature.recip()?;
    let min_melting = fusion[0]
        .melting_temperature()
        .min(fusion[1].melting_temperature());
    if !temperature.is_strictly_positive() || &temperature.upper() >= min_melting {
        return Err(SolidLiquidError::UncertifiedTemperature);
    }

    let liquid_curvature_lower_bound = certify_liquid_stability(
        composition,
        excess_gibbs_over_rt,
        &slope,
        &second,
        precision,
    )?;
    Ok(EutecticCertificate {
        isolator: isolator.clone(),
        mole_fraction,
        temperature,
        endpoint_residuals,
        residual_derivative,
        liquid_curvature_lower_bound,
    })
}

pub(super) fn liquid_log_activities(x: &Expr, f: &Expr, slope: &Expr) -> [Expr; 2] {
    let y = 1 - x;
    [ln(x) + f + &y * slope, ln(y) + f - x * slope]
}

fn saturation_inverse_temperatures(fusion: &[FusionProperties; 2], ln_a: &[Expr; 2]) -> [Expr; 2] {
    std::array::from_fn(|i| {
        Expr::from(fusion[i].melting_temperature.recip())
            - Expr::from(fusion[i].fusion_enthalpy_over_r.recip()) * &ln_a[i]
    })
}

pub(super) fn evaluate_on(
    expr: &Expr,
    composition: &Symbol,
    region: &RealBall,
) -> ball::Result<RealBall> {
    evaluate_expr(
        expr,
        region.precision(),
        &BTreeMap::from([(composition.clone(), region.clone())]),
        BallEvalLimits::default(),
    )
}

/// `value` and `derivative` enclose the same continuously differentiable function on the isolator.
pub(super) fn certify_increasing_crossing(
    isolator: &RealBall,
    derivative: &RealBall,
    value: impl Fn(&RealBall) -> ball::Result<RealBall>,
) -> Result<(RealBall, [RealBall; 2]), SolidLiquidError> {
    if !derivative.is_strictly_positive() {
        return Err(SolidLiquidError::UncertifiedCrossing);
    }
    let point = |x: &BigRational| RealBall::from_rational(x, isolator.precision());
    let endpoints = [
        value(&point(&isolator.lower()))?,
        value(&point(&isolator.upper()))?,
    ];
    if !endpoints[0].is_strictly_negative() || !endpoints[1].is_strictly_positive() {
        return Err(SolidLiquidError::UncertifiedCrossing);
    }
    let center_value = value(&point(isolator.midpoint()))?;
    let root = interval_newton_step(isolator, &center_value, derivative)?
        .intersect(isolator)
        .ok_or(SolidLiquidError::UncertifiedCrossing)?;
    Ok((root, endpoints))
}

/// Bounds the ideal mixing curvature on an interval strictly inside `(0, 1)`.
pub(super) fn ideal_curvature_bounds(region: &RealBall) -> ball::Result<RealBall> {
    let (lo, hi) = (region.lower(), region.upper());
    RealBall::from_bounds(
        ideal_curvature_lower(&lo, &hi),
        ideal_curvature(&lo).max(ideal_curvature(&hi)),
        region.precision(),
    )
}

fn ideal_curvature(x: &BigRational) -> BigRational {
    (x * (BigRational::one() - x)).recip()
}

fn ideal_curvature_lower(lo: &BigRational, hi: &BigRational) -> BigRational {
    let half = BigRational::new(1.into(), 2.into());
    ideal_curvature((&half).clamp(lo, hi))
}

pub(super) fn certify_liquid_stability(
    composition: &Symbol,
    f: &Expr,
    slope: &Expr,
    second: &Expr,
    precision: BinaryPrecision,
) -> Result<BigRational, SolidLiquidError> {
    let zero = BigRational::zero();
    let one = BigRational::one();
    for endpoint in [&zero, &one] {
        let value = evaluate_on(
            f,
            composition,
            &RealBall::from_rational(endpoint, precision),
        )?;
        if !value.midpoint().is_zero() || !value.radius().is_zero() {
            return Err(SolidLiquidError::UncertifiedStandardState);
        }
    }

    const MAX_DEPTH: u32 = 8;
    let mut pending = vec![(RealBall::from_bounds(zero, one, precision)?, 0)];
    let mut lower_bound: Option<BigRational> = None;
    while let Some((region, depth)) = pending.pop() {
        let evaluate = |expr: &Expr| evaluate_on(expr, composition, &region);
        let (lo, hi) = (region.lower(), region.upper());
        match evaluate(f)
            .and_then(|_| evaluate(slope))
            .and_then(|_| evaluate(second))
        {
            Ok(value) => {
                let bound = ideal_curvature_lower(&lo, &hi) + value.lower();
                if bound.is_positive() {
                    lower_bound = Some(match lower_bound {
                        Some(previous) => previous.min(bound),
                        None => bound,
                    });
                    continue;
                }
            }
            Err(ball::Error::Domain(_)) => {} // Subdivision may separate a denominator from zero.
            Err(error) => return Err(error.into()),
        }
        if depth == MAX_DEPTH {
            return Err(SolidLiquidError::UncertifiedLiquidStability);
        }
        let mid = region.midpoint();
        pending.push((
            RealBall::from_bounds(mid.clone(), hi, precision)?,
            depth + 1,
        ));
        pending.push((
            RealBall::from_bounds(lo, mid.clone(), precision)?,
            depth + 1,
        ));
    }
    Ok(lower_bound.expect("successful subdivision covers the simplex with at least one piece"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::{ball::enclose_expr, exp};

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn fusion(melting: i64, latent: i64) -> FusionProperties {
        FusionProperties::new(q(melting, 1), q(latent, 1)).unwrap()
    }

    fn bracket(lo: i64, hi: i64, denominator: i64) -> RealBall {
        let precision = BinaryPrecision::new(96).unwrap();
        RealBall::from_bounds(q(lo, denominator), q(hi, denominator), precision).unwrap()
    }

    #[test]
    fn exact_saturation_equations_use_the_activity_and_fusion_terms() {
        let x = Symbol::new("x");
        let composition = Expr::from(&x);
        let props = [fusion(500, 900), fusion(500, 900)];
        let f = &composition * (1 - &composition);
        let temperature = Expr::integer(400);
        let equations = binary_solid_liquid_equilibrium(&props, &x, &temperature, &f).unwrap();
        let half = bracket(1, 1, 2);
        let exact = Expr::from(q(7, 10)) - ln(Expr::integer(2));
        let expected = enclose_expr(&exact, half.precision()).unwrap();
        for residual in equations.residuals {
            let evaluated = evaluate_on(&residual, &x, &half).unwrap();
            assert!(evaluated.overlaps(&expected));
            assert!(evaluated.width() < q(1, 1_000_000));
        }
    }

    #[test]
    fn ideal_and_regular_eutectics_match_the_symmetric_exact_formula() {
        let x = Symbol::new("x");
        let composition = Expr::from(&x);
        let props = [fusion(500, 1200), fusion(500, 1200)];
        let isolator = bracket(49, 51, 100);
        for interaction in [0, 1] {
            let f = interaction * &composition * (1 - &composition);
            let certified = certify_binary_eutectic(&props, &x, &f, &isolator).unwrap();
            let depression = ln(Expr::integer(2)) - Expr::from(q(interaction, 4));
            let inverse = Expr::from(q(1, 500)) + Expr::from(q(1, 1200)) * depression;
            let exact = Expr::pow(inverse, -1).unwrap();
            let expected = enclose_expr(&exact, isolator.precision()).unwrap();
            assert!(certified.mole_fraction().contains(&q(1, 2)));
            assert!(certified.temperature().overlaps(&expected));
            assert!(certified.temperature().width() < q(1, 1_000_000));
            assert_eq!(
                certified.liquid_curvature_lower_bound(),
                &q(4 - 2 * interaction, 1)
            );
        }
    }

    #[test]
    fn asymmetric_margules_and_nrtl_eutectics_are_stable() {
        let x = Symbol::new("x");
        let c = Expr::from(&x);
        let y = 1 - &c;
        let props = [fusion(500, 1100), fusion(530, 1000)];
        let margules = &c * &y * (Expr::from(q(1, 3)) * &y + Expr::from(q(2, 3)) * &c);
        let g21 = exp(Expr::from(q(-1, 6)));
        let g12 = exp(Expr::from(q(-1, 12)));
        let nrtl = &c
            * &y
            * (Expr::from(q(1, 2)) * &g21 * Expr::pow(&c + &y * &g21, -1).unwrap()
                + Expr::from(q(1, 4)) * &g12 * Expr::pow(&y + &c * &g12, -1).unwrap());
        for (f, isolator, temperature_floor) in [
            (margules, bracket(493, 494, 1000), 402),
            (nrtl, bracket(531, 533, 1000), 409),
        ] {
            let cert = certify_binary_eutectic(&props, &x, &f, &isolator).unwrap();
            assert!(isolator.strictly_encloses(cert.mole_fraction()));
            assert!(cert.temperature().lower() > q(temperature_floor, 1));
            assert!(cert.temperature().upper() < q(temperature_floor + 1, 1));
            assert!(cert.endpoint_residuals()[0].is_strictly_negative());
            assert!(cert.endpoint_residuals()[1].is_strictly_positive());
            assert!(cert.residual_derivative().is_strictly_positive());
            assert!(cert.liquid_curvature_lower_bound().is_positive());
        }
    }

    #[test]
    fn refuses_uncertified_or_nonphysical_crossings() {
        let x = Symbol::new("x");
        let c = Expr::from(&x);
        let props = [fusion(500, 1200), fusion(500, 1200)];
        let z = &c * (1 - &c);
        let strong_regular = 3 * &z;
        assert_eq!(
            certify_binary_eutectic(&props, &x, &strong_regular, &bracket(65, 80, 1000)),
            Err(SolidLiquidError::UncertifiedLiquidStability),
        );
        assert_eq!(
            certify_binary_eutectic(&props, &x, &Expr::integer(0), &bracket(1, 2, 10)),
            Err(SolidLiquidError::UncertifiedCrossing),
        );
        let above_melting = 8 * &z - 16 * Expr::pow(z, 2).unwrap();
        assert_eq!(
            certify_binary_eutectic(&props, &x, &above_melting, &bracket(49, 51, 100)),
            Err(SolidLiquidError::UncertifiedTemperature),
        );
        assert_eq!(
            certify_binary_eutectic(&props, &x, &Expr::symbol("T"), &bracket(49, 51, 100)),
            Err(SolidLiquidError::UnboundParameter(Symbol::new("T"))),
        );
    }
}
