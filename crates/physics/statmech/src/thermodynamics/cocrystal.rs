//! Binary SLE with a stoichiometric line compound and two pure solids.

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::ball::{self, RealBall};
use symrs::math::{
    DifferentiationError, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
};
use symrs::{DomainCondition, Expr, ExprError, Symbol, differentiate};
use thiserror::Error;

use super::solid_liquid::{
    FusionProperties, SolidLiquidError, certify_liquid_stability, evaluate_on,
    ideal_curvature_bounds, liquid_log_activities,
};

/// Cocrystal `A_m B_n` with `ln Ksp(T) = intercept − (ΔH_diss/R)/T`.
#[derive(Clone, Debug)]
pub struct CocrystalProperties {
    stoichiometry: [u32; 2],
    log_k_intercept: Expr,
    dissolution_enthalpy_over_r: BigRational,
}

impl CocrystalProperties {
    pub fn new(
        stoichiometry: [u32; 2],
        log_k_intercept: Expr,
        dissolution_enthalpy_over_r: BigRational,
    ) -> Result<Self, CocrystalError> {
        if stoichiometry.contains(&0)
            || !dissolution_enthalpy_over_r.is_positive()
            || log_k_intercept.free_symbols_iter().next().is_some()
        {
            return Err(CocrystalError::InvalidProperties);
        }
        Ok(Self {
            stoichiometry,
            log_k_intercept,
            dissolution_enthalpy_over_r,
        })
    }

    #[must_use]
    pub const fn stoichiometry(&self) -> [u32; 2] {
        self.stoichiometry
    }

    #[must_use]
    pub const fn log_k_intercept(&self) -> &Expr {
        &self.log_k_intercept
    }

    #[must_use]
    pub const fn dissolution_enthalpy_over_r(&self) -> &BigRational {
        &self.dissolution_enthalpy_over_r
    }

    fn stoichiometric_fraction(&self) -> BigRational {
        let [m, n] = self.stoichiometry.map(u64::from);
        BigRational::new(m.into(), (m + n).into())
    }

    fn log_activity_product(&self, log_activities: &[Expr; 2]) -> Expr {
        let [m, n] = self.stoichiometry.map(Expr::integer);
        m * &log_activities[0] + n * &log_activities[1]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinaryEndmember {
    First,
    Second,
}

#[derive(Debug, Error)]
pub enum CocrystalError {
    #[error("both stoichiometric counts and ΔH_diss/R must be positive, and the intercept closed")]
    InvalidProperties,
    #[error("temperature must be positive and independent of the composition")]
    InvalidTemperature,
    #[error("the isolator must lie strictly between the cocrystal and endmember compositions")]
    InvalidIsolator,
    #[error(
        "could not certify positive eutectic temperature below the coexisting endmember’s melting point"
    )]
    UncertifiedTemperature,
    #[error("could not certify undersaturation of the other pure solid")]
    CompetingSolid,
    #[error(transparent)]
    Liquid(#[from] SolidLiquidError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Ball(#[from] ball::Error),
}

#[derive(Clone, Debug)]
pub struct CocrystalEutecticCertificate {
    endmember: BinaryEndmember,
    mole_fraction: RealBall,
    temperature: RealBall,
    other_solid_residual: RealBall,
    endpoint_residuals: [RealBall; 2],
    oriented_derivative: RealBall,
    liquid_curvature_lower_bound: BigRational,
}

impl CocrystalEutecticCertificate {
    #[must_use]
    pub const fn endmember(&self) -> BinaryEndmember {
        self.endmember
    }

    #[must_use]
    pub const fn mole_fraction(&self) -> &RealBall {
        &self.mole_fraction
    }

    #[must_use]
    pub const fn temperature(&self) -> &RealBall {
        &self.temperature
    }

    /// Strictly negative saturation residual for the noncoexisting pure solid.
    #[must_use]
    pub const fn other_solid_residual(&self) -> &RealBall {
        &self.other_solid_residual
    }

    /// Endpoint enclosures for the residual oriented to increase with composition.
    #[must_use]
    pub const fn endpoint_residuals(&self) -> &[RealBall; 2] {
        &self.endpoint_residuals
    }

    #[must_use]
    pub const fn oriented_derivative(&self) -> &RealBall {
        &self.oriented_derivative
    }

    #[must_use]
    pub const fn liquid_curvature_lower_bound(&self) -> &BigRational {
        &self.liquid_curvature_lower_bound
    }
}

/// Exact `m ln(a₁) + n ln(a₂) − ln Ksp(T)`. Zero denotes saturation; a
/// positive value denotes supersaturation relative to the modeled cocrystal.
pub fn cocrystal_saturation_residual(
    cocrystal: &CocrystalProperties,
    composition: &Symbol,
    temperature: &Expr,
    excess: &Expr,
) -> Result<Expr, CocrystalError> {
    if temperature.contains_symbol(composition)
        || temperature.as_rational().is_some_and(|t| !t.is_positive())
    {
        return Err(CocrystalError::InvalidTemperature);
    }
    let slope = differentiate(excess, composition)?;
    let x = Expr::from(composition);
    let ln_a = liquid_log_activities(&x, excess, &slope);
    let theta = Expr::from_rational(cocrystal.dissolution_enthalpy_over_r.clone())?;
    let residual = (cocrystal.log_activity_product(&ln_a) - &cocrystal.log_k_intercept
        + theta.div(temperature)?)
    .with_domain_condition(DomainCondition::predicate(
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        [x],
    ));
    Ok(if temperature.as_rational().is_some() {
        residual
    } else {
        residual.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [temperature.clone()],
        ))
    })
}

/// Certifies the cocrystal–pure solid eutectic on the selected stoichiometric side.
/// The excess model must be temperature-independent in dimensionless units. The
/// liquid is globally strictly convex, and the remaining endmember solid must be
/// strictly undersaturated. Other compounds and solid solutions are not modeled.
pub fn certify_cocrystal_eutectic(
    fusion: &[FusionProperties; 2],
    cocrystal: &CocrystalProperties,
    endmember: BinaryEndmember,
    composition: &Symbol,
    excess: &Expr,
    isolator: &RealBall,
) -> Result<CocrystalEutecticCertificate, CocrystalError> {
    let (lo, hi) = (isolator.lower(), isolator.upper());
    let xc = cocrystal.stoichiometric_fraction();
    let (i, orientation) = match endmember {
        BinaryEndmember::First if lo > xc => (0, -1),
        BinaryEndmember::Second if hi < xc => (1, 1),
        _ => return Err(CocrystalError::InvalidIsolator),
    };
    if lo >= hi || !lo.is_positive() || hi >= BigRational::one() {
        return Err(CocrystalError::InvalidIsolator);
    }
    let precision = isolator.precision();
    let evaluate = |expr: &Expr, region: &RealBall| evaluate_on(expr, composition, region);
    let slope = differentiate(excess, composition)?;
    let second = differentiate(&slope, composition)?;
    let ln_a = liquid_log_activities(&Expr::from(composition), excess, &slope);
    let theta = fusion[i].fusion_enthalpy_over_r();
    let inverse_t = Expr::from_rational(fusion[i].melting_temperature().recip())?
        - &ln_a[i] * Expr::from_rational(theta.recip())?;
    let theta_c = &cocrystal.dissolution_enthalpy_over_r;
    let residual = orientation
        * (cocrystal.log_activity_product(&ln_a) - &cocrystal.log_k_intercept
            + Expr::from_rational(theta_c.clone())? * &inverse_t);
    let derivative_factor =
        oriented_derivative_factor(cocrystal, endmember, theta_c / theta, isolator)?;
    let curvature = ideal_curvature_bounds(isolator)?.add(&evaluate(&second, isolator)?);
    let oriented_derivative = derivative_factor.mul(&curvature);
    let (mole_fraction, endpoint_residuals) =
        ball::subdivision::increasing_crossing(isolator, &oriented_derivative, |region| {
            evaluate(&residual, region)
        })
        .map_err(SolidLiquidError::from)?
        .ok_or(SolidLiquidError::UncertifiedCrossing)?;
    let inverse_t = evaluate(&inverse_t, &mole_fraction)?;
    if !inverse_t.is_strictly_positive() {
        return Err(CocrystalError::UncertifiedTemperature);
    }
    let temperature = inverse_t.recip()?;
    if !temperature.is_strictly_positive()
        || temperature.upper() >= *fusion[i].melting_temperature()
    {
        return Err(CocrystalError::UncertifiedTemperature);
    }
    let other = &fusion[1 - i];
    let theta_other = other.fusion_enthalpy_over_r();
    let point = |x: &BigRational| RealBall::from_rational(x, precision);
    let other_solid_residual = evaluate(&ln_a[1 - i], &mole_fraction)?
        .add(&point(theta_other).mul(&inverse_t))
        .sub(&point(&(theta_other / other.melting_temperature())));
    if !other_solid_residual.is_strictly_negative() {
        return Err(CocrystalError::CompetingSolid);
    }
    let liquid_curvature_lower_bound =
        certify_liquid_stability(composition, excess, &slope, &second, precision)?;
    Ok(CocrystalEutecticCertificate {
        endmember,
        mole_fraction,
        temperature,
        other_solid_residual,
        endpoint_residuals,
        oriented_derivative,
        liquid_curvature_lower_bound,
    })
}

fn oriented_derivative_factor(
    cocrystal: &CocrystalProperties,
    endmember: BinaryEndmember,
    ratio: BigRational,
    isolator: &RealBall,
) -> ball::Result<RealBall> {
    let [m, n] = cocrystal
        .stoichiometry
        .map(|n| BigRational::from_integer(n.into()));
    let factor = |x: BigRational| {
        let complement = BigRational::one() - &x;
        let stoichiometry = &m * &complement - &n * &x;
        match endmember {
            BinaryEndmember::First => &ratio * complement - stoichiometry,
            BinaryEndmember::Second => stoichiometry + &ratio * x,
        }
    };
    let (at_lo, at_hi) = (factor(isolator.lower()), factor(isolator.upper()));
    RealBall::from_bounds(
        at_lo.clone().min(at_hi.clone()),
        at_lo.max(at_hi),
        isolator.precision(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::ln;
    use symrs::math::high_precision::BinaryPrecision;

    #[test]
    fn regular_solution_cocrystal_has_two_certified_eutectic_sides() {
        let component = FusionProperties::new(q(400, 1), q(1200, 1)).unwrap();
        let f = [component.clone(), component];
        let c = CocrystalProperties::new(
            [1, 1],
            3 + ln(Expr::rational(1, 4).unwrap()) + Expr::rational(9, 16).unwrap(),
            q(1200, 1),
        )
        .unwrap();
        let variable = Symbol::new("x");
        let x = Expr::from(&variable);
        let excess = &x * (1 - &x);
        let precision = BinaryPrecision::new(80).unwrap();
        for (endmember, n) in [(BinaryEndmember::First, 3), (BinaryEndmember::Second, 1)] {
            let bracket =
                RealBall::from_bounds(q(10 * n - 1, 40), q(10 * n + 1, 40), precision).unwrap();
            let cert = certify_cocrystal_eutectic(&f, &c, endmember, &variable, &excess, &bracket)
                .unwrap();
            assert!(cert.mole_fraction().contains(&q(n, 4)));
            assert!(cert.endpoint_residuals()[0].is_strictly_negative());
            assert!(cert.endpoint_residuals()[1].is_strictly_positive());
            assert!(cert.oriented_derivative().is_strictly_positive());
            assert!(cert.other_solid_residual().is_strictly_negative());
            assert!(cert.liquid_curvature_lower_bound().is_positive());
        }
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
