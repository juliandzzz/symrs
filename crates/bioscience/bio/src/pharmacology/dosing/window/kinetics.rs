//! Outward enclosures of the analytic steady-state extrema for each route.

use num_traits::Zero;
use symrs_algebra::ball::{Error, RealBall, Result};

use super::{ConcentrationExtrema, DoseParameterBox, DosingRoute};

pub(super) fn extrema(regimen: &DoseParameterBox) -> Result<ConcentrationExtrema> {
    let DoseParameterBox {
        amount,
        volume,
        elimination_rate: k,
        interval: tau,
        route,
    } = regimen;
    if amount.upper().is_zero() {
        return Ok(zero_concentration(volume));
    }
    match route {
        DosingRoute::IvBolus => iv_extrema(amount.div(volume)?, k, tau, None),
        DosingRoute::IvInfusion { duration } => {
            iv_extrema(amount.div(volume)?, k, tau, Some(duration))
        }
        DosingRoute::Oral {
            absorption_rate,
            bioavailability,
        } => {
            if bioavailability.upper().is_zero() {
                return Ok(zero_concentration(volume));
            }
            let scale = amount.mul(bioavailability).div(volume)?;
            oral_extrema(scale, k, tau, absorption_rate)
        }
    }
}

fn iv_extrema(
    scale: RealBall,
    k: &RealBall,
    tau: &RealBall,
    infusion: Option<&RealBall>,
) -> Result<ConcentrationExtrema> {
    let (peak, free_time) = if let Some(duration) = infusion {
        let infused_scale = scale.div(&k.mul(duration))?;
        if duration.radius().is_zero()
            && tau.radius().is_zero()
            && duration.midpoint() == tau.midpoint()
        {
            return Ok(ConcentrationExtrema {
                trough: infused_scale.clone(),
                peak: infused_scale,
            });
        }
        let fraction =
            accumulation_denominator(k, duration)?.div(&accumulation_denominator(k, tau)?)?;
        (infused_scale.mul(&fraction), tau.sub(duration))
    } else {
        (scale.div(&accumulation_denominator(k, tau)?)?, tau.clone())
    };
    let trough = peak.mul(&decay(k, &free_time)?);
    Ok(ConcentrationExtrema { trough, peak })
}

fn oral_extrema(
    scale: RealBall,
    k: &RealBall,
    tau: &RealBall,
    a: &RealBall,
) -> Result<ConcentrationExtrema> {
    let diff = a.sub(k);
    let dk = accumulation_denominator(k, tau)?;
    let (time, trough_factor) = if diff.contains_zero() {
        // Mean-value theorem in rate space avoids dividing by a - k.
        // For equal rates this is the exact continuous extension of both quotients.
        let rate = k.hull(a);
        let remaining = decay(&rate, tau)?;
        let denominator = RealBall::one(rate.precision()).sub(&remaining);
        let carry = remaining.div(&denominator)?;
        let time = rate.recip()?.sub(&tau.mul(&carry));
        let trough_factor = tau.mul(&carry).div(&denominator)?;
        (time, trough_factor)
    } else {
        let da = accumulation_denominator(a, tau)?;
        let time = a.mul(&dk).div(&k.mul(&da))?.ln()?.div(&diff)?;
        let trough_factor = da.recip()?.neg().add(&dk.recip()?).div(&diff)?;
        (time, trough_factor)
    };
    // For E(r,t) = exp(-r*t) / (1 - exp(-r*tau)), r E(r,0) increases in r
    // and r E(r,tau) decreases. Thus the profile rises at 0 and falls at tau.
    // Between them the unique peak solves k E(k,t) = a E(a,t) (or its equal-rate limit).
    let cycle = RealBall::from_bounds(Zero::zero(), tau.upper(), tau.precision())?;
    let time = time.intersect(&cycle).ok_or(Error::NoCertificate)?;
    let peak = scale.mul(&decay(k, &time)?.div(&dk)?);
    let trough = scale.mul(a).mul(&trough_factor);
    Ok(ConcentrationExtrema { trough, peak })
}

fn accumulation_denominator(rate: &RealBall, duration: &RealBall) -> Result<RealBall> {
    Ok(RealBall::one(rate.precision()).sub(&decay(rate, duration)?))
}

fn decay(rate: &RealBall, duration: &RealBall) -> Result<RealBall> {
    rate.mul(duration).neg().exp()
}

fn zero_concentration(like: &RealBall) -> ConcentrationExtrema {
    let zero = RealBall::zero(like.precision());
    ConcentrationExtrema {
        trough: zero.clone(),
        peak: zero,
    }
}
