//! Exact linear one-compartment PK at periodic steady state.

use symrs::{Expr, ExprError, exp, ln};
use thiserror::Error;

use crate::ScalarDomain;

/// One dose in every interval, with linear first-order elimination.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepeatedRegimen {
    pub dose: Expr,
    pub interval: Expr,
    pub volume: Expr,
    pub elimination_rate: Expr,
}

/// Dose input starting at time zero within each interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RepeatedRoute {
    IvBolus,
    /// A zero-order infusion lasting at most one interval.
    IvInfusion {
        duration: Expr,
    },
    /// A first-order depot without lag. Use the elimination expression itself
    /// as `absorption_rate` to select the coincident-rate formula symbolically.
    Oral {
        absorption_rate: Expr,
        bioavailability: Expr,
    },
}

/// Peak, trough, and integrated exposure for one steady-state dose interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SteadyStatePk {
    pub c_max: Expr,
    pub c_min: Expr,
    pub c_avg: Expr,
    pub auc_tau: Expr,
    /// Time after the dose starts at which the maximum is attained.
    pub t_max: Expr,
    /// Steady-state peak divided by the peak of one isolated dose of this route.
    pub accumulation_ratio: Expr,
}

/// Failure to construct a repeated-regimen expression.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RepeatedPkError {
    #[error("{0} is outside the physical domain of the repeated regimen")]
    Domain(&'static str),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl RepeatedRegimen {
    /// Dose, interval, central volume, and decay rates must be strictly positive.
    /// Oral bioavailability is in `(0,1]`; an infusion occupies `(0, interval]`.
    /// Symbolic physical constraints and nonzero denominators are retained as
    /// expression guards. Use the coincident-rate branch on `k_a = k`.
    pub fn steady_state(&self, route: &RepeatedRoute) -> Result<SteadyStatePk, RepeatedPkError> {
        use ScalarDomain::{Frequency, Nonnegative, Positive};
        let dose = physical(Positive, &self.dose, "dose")?;
        let tau = physical(Positive, &self.interval, "interval")?;
        let volume = physical(Positive, &self.volume, "volume")?;
        let k = physical(Positive, &self.elimination_rate, "elimination rate")?;
        let mut physical_domain: Vec<_> = [&dose, &tau, &volume, &k]
            .into_iter()
            .flat_map(|value| value.domain_conditions().iter().cloned())
            .collect();
        let decay = PeriodDecay::new(&k, &tau)?;
        let amplitude = dose * Expr::pow(volume, -1)?;
        let (systemic_amplitude, extrema) = match route {
            RepeatedRoute::IvBolus => {
                let peak = &amplitude * &decay.accumulation;
                (
                    amplitude,
                    Extrema {
                        trough: &peak * decay.remaining,
                        peak,
                        peak_time: Expr::integer(0),
                        accumulation: decay.accumulation,
                    },
                )
            }
            RepeatedRoute::IvInfusion { duration } => {
                let duration = physical(Positive, duration, "infusion duration")?;
                let off = physical(Nonnegative, &(&tau - &duration), "time between infusions")?;
                physical_domain.extend(off.domain_conditions().iter().cloned());
                let peak = &amplitude
                    * (1 - exp(-&k * &duration))
                    * &decay.accumulation
                    * Expr::pow(&k * &duration, -1)?;
                let trough = if off.is_zero() {
                    peak.clone()
                } else {
                    &peak * exp(-&k * off)
                };
                (
                    amplitude,
                    Extrema {
                        peak,
                        trough,
                        peak_time: duration,
                        accumulation: decay.accumulation,
                    },
                )
            }
            RepeatedRoute::Oral {
                absorption_rate,
                bioavailability,
            } => {
                let absorption = physical(Positive, absorption_rate, "absorption rate")?;
                let f = physical(
                    Frequency,
                    &physical(Positive, bioavailability, "bioavailability")?,
                    "bioavailability",
                )?;
                physical_domain.extend(absorption.domain_conditions().iter().cloned());
                physical_domain.extend(f.domain_conditions().iter().cloned());
                let systemic_amplitude = amplitude * f;
                let extrema = oral_extrema(&systemic_amplitude, &k, &absorption, &tau, decay)?;
                (systemic_amplitude, extrema)
            }
        };
        let auc_tau = systemic_amplitude * Expr::pow(k, -1)?;
        let restricted = |value: Expr| value.with_conditions(physical_domain.iter().cloned());
        Ok(SteadyStatePk {
            c_max: restricted(extrema.peak),
            c_min: restricted(extrema.trough),
            c_avg: restricted(&auc_tau * Expr::pow(tau, -1)?),
            auc_tau: restricted(auc_tau),
            t_max: restricted(extrema.peak_time),
            accumulation_ratio: restricted(extrema.accumulation),
        })
    }
}

struct PeriodDecay {
    remaining: Expr,
    loss: Expr,
    accumulation: Expr,
}

impl PeriodDecay {
    fn new(rate: &Expr, tau: &Expr) -> Result<Self, ExprError> {
        let remaining = exp(-rate * tau);
        let loss = 1 - &remaining;
        Ok(Self {
            accumulation: Expr::pow(loss.clone(), -1)?,
            remaining,
            loss,
        })
    }
}

struct Extrema {
    peak: Expr,
    trough: Expr,
    peak_time: Expr,
    accumulation: Expr,
}

fn oral_extrema(
    amplitude: &Expr,
    k: &Expr,
    absorption: &Expr,
    tau: &Expr,
    el: PeriodDecay,
) -> Result<Extrema, ExprError> {
    let difference = absorption - k;
    let (peak_time, single_peak_time, trough) = if difference.is_zero() {
        let tail = tau * &el.remaining * &el.accumulation;
        let single = Expr::pow(k.clone(), -1)?;
        let trough = amplitude * k * &tail * &el.accumulation;
        (&single - tail, single, trough)
    } else {
        let abs = PeriodDecay::new(absorption, tau)?;
        let inverse_difference = Expr::pow(difference, -1)?;
        let rate_ratio = absorption * Expr::pow(k.clone(), -1)?;
        let peak_time = ln(&rate_ratio * &el.loss * &abs.accumulation) * &inverse_difference;
        let single = ln(rate_ratio) * &inverse_difference;
        let trough =
            amplitude * absorption * inverse_difference * (&el.accumulation - abs.accumulation);
        (peak_time, single, trough)
    };
    // At stationarity the depot input and central elimination cancel; this
    // expression for the maximum has no divided difference, even at equal rates.
    Ok(Extrema {
        peak: amplitude * exp(-k * &peak_time) * &el.accumulation,
        trough,
        accumulation: exp(k * (single_peak_time - &peak_time)) * el.accumulation,
        peak_time,
    })
}

fn physical(
    domain: ScalarDomain,
    value: &Expr,
    name: &'static str,
) -> Result<Expr, RepeatedPkError> {
    domain.restrict(value).ok_or(RepeatedPkError::Domain(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intravenous_bolus_is_an_exact_geometric_series() {
        let pk = regimen().steady_state(&RepeatedRoute::IvBolus).unwrap();
        let tail = exp(int(-4));
        let geometric = Expr::pow(1 - &tail, -1).unwrap();
        assert_eq!(pk.c_max, 4 * &geometric);
        assert_eq!(pk.c_min, 4 * &geometric * tail);
        assert_eq!(pk.accumulation_ratio, geometric);
        assert_eq!(pk.c_avg, int(1));
        assert_eq!(pk.auc_tau, int(2));
        assert!(pk.t_max.is_zero());
    }

    #[test]
    fn infusion_end_and_off_period_give_the_extrema_and_continuous_infusion_is_constant() {
        let pk = regimen()
            .steady_state(&RepeatedRoute::IvInfusion { duration: int(1) })
            .unwrap();
        let e = exp(int(-2));
        let geometric = Expr::pow(1 - exp(int(-4)), -1).unwrap();
        let peak = 2 * (1 - &e) * &geometric;
        assert_eq!(pk.c_max, peak);
        assert_eq!(pk.c_min, peak * e);
        assert_eq!(pk.accumulation_ratio, geometric);
        assert_eq!(pk.t_max, int(1));
        assert_eq!(pk.auc_tau, int(2));
        let constant = regimen()
            .steady_state(&RepeatedRoute::IvInfusion { duration: int(2) })
            .unwrap();
        assert_eq!(constant.c_max.without_conditions(), int(1));
        assert_eq!(constant.c_min, constant.c_max);
        assert_eq!(constant.c_avg, int(1));
    }

    #[test]
    fn distinct_and_coincident_oral_rates_give_exact_bateman_extrema() {
        let half = Expr::rational(1, 2).unwrap();
        let distinct = regimen()
            .steady_state(&RepeatedRoute::Oral {
                absorption_rate: int(4),
                bioavailability: half.clone(),
            })
            .unwrap();
        let tail = exp(int(-4));
        let edge = Expr::pow(1 - &tail, -1).unwrap();
        let edge_a = Expr::pow(1 - exp(int(-8)), -1).unwrap();
        assert_eq!(distinct.c_min, 4 * (&edge - &edge_a));
        assert_eq!(distinct.t_max, &half * ln(2 * (1 - &tail) * &edge_a));
        assert_eq!(distinct.c_max, 2 * exp(-2 * &distinct.t_max) * &edge);
        assert_eq!(distinct.auc_tau, int(1));
        assert_eq!(distinct.c_avg, half);
        let equal = regimen()
            .steady_state(&RepeatedRoute::Oral {
                absorption_rate: int(2),
                bioavailability: int(1),
            })
            .unwrap();
        assert_eq!(equal.c_min, 16 * &tail * &edge * &edge);
        assert_eq!(equal.t_max, half - 2 * &tail * &edge);
        assert_eq!(equal.c_max, 4 * exp(-2 * &equal.t_max) * &edge);
        assert_eq!(
            equal.accumulation_ratio,
            exp(2 * (Expr::rational(1, 2).unwrap() - &equal.t_max)) * edge
        );
    }

    #[test]
    fn invalid_administration_and_nondecaying_rates_are_rejected() {
        let mut r = regimen();
        assert!(matches!(
            r.steady_state(&RepeatedRoute::IvInfusion { duration: int(3) }),
            Err(RepeatedPkError::Domain("time between infusions"))
        ));
        assert!(matches!(
            r.steady_state(&RepeatedRoute::Oral {
                absorption_rate: int(1),
                bioavailability: int(2)
            }),
            Err(RepeatedPkError::Domain("bioavailability"))
        ));
        r.elimination_rate = int(0);
        assert!(matches!(
            r.steady_state(&RepeatedRoute::IvBolus),
            Err(RepeatedPkError::Domain("elimination rate"))
        ));
    }

    #[test]
    fn even_metrics_independent_of_duration_retain_the_regimen_domain() {
        let duration = Expr::symbol("duration");
        let metrics = regimen()
            .steady_state(&RepeatedRoute::IvInfusion {
                duration: duration.clone(),
            })
            .unwrap();
        let last = symrs::DomainCondition::predicate(
            symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            [2 - duration],
        );
        for result in [
            metrics.c_max,
            metrics.c_min,
            metrics.c_avg,
            metrics.auc_tau,
            metrics.t_max,
            metrics.accumulation_ratio,
        ] {
            assert!(result.domain_conditions().contains(&last));
        }
    }

    fn regimen() -> RepeatedRegimen {
        RepeatedRegimen {
            dose: int(12),
            interval: int(2),
            volume: int(3),
            elimination_rate: int(2),
        }
    }

    fn int(value: i32) -> Expr {
        Expr::integer(value)
    }
}
