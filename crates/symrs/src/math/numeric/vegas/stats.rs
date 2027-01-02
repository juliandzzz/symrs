/// Estimate from one batch of samples drawn using a fixed VEGAS map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterationEstimate {
    /// Mean of the Jacobian-weighted integrand.
    pub avg: f64,
    /// Estimated standard error of the mean. Integration drivers report infinity
    /// for a stochastic iteration with no observed variation. Manual training
    /// returns the raw sample statistic for pooling batches.
    pub err: f64,
    /// Number of integrand evaluations.
    pub evaluations: usize,
}

/// Combined result over all VEGAS iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct VegasResult {
    /// Combined integral estimate.
    pub avg: f64,
    /// Estimated standard error of the combined mean, never below the
    /// observed between-iteration scatter. Infinite when no iteration
    /// produced a finite error estimate.
    pub err: f64,
    /// Chi-squared about the best fit to iterations with positive finite errors.
    pub chi_sq: f64,
    /// Chi-squared per degree of freedom, or zero when there is no degree of freedom.
    pub chi_sq_per_dof: f64,
    /// Total number of integrand evaluations, including zero-variance iterations.
    pub evaluations: usize,
    /// Per-iteration diagnostics, in execution order.
    pub iterations: Vec<IterationEstimate>,
}

impl VegasResult {
    pub(super) fn combine(
        iterations: Vec<IterationEstimate>,
        evaluations: usize,
        adaptive: bool,
    ) -> Self {
        // Weights must not depend on the observed sample variance: otherwise,
        // for two Bernoulli draws only mixed pairs survive, always averaging 1/2.
        let mut means = Moments::default();
        let mut scatter = Moments::default();
        let mut weight_sum = 0.0;
        let mut within = 0.0_f64;
        let mut resolved = false;
        for (i, estimate) in iterations.iter().enumerate() {
            let weight = if adaptive {
                ((i + 1) as f64).powi(2)
            } else {
                1.0
            };
            weight_sum += weight;
            let fraction = weight / weight_sum;
            means.push_weighted(estimate.avg, fraction);
            scatter.push(estimate.avg);
            within *= 1.0 - fraction;
            if estimate.err.is_finite() {
                resolved = true;
                within = within.hypot(fraction * estimate.err);
            }
        }
        let avg = means.avg();
        let err = if resolved {
            within.max(scatter.estimate().err)
        } else {
            f64::INFINITY
        };
        let (chi_sq, dof) = consistency(&iterations);
        Self {
            avg,
            err,
            chi_sq,
            chi_sq_per_dof: if dof == 0 { 0.0 } else { chi_sq / dof as f64 },
            evaluations,
            iterations,
        }
    }

    /// Combines per-iteration estimates with deterministic weights independent of sample variance.
    ///
    /// Zero-error stochastic iterations are kept in the mean and between-iteration scatter
    /// while excluded from inverse-variance chi-squared fitting.
    /// Evaluation counts saturate at `usize::MAX`; nonfinite means propagate as NaN.
    pub fn combine_iterations(iterations: Vec<IterationEstimate>, adaptive: bool) -> Self {
        let evaluations = iterations.iter().fold(0_usize, |total, estimate| {
            total.saturating_add(estimate.evaluations)
        });
        Self::combine(iterations, evaluations, adaptive)
    }
}

// Inverse-variance fitting is only for the consistency diagnostic, not the integral.
fn consistency(iterations: &[IterationEstimate]) -> (f64, usize) {
    let usable = iterations
        .iter()
        .filter(|estimate| estimate.err.is_finite() && estimate.err > 0.0);
    let Some(min_err) = usable.clone().map(|estimate| estimate.err).reduce(f64::min) else {
        return (0.0, 0);
    };
    let mut fit = Moments::default();
    let mut weight_sum = 0.0;
    let mut used = 0;
    for estimate in usable.clone() {
        let weight = (min_err / estimate.err).powi(2);
        weight_sum += weight;
        if weight > 0.0 {
            fit.push_weighted(estimate.avg, weight / weight_sum);
        }
        used += 1;
    }
    let avg = fit.avg();
    let chi_sq = usable
        .map(|estimate| {
            let delta = estimate.avg - avg;
            let standardized = if delta.is_finite() {
                delta / estimate.err
            } else {
                estimate.avg / estimate.err - avg / estimate.err
            };
            standardized.powi(2)
        })
        .sum();
    (chi_sq, used - 1)
}

#[derive(Default)]
pub(super) struct Moments {
    n: usize,
    avg: f64,
    square_deviations: f64,
    compensation: f64,
    scale: f64,
}

impl Moments {
    pub(super) fn push(&mut self, value: f64) {
        self.n += 1;
        let value = self.scaled(value);
        let delta = value - self.avg;
        self.avg += delta / self.n as f64;
        let addition = delta * (value - self.avg) - self.compensation;
        let sum = self.square_deviations + addition;
        self.compensation = (sum - self.square_deviations) - addition;
        self.square_deviations = sum;
    }

    fn push_weighted(&mut self, value: f64, fraction: f64) {
        let value = self.scaled(value);
        self.avg += fraction * (value - self.avg);
    }

    fn scaled(&mut self, value: f64) -> f64 {
        if !value.is_finite() {
            return f64::NAN;
        }
        if value.abs() > self.scale {
            let ratio = self.scale / value.abs();
            self.avg *= ratio;
            self.square_deviations *= ratio * ratio;
            self.compensation *= ratio * ratio;
            self.scale = value.abs();
        }
        if self.scale > 0.0 {
            value / self.scale
        } else {
            0.0
        }
    }

    fn avg(&self) -> f64 {
        self.avg.clamp(-1.0, 1.0) * self.scale
    }

    pub(super) fn estimate(&self) -> IterationEstimate {
        let err = if self.n > 1 {
            let divisor = self.n as f64 * (self.n - 1) as f64;
            (self.square_deviations.max(0.0) / divisor).sqrt() * self.scale
        } else {
            0.0
        };
        IterationEstimate {
            avg: self.avg(),
            err,
            evaluations: self.n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(avg: f64, err: f64, evaluations: usize) -> IterationEstimate {
        IterationEstimate {
            avg,
            err,
            evaluations,
        }
    }

    #[test]
    fn combined_evaluation_count_saturates() {
        let result = VegasResult::combine_iterations(
            vec![estimate(1.0, 0.0, usize::MAX), estimate(1.0, 0.0, 1)],
            false,
        );
        assert_eq!(result.evaluations, usize::MAX);
    }

    #[test]
    fn nonfinite_iteration_means_are_not_treated_as_zero() {
        for avg in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let invalid = estimate(avg, 0.0, 1);
            for batch in [vec![invalid], vec![invalid, estimate(2.0, 0.0, 1)]] {
                assert!(VegasResult::combine_iterations(batch, false).avg.is_nan());
            }
        }
    }

    #[test]
    fn unresolved_iterations_do_not_certify_zero_error() {
        let result = VegasResult::combine(
            vec![
                estimate(0.0, f64::INFINITY, 100),
                estimate(1.0, f64::INFINITY, 100),
            ],
            200,
            false,
        );
        assert_eq!(result.avg, 0.5);
        assert!(result.err.is_infinite() && result.err > 0.0);
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn unresolved_iterations_contribute_to_the_mean_and_scatter() {
        let result = VegasResult::combine(
            vec![estimate(0.0, f64::INFINITY, 100), estimate(2.0, 0.5, 100)],
            200,
            false,
        );
        assert_eq!(result.avg, 1.0);
        assert_eq!(result.err, 1.0);
        assert_eq!(result.chi_sq, 0.0);
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn exact_unit_estimates_keep_zero_error() {
        let result = VegasResult::combine(
            vec![estimate(-1.25, 0.0, 37), estimate(-1.25, 0.0, 37)],
            74,
            true,
        );
        assert_eq!((result.avg, result.err), (-1.25, 0.0));
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn adaptive_weights_do_not_depend_on_measured_variance() {
        let result = VegasResult::combine(
            vec![estimate(0.0, 3.0, 10), estimate(1.0, 1.0, 10)],
            20,
            true,
        );
        assert_eq!(result.avg, 0.8);
        assert!((result.err - 1.0).abs() < 1e-14);
        assert!((result.chi_sq - 0.1).abs() < 1e-14);
        assert_eq!(result.chi_sq_per_dof, result.chi_sq);
    }

    #[test]
    fn between_iteration_scatter_floor_is_reported() {
        let result = VegasResult::combine(
            vec![estimate(1.0, 0.01, 100), estimate(1.1, 0.01, 100)],
            200,
            false,
        );
        assert!((result.avg - 1.05).abs() < 1e-12);
        assert!((result.err - 0.05).abs() < 1e-12);
    }
}
