/// Estimate from one batch of samples drawn using a fixed VEGAS map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterationEstimate {
    /// Mean of the Jacobian-weighted integrand.
    pub avg: f64,
    /// Estimated standard error of the mean. Infinite when a continuous
    /// iteration observed no variation: a finite sample cannot certify a zero
    /// error if the map never reached part of the domain.
    pub err: f64,
    /// Number of integrand evaluations.
    pub evaluations: usize,
}

/// Inverse-variance weighted result over VEGAS iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct VegasResult {
    /// Combined integral estimate.
    pub avg: f64,
    /// Estimated standard error of the combined mean, never below the
    /// observed between-iteration scatter. Infinite when no iteration
    /// produced a finite error estimate.
    pub err: f64,
    /// Chi-squared statistic for consistency between iterations.
    pub chi_sq: f64,
    /// Chi-squared per degree of freedom, or zero when there is no degree of freedom.
    pub chi_sq_per_dof: f64,
    /// Total number of integrand evaluations, including zero-variance iterations.
    pub evaluations: usize,
    /// Per-iteration diagnostics, in execution order.
    pub iterations: Vec<IterationEstimate>,
}

impl VegasResult {
    pub(super) fn combine(iterations: Vec<IterationEstimate>, evaluations: usize) -> Self {
        let min_err = iterations
            .iter()
            .filter(|estimate| is_resolved(estimate))
            .map(|estimate| estimate.err)
            .fold(f64::INFINITY, f64::min);
        let mut means = Moments::default();
        let mut weight_sum = 0.0;
        let (avg, err, chi_sq, dof) = if min_err.is_finite() {
            let mut used = 0;
            for estimate in iterations.iter().filter(|estimate| is_resolved(estimate)) {
                let weight = (min_err / estimate.err).powi(2);
                weight_sum += weight;
                if weight > 0.0 {
                    means.push_weighted(estimate.avg, weight / weight_sum);
                }
                used += 1;
            }
            let avg = means.avg();
            // Formal inverse-variance errors can fall below the observed
            // iteration scatter when later adaptive maps are biased; never
            // report less than the between-iteration standard error.
            let mut scatter = Moments::default();
            for estimate in iterations.iter().filter(|estimate| is_resolved(estimate)) {
                scatter.push(estimate.avg);
            }
            let between_err = scatter.estimate().err;
            let chi_sq = iterations
                .iter()
                .filter(|estimate| is_resolved(estimate))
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
            (
                avg,
                (min_err / weight_sum.sqrt()).max(between_err),
                chi_sq,
                used - 1,
            )
        } else {
            for iteration in &iterations {
                means.push(iteration.avg);
            }
            let estimate = means.estimate();
            let err = if estimate.err > 0.0 {
                estimate.err
            } else if iterations
                .iter()
                .any(|iteration| !iteration.err.is_finite())
            {
                f64::INFINITY
            } else {
                0.0
            };
            (estimate.avg, err, 0.0, 0)
        };
        Self {
            avg,
            err,
            chi_sq,
            chi_sq_per_dof: if dof == 0 { 0.0 } else { chi_sq / dof as f64 },
            evaluations,
            iterations,
        }
    }
}

fn is_resolved(estimate: &IterationEstimate) -> bool {
    estimate.err.is_finite() && estimate.err > 0.0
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
    fn unresolved_iterations_do_not_certify_zero_error() {
        let result = VegasResult::combine(
            vec![
                estimate(0.0, f64::INFINITY, 100),
                estimate(0.0, f64::INFINITY, 100),
            ],
            200,
        );
        assert_eq!(result.avg, 0.0);
        assert!(result.err.is_infinite() && result.err > 0.0);
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn unresolved_iterations_are_excluded_from_finite_pooling() {
        let result = VegasResult::combine(
            vec![estimate(0.0, f64::INFINITY, 100), estimate(2.0, 0.5, 100)],
            200,
        );
        assert_eq!(result.avg, 2.0);
        assert_eq!(result.err, 0.5);
        assert_eq!(result.chi_sq, 0.0);
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn exact_unit_estimates_keep_zero_error() {
        let result =
            VegasResult::combine(vec![estimate(-1.25, 0.0, 37), estimate(-1.25, 0.0, 37)], 74);
        assert_eq!((result.avg, result.err), (-1.25, 0.0));
        assert_eq!(result.chi_sq_per_dof, 0.0);
    }

    #[test]
    fn between_iteration_scatter_floor_is_reported() {
        let result = VegasResult::combine(
            vec![estimate(1.0, 0.01, 100), estimate(1.1, 0.01, 100)],
            200,
        );
        assert!((result.avg - 1.05).abs() < 1e-12);
        assert!((result.err - 0.05).abs() < 1e-12);
    }
}
