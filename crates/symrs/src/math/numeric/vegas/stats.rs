/// Estimate from one batch of samples drawn using a fixed VEGAS map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterationEstimate {
    /// Mean of the Jacobian-weighted integrand.
    pub avg: f64,
    /// Estimated standard error of the mean.
    pub err: f64,
    /// Number of integrand evaluations.
    pub evaluations: usize,
}

/// Inverse-variance weighted result over VEGAS iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct VegasResult {
    /// Combined integral estimate.
    pub avg: f64,
    /// Estimated standard error of the combined mean.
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
            .map(|i| i.err)
            .filter(|err| *err > 0.0)
            .fold(f64::INFINITY, f64::min);
        let mut means = Moments::default();
        let mut weight_sum = 0.0;
        let (avg, err, chi_sq, dof) = if min_err.is_finite() {
            let mut used = 0;
            for i in iterations.iter().filter(|i| i.err > 0.0) {
                let weight = (min_err / i.err).powi(2);
                weight_sum += weight;
                if weight > 0.0 {
                    means.push_weighted(i.avg, weight / weight_sum);
                }
                used += 1;
            }
            let avg = means.avg();
            let chi_sq = iterations
                .iter()
                .filter(|i| i.err > 0.0)
                .map(|i| {
                    let delta = i.avg - avg;
                    let standardized = if delta.is_finite() {
                        delta / i.err
                    } else {
                        i.avg / i.err - avg / i.err
                    };
                    standardized.powi(2)
                })
                .sum();
            (avg, min_err / weight_sum.sqrt(), chi_sq, used - 1)
        } else {
            for iteration in &iterations {
                means.push(iteration.avg);
            }
            let estimate = means.estimate();
            (estimate.avg, estimate.err, 0.0, 0)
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
