use super::rng::VegasRng;
use super::stats::{IterationEstimate, Moments};

const MAX_STRATA: usize = 256;
const SAMPLES_PER_STRATUM: usize = 16;

// Subdivide y-space, before the separable importance map, as in VEGAS+.
pub(super) struct Allocation {
    axes: usize,
    side: usize,
    ends: Vec<usize>,
    pilot: usize,
}

impl Allocation {
    pub(super) fn new(n: usize, dims: usize) -> Self {
        let budget = (n / SAMPLES_PER_STRATUM).clamp(1, MAX_STRATA);
        let axes = dims.min(budget.ilog2() as usize);
        let mut side = 1_usize;
        if axes > 0 {
            while (side + 1).pow(axes as u32) <= budget {
                side += 1;
            }
        }
        let cells = side.pow(axes as u32);
        let pilot = if cells == 1 { n } else { n / (2 * cells) };
        let mut allocation = Self {
            axes,
            side,
            ends: vec![0; cells],
            pilot,
        };
        allocation.assign(n, &vec![1.0; cells]);
        allocation
    }

    pub(super) fn draws(&self, offset: usize) -> Draws<'_> {
        let cell = self.ends.partition_point(|&end| end <= offset);
        let start = if cell == 0 { 0 } else { self.ends[cell - 1] };
        Draws {
            allocation: self,
            next: offset,
            cell,
            start,
        }
    }

    pub(super) fn moments(&self) -> StratifiedMoments<'_> {
        StratifiedMoments {
            draws: self.draws(0),
            moments: std::iter::repeat_with(Moments::default)
                .take(self.ends.len())
                .collect(),
        }
    }

    pub(super) fn refine(&mut self, n: usize, cells: &[IterationEstimate]) {
        if cells.len() == 1 {
            return;
        }
        let max_err = cells.iter().map(|cell| cell.err).fold(0.0, f64::max);
        if max_err > 0.0 {
            let weights: Vec<f64> = cells
                .iter()
                .map(|cell| {
                    // The conditional standard deviation is stderr * sqrt(n).
                    ((cell.err / max_err) * (cell.evaluations as f64).sqrt()).powf(0.75)
                })
                .collect();
            self.assign(n, &weights);
        }
    }

    fn assign(&mut self, n: usize, weights: &[f64]) {
        let extra = n - self.pilot * weights.len();
        let total: f64 = weights.iter().sum();
        let mut cumulative = 0.0;
        for (i, (&weight, end)) in weights.iter().zip(&mut self.ends).enumerate() {
            cumulative += weight;
            let allotted = ((cumulative / total * extra as f64).round() as usize).min(extra);
            *end = self.pilot * (i + 1) + allotted;
        }
        *self.ends.last_mut().expect("at least one stratum") = n;
    }
}

pub(super) struct Draws<'a> {
    allocation: &'a Allocation,
    next: usize,
    cell: usize,
    start: usize,
}

impl Draws<'_> {
    fn assignment(&mut self) -> (usize, bool) {
        if self.next == self.allocation.ends[self.cell] {
            self.cell += 1;
            self.start = self.next;
        }
        // Equal pilot counts keep importance-map training uniform in y-space
        // even after the estimator allocates different sample counts to strata.
        let pilot = self.next - self.start < self.allocation.pilot;
        self.next += 1;
        (self.cell, pilot)
    }

    pub(super) fn next(&mut self) -> (Stratum, bool) {
        let (index, train) = self.assignment();
        (
            Stratum {
                index,
                side: self.allocation.side,
                axes: self.allocation.axes,
            },
            train,
        )
    }
}

#[derive(Default)]
pub(super) struct Stratum {
    index: usize,
    side: usize,
    axes: usize,
}

impl Stratum {
    pub(super) fn coordinate(&mut self, rng: &mut VegasRng) -> f64 {
        let u = rng.next_f64();
        if self.axes == 0 || self.side == 1 {
            return u;
        }
        let bin = self.index % self.side;
        self.index /= self.side;
        self.axes -= 1;
        ((bin as f64 + u) / self.side as f64).min(1.0_f64.next_down())
    }
}

pub(super) struct StratifiedMoments<'a> {
    draws: Draws<'a>,
    moments: Vec<Moments>,
}

impl StratifiedMoments<'_> {
    pub(super) fn push(&mut self, value: f64) -> bool {
        let (index, train) = self.draws.assignment();
        self.moments[index].push(value);
        train
    }

    pub(super) fn finish(self) -> (IterationEstimate, Vec<IterationEstimate>) {
        let estimates: Vec<_> = self.moments.iter().map(Moments::estimate).collect();
        let n_cells = estimates.len() as f64;
        let mut means = Moments::default();
        let mut err = 0.0_f64;
        let mut evaluations = 0;
        for estimate in &estimates {
            means.push(estimate.avg);
            err = err.hypot(estimate.err / n_cells);
            evaluations += estimate.evaluations;
        }
        (
            IterationEstimate {
                avg: means.estimate().avg,
                err,
                evaluations,
            },
            estimates,
        )
    }
}
