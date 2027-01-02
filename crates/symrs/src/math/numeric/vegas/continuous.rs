use super::histogram::{Histogram, Squared};
use super::rng::VegasRng;
use super::serde_bin::{Decoder, Encoder, VegasError, decode_partition};
use super::stratification::Stratum;

/// A separable VEGAS importance map on a unit cube.
#[derive(Clone, Debug)]
pub struct ContinuousGrid {
    axes: Vec<Axis>,
}

impl ContinuousGrid {
    /// Build a uniform grid with the same number of bins on each axis.
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidContinuousGrid`] for zero dimensions or an
    /// invalid number of bins.
    pub fn new(dims: usize, bins: usize) -> Result<Self, VegasError> {
        if dims == 0 || !valid_bins(bins) || dims.checked_mul(bins).is_none() {
            return Err(VegasError::InvalidContinuousGrid);
        }
        let mut axes = Vec::new();
        axes.try_reserve_exact(dims)
            .map_err(|_| VegasError::InvalidContinuousGrid)?;
        for _ in 0..dims {
            let mut edges = Vec::new();
            edges
                .try_reserve_exact(bins + 1)
                .map_err(|_| VegasError::InvalidContinuousGrid)?;
            edges.extend((0..=bins).map(|i| i as f64 / bins as f64));
            axes.push(Axis {
                edges,
                training: Histogram::new(bins).map_err(|_| VegasError::InvalidContinuousGrid)?,
            });
        }
        Ok(Self { axes })
    }

    pub(super) fn dimensions(&self) -> usize {
        self.axes.len()
    }

    pub(super) fn generate(
        &self,
        rng: &mut VegasRng,
        stratum: &mut Stratum,
        coordinates: &mut Vec<f64>,
        path: &mut Vec<usize>,
    ) -> f64 {
        let mut weight = 1.0;
        for axis in &self.axes {
            let bins = axis.edges.len() - 1;
            let mapped = stratum.coordinate(rng) * bins as f64;
            let bin = (mapped as usize).min(bins - 1);
            let low = axis.edges[bin];
            let high = axis.edges[bin + 1];
            let width = high - low;
            coordinates.push(
                width
                    .mul_add(mapped - bin as f64, low)
                    .min(high.next_down()),
            );
            path.push(bin);
            weight *= width * bins as f64;
        }
        weight
    }

    pub(super) fn locate(&self, coordinates: &[f64], path: &mut Vec<usize>) -> Option<f64> {
        if coordinates.len() != self.axes.len() {
            return None;
        }
        let mut weight = 1.0;
        for (axis, &x) in self.axes.iter().zip(coordinates) {
            if !(0.0..1.0).contains(&x) {
                return None;
            }
            let bin = axis.edges.partition_point(|edge| *edge <= x) - 1;
            path.push(bin);
            weight *= (axis.edges[bin + 1] - axis.edges[bin]) * (axis.edges.len() - 1) as f64;
        }
        Some(weight)
    }

    pub(super) fn train(&mut self, path: &mut impl Iterator<Item = usize>, squared: &Squared) {
        for axis in &mut self.axes {
            axis.training
                .add(path.next().expect("validated axis index"), squared);
        }
    }

    pub(super) fn update(&mut self, damping: f64) {
        for axis in &mut self.axes {
            if damping > 0.0 {
                axis.redistribute(damping);
            }
            axis.training.clear();
        }
    }

    /// Probe the current interior knots for a narrow isolated feature.
    ///
    /// Detection is limited to features visible at a knot; a peak between
    /// knots is not discovered by this pilot.
    pub(super) fn probe_narrow_peak(
        &self,
        mut probe: impl FnMut(f64) -> f64,
        budget: usize,
    ) -> Result<PeakProbe, VegasError> {
        let mut checked = |x| {
            let value = probe(x);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(VegasError::NonFiniteValue)
            }
        };
        let edges = &self.axes[0].edges;
        let bins = edges.len() - 1;
        let interior = &edges[1..bins];
        if interior.len() + MIN_BRACKET_EVALUATIONS > budget {
            return Ok(PeakProbe::default());
        }
        let values = interior
            .iter()
            .copied()
            .map(&mut checked)
            .collect::<Result<Vec<_>, _>>()?;
        let mut evaluations = values.len();
        let Some((index, peak)) = narrow_peak(&values) else {
            return Ok(PeakProbe {
                bracket: None,
                evaluations,
            });
        };
        let center = interior[index];
        let mut distance = 0.5
            * (interior[index] - interior[index - 1]).min(interior[index + 1] - interior[index]);
        let half = 0.5 * peak;
        let mut outer = None;
        let max_steps = (budget - evaluations) / 2;
        for _ in 0..max_steps {
            evaluations += 2;
            let left = checked(center - distance)?;
            let right = checked(center + distance)?;
            if left.abs().max(right.abs()) >= half {
                break;
            }
            outer = Some(distance);
            distance *= 0.5;
            if distance <= f64::MIN_POSITIVE {
                break;
            }
        }
        let Some(outer) = outer else {
            return Ok(PeakProbe {
                bracket: None,
                evaluations,
            });
        };
        // Three bracket widths retain the dominant mass of a narrow
        // isolated feature while keeping each seeded band bin below the
        // bracket scale.
        let width = 3.0 * outer;
        let low = center - width;
        let high = center + width;
        if low <= 0.0 || high >= 1.0 {
            return Ok(PeakProbe {
                bracket: None,
                evaluations,
            });
        }
        Ok(PeakProbe {
            bracket: Some((low, high)),
            evaluations,
        })
    }

    /// Replace the axis edges with equal-probability bins: a narrow band
    /// around the detected interval plus coarse bins covering the rest of
    /// `[0, 1]`, so the map retains probability everywhere.
    pub(super) fn seed_peak_interval(&mut self, low: f64, high: f64) {
        let axis = &mut self.axes[0];
        let bins = axis.edges.len() - 1;
        let peak_bins = (bins / 5).clamp(2, 12);
        let left_bins = (bins - peak_bins) / 2;
        let right_bins = bins - peak_bins - left_bins;
        if left_bins == 0 || right_bins == 0 {
            return;
        }
        let mut edges = Vec::with_capacity(bins + 1);
        edges.push(0.0);
        for bin in 1..left_bins {
            edges.push(low * bin as f64 / left_bins as f64);
        }
        edges.push(low);
        for bin in 1..peak_bins {
            edges.push(low + (high - low) * bin as f64 / peak_bins as f64);
        }
        edges.push(high);
        for bin in 1..right_bins {
            edges.push(high + (1.0 - high) * bin as f64 / right_bins as f64);
        }
        edges.push(1.0);
        if edges.iter().any(|edge| !edge.is_finite())
            || edges.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return;
        }
        axis.edges = edges;
        axis.training.clear();
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        self.axes.len() == other.axes.len()
            && self
                .axes
                .iter()
                .zip(&other.axes)
                .all(|(a, b)| a.edges == b.edges)
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for (axis, rhs) in self.axes.iter_mut().zip(&other.axes) {
            axis.training.merge(&rhs.training);
        }
    }

    pub(super) fn encode(&self, encoder: &mut Encoder) {
        encoder.word(self.axes.len() as u64);
        encoder.word((self.axes[0].edges.len() - 1) as u64);
        for axis in &self.axes {
            for &edge in &axis.edges[1..axis.edges.len() - 1] {
                encoder.float(edge);
            }
            axis.training.encode(encoder);
        }
    }

    pub(super) fn decode(decoder: &mut Decoder<'_>, count: u64) -> Result<Self, VegasError> {
        let dims = decoder.size()?;
        let bins = decoder.size()?;
        if dims == 0 || !valid_bins(bins) {
            return Err(VegasError::InvalidSnapshot);
        }
        let bound = dims.checked_mul(bins).and_then(|n| n.checked_mul(10));
        decoder.bound(bound.ok_or(VegasError::InvalidSnapshot)?)?;
        let mut axes = Vec::with_capacity(dims);
        for _ in 0..dims {
            axes.push(Axis {
                edges: decode_partition(decoder, bins - 1)?,
                training: Histogram::decode(decoder, bins, count)?,
            });
        }
        Ok(Self { axes })
    }
}

/// Narrow feature found by [`ContinuousGrid::probe_narrow_peak`].
#[derive(Default)]
pub(super) struct PeakProbe {
    pub(super) bracket: Option<(f64, f64)>,
    pub(super) evaluations: usize,
}

const PEAK_CONTRAST: f64 = 16.0;
const MIN_BRACKET_EVALUATIONS: usize = 8;

fn valid_bins(bins: usize) -> bool {
    (1..usize::MAX).contains(&bins) && (bins as u64) < (1_u64 << 52)
}

fn narrow_peak(values: &[f64]) -> Option<(usize, f64)> {
    let mut candidate = None;
    for index in 1..values.len().saturating_sub(1) {
        let magnitude = values[index].abs();
        if magnitude == 0.0 {
            continue;
        }
        let neighbor = values[index - 1].abs().max(values[index + 1].abs());
        let better = match candidate {
            None => true,
            Some((_, best)) => magnitude > best,
        };
        if better && magnitude > PEAK_CONTRAST * neighbor {
            candidate = Some((index, magnitude));
        }
    }
    candidate
}

#[derive(Clone, Debug)]
struct Axis {
    edges: Vec<f64>,
    training: Histogram,
}

impl Axis {
    fn redistribute(&mut self, damping: f64) {
        let bins = self.edges.len() - 1;
        if bins == 1 {
            return;
        }
        let mut scores: Vec<_> = self.training.mean_squares().collect();
        let (sum, visited) = scores
            .iter()
            .flatten()
            .fold((0.0, 0_usize), |(sum, n), score| (sum + score, n + 1));
        if sum == 0.0 {
            return;
        }
        let prior = sum / visited as f64;
        let scores: Vec<_> = scores
            .drain(..)
            .map(|score| score.unwrap_or(prior))
            .collect();
        let mut importance: Vec<_> = (0..bins)
            .map(|i| {
                (scores[i.saturating_sub(1)] + 6.0 * scores[i] + scores[(i + 1).min(bins - 1)])
                    / 8.0
            })
            .collect();
        let total: f64 = importance.iter().sum();
        for mass in &mut importance {
            let m = *mass / total;
            // Work in log space so large damping cannot underflow every weight.
            *mass = if m < 1.0 {
                ((1.0 - m) / -m.ln()).ln()
            } else {
                0.0
            };
        }
        let max = importance.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for mass in &mut importance {
            *mass = (damping * (*mass - max)).exp().max(1e-12);
        }
        let step = importance.iter().sum::<f64>() / bins as f64;
        let mut edges = Vec::with_capacity(bins + 1);
        edges.push(0.0_f64);
        let mut bin = 0;
        let mut accumulated = 0.0;
        for edge in 1..bins {
            let target = edge as f64 * step;
            while bin < bins - 1 && accumulated + importance[bin] < target {
                accumulated += importance[bin];
                bin += 1;
            }
            let left = self.edges[bin];
            let right = self.edges[bin + 1];
            let fraction = ((target - accumulated) / importance[bin]).clamp(0.0, 1.0);
            let min = edges[edge - 1].next_up();
            let max = 1.0 - (bins - edge) as f64 * f64::EPSILON;
            edges.push((right - left).mul_add(fraction, left).clamp(min, max));
        }
        edges.push(1.0);
        self.edges = edges;
    }
}
