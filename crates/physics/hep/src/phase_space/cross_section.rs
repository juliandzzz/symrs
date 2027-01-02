use rayon::prelude::*;

use super::{PhaseSpaceError, PhaseSpaceGenerator, PhaseSpacePoint, two_body_beta};

/// A weighted histogram with half-open bins (the last includes its right edge).
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram1D {
    edges: Vec<f64>,
    bins: Vec<BinSums>,
}

/// The bin integral and its counting uncertainty `sqrt(sum(weight²))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramBin {
    pub lower: f64,
    pub upper: f64,
    pub weight: f64,
    pub error: f64,
}

impl HistogramBin {
    /// Returns the bin integral and error divided by its width.
    pub fn density(self) -> (f64, f64) {
        let width = self.upper - self.lower;
        (self.weight / width, self.error / width)
    }
}

impl Histogram1D {
    pub fn new(edges: impl Into<Vec<f64>>) -> Result<Self, PhaseSpaceError> {
        let edges = edges.into();
        if edges.len() < 2
            || edges.iter().any(|e| !e.is_finite())
            || edges
                .windows(2)
                .any(|e| e[0] >= e[1] || !(e[1] - e[0]).is_finite())
        {
            return Err(PhaseSpaceError::HistogramEdges);
        }
        Ok(Self {
            bins: vec![BinSums::default(); edges.len() - 1],
            edges,
        })
    }

    /// Accumulates a (possibly signed) weight; returns false outside the range.
    pub fn fill(&mut self, value: f64, weight: f64) -> Result<bool, PhaseSpaceError> {
        if !value.is_finite() || !weight.is_finite() {
            return Err(PhaseSpaceError::HistogramSample);
        }
        if value < self.edges[0] || value > self.edges[self.bins.len()] {
            return Ok(false);
        }
        let index =
            (self.edges.partition_point(|edge| *edge <= value) - 1).min(self.bins.len() - 1);
        self.bins[index].add(BinSums {
            weight,
            squared: weight * weight,
        })?;
        Ok(true)
    }

    pub fn bins(&self) -> impl ExactSizeIterator<Item = HistogramBin> + '_ {
        self.bins
            .iter()
            .zip(self.edges.windows(2))
            .map(|(bin, edges)| HistogramBin {
                lower: edges[0],
                upper: edges[1],
                weight: bin.weight,
                error: bin.squared.sqrt(),
            })
    }

    fn accumulate(&mut self, other: Self) -> Result<(), PhaseSpaceError> {
        for (sum, chunk) in self.bins.iter_mut().zip(other.bins) {
            sum.add(chunk)?;
        }
        Ok(())
    }
}

/// A differential distribution of a scalar measurement on each event.
pub struct Observable<'a> {
    pub bin_edges: &'a [f64],
    pub measure: &'a (dyn Fn(&PhaseSpacePoint) -> f64 + Sync),
}

/// Sampling and incoming-state normalization for a two-beam cross section.
#[derive(Clone, Copy, Debug)]
pub struct CrossSectionOptions {
    pub samples: usize,
    pub seed: u64,
    pub incoming_masses: [f64; 2],
    /// Product of factorials of identical final-state multiplicities.
    pub symmetry_factor: u64,
}

/// Total cross section, its Monte Carlo standard error, and distributions.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossSection {
    value: f64,
    standard_error: f64,
    histograms: Vec<Histogram1D>,
}

impl CrossSection {
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn standard_error(&self) -> f64 {
        self.standard_error
    }

    pub fn histograms(&self) -> &[Histogram1D] {
        &self.histograms
    }
}

/// Integrates a spin/color-averaged squared matrix element against the phase
/// space, including `1/(2√λ)` and `1/symmetry_factor`. Cuts can return zero.
/// A seed has the same sample sequence and reduction order on every Rayon pool.
pub fn integrate_cross_section(
    generator: &(impl PhaseSpaceGenerator + ?Sized),
    options: CrossSectionOptions,
    matrix_element_squared: impl Fn(&PhaseSpacePoint) -> f64 + Sync,
    observables: &[Observable<'_>],
) -> Result<CrossSection, PhaseSpaceError> {
    let normalization = incoming_normalization(generator.center_of_mass_energy(), options)?;
    let mut histograms = observables
        .iter()
        .map(|o| Histogram1D::new(o.bin_edges))
        .collect::<Result<Vec<_>, _>>()?;
    let mut total = Moments::default();
    let chunk_size = options.samples.div_ceil(256).max(1024);
    let chunks = 0..options.samples.div_ceil(chunk_size);
    let evaluate = |chunk: usize| {
        let start = chunk * chunk_size;
        let end = start.saturating_add(chunk_size).min(options.samples);
        let mut moments = Moments::default();
        let mut local_histograms = histograms.clone();
        let mut coordinates = vec![0.0; generator.dimensions()];
        let dimensions = coordinates.len() as u64;
        for index in start..end {
            symrs_core::check_cancelled()?;
            let counter = (index as u64).wrapping_mul(dimensions);
            for (dim, u) in coordinates.iter_mut().enumerate() {
                *u = random_open_unit(options.seed, counter.wrapping_add(dim as u64));
            }
            let point = generator.generate(&coordinates)?;
            let squared = matrix_element_squared(&point);
            if !squared.is_finite() || squared < 0.0 {
                return Err(PhaseSpaceError::InvalidMatrixElement(index));
            }
            let event_weight = (point.weight() * normalization) * squared;
            if !event_weight.is_finite() {
                return Err(PhaseSpaceError::NumericalRange);
            }
            moments.push(event_weight);
            if event_weight > 0.0 {
                let contribution = event_weight / options.samples as f64;
                for (hist, observable) in local_histograms.iter_mut().zip(observables) {
                    hist.fill((observable.measure)(&point), contribution)?;
                }
            }
        }
        Ok((moments, local_histograms))
    };
    let results: Vec<_> = if chunks.len() > 1 {
        let active = symrs_core::ActiveCancellation::snapshot();
        chunks
            .into_par_iter()
            .map(|chunk| active.enter(|| evaluate(chunk)))
            .collect()
    } else {
        chunks.map(evaluate).collect()
    };
    for result in results {
        let (moments, local_histograms) = result?;
        total.merge(moments);
        for (histogram, local) in histograms.iter_mut().zip(local_histograms) {
            histogram.accumulate(local)?;
        }
    }
    let standard_error = (total.m2 / (total.count - 1) as f64 / total.count as f64).sqrt();
    if !total.mean.is_finite() || !standard_error.is_finite() {
        return Err(PhaseSpaceError::NumericalRange);
    }
    Ok(CrossSection {
        value: total.mean,
        standard_error,
        histograms,
    })
}

fn incoming_normalization(
    energy: f64,
    options: CrossSectionOptions,
) -> Result<f64, PhaseSpaceError> {
    let [a, b] = options.incoming_masses;
    if options.samples < 2
        || options.symmetry_factor == 0
        || !energy.is_finite()
        || !a.is_finite()
        || !b.is_finite()
        || a < 0.0
        || b < 0.0
        || energy <= a + b
    {
        return Err(PhaseSpaceError::InvalidCrossSection);
    }
    let beta = two_body_beta(energy, a, b);
    let norm = (0.5 / energy / energy / beta) / options.symmetry_factor as f64;
    if !norm.is_finite() || norm <= 0.0 {
        return Err(PhaseSpaceError::NumericalRange);
    }
    Ok(norm)
}

fn random_open_unit(seed: u64, counter: u64) -> f64 {
    // SplitMix64: a counter-based permutation prevents scheduling from changing the stream.
    let k = seed.wrapping_add(counter.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
    let k = (k ^ (k >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let k = (k ^ (k >> 27)).wrapping_mul(0x94d049bb133111eb);
    let k = k ^ (k >> 31);
    ((k >> 12) as f64 + 0.5) * (1.0 / (1_u64 << 52) as f64)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct BinSums {
    weight: f64,
    squared: f64,
}

impl BinSums {
    fn add(&mut self, other: Self) -> Result<(), PhaseSpaceError> {
        let weight = self.weight + other.weight;
        let squared = self.squared + other.squared;
        if !weight.is_finite() || !squared.is_finite() {
            return Err(PhaseSpaceError::NumericalRange);
        }
        *self = Self { weight, squared };
        Ok(())
    }
}

#[derive(Default)]
struct Moments {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn merge(&mut self, other: Self) {
        let delta = other.mean - self.mean;
        let total = self.count + other.count;
        let fraction = other.count as f64 / total as f64;
        self.m2 += other.m2 + (delta * fraction) * (delta * self.count as f64);
        self.mean += delta * fraction;
        self.count = total;
    }
}
