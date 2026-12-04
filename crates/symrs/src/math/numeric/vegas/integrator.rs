use rayon::prelude::*;

use super::continuous::ContinuousGrid;
use super::discrete::{DiscreteGrid, Grid};
use super::histogram::Squared;
use super::rng::VegasRng;
use super::serde_bin::{Decoder, Encoder, HEADER, VegasError};
use super::stats::{IterationEstimate, Moments, VegasResult};
use super::stratification::{Allocation, Stratum};

const CHUNK_SIZE: usize = 512;
const PARALLEL_THRESHOLD: usize = 4096;
const WINDOW_SIZE: usize = CHUNK_SIZE * 64;

/// One draw from a VEGAS grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// Continuous coordinates in `[0, 1)`, from the selected leaf.
    pub c: Vec<f64>,
    /// Channel indices from root to leaf, in traversal order.
    pub d: Vec<usize>,
    /// Inverse density of the importance map, relative to Lebesgue and counting
    /// measure. Stratified drivers account for the per-stratum allocation separately.
    pub weight: f64,
}

/// Adaptive importance sampling and integration over a unit cube or channel tree.
///
/// A discrete node integrates the **sum**, not the mean, of its child integrals.
/// Return the unweighted integrand from callbacks; the integrator applies
/// [`Sample::weight`] automatically.
#[derive(Clone, Debug)]
pub struct NumericalIntegrator {
    grid: Grid,
    rng: VegasRng,
    training_count: u64,
}

impl NumericalIntegrator {
    /// Build a uniform importance map on `[0, 1]^dims`.
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidContinuousGrid`] for zero dimensions or an
    /// invalid number of bins.
    pub fn continuous(dims: usize, bins: usize) -> Result<Self, VegasError> {
        Ok(ContinuousGrid::new(dims, bins)?.into())
    }

    /// Build a discrete selector with initially uniform channel probabilities.
    /// Existing child maps are kept, but their pending training is cleared,
    /// because it was collected under a different sampling measure.
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidDiscreteGrid`] when there are no channels or
    /// the nesting limit would be exceeded.
    pub fn discrete(channels: Vec<Self>) -> Result<Self, VegasError> {
        let children = channels
            .into_iter()
            .map(|mut child| {
                if child.training_count > 0 {
                    child.grid.update(0.0);
                }
                child.grid
            })
            .collect();
        Ok(Self::from_grid(Grid::Discrete(DiscreteGrid::build(
            children,
        )?)))
    }

    /// Return the root discrete selector, if this is a multi-channel grid.
    pub fn as_discrete(&self) -> Option<&DiscreteGrid> {
        self.grid.as_discrete()
    }

    /// Build a unit leaf with no coordinates and integral equal to its value.
    pub fn unit() -> Self {
        Self::from_grid(Grid::Unit)
    }

    /// Set the seed for the integration drivers; manual sampling uses its own RNG.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = VegasRng::new(seed);
        self
    }

    /// Draw independent samples from the current map without training it.
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidWeight`] if an inverse density is not
    /// representable as a positive finite `f64`.
    pub fn sample(&self, n_samples: usize, rng: &mut VegasRng) -> Result<Vec<Sample>, VegasError> {
        let mut path = Vec::new();
        (0..n_samples)
            .map(|_| {
                let mut sample = Sample::empty();
                path.clear();
                sample.draw(&self.grid, rng, &mut Stratum::default(), &mut path)?;
                Ok(sample)
            })
            .collect()
    }

    /// Train the current grid with unweighted integrand values and return the
    /// batch estimate. The samples must be drawn from the current sampling map.
    ///
    /// # Errors
    /// Does not add training if the arrays differ in length, a sample does not
    /// match the grid, a weighted value is nonfinite, or the count overflows.
    pub fn add_training_samples(
        &mut self,
        samples: &[Sample],
        values: &[f64],
    ) -> Result<IterationEstimate, VegasError> {
        if samples.len() != values.len() {
            return Err(VegasError::LengthMismatch);
        }
        let next_count = self.next_count(samples.len())?;
        let mut batch = Batch::new(samples.len());
        for (sample, &value) in samples.iter().zip(values) {
            let weight = self
                .grid
                .locate(&sample.c, &sample.d, &mut batch.paths)
                .ok_or(VegasError::InvalidSample)?;
            if weight.to_bits() != sample.weight.to_bits() || !valid_weight(weight) {
                return Err(VegasError::InvalidSample);
            }
            batch.values.push(weighted(weight, value)?);
        }
        let mut moments = Moments::default();
        batch.apply(&mut self.grid, |value| {
            moments.push(value);
            true
        });
        self.training_count = next_count;
        Ok(moments.estimate())
    }

    /// Refine the map using pending training, then clear the training histograms.
    /// Zero damping clears training without changing the map.
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidDamping`] for negative or nonfinite damping.
    pub fn update(&mut self, damping: f64) -> Result<(), VegasError> {
        validate_damping(damping)?;
        if self.training_count > 0 {
            self.grid.update(damping);
            self.training_count = 0;
        }
        Ok(())
    }

    /// Integrate, refining the grid after each iteration. A continuous root
    /// additionally uses adaptive stratification in transformed space.
    /// Results combine positive-variance iterations using inverse variance.
    /// If none have positive variance, they are weighted equally.
    ///
    /// # Errors
    /// Rejects negative or nonfinite damping, an empty run or an iteration
    /// with fewer than two samples, counts that overflow, and nonrepresentable
    /// inverse densities or weighted integrand values. A failed iteration
    /// leaves any already accumulated training available to [`Self::update`].
    pub fn integrate(
        &mut self,
        n_iter: usize,
        n_samples_per_iter: usize,
        damping: f64,
        mut integrand: impl FnMut(&Sample) -> f64,
    ) -> Result<VegasResult, VegasError> {
        self.run(n_iter, n_samples_per_iter, damping, |window| {
            window
                .chunks()
                .map(|index| window.evaluate(index, &mut integrand))
                .collect()
        })
    }

    /// Integrate with Rayon above the workload threshold. Fixed chunk streams
    /// and accumulation order make results independent of the Rayon pool size
    /// (and identical to [`Self::integrate`] for a pure integrand and the same
    /// starting grid and seed).
    ///
    /// # Errors
    /// Has the same error conditions as [`Self::integrate`].
    pub fn integrate_parallel(
        &mut self,
        n_iter: usize,
        n_samples_per_iter: usize,
        damping: f64,
        integrand: impl Fn(&Sample) -> f64 + Sync,
    ) -> Result<VegasResult, VegasError> {
        self.run(n_iter, n_samples_per_iter, damping, |window| {
            let indices = window.chunks();
            let evaluate = |index| window.evaluate(index, &integrand);
            if n_samples_per_iter >= PARALLEL_THRESHOLD {
                indices
                    .into_par_iter()
                    .map(evaluate)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .collect()
            } else {
                indices.map(evaluate).collect()
            }
        })
    }

    /// Export the current map, pending training and local driver RNG as a
    /// versioned, little-endian snapshot. Run results are not part of the grid.
    pub fn export_grid(&self) -> Vec<u8> {
        let mut encoder = Encoder(HEADER.to_vec());
        for word in self.rng.words() {
            encoder.word(word);
        }
        encoder.word(self.training_count);
        self.grid.encode(&mut encoder);
        encoder.0
    }

    /// Restore a grid snapshot created by [`Self::export_grid`].
    ///
    /// # Errors
    /// Returns [`VegasError::InvalidSnapshot`] for malformed or unsupported data.
    pub fn import_grid(bytes: &[u8]) -> Result<Self, VegasError> {
        let mut decoder = Decoder(
            bytes
                .strip_prefix(HEADER)
                .ok_or(VegasError::InvalidSnapshot)?,
        );
        let rng = VegasRng::from_words([
            decoder.word()?,
            decoder.word()?,
            decoder.word()?,
            decoder.word()?,
        ])
        .ok_or(VegasError::InvalidSnapshot)?;
        let training_count = decoder.word()?;
        let grid = Grid::decode(&mut decoder, training_count, 1)?;
        if !decoder.0.is_empty() {
            return Err(VegasError::InvalidSnapshot);
        }
        Ok(Self {
            grid,
            rng,
            training_count,
        })
    }

    /// Merge pending training from an identical sampling map, without changing
    /// this grid’s map or RNG. Start workers from a snapshot with no pending
    /// training so the same observations are not merged more than once.
    ///
    /// # Errors
    /// Leaves this grid unchanged if maps differ or the merged count overflows.
    pub fn merge(&mut self, other: &Self) -> Result<(), VegasError> {
        if !self.grid.matches(&other.grid) {
            return Err(VegasError::IncompatibleGrid);
        }
        let count = self
            .training_count
            .checked_add(other.training_count)
            .ok_or(VegasError::CountOverflow)?;
        self.grid.merge(&other.grid);
        self.training_count = count;
        Ok(())
    }

    fn from_grid(grid: Grid) -> Self {
        Self {
            grid,
            rng: VegasRng::new(0),
            training_count: 0,
        }
    }

    fn next_count(&self, n: usize) -> Result<u64, VegasError> {
        self.training_count
            .checked_add(n as u64)
            .ok_or(VegasError::CountOverflow)
    }

    fn run(
        &mut self,
        n_iter: usize,
        n_samples: usize,
        damping: f64,
        mut evaluate: impl FnMut(SamplingWindow<'_>) -> Result<Vec<Batch>, VegasError>,
    ) -> Result<VegasResult, VegasError> {
        validate_damping(damping)?;
        if n_iter == 0 || n_samples < 2 {
            return Err(VegasError::InvalidRunSize);
        }
        let evaluations = n_iter
            .checked_mul(n_samples)
            .ok_or(VegasError::CountOverflow)?;
        self.next_count(n_samples)?;
        let mut iterations = Vec::with_capacity(n_iter);
        let mut allocation = Allocation::new(n_samples, self.grid.continuous_dimensions());
        for _ in 0..n_iter {
            let seed = self.rng.next_u64();
            let mut moments = allocation.moments();
            for offset in (0..n_samples).step_by(WINDOW_SIZE) {
                let len = (n_samples - offset).min(WINDOW_SIZE);
                let window = SamplingWindow {
                    grid: &self.grid,
                    allocation: &allocation,
                    seed,
                    offset,
                    len,
                };
                for batch in evaluate(window)? {
                    let trained = batch.apply(&mut self.grid, |value| moments.push(value));
                    self.training_count += trained as u64;
                }
            }
            let (estimate, diagnostics) = moments.finish();
            iterations.push(estimate);
            allocation.refine(n_samples, &diagnostics);
            self.update(damping)?;
        }
        Ok(VegasResult::combine(iterations, evaluations))
    }
}

impl From<ContinuousGrid> for NumericalIntegrator {
    fn from(grid: ContinuousGrid) -> Self {
        Self::from_grid(Grid::Continuous(grid))
    }
}

impl Sample {
    fn empty() -> Self {
        Self {
            c: Vec::new(),
            d: Vec::new(),
            weight: 1.0,
        }
    }

    fn draw(
        &mut self,
        grid: &Grid,
        rng: &mut VegasRng,
        stratum: &mut Stratum,
        path: &mut Vec<usize>,
    ) -> Result<(), VegasError> {
        self.c.clear();
        self.d.clear();
        self.weight = grid.generate(rng, stratum, &mut self.c, &mut self.d, path);
        if !valid_weight(self.weight) {
            return Err(VegasError::InvalidWeight);
        }
        Ok(())
    }
}

struct SamplingWindow<'a> {
    grid: &'a Grid,
    allocation: &'a Allocation,
    seed: u64,
    offset: usize,
    len: usize,
}

impl SamplingWindow<'_> {
    fn chunks(&self) -> std::ops::Range<usize> {
        0..self.len.div_ceil(CHUNK_SIZE)
    }

    fn evaluate(
        &self,
        index: usize,
        mut integrand: impl FnMut(&Sample) -> f64,
    ) -> Result<Batch, VegasError> {
        let start = index * CHUNK_SIZE;
        let n = (self.len - start).min(CHUNK_SIZE);
        let mut batch = Batch::new(n);
        let mut sample = Sample::empty();
        let mut rng = VegasRng::fork(self.seed, ((self.offset + start) / CHUNK_SIZE) as u64);
        let mut draws = self.allocation.draws(self.offset + start);
        for _ in 0..n {
            let (mut stratum, train) = draws.next();
            let len = batch.paths.len();
            sample.draw(self.grid, &mut rng, &mut stratum, &mut batch.paths)?;
            if !train {
                batch.paths.truncate(len);
            }
            batch
                .values
                .push(weighted(sample.weight, integrand(&sample))?);
        }
        Ok(batch)
    }
}

struct Batch {
    paths: Vec<usize>,
    values: Vec<f64>,
}

impl Batch {
    fn new(n: usize) -> Self {
        Self {
            paths: Vec::new(),
            values: Vec::with_capacity(n),
        }
    }

    fn apply(self, grid: &mut Grid, mut observe: impl FnMut(f64) -> bool) -> usize {
        let mut path = self.paths.into_iter();
        let mut trained = 0;
        for value in self.values {
            if observe(value) {
                grid.train(&mut path, &Squared::new(value));
                trained += 1;
            }
        }
        debug_assert!(path.next().is_none());
        trained
    }
}

fn valid_weight(weight: f64) -> bool {
    weight.is_finite() && weight > 0.0
}

fn weighted(weight: f64, value: f64) -> Result<f64, VegasError> {
    let estimate = weight * value;
    if estimate.is_finite() {
        Ok(estimate)
    } else {
        Err(VegasError::NonFiniteValue)
    }
}

fn validate_damping(damping: f64) -> Result<(), VegasError> {
    if damping.is_finite() && damping >= 0.0 {
        Ok(())
    } else {
        Err(VegasError::InvalidDamping)
    }
}
