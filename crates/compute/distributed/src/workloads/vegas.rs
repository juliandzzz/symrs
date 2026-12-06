//! Distributed VEGAS on continuous unit cubes.

use rayon::prelude::*;
use symrs::math::{IterationEstimate, NumericalIntegrator, VegasError, VegasResult, VegasRng};

use crate::coordination::broadcast_root_result;
use crate::wire::{MAX_PAYLOAD, WireReader, WireWriter};
use crate::{CheckpointStore, Communicator, DistError, Result};

const RUN_KIND: u16 = 0x310;
const TRAINING_KIND: u16 = 0x311;
const CHECKPOINT_KIND: u16 = 0x312;
const BATCH_SIZE: usize = 512;
const WINDOW_BATCHES: usize = 64;

/// Rank-zero run configuration for a continuous unit-cube integral.
#[derive(Clone, Copy, Debug)]
pub struct DistributedVegasConfig {
    dimensions: usize,
    bins: usize,
    iterations: usize,
    samples_per_iteration: usize,
    damping: f64,
    seed: u64,
}

impl DistributedVegasConfig {
    /// Set the grid shape, total iteration target, global samples per iteration,
    /// map adaptation damping, and global seed. The workload validates these
    /// values collectively before starting.
    pub const fn new(
        dimensions: usize,
        bins: usize,
        iterations: usize,
        samples_per_iteration: usize,
        damping: f64,
        seed: u64,
    ) -> Self {
        Self {
            dimensions,
            bins,
            iterations,
            samples_per_iteration,
            damping,
            seed,
        }
    }

    fn validate(self) -> Result<()> {
        if self.dimensions == 0
            || self.bins == 0
            || self.dimensions.saturating_mul(self.bins) > MAX_PAYLOAD / size_of::<f64>()
        {
            return Err(vegas_error("invalid or oversized continuous grid shape"));
        }
        if self.iterations == 0
            || self.samples_per_iteration < 2
            || self
                .iterations
                .checked_mul(self.samples_per_iteration)
                .is_none()
        {
            return Err(vegas_error("invalid iteration or evaluation count"));
        }
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err(vegas_error("damping must be finite and nonnegative"));
        }
        Ok(())
    }

    fn identity(self, ranks: usize) -> [u64; 6] {
        [
            self.dimensions as u64,
            self.bins as u64,
            self.samples_per_iteration as u64,
            self.damping.to_bits(),
            self.seed,
            ranks as u64,
        ]
    }
}

/// Integrate over `[0, 1]^dimensions` with a globally adapted importance map.
///
/// Only rank zero supplies `config` and `checkpoint` and receives the result.
/// All ranks supply the same pure, thread-safe, unweighted integrand. Ranks
/// draw independent streams and merge training before every global map update.
/// This uses independent importance samples, not VEGAS+ stratum allocation.
///
/// A checkpoint is saved after every completed iteration. If it exists, the
/// run resumes to the requested total iteration count and includes old estimates.
/// Resume requires the same grid shape, sample budget, damping, seed, integrand
/// and rank count. The caller must ensure the integrand is unchanged. For the
/// same executable and rank count, the streams and reduction order do not
/// depend on Rayon scheduling. Changing rank count changes the streams.
///
/// # Errors
/// Returns an error on invalid configuration, a nonfinite weighted integrand,
/// invalid or incompatible checkpoint data, or checkpoint/transport failure.
pub fn distributed_vegas_integrate(
    comm: &impl Communicator,
    config: Option<&DistributedVegasConfig>,
    integrand: impl Fn(&[f64]) -> f64 + Sync,
    checkpoint: Option<&CheckpointStore>,
) -> Result<Option<VegasResult>> {
    let mut root = None;
    let start = broadcast_root_result(comm, || {
        let config = *config.ok_or_else(|| vegas_error("rank zero must supply a configuration"))?;
        config.validate()?;
        let state = State::start(config, comm.size(), checkpoint)?;
        let bytes = state.encode_start(config)?;
        root = Some((config, state));
        Ok(bytes)
    })?;
    let mut start = WireReader::new(RUN_KIND, &start)?;
    let iterations = read_count(&mut start)?;
    let completed = read_count(&mut start)?;
    let samples = read_count(&mut start)?;
    let seed = start.get_u64()?;
    let mut grid = import_grid(start.get_bytes()?)?;
    start.finish()?;
    let evaluations = rank_samples(samples, comm.size(), comm.rank());
    for iteration in completed..iterations {
        let seed = VegasRng::fork(seed, iteration as u64).next_u64();
        let seed = VegasRng::fork(seed, comm.rank() as u64).next_u64();
        let training = train_local(&grid, evaluations, seed, &integrand);
        let gathered = comm.gather_bytes(0, &encode_training(training))?;
        let next = broadcast_root_result(comm, || {
            let (config, state) = root.as_mut().expect("rank zero owns VEGAS state");
            let gathered = gathered.expect("rank zero receives all training");
            state.update(&gathered, *config)?;
            let grid = state.grid.export_grid();
            if let Some(store) = checkpoint {
                store.save(&state.encode_checkpoint(*config, comm.size(), &grid)?)?;
            }
            Ok(grid)
        })?;
        grid = import_grid(&next)?;
    }
    Ok(root.map(|(_, state)| combine_iterations(state.estimates)))
}

struct State {
    grid: NumericalIntegrator,
    estimates: Vec<IterationEstimate>,
}

impl State {
    fn start(
        config: DistributedVegasConfig,
        ranks: usize,
        checkpoint: Option<&CheckpointStore>,
    ) -> Result<Self> {
        if let Some(store) = checkpoint
            && store.exists()?
        {
            return Self::decode_checkpoint(config, ranks, &store.load()?);
        }
        Ok(Self {
            grid: NumericalIntegrator::continuous(config.dimensions, config.bins)
                .map_err(vegas_error)?,
            estimates: Vec::new(),
        })
    }

    fn update(&mut self, frames: &[Vec<u8>], config: DistributedVegasConfig) -> Result<()> {
        let mut estimate = empty_estimate();
        for (rank, frame) in frames.iter().enumerate() {
            let evaluations = rank_samples(config.samples_per_iteration, frames.len(), rank);
            let (trained, batch) = decode_training(frame, rank, evaluations)?;
            self.grid.merge(&trained).map_err(vegas_error)?;
            estimate = pool(estimate, batch);
        }
        self.grid.update(config.damping).map_err(vegas_error)?;
        self.estimates.push(estimate);
        Ok(())
    }

    fn encode_start(&self, config: DistributedVegasConfig) -> Result<Vec<u8>> {
        let mut wire = WireWriter::new(RUN_KIND);
        wire.put_u64(config.iterations as u64)?;
        wire.put_u64(self.estimates.len() as u64)?;
        wire.put_u64(config.samples_per_iteration as u64)?;
        wire.put_u64(config.seed)?;
        wire.put_bytes(&self.grid.export_grid())?;
        Ok(wire.finish())
    }

    fn encode_checkpoint(
        &self,
        config: DistributedVegasConfig,
        ranks: usize,
        grid: &[u8],
    ) -> Result<Vec<u8>> {
        let mut wire = WireWriter::new(CHECKPOINT_KIND);
        for field in config.identity(ranks) {
            wire.put_u64(field)?;
        }
        wire.put_u64(self.estimates.len() as u64)?;
        for estimate in &self.estimates {
            wire.put_f64(estimate.avg)?;
            wire.put_f64(estimate.err)?;
        }
        wire.put_bytes(grid)?;
        Ok(wire.finish())
    }

    fn decode_checkpoint(
        config: DistributedVegasConfig,
        ranks: usize,
        frame: &[u8],
    ) -> Result<Self> {
        let mut wire = WireReader::new(CHECKPOINT_KIND, frame)?;
        for field in config.identity(ranks) {
            if wire.get_u64()? != field {
                return Err(vegas_error(
                    "checkpoint configuration or rank count does not match",
                ));
            }
        }
        let completed = read_count(&mut wire)?;
        if completed > config.iterations {
            return Err(vegas_error(
                "checkpoint already exceeds the requested iteration target",
            ));
        }
        let mut estimates = Vec::new();
        for _ in 0..completed {
            estimates.push(read_estimate(&mut wire, config.samples_per_iteration)?);
        }
        let snapshot = wire.get_bytes()?;
        wire.finish()?;
        let mut grid = import_grid(snapshot)?;
        let probe = grid
            .sample(1, &mut VegasRng::new(config.seed))
            .map_err(vegas_error)?;
        if !probe[0].d.is_empty() || probe[0].c.len() != config.dimensions {
            return Err(vegas_error(
                "checkpoint grid does not match the continuous domain",
            ));
        }
        // The opaque upstream snapshot must contain a finished map, not pending training.
        grid.update(0.0).map_err(vegas_error)?;
        if grid.export_grid() != snapshot {
            return Err(vegas_error("checkpoint grid contains unfinished training"));
        }
        Ok(Self { grid, estimates })
    }
}

fn rank_samples(samples: usize, ranks: usize, rank: usize) -> usize {
    samples / ranks + usize::from(rank < samples % ranks)
}

fn train_local(
    grid: &NumericalIntegrator,
    evaluations: usize,
    seed: u64,
    integrand: &(impl Fn(&[f64]) -> f64 + Sync),
) -> Result<(NumericalIntegrator, IterationEstimate)> {
    let train_batch = |batch: usize| {
        let count = (evaluations - batch * BATCH_SIZE).min(BATCH_SIZE);
        let mut rng = VegasRng::fork(seed, batch as u64);
        let mut training = grid.clone();
        let samples = grid.sample(count, &mut rng)?;
        let values: Vec<_> = samples.iter().map(|sample| integrand(&sample.c)).collect();
        let estimate = training.add_training_samples(&samples, &values)?;
        Ok::<_, VegasError>((training, estimate))
    };
    let batches = evaluations.div_ceil(BATCH_SIZE);
    let mut training = grid.clone();
    let mut estimate = empty_estimate();
    // Fixed batches and ordered collection keep reduction independent of Rayon scheduling.
    for offset in (0..batches).step_by(WINDOW_BATCHES) {
        let window = offset..(offset + WINDOW_BATCHES).min(batches);
        let results: Vec<_> = if window.len() == 1 {
            window.map(train_batch).collect()
        } else {
            window.into_par_iter().map(train_batch).collect()
        };
        for result in results {
            let (trained, partial) = result.map_err(vegas_error)?;
            training
                .merge(&trained)
                .expect("local batches start from the same grid");
            estimate = pool(estimate, partial);
        }
    }
    Ok((training, estimate))
}

fn encode_training(result: Result<(NumericalIntegrator, IterationEstimate)>) -> Vec<u8> {
    let mut wire = WireWriter::new(TRAINING_KIND);
    let result = result.and_then(|(grid, estimate)| {
        wire.put_u8(1)?;
        wire.put_f64(estimate.avg)?;
        wire.put_f64(estimate.err)?;
        wire.put_bytes(&grid.export_grid())?;
        Ok(())
    });
    if let Err(error) = result {
        // Send a bounded error through the same gather so failed ranks do not skip it.
        let message = error.to_string();
        wire = WireWriter::new(TRAINING_KIND);
        wire.put_u8(0).expect("status fits a fresh frame");
        wire.put_bytes(&message.as_bytes()[..message.floor_char_boundary(4096)])
            .expect("bounded error fits the training frame");
    }
    wire.finish()
}

fn decode_training(
    frame: &[u8],
    rank: usize,
    evaluations: usize,
) -> Result<(NumericalIntegrator, IterationEstimate)> {
    let mut wire = WireReader::new(TRAINING_KIND, frame)?;
    let result = match wire.get_u8()? {
        0 => {
            let message = std::str::from_utf8(wire.get_bytes()?).map_err(vegas_error)?;
            Err(DistError::Peer {
                rank,
                message: message.to_owned(),
            })
        }
        1 => {
            let estimate = read_estimate(&mut wire, evaluations)?;
            Ok((import_grid(wire.get_bytes()?)?, estimate))
        }
        _ => return Err(vegas_error("invalid training record tag")),
    };
    wire.finish()?;
    result
}

fn read_estimate(wire: &mut WireReader<'_>, evaluations: usize) -> Result<IterationEstimate> {
    let avg = wire.get_f64()?;
    let err = wire.get_f64()?;
    if !avg.is_finite() || !err.is_finite() || err < 0.0 {
        return Err(vegas_error("invalid iteration statistics"));
    }
    Ok(IterationEstimate {
        avg,
        err,
        evaluations,
    })
}

fn read_count(wire: &mut WireReader<'_>) -> Result<usize> {
    usize::try_from(wire.get_u64()?).map_err(vegas_error)
}

fn import_grid(bytes: &[u8]) -> Result<NumericalIntegrator> {
    NumericalIntegrator::import_grid(bytes).map_err(vegas_error)
}

fn vegas_error(error: impl std::fmt::Display) -> DistError {
    DistError::Workload(format!("distributed VEGAS: {error}"))
}

fn empty_estimate() -> IterationEstimate {
    IterationEstimate {
        avg: 0.0,
        err: 0.0,
        evaluations: 0,
    }
}

fn pool(left: IterationEstimate, right: IterationEstimate) -> IterationEstimate {
    if left.evaluations == 0 {
        return right;
    }
    if right.evaluations == 0 {
        return left;
    }
    let evaluations = left.evaluations + right.evaluations;
    let scale = left
        .avg
        .abs()
        .max(right.avg.abs())
        .max(left.err)
        .max(right.err);
    if scale == 0.0 {
        return IterationEstimate {
            evaluations,
            ..empty_estimate()
        };
    }
    let weight_left = left.evaluations as f64 / evaluations as f64;
    let weight_right = right.evaluations as f64 / evaluations as f64;
    let avg_left = left.avg / scale;
    let avg_right = right.avg / scale;
    let avg = (avg_left * weight_left + avg_right * weight_right).clamp(-1.0, 1.0) * scale;
    // Combine within-batch and between-batch second moments without squaring raw values.
    let within_left = left.err / scale * (weight_left * (left.evaluations - 1) as f64).sqrt();
    let within_right = right.err / scale * (weight_right * (right.evaluations - 1) as f64).sqrt();
    let between = (avg_right - avg_left) * (weight_left * weight_right).sqrt();
    let err = (within_left.hypot(within_right).hypot(between) / ((evaluations - 1) as f64).sqrt())
        .min(1.0)
        * scale;
    IterationEstimate {
        avg,
        err,
        evaluations,
    }
}

fn combine_iterations(iterations: Vec<IterationEstimate>) -> VegasResult {
    let weighted = iterations.iter().filter(|estimate| estimate.err > 0.0);
    let evaluations = iterations.iter().map(|estimate| estimate.evaluations).sum();
    let (avg, err, chi_sq, dof) =
        if let Some(min_err) = weighted.clone().map(|e| e.err).reduce(f64::min) {
            let mut avg = 0.0_f64;
            let mut total_weight = 0.0;
            for estimate in weighted.clone() {
                let weight = (min_err / estimate.err).powi(2);
                if weight > 0.0 {
                    total_weight += weight;
                    let scale = avg.abs().max(estimate.avg.abs());
                    if scale > 0.0 {
                        let mean = avg / scale;
                        avg = (mean + (weight / total_weight) * (estimate.avg / scale - mean))
                            .clamp(-1.0, 1.0)
                            * scale;
                    }
                }
            }
            let dof = weighted.clone().count() - 1;
            let chi_sq = weighted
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
            (avg, min_err / total_weight.sqrt(), chi_sq, dof)
        } else {
            let estimate = iterations
                .iter()
                .fold(empty_estimate(), |pooled, estimate| {
                    pool(
                        pooled,
                        IterationEstimate {
                            evaluations: 1,
                            ..*estimate
                        },
                    )
                });
            (estimate.avg, estimate.err, 0.0, 0)
        };
    VegasResult {
        avg,
        err,
        chi_sq,
        chi_sq_per_dof: if dof == 0 { 0.0 } else { chi_sq / dof as f64 },
        evaluations,
        iterations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_recovers_between_batch_variance_with_unequal_sample_counts() {
        let left = IterationEstimate {
            avg: 0.0,
            err: 0.0,
            evaluations: 1,
        };
        let right = IterationEstimate {
            avg: 4.0,
            err: (4.0_f64 / 3.0).sqrt(),
            evaluations: 3,
        };
        let combined = pool(left, right); // Observations [0] and [2, 4, 6].
        assert_eq!(combined.evaluations, 4);
        assert_eq!(combined.avg, 3.0);
        let expected = (20.0_f64 / 12.0).sqrt();
        assert!((combined.err - expected).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn rejects_a_well_formed_checkpoint_with_the_wrong_grid_dimension() {
        let config = DistributedVegasConfig::new(4, 32, 1, 16, 1.5, 0);
        let state = State {
            grid: NumericalIntegrator::continuous(2, 32).unwrap(),
            estimates: vec![],
        };
        let bytes = state
            .encode_checkpoint(config, 1, &state.grid.export_grid())
            .unwrap();
        let error = State::decode_checkpoint(config, 1, &bytes).err().unwrap();
        assert!(error.to_string().contains("checkpoint grid does not match"));
    }
}
