//! Dense Transformer training costs under tensor, sequence, and pipeline parallelism.
//!
//! One replica trains a stack of identical blocks with one microbatch shape. Each block
//! has dense, unmasked multi-head self-attention (no grouped-query attention), a two-matrix
//! feed-forward network, and two residual adds. The workload covers forward and backward
//! only. FLOPs count two per multiply-add in the six GEMMs (QKV, QKᵀ, PV, output
//! projection, and both feed-forward projections) and one per forward residual add.
//! Backward uses two adjoint GEMMs per forward GEMM; residual adjoints copy gradients.
//!
//! HBM is a streamed operand model, not a memory-capacity or hardware prediction:
//! each GEMM reads both inputs once and writes its result once, including materialized
//! attention scores and probabilities as separate tensors. Each adjoint reads
//! its own two inputs and writes a result. Each residual add reads two arrays and
//! writes one; its backward reads one and writes two distinct gradient arrays.
//! No cross-kernel cache reuse, kernel fusion, or recomputation is modeled. Both FLOPs
//! and HBM exclude the other kernels (normalization, softmax, nonlinearities, gradient
//! accumulation), embeddings, heads outside the block stack, optimizer work, and
//! communication/reduction buffer traffic. Network bytes are accounted separately.
//!
//! Within each pipeline stage, tensor parallelism (TP) splits attention by whole heads
//! and the feed-forward intermediate width by rank. The QKV and feed-forward input
//! projections are column-parallel, and their output projections are row-parallel.
//! Without sequence parallelism (SP), residual-region activations are replicated and
//! two all-reduces per layer combine row-parallel outputs in forward, or
//! column-parallel input gradients in backward. With SP, the residual region is
//! split over sequence positions; the attention kernels still see the full sequence.
//! Forward all-gathers before column-parallel projections and reduce-scatters after
//! row-parallel projections; backward reverses these operations. The gathered forward
//! inputs are saved for weight gradients, so backward does not gather them again.
//!
//! Pipeline parallelism (PP) uses equal block partitions, a non-interleaved GPipe
//! flush (all forwards, then all backwards), and matching TP lanes across stages.
//! Each lane ships one residual-region tensor per microbatch over each adjacent stage
//! boundary, forward for activations and backward for activation gradients.

use std::num::NonZeroU64;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use symrs::{Expr, ExprError};
use thiserror::Error;

/// Shape, storage width, and layout of one training replica.
pub struct TrainingRun {
    /// Total number of Transformer blocks.
    pub layers: Expr,
    /// Residual-stream width.
    pub hidden: Expr,
    /// Intermediate width of the feed-forward network.
    pub feed_forward: Expr,
    /// Number of attention heads.
    pub heads: Expr,
    /// Sequence length, per example.
    pub sequence: Expr,
    /// Number of examples per microbatch.
    pub microbatch_size: Expr,
    /// Number of microbatches in one forward/backward pipeline flush.
    pub microbatches: Expr,
    /// Bytes per tensor element, uniform for weights, activations, gradients, and payloads.
    pub bytes_per_element: Expr,
    /// Tensor-parallel ranks per stage.
    pub tensor_parallel: NonZeroU64,
    /// Number of pipeline stages.
    pub pipeline_parallel: NonZeroU64,
    /// Shard residual-region tensors over sequence positions across the TP ranks.
    pub sequence_parallel: bool,
}

/// Rates per rank, in FLOP/s or bytes/s. All ranks are modeled with identical rates.
pub struct Rates {
    /// Compute throughput for the modeled FLOPs.
    pub compute: Expr,
    /// Aggregate HBM bandwidth, shared by reads and writes.
    pub hbm: Expr,
    /// Full-duplex network bandwidth in each direction, shared by TP and PP.
    pub network: Expr,
}

/// Validated cost expressions for a training run, before hardware rates are applied.
pub struct TrainingCosts {
    forward: KernelWork,
    backward: KernelWork,
    tensor: RingTraffic,
    pipeline_payload: Expr,
    microbatches: Expr,
    tensor_parallel: NonZeroU64,
    pipeline_parallel: NonZeroU64,
}

/// Separate forward/backward work in the scope selected by the query.
pub struct Work {
    /// Forward kernel work.
    pub forward: KernelWork,
    /// Backward kernel work.
    pub backward: KernelWork,
    /// Ring traffic in **each** phase (the two phases have equal totals).
    pub tensor_per_phase: RingTraffic,
    /// Activation transfers in forward.
    pub pipeline_forward: PipelineTraffic,
    /// Activation gradient transfers in backward.
    pub pipeline_backward: PipelineTraffic,
}

/// Compute and streamed HBM work; HBM reads and writes are separate.
pub struct KernelWork {
    /// Floating-point operations.
    pub flops: Expr,
    /// Bytes read from HBM.
    pub hbm_read_bytes: Expr,
    /// Bytes written to HBM.
    pub hbm_write_bytes: Expr,
}

/// Endpoint counts and wire volume for the TP ring.
///
/// For `T` ranks and a full `A`-byte tensor, an all-gather or reduce-scatter takes
/// `T - 1` rounds and sends (and receives) `(T - 1) A / T` bytes per rank. An
/// all-reduce is their composition and doubles both the rounds and bytes. At `T = 1`,
/// identity calls are elided. Traffic counts rank participation, not distinct groups.
pub struct RingTraffic {
    /// Active all-reduce calls counted once per participating rank.
    pub all_reduce_calls: Expr,
    /// Active all-gather calls counted once per participating rank.
    pub all_gather_calls: Expr,
    /// Active reduce-scatter calls counted once per participating rank.
    pub reduce_scatter_calls: Expr,
    /// Count of ring rounds per rank (summed over ranks in a global query).
    pub rounds: Expr,
    /// Bytes sent, equal to bytes received; not their sum.
    pub bytes_per_direction: Expr,
}

/// PP point-to-point messages and payload bytes in each direction.
pub struct PipelineTraffic {
    /// Number of sends.
    pub sends: Expr,
    /// Number of receives.
    pub receives: Expr,
    /// Outgoing bytes.
    pub sent_bytes: Expr,
    /// Incoming bytes.
    pub received_bytes: Expr,
}

/// Resource service times for one paced pipeline slot, in seconds.
pub struct ServiceTimes {
    /// FLOPs divided by compute throughput.
    pub compute: Expr,
    /// Read plus written bytes divided by aggregate HBM bandwidth.
    pub hbm: Expr,
    /// Maximum of sent and received bytes divided by per-direction network bandwidth.
    pub network: Expr,
}

/// Ideal-overlap roofline for one forward/backward flush.
pub struct Roofline {
    /// Resource service times for a forward slot.
    pub forward: ServiceTimes,
    /// Resource service times for a backward slot.
    pub backward: ServiceTimes,
    /// Fraction of equally paced slots per phase in which a stage is idle.
    pub bubble_fraction: Expr,
    /// Predicted step seconds in this paced, ideal-overlap abstraction.
    pub step_seconds: Expr,
}

/// Invalid model input or an expression construction error.
#[derive(Debug, Error)]
pub enum RooflineError {
    /// A known scalar violates its positivity or integrality requirement.
    #[error("{field} must be {requirement}")]
    InvalidScalar {
        /// Field name.
        field: &'static str,
        /// Expected scalar domain.
        requirement: &'static str,
    },
    /// A known shape cannot be split evenly.
    #[error("{dimension} must be divisible by {divisor}")]
    Indivisible {
        /// Name of the dimension being partitioned.
        dimension: &'static str,
        /// Name of the partition count.
        divisor: &'static str,
    },
    /// The requested stage is outside the configured pipeline.
    #[error("stage {stage} is outside 0..{stages}")]
    StageOutOfRange {
        /// Requested zero-based stage.
        stage: u64,
        /// Number of stages.
        stages: u64,
    },
    /// The CAS rejected a formula construction.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl TrainingRun {
    /// Builds exact cost expressions for this run.
    ///
    /// All shape dimensions and the microbatch count must be positive integers, and
    /// storage width must be positive real. Layers divide evenly across stages; hidden
    /// width divides evenly across heads; heads and feed-forward width divide evenly
    /// across TP ranks. SP also requires sequence length divisible by TP degree.
    /// These restrictions apply to all substitutions for symbolic inputs.
    ///
    /// # Errors
    /// Returns an error if the known rational inputs violate those restrictions. The
    /// caller must satisfy the same restrictions for inputs not known to be rational.
    pub fn costs(&self) -> Result<TrainingCosts, RooflineError> {
        self.validate()?;
        let layers = Expr::mul([
            self.layers.clone(),
            reciprocal_degree(self.pipeline_parallel),
        ]);
        let tokens = Expr::mul([self.microbatch_size.clone(), self.sequence.clone()]);
        let activation = Expr::mul([tokens.clone(), self.hidden.clone()]);
        let activation_per_rank = if self.sequence_parallel {
            Expr::mul([activation.clone(), reciprocal_degree(self.tensor_parallel)])
        } else {
            activation.clone()
        };
        let (forward, backward) =
            self.kernel_work(&layers, &tokens, &activation, &activation_per_rank);
        let tensor_payload = Expr::mul([self.bytes_per_element.clone(), activation]);
        Ok(TrainingCosts {
            forward,
            backward,
            tensor: ring_traffic(
                layers,
                tensor_payload,
                self.tensor_parallel,
                self.sequence_parallel,
            ),
            pipeline_payload: Expr::mul([self.bytes_per_element.clone(), activation_per_rank]),
            microbatches: self.microbatches.clone(),
            tensor_parallel: self.tensor_parallel,
            pipeline_parallel: self.pipeline_parallel,
        })
    }

    fn validate(&self) -> Result<(), RooflineError> {
        for (field, value) in [
            ("layers", &self.layers),
            ("hidden", &self.hidden),
            ("feed_forward", &self.feed_forward),
            ("heads", &self.heads),
            ("sequence", &self.sequence),
            ("microbatch_size", &self.microbatch_size),
            ("microbatches", &self.microbatches),
        ] {
            validate_positive(field, value, true)?;
        }
        validate_positive("bytes_per_element", &self.bytes_per_element, false)?;
        let tp = Expr::integer(self.tensor_parallel.get());
        let pp = Expr::integer(self.pipeline_parallel.get());
        for ((dimension, extent), (divisor, parts)) in [
            (("layers", &self.layers), ("pipeline_parallel", &pp)),
            (("hidden", &self.hidden), ("heads", &self.heads)),
            (("heads", &self.heads), ("tensor_parallel", &tp)),
            (
                ("feed_forward", &self.feed_forward),
                ("tensor_parallel", &tp),
            ),
        ] {
            validate_divisibility(dimension, extent, divisor, parts)?;
        }
        if self.sequence_parallel {
            validate_divisibility("sequence", &self.sequence, "tensor_parallel", &tp)?;
        }
        Ok(())
    }

    fn kernel_work(
        &self,
        layers: &Expr,
        tokens: &Expr,
        activation: &Expr,
        activation_per_rank: &Expr,
    ) -> (KernelWork, KernelWork) {
        let inverse_tp = reciprocal_degree(self.tensor_parallel);
        let weights = Expr::mul([
            self.hidden.clone(),
            Expr::add([scaled(4, &self.hidden), scaled(2, &self.feed_forward)]),
        ]);
        let gemm_flops = Expr::mul([
            inverse_tp.clone(),
            Expr::add([
                Expr::mul([Expr::integer(2), tokens.clone(), weights.clone()]),
                Expr::mul([Expr::integer(4), activation.clone(), self.sequence.clone()]),
            ]),
        ]);
        let feed_forward_elements = Expr::mul([tokens.clone(), self.feed_forward.clone()]);
        let attention_elements =
            Expr::mul([tokens.clone(), self.sequence.clone(), self.heads.clone()]);
        let gemm_writes = Expr::add([
            scaled(2, activation),
            Expr::mul([
                inverse_tp.clone(),
                Expr::add([
                    scaled(4, activation),
                    feed_forward_elements,
                    attention_elements,
                ]),
            ]),
        ]);
        let gemm_reads = Expr::add([gemm_writes.clone(), Expr::mul([inverse_tp, weights])]);
        // For C = A B, the two adjoints read A, B and dC twice; they write dA and dB.
        let adjoint_reads = Expr::add([gemm_reads.clone(), scaled(2, &gemm_writes)]);
        let residual_elements = scaled(2, activation_per_rank);
        let byte_scale = Expr::mul([layers.clone(), self.bytes_per_element.clone()]);
        let bytes = |gemms: Expr, residuals: u32| {
            Expr::mul([
                byte_scale.clone(),
                Expr::add([gemms, scaled(residuals, &residual_elements)]),
            ])
        };
        (
            KernelWork {
                flops: Expr::mul([
                    layers.clone(),
                    Expr::add([gemm_flops.clone(), residual_elements.clone()]),
                ]),
                hbm_read_bytes: bytes(gemm_reads.clone(), 2),
                hbm_write_bytes: bytes(gemm_writes, 1),
            },
            KernelWork {
                flops: Expr::mul([layers.clone(), scaled(2, &gemm_flops)]),
                hbm_read_bytes: bytes(adjoint_reads, 1),
                hbm_write_bytes: bytes(gemm_reads, 2),
            },
        )
    }
}

impl TrainingCosts {
    /// Returns work for one TP lane at the given zero-based stage, for one microbatch.
    ///
    /// # Errors
    /// Returns an error if the stage is outside the pipeline.
    pub fn rank_microbatch(&self, stage: u64) -> Result<Work, RooflineError> {
        let stages = self.pipeline_parallel.get();
        if stage >= stages {
            return Err(RooflineError::StageOutOfRange { stage, stages });
        }
        Ok(self.work(
            &Expr::integer(1),
            Expr::integer(u8::from(stage + 1 < stages)),
            Expr::integer(u8::from(stage > 0)),
        ))
    }

    /// Returns work over all ranks and all microbatches in one replica.
    ///
    /// Each PP transfer contributes one send and one receive, not two sends. Ring
    /// call and round totals sum over participating ranks; divide by TP degree to
    /// obtain counts over distinct TP groups. Wire bytes are endpoint totals, not
    /// interconnect-hop volume.
    pub fn global_step(&self) -> Work {
        let stages = self.pipeline_parallel.get();
        let lane_microbatches = Expr::mul([
            self.microbatches.clone(),
            Expr::integer(self.tensor_parallel.get()),
        ]);
        let rank_microbatches = Expr::mul([lane_microbatches.clone(), Expr::integer(stages)]);
        let transfers = Expr::mul([lane_microbatches, Expr::integer(stages - 1)]);
        self.work(&rank_microbatches, transfers.clone(), transfers)
    }

    /// Applies a phase-wise, ideal-overlap roofline to the non-interleaved flush.
    ///
    /// With `M` microbatches and `P` stages, each phase has `M + P - 1` paced slots.
    /// Slot time is the maximum of compute, HBM and network service times on the
    /// busiest stage. Sending and receiving can overlap; in either direction TP
    /// and PP use the same bandwidth budget. Each phase has one PP edge worth of
    /// traffic in the busiest direction if `P > 1`, and none otherwise. This
    /// bandwidth-only model ignores startup latency, contention outside each rank,
    /// and dependency constraints on overlap within a slot; it does not predict
    /// an attainable runtime for any particular device or implementation.
    ///
    /// # Errors
    /// Rejects known nonpositive rates or reports an expression construction error.
    /// Symbolic rates must specialize to positive real values.
    pub fn ideal_overlap(&self, rates: &Rates) -> Result<Roofline, RooflineError> {
        for (field, rate) in [
            ("compute", &rates.compute),
            ("hbm", &rates.hbm),
            ("network", &rates.network),
        ] {
            validate_positive(field, rate, false)?;
        }
        let compute = Expr::pow(rates.compute.clone(), -1)?;
        let hbm = Expr::pow(rates.hbm.clone(), -1)?;
        let busiest_bytes = if self.pipeline_parallel.get() == 1 {
            self.tensor.bytes_per_direction.clone()
        } else {
            Expr::add([
                self.tensor.bytes_per_direction.clone(),
                self.pipeline_payload.clone(),
            ])
        };
        let network = Expr::mul([busiest_bytes, Expr::pow(rates.network.clone(), -1)?]);
        let service = |work: &KernelWork| ServiceTimes {
            compute: Expr::mul([work.flops.clone(), compute.clone()]),
            hbm: Expr::mul([
                hbm.clone(),
                Expr::add([work.hbm_read_bytes.clone(), work.hbm_write_bytes.clone()]),
            ]),
            network: network.clone(),
        };
        let forward = service(&self.forward);
        let backward = service(&self.backward);
        let idle = Expr::integer(self.pipeline_parallel.get() - 1);
        let slots = Expr::add([self.microbatches.clone(), idle.clone()]);
        let step_seconds = Expr::mul([
            slots.clone(),
            Expr::add([forward.slot_seconds()?, backward.slot_seconds()?]),
        ]);
        let bubble_fraction = Expr::mul([idle, Expr::pow(slots, -1)?]);
        Ok(Roofline {
            forward,
            backward,
            bubble_fraction,
            step_seconds,
        })
    }

    fn work(&self, multiplier: &Expr, sends: Expr, receives: Expr) -> Work {
        let many = |value: &Expr| Expr::mul([value.clone(), multiplier.clone()]);
        let kernel = |kernel: &KernelWork| KernelWork {
            flops: many(&kernel.flops),
            hbm_read_bytes: many(&kernel.hbm_read_bytes),
            hbm_write_bytes: many(&kernel.hbm_write_bytes),
        };
        let pipeline = |sends: Expr, receives: Expr| PipelineTraffic {
            sent_bytes: Expr::mul([sends.clone(), self.pipeline_payload.clone()]),
            received_bytes: Expr::mul([receives.clone(), self.pipeline_payload.clone()]),
            sends,
            receives,
        };
        Work {
            forward: kernel(&self.forward),
            backward: kernel(&self.backward),
            tensor_per_phase: RingTraffic {
                all_reduce_calls: many(&self.tensor.all_reduce_calls),
                all_gather_calls: many(&self.tensor.all_gather_calls),
                reduce_scatter_calls: many(&self.tensor.reduce_scatter_calls),
                rounds: many(&self.tensor.rounds),
                bytes_per_direction: many(&self.tensor.bytes_per_direction),
            },
            pipeline_forward: pipeline(sends.clone(), receives.clone()),
            pipeline_backward: pipeline(receives, sends),
        }
    }
}

impl ServiceTimes {
    fn slot_seconds(&self) -> Result<Expr, ExprError> {
        real_max(
            real_max(self.compute.clone(), self.hbm.clone())?,
            self.network.clone(),
        )
    }
}

fn ring_traffic(layers: Expr, payload: Expr, degree: NonZeroU64, sp: bool) -> RingTraffic {
    let peers = degree.get() - 1;
    let sites = scaled(2 * u32::from(peers > 0), &layers);
    let zero = Expr::integer(0);
    let (all_reduce_calls, all_gather_calls, reduce_scatter_calls) = if sp {
        (zero, sites.clone(), sites)
    } else {
        (sites, zero.clone(), zero)
    };
    let ring_halves = Expr::add([
        scaled(2, &all_reduce_calls),
        all_gather_calls.clone(),
        reduce_scatter_calls.clone(),
    ]);
    let rounds = Expr::mul([ring_halves, Expr::integer(peers)]);
    let bytes_per_direction = Expr::mul([rounds.clone(), payload, reciprocal_degree(degree)]);
    RingTraffic {
        all_reduce_calls,
        all_gather_calls,
        reduce_scatter_calls,
        rounds,
        bytes_per_direction,
    }
}

fn validate_positive(
    field: &'static str,
    value: &Expr,
    integer: bool,
) -> Result<(), RooflineError> {
    if value
        .as_rational()
        .is_some_and(|x| !x.is_positive() || (integer && !x.is_integer()))
    {
        let requirement = if integer {
            "a positive integer"
        } else {
            "positive"
        };
        return Err(RooflineError::InvalidScalar { field, requirement });
    }
    Ok(())
}

fn validate_divisibility(
    dimension: &'static str,
    extent: &Expr,
    divisor: &'static str,
    parts: &Expr,
) -> Result<(), RooflineError> {
    if let (Some(extent), Some(parts)) = (extent.as_rational(), parts.as_rational())
        && !(extent / parts).is_integer()
    {
        return Err(RooflineError::Indivisible { dimension, divisor });
    }
    Ok(())
}

fn scaled(coefficient: u32, value: &Expr) -> Expr {
    Expr::mul([Expr::integer(coefficient), value.clone()])
}

fn reciprocal_degree(degree: NonZeroU64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(BigInt::from(1), degree.get().into()))
}

fn real_max(a: Expr, b: Expr) -> Result<Expr, ExprError> {
    // For real inputs, sqrt((a - b)^2) is |a - b| and specializes exactly on rationals.
    let half = BigRational::new(1.into(), 2.into());
    let difference = Expr::add([a.clone(), Expr::mul([Expr::integer(-1), b.clone()])]);
    let distance = Expr::pow_rational(Expr::pow(difference, 2)?, half.clone())?;
    Ok(Expr::mul([
        Expr::from_normalized_rational(half),
        Expr::add([a, b, distance]),
    ]))
}

#[cfg(test)]
mod tests;
