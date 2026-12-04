//! Distributed rule-based integration over an ordered batch.

use symrs_core::{Expr, Symbol};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, IntegrateStop, integrate};

use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::codecs::{expr_codec, pair_codec};
use crate::wire::{Codec, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

const RESULT_KIND: u16 = 0x412;

/// The exact outcome and termination reason of one integration attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedIntegral {
    outcome: IntegrateOutcome,
    stop: Option<IntegrateStop>,
}

impl DistributedIntegral {
    /// The full or partial primitive, or an unsolved result.
    pub fn outcome(&self) -> &IntegrateOutcome {
        &self.outcome
    }

    /// The first unresolved reason, absent for a solved integral.
    pub fn stop(&self) -> Option<IntegrateStop> {
        self.stop
    }
}

/// Integrates independent expressions using the same options on each rank.
///
/// Only rank 0 supplies items and receives the ordered results. Rule tracing
/// and post-hoc verification are disabled because neither changes the outcome.
/// Remote inputs and outputs must fit the canonical [`crate::wire::codecs`] limits;
/// rank-zero chunks do not serialize expressions.
///
/// # Errors
/// Expression transport and integration failures are reported collectively;
/// communicator failures are returned when encountered. Partial and unsolved
/// integrals are outcomes, not errors.
pub fn distributed_integrate_batch(
    comm: &(impl Communicator + ?Sized),
    items: &[(Expr, Symbol)],
    options: &IntegrateOptions,
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<DistributedIntegral>>> {
    let options = options
        .with_trace(false)
        .with_verification(symrs_integrate::VerificationMode::Off);
    distributed_rayon_map(
        comm,
        items,
        pair_codec::<Expr, Symbol>(),
        |(expr, var)| {
            let result = integrate(expr, var, &options)
                .map_err(|error| DistError::Workload(error.to_string()))?;
            Ok(DistributedIntegral {
                outcome: result.outcome().clone(),
                stop: result.stop(),
            })
        },
        Codec::new(encode_integral, decode_integral),
        schedule,
    )
}

fn encode_integral(result: &DistributedIntegral) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(RESULT_KIND);
    let stop = match result.stop {
        None => 0,
        Some(IntegrateStop::NoRule) => 1,
        Some(IntegrateStop::Cycle) => 2,
        Some(IntegrateStop::DepthLimit) => 3,
        Some(IntegrateStop::NodeLimit) => 4,
        Some(IntegrateStop::StepLimit) => 5,
        Some(IntegrateStop::MatchLimit) => 6,
    };
    writer.put_u8(stop)?;
    match &result.outcome {
        IntegrateOutcome::Solved(expr) | IntegrateOutcome::Partial(expr) => {
            writer.put_u8(1)?;
            writer.put_bytes(&expr_codec().encode(expr)?)?;
        }
        IntegrateOutcome::Unsolved => writer.put_u8(0)?,
    }
    Ok(writer.finish())
}

fn decode_integral(bytes: &[u8]) -> Result<DistributedIntegral> {
    let mut reader = WireReader::new(RESULT_KIND, bytes)?;
    let stop = match reader.get_u8()? {
        0 => None,
        1 => Some(IntegrateStop::NoRule),
        2 => Some(IntegrateStop::Cycle),
        3 => Some(IntegrateStop::DepthLimit),
        4 => Some(IntegrateStop::NodeLimit),
        5 => Some(IntegrateStop::StepLimit),
        6 => Some(IntegrateStop::MatchLimit),
        _ => return Err(DistError::Workload("invalid integration stop tag".into())),
    };
    let outcome = match (reader.get_u8()?, stop) {
        (1, None) => IntegrateOutcome::Solved(expr_codec().decode(reader.get_bytes()?)?),
        (1, Some(_)) => IntegrateOutcome::Partial(expr_codec().decode(reader.get_bytes()?)?),
        (0, Some(_)) => IntegrateOutcome::Unsolved,
        _ => {
            return Err(DistError::Workload(
                "invalid integration outcome tag".into(),
            ));
        }
    };
    reader.finish()?;
    Ok(DistributedIntegral { outcome, stop })
}
