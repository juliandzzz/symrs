//! Distributed elementary and special-function integration over an ordered batch.

use symrs::math::risch::{RischError, RischOutcome, integrate_liouvillian};
use symrs_core::{ActiveCancellation, Expr, Symbol};

use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::codecs::{expr_codec, pair_codec};
use crate::wire::{Codec, WireError, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

const RESULT_KIND: u16 = 0x413;

/// The decision for one integrand, without the local tower or proof payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DistributedIntegral {
    Elementary(Expr),
    Special(Expr),
    /// A proof excludes an elementary primitive and no special primitive was found.
    NonElementary,
    /// The engine could not decide elementary integrability.
    Unsupported,
    Cancelled,
}

/// Integrates independent expressions with [`integrate_liouvillian`].
///
/// Only rank zero supplies items and receives the ordered results. Remote inputs
/// and outputs must fit the canonical [`crate::wire::codecs`] limits.
///
/// # Errors
/// Transport, codec and computation failures are errors. Cancellation and
/// unsupported inputs are reported as individual outcomes.
pub fn distributed_integrate_batch(
    comm: &(impl Communicator + ?Sized),
    items: &[(Expr, Symbol)],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<DistributedIntegral>>> {
    let active = ActiveCancellation::snapshot();
    distributed_rayon_map(
        comm,
        items,
        pair_codec::<Expr, Symbol>(),
        |(expr, var)| active.enter(|| integrate(expr, var)),
        Codec::new(encode_integral, decode_integral),
        schedule,
    )
}

fn integrate(expr: &Expr, var: &Symbol) -> Result<DistributedIntegral> {
    match integrate_liouvillian(expr, var) {
        Ok(RischOutcome::Elementary(value)) => Ok(DistributedIntegral::Elementary(value)),
        Ok(RischOutcome::Special(value)) => Ok(DistributedIntegral::Special(value)),
        Ok(RischOutcome::ProvablyNonElementary(_)) => Ok(DistributedIntegral::NonElementary),
        Ok(RischOutcome::Unsupported(_)) => Ok(DistributedIntegral::Unsupported),
        Err(RischError::Cancelled(_)) => Ok(DistributedIntegral::Cancelled),
        Err(error) => Err(DistError::Workload(error.to_string())),
    }
}

fn encode_integral(result: &DistributedIntegral) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(RESULT_KIND);
    match result {
        DistributedIntegral::Elementary(expr) => {
            writer.put_u8(0)?;
            writer.put_bytes(&expr_codec().encode(expr)?)?;
        }
        DistributedIntegral::Special(expr) => {
            writer.put_u8(1)?;
            writer.put_bytes(&expr_codec().encode(expr)?)?;
        }
        DistributedIntegral::NonElementary => writer.put_u8(2)?,
        DistributedIntegral::Unsupported => writer.put_u8(3)?,
        DistributedIntegral::Cancelled => writer.put_u8(4)?,
    }
    Ok(writer.finish())
}

fn decode_integral(bytes: &[u8]) -> Result<DistributedIntegral> {
    let mut reader = WireReader::new(RESULT_KIND, bytes)?;
    let result = match reader.get_u8()? {
        0 => DistributedIntegral::Elementary(expr_codec().decode(reader.get_bytes()?)?),
        1 => DistributedIntegral::Special(expr_codec().decode(reader.get_bytes()?)?),
        2 => DistributedIntegral::NonElementary,
        3 => DistributedIntegral::Unsupported,
        4 => DistributedIntegral::Cancelled,
        _ => return Err(WireError::InvalidValue("unknown integration outcome").into()),
    };
    reader.finish()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::encode_frame;

    #[test]
    fn integration_codec_preserves_decisions_and_guarded_expressions() {
        let x = Expr::symbol("x");
        for result in [
            DistributedIntegral::Elementary(x.pow_i64(-1).unwrap()),
            DistributedIntegral::Special(Expr::apply("erf", [x])),
            DistributedIntegral::NonElementary,
            DistributedIntegral::Unsupported,
            DistributedIntegral::Cancelled,
        ] {
            let bytes = encode_integral(&result).unwrap();
            assert_eq!(decode_integral(&bytes).unwrap(), result);
        }
    }

    #[test]
    fn integration_codec_rejects_unknown_tags_and_malformed_payloads() {
        for payload in [&[255][..], &[0], &[1], &[2, 0], &[3, 0], &[4, 0]] {
            let frame = encode_frame(RESULT_KIND, payload).unwrap();
            assert!(matches!(decode_integral(&frame), Err(DistError::Wire(_))));
        }
    }

    #[test]
    fn cancelled_integration_is_not_an_unsupported_input() {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            integrate(&Expr::symbol("x"), &Symbol::new("x"))
        });
        assert_eq!(result.unwrap(), DistributedIntegral::Cancelled);
    }
}
