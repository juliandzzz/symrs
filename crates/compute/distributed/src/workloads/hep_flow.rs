//! Distributed numerical continuation from a common HEP boundary seed.

use std::borrow::Cow;

use symrs_hep::flow::{
    BoundarySeed, Complex64, IntegralEvaluator, LaurentSeries, TransportedValues,
};

use crate::collectives::broadcast_value;
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::{Codec, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

const SEED_KIND: u16 = 0x400;
const POINT_KIND: u16 = 0x401;
const RESULT_KIND: u16 = 0x402;

/// Laurent expansions and error estimates in master-basis order. If the seed
/// has no error estimate these cover only numerical transport, not seed uncertainty.
pub type FlowEvaluation = (TransportedValues, Vec<f64>);

/// Evaluates independent flow destinations from one common boundary seed.
///
/// Each rank supplies an evaluator for the same differential system and
/// numerical settings. The scheduler controls node-local parallelism. Only
/// rank 0 supplies `root_seed` (which can come from
/// [`BoundaryCache::get`](symrs_hep::flow::BoundaryCache::get)) and
/// `destinations`, and only rank 0 receives the ordered results.
///
/// # Errors
/// Missing or invalid root seed data and evaluation failures are reported
/// collectively. Transport failures are returned when encountered.
pub fn distributed_flow_evaluate(
    comm: &impl Communicator,
    evaluator: &IntegralEvaluator,
    root_seed: Option<&BoundarySeed>,
    destinations: &[Complex64],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<FlowEvaluation>>> {
    let seed_codec = Codec::new(
        |seed: &Option<Cow<'_, BoundarySeed>>| {
            let seed = seed
                .as_deref()
                .ok_or_else(|| DistError::Workload("missing flow boundary seed".into()))?;
            encode_seed(seed)
        },
        |bytes| decode_seed(bytes).map(|seed| Some(Cow::Owned(seed))),
    );
    let seed = broadcast_value(comm, 0, Some(&root_seed.map(Cow::Borrowed)), &seed_codec)?
        .expect("a successful flow seed decode always has a value");
    distributed_rayon_map(
        comm,
        destinations,
        Codec::new(encode_point, decode_point),
        |&point| {
            evaluator
                .evaluate(&seed, point)
                .map_err(|error| DistError::Workload(error.to_string()))
        },
        Codec::new(encode_evaluation, decode_evaluation),
        schedule,
    )
}

fn encode_seed(seed: &BoundarySeed) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(SEED_KIND);
    write_complex(&mut writer, seed.coordinate())?;
    if let Some(error) = seed.abs_error() {
        writer.put_u8(1)?;
        writer.put_f64(error)?;
    } else {
        writer.put_u8(0)?;
    }
    write_expansions(&mut writer, seed.values())?;
    Ok(writer.finish())
}

fn decode_seed(bytes: &[u8]) -> Result<BoundarySeed> {
    let mut reader = WireReader::new(SEED_KIND, bytes)?;
    let coordinate = read_coordinate(&mut reader)?;
    let abs_error = match reader.get_u8()? {
        0 => None,
        1 => Some(read_error_estimate(&mut reader)?),
        _ => return Err(DistError::Workload("invalid boundary error tag".into())),
    };
    let values = read_expansions(&mut reader)?;
    reader.finish()?;
    let seed = BoundarySeed::new(coordinate, values);
    Ok(match abs_error {
        Some(error) => seed.with_abs_error(error),
        None => seed,
    })
}

fn encode_point(point: &Complex64) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(POINT_KIND);
    write_complex(&mut writer, *point)?;
    Ok(writer.finish())
}

fn decode_point(bytes: &[u8]) -> Result<Complex64> {
    let mut reader = WireReader::new(POINT_KIND, bytes)?;
    let point = read_coordinate(&mut reader)?;
    reader.finish()?;
    Ok(point)
}

fn encode_evaluation((values, estimates): &FlowEvaluation) -> Result<Vec<u8>> {
    assert_eq!(
        values.len(),
        estimates.len(),
        "one error estimate per master"
    );
    let mut writer = WireWriter::new(RESULT_KIND);
    write_expansions(&mut writer, values)?;
    for &estimate in estimates {
        writer.put_f64(estimate)?;
    }
    Ok(writer.finish())
}

fn decode_evaluation(bytes: &[u8]) -> Result<FlowEvaluation> {
    let mut reader = WireReader::new(RESULT_KIND, bytes)?;
    let values = read_expansions(&mut reader)?;
    let estimates = (0..values.len())
        .map(|_| read_error_estimate(&mut reader))
        .collect::<Result<_>>()?;
    reader.finish()?;
    Ok((values, estimates))
}

fn write_expansions(writer: &mut WireWriter, values: &[LaurentSeries]) -> Result<()> {
    write_count(writer, values.len())?;
    for series in values {
        writer.put_u32(u32::from_le_bytes(series.min_power().to_le_bytes()))?;
        write_count(writer, series.coefficients().len())?;
        for &coefficient in series.coefficients() {
            write_complex(writer, coefficient)?;
        }
    }
    Ok(())
}

fn read_expansions(reader: &mut WireReader<'_>) -> Result<TransportedValues> {
    (0..reader.get_u32()?)
        .map(|_| {
            let min_power = i32::from_le_bytes(reader.get_u32()?.to_le_bytes());
            let coefficients = (0..reader.get_u32()?)
                .map(|_| read_components(reader))
                .collect::<Result<_>>()?;
            LaurentSeries::new(min_power, coefficients)
                .map_err(|error| DistError::Workload(error.to_string()))
        })
        .collect()
}

fn write_count(writer: &mut WireWriter, count: usize) -> Result<()> {
    let count = u32::try_from(count)
        .map_err(|_| DistError::Workload("flow expansion count exceeds wire limit".into()))?;
    Ok(writer.put_u32(count)?)
}

fn write_complex(writer: &mut WireWriter, value: Complex64) -> Result<()> {
    writer.put_f64(value.re)?;
    Ok(writer.put_f64(value.im)?)
}

fn read_coordinate(reader: &mut WireReader<'_>) -> Result<Complex64> {
    let value = read_components(reader)?;
    if !value.is_finite() {
        return Err(DistError::Workload("non-finite flow coordinate".into()));
    }
    Ok(value)
}

fn read_components(reader: &mut WireReader<'_>) -> Result<Complex64> {
    Ok(Complex64::new(reader.get_f64()?, reader.get_f64()?))
}

fn read_error_estimate(reader: &mut WireReader<'_>) -> Result<f64> {
    let error = reader.get_f64()?;
    if !error.is_finite() || error < 0.0 {
        return Err(DistError::Workload("invalid flow error estimate".into()));
    }
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_roundtrip_preserves_signed_zero_and_optional_metadata() {
        let original = BoundarySeed::new(
            Complex64::new(0.5, -0.0),
            vec![LaurentSeries::new(-2, vec![Complex64::new(-0.0, 0.0)]).unwrap()],
        )
        .with_abs_error(-0.0);
        let decoded = decode_seed(&encode_seed(&original).unwrap()).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(decoded.coordinate().im.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            decoded.values()[0].coefficient(-2).re.to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(decoded.abs_error().unwrap().to_bits(), (-0.0_f64).to_bits());
    }
}
