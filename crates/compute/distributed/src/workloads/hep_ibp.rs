//! Distributed exact Laporta reduction at independent kinematic specializations.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;
use symrs_hep::ibp::{IbpSystem, IntegralId};

use crate::collectives::broadcast_value;
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::codecs::MAX_VALUE_ITEMS;
use crate::wire::{Codec, WireCodec, WireError, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

const TARGETS_KIND: u16 = 0x440;
const REDUCTION_KIND: u16 = 0x441;

/// Exact Laporta output for one specialization, without run-dependent timing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IbpReduction {
    /// The master integrals used, in Laporta order.
    pub masters: Vec<IntegralId>,
    /// Exact coefficients for each target in the returned master basis.
    pub solutions: BTreeMap<IntegralId, BTreeMap<IntegralId, RationalFunction>>,
}

/// Specializes the defining IBP identities and reduces the targets at each point.
///
/// Each rank supplies the same generated `system`. Only rank zero supplies
/// `targets`, `kinematics`, and the assignment policy. The points can leave
/// scales symbolic by omitting them. Rank zero receives one reduction per
/// point in input order; other ranks receive `None`.
///
/// # Errors
/// An invalid target, failed exact reduction, or codec failure is reported
/// collectively. Transport failures are returned when encountered.
pub fn distributed_ibp_sweep(
    comm: &(impl Communicator + ?Sized),
    system: &IbpSystem,
    targets: &[IntegralId],
    kinematics: &[BTreeMap<Symbol, BigRational>],
    schedule: &ScheduleOptions,
) -> Result<Option<Vec<IbpReduction>>> {
    let root_targets = (comm.rank() == 0).then(|| targets.to_vec());
    let targets = broadcast_value(
        comm,
        0,
        root_targets.as_ref(),
        &Codec::new(|targets| encode_targets(targets), decode_targets),
    )?;
    distributed_rayon_map(
        comm,
        kinematics,
        BTreeMap::<Symbol, BigRational>::CODEC,
        |point| {
            let specialization = point
                .iter()
                .map(|(scale, value)| {
                    (
                        scale.clone(),
                        RationalFunction::from_rational(value.clone()),
                    )
                })
                .collect();
            let reduction = system
                .reduce_direct_specialized(&targets, &specialization)
                .map_err(|error| DistError::Workload(error.to_string()))?;
            Ok(IbpReduction {
                masters: reduction.masters,
                solutions: reduction.solutions,
            })
        },
        Codec::new(encode_reduction, decode_reduction),
        schedule,
    )
}

fn encode_targets(targets: &[IntegralId]) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(TARGETS_KIND);
    write_integrals(&mut writer, targets)?;
    Ok(writer.finish())
}

fn decode_targets(bytes: &[u8]) -> Result<Vec<IntegralId>> {
    let mut reader = WireReader::new(TARGETS_KIND, bytes)?;
    let targets = read_integrals(&mut reader)?;
    reader.finish()?;
    Ok(targets)
}

fn encode_reduction(reduction: &IbpReduction) -> Result<Vec<u8>> {
    let mut writer = WireWriter::new(REDUCTION_KIND);
    write_integrals(&mut writer, &reduction.masters)?;
    write_count(&mut writer, reduction.solutions.len())?;
    for (target, expansion) in &reduction.solutions {
        write_integral(&mut writer, target)?;
        write_count(&mut writer, expansion.len())?;
        for (master, coefficient) in expansion {
            write_integral(&mut writer, master)?;
            writer.put_bytes(&RationalFunction::CODEC.encode(coefficient)?)?;
        }
    }
    Ok(writer.finish())
}

fn decode_reduction(bytes: &[u8]) -> Result<IbpReduction> {
    let mut reader = WireReader::new(REDUCTION_KIND, bytes)?;
    let masters = read_integrals(&mut reader)?;
    if masters.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(WireError::InvalidValue("unordered IBP master basis").into());
    }
    let solutions = read_integral_map(&mut reader, |reader| {
        read_integral_map(reader, |reader| {
            RationalFunction::CODEC.decode(reader.get_bytes()?)
        })
    })?;
    reader.finish()?;
    Ok(IbpReduction { masters, solutions })
}

fn read_integral_map<T>(
    reader: &mut WireReader<'_>,
    mut read_value: impl FnMut(&mut WireReader<'_>) -> Result<T>,
) -> Result<BTreeMap<IntegralId, T>> {
    let mut expansion = BTreeMap::new();
    for _ in 0..read_count(reader)? {
        let integral = read_integral(reader)?;
        if expansion
            .last_key_value()
            .is_some_and(|(previous, _)| previous >= &integral)
        {
            return Err(WireError::InvalidValue("unordered IBP expansion").into());
        }
        expansion.insert(integral, read_value(reader)?);
    }
    Ok(expansion)
}

fn write_integrals(writer: &mut WireWriter, integrals: &[IntegralId]) -> Result<()> {
    write_count(writer, integrals.len())?;
    for integral in integrals {
        write_integral(writer, integral)?;
    }
    Ok(())
}

fn read_integrals(reader: &mut WireReader<'_>) -> Result<Vec<IntegralId>> {
    (0..read_count(reader)?)
        .map(|_| read_integral(reader))
        .collect()
}

fn write_integral(writer: &mut WireWriter, integral: &IntegralId) -> Result<()> {
    write_count(writer, integral.len())?;
    for &power in integral.powers() {
        writer.put_u32(u32::from_le_bytes(power.to_le_bytes()))?;
    }
    Ok(())
}

fn read_integral(reader: &mut WireReader<'_>) -> Result<IntegralId> {
    let powers = (0..read_count(reader)?)
        .map(|_| {
            reader
                .get_u32()
                .map(|power| i32::from_le_bytes(power.to_le_bytes()))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(IntegralId::new(powers))
}

fn write_count(writer: &mut WireWriter, count: usize) -> Result<()> {
    if count > MAX_VALUE_ITEMS {
        return Err(WireError::ValueItems.into());
    }
    Ok(writer.put_u32(u32::try_from(count).expect("wire item limit fits u32"))?)
}

fn read_count(reader: &mut WireReader<'_>) -> Result<u32> {
    let count = reader.get_u32()?;
    if count as usize > MAX_VALUE_ITEMS {
        return Err(WireError::ValueItems.into());
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{decode_frame, encode_frame};
    use symrs_algebra::Polynomial;

    #[test]
    fn rejects_noncanonical_two_over_two_in_reduction() -> Result<()> {
        let canonical = RationalFunction::CODEC.encode(&RationalFunction::one())?;
        let (kind, _) = decode_frame(&canonical, None)?;
        let two = Polynomial::CODEC.encode(&(Polynomial::one() + Polynomial::one()))?;
        let (_, polynomial) = decode_frame(&two, None)?;
        let fraction = encode_frame(kind, &[polynomial, polynomial].concat())?;
        let mut writer = WireWriter::new(REDUCTION_KIND);
        let master = IntegralId::new(vec![1]);
        write_integrals(&mut writer, std::slice::from_ref(&master))?;
        write_count(&mut writer, 1)?;
        write_integral(&mut writer, &IntegralId::new(vec![2]))?;
        write_count(&mut writer, 1)?;
        write_integral(&mut writer, &master)?;
        writer.put_bytes(&fraction)?;
        assert!(matches!(
            decode_reduction(&writer.finish()),
            Err(DistError::Wire(WireError::InvalidValue(
                "noncanonical rational function"
            )))
        ));
        Ok(())
    }
}
