//! Deterministic cache-file framing and structural validation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;

use symrs_algebra::{RationalFunction, Symbol};

use super::super::encoding::{Reader, Writer, checksum, invalid};
use super::{
    CacheState, Expansions, FamilyEntries, IbpRelation, IntegralFamily, IntegralId,
    SymbolicIbpRule, descends, is_identity,
};

const MAGIC: &[u8; 8] = b"CASHEPIB";
// Version 1 stored modular-probe and exact results indistinguishably.
const VERSION: u32 = 2;
const MAX_FILE_BYTES: usize = 1 << 28;
const CHECKSUM_SIZE: usize = size_of::<u64>();

pub(super) fn encode(state: &CacheState) -> io::Result<Vec<u8>> {
    let mut body = Writer::bounded(MAX_FILE_BYTES - CHECKSUM_SIZE);
    body.fixed_bytes(MAGIC);
    body.u32(VERSION);
    write_count(&mut body, state.len());
    for (fingerprint, family) in state {
        IntegralFamily::validate_fingerprint(fingerprint)?;
        body.bytes(fingerprint);
        write_count(&mut body, family.rules.len());
        for rule in family.rules.values() {
            body.bytes(&rule_writer(rule).finish_checked()?);
        }
        write_count(&mut body, family.reductions.len());
        for (specialization, entries) in &family.reductions {
            validate_specialization(specialization)?;
            body.bytes(specialization);
            write_count(&mut body, entries.len());
            for (target, expansion) in entries.iter() {
                write_integral(&mut body, target);
                write_expansion(&mut body, expansion);
            }
        }
    }
    let mut bytes = body.finish_checked()?;
    bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
    Ok(bytes)
}

pub(super) fn read_file(path: &Path) -> io::Result<CacheState> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err(invalid("IBP cache file exceeds the size limit"));
    }
    decode(&bytes)
}

fn decode(bytes: &[u8]) -> io::Result<CacheState> {
    let trailer_offset = bytes
        .len()
        .checked_sub(CHECKSUM_SIZE)
        .ok_or_else(|| invalid("truncated IBP cache file"))?;
    let (data, trailer) = bytes.split_at(trailer_offset);
    let mut reader = Reader::new(data);
    if reader.take(MAGIC.len())? != MAGIC {
        return Err(invalid("invalid IBP cache magic"));
    }
    if reader.u32()? != VERSION {
        return Err(invalid("unsupported IBP cache version"));
    }
    if trailer != checksum(data).to_le_bytes() {
        return Err(invalid("invalid IBP cache checksum"));
    }

    let mut state = CacheState::new();
    for _ in 0..reader.count(12)? {
        let fingerprint: Arc<[u8]> = reader.bytes()?.into();
        require_next(&state, &fingerprint, "family")?;
        let lines = IntegralFamily::validate_fingerprint(&fingerprint)?;
        let family = read_family(&mut reader, &fingerprint, lines)?;
        state.insert(fingerprint, family);
    }
    require_end(&reader)?;
    Ok(state)
}

fn read_family(
    reader: &mut Reader<'_>,
    fingerprint: &Arc<[u8]>,
    lines: usize,
) -> io::Result<FamilyEntries> {
    let mut family = FamilyEntries::default();
    for _ in 0..reader.count(4)? {
        let key = reader.bytes()?.to_vec();
        require_next(&family.rules, &key, "rule")?;
        let mut rule_reader = Reader::new(&key);
        let rule = SymbolicIbpRule::decode(fingerprint.clone(), &mut rule_reader)?;
        require_end(&rule_reader)?;
        if rule_key(&rule) != key {
            return Err(invalid("noncanonical IBP rule encoding"));
        }
        family.rules.insert(key, Arc::new(rule));
    }
    for _ in 0..reader.count(8)? {
        let key = reader.bytes()?.to_vec();
        require_next(&family.reductions, &key, "specialization")?;
        validate_specialization(&key)?;
        let entries = read_entries(reader, lines)?;
        family.reductions.insert(key, Arc::new(entries));
    }
    if family.rules.is_empty() && family.reductions.is_empty() {
        return Err(invalid("empty IBP cache family group"));
    }
    Ok(family)
}

fn read_entries(reader: &mut Reader<'_>, lines: usize) -> io::Result<Expansions> {
    let count = reader.count(lines * size_of::<i32>() + size_of::<u32>())?;
    if count == 0 {
        return Err(invalid("empty IBP cache specialization group"));
    }
    let mut entries = Expansions::new();
    for _ in 0..count {
        let target = read_integral(reader, lines)?;
        require_next(&entries, &target, "reduction target")?;
        let expansion = read_expansion(reader, lines)?;
        if !descends(&target, &expansion) && !is_identity(&target, &expansion) {
            return Err(invalid("non-descending IBP cache expansion"));
        }
        entries.insert(target, Arc::new(expansion));
    }
    Ok(entries)
}

pub(super) fn specialization_key(values: &BTreeMap<Symbol, RationalFunction>) -> Vec<u8> {
    let mut writer = Writer::new();
    write_count(&mut writer, values.len());
    for (symbol, value) in values {
        writer.symbol(symbol);
        writer.rational(value);
    }
    writer.finish()
}

fn validate_specialization(key: &[u8]) -> io::Result<()> {
    let mut reader = Reader::new(key);
    let mut previous = None;
    for _ in 0..reader.count(5)? {
        let symbol = reader.symbol()?;
        if previous.as_ref().is_some_and(|last| last >= &symbol) {
            return Err(invalid("duplicate or unordered IBP specialization symbols"));
        }
        reader.rational()?;
        previous = Some(symbol);
    }
    require_end(&reader)
}

pub(super) fn rule_key(rule: &SymbolicIbpRule) -> Vec<u8> {
    rule_writer(rule).finish()
}

fn rule_writer(rule: &SymbolicIbpRule) -> Writer {
    let mut writer = Writer::new();
    rule.encode(&mut writer);
    writer
}

pub(super) fn expansion_key(expansion: &IbpRelation) -> Vec<u8> {
    let mut writer = Writer::new();
    write_expansion(&mut writer, expansion);
    writer.finish()
}

fn write_expansion(writer: &mut Writer, expansion: &IbpRelation) {
    write_count(writer, expansion.len());
    for (term, coefficient) in expansion {
        write_integral(writer, term);
        writer.rational(coefficient);
    }
}

fn read_expansion(reader: &mut Reader<'_>, lines: usize) -> io::Result<IbpRelation> {
    let mut expansion = IbpRelation::new();
    for _ in 0..reader.count(lines * size_of::<i32>() + 1)? {
        let term = read_integral(reader, lines)?;
        require_next(&expansion, &term, "expansion integral")?;
        let coefficient = reader.rational()?;
        if coefficient.is_zero() {
            return Err(invalid("zero coefficient in an IBP cache expansion"));
        }
        expansion.insert(term, coefficient);
    }
    Ok(expansion)
}

fn write_integral(writer: &mut Writer, target: &IntegralId) {
    for &power in target.powers() {
        writer.i32(power);
    }
}

fn read_integral(reader: &mut Reader<'_>, lines: usize) -> io::Result<IntegralId> {
    let powers = (0..lines)
        .map(|_| reader.i32())
        .collect::<io::Result<Vec<_>>>()?;
    Ok(IntegralId::new(powers))
}

fn write_count(writer: &mut Writer, count: usize) {
    writer.u32(u32::try_from(count).expect("cache collection length fits a u32 prefix"));
}

fn require_next<K: Ord, V>(map: &BTreeMap<K, V>, key: &K, kind: &str) -> io::Result<()> {
    if map
        .last_key_value()
        .is_some_and(|(previous, _)| previous >= key)
    {
        return Err(invalid(&format!("duplicate or unordered IBP cache {kind}")));
    }
    Ok(())
}

fn require_end(reader: &Reader<'_>) -> io::Result<()> {
    if reader.remaining() != 0 {
        return Err(invalid("trailing bytes in IBP cache encoding"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_snapshots_that_may_contain_probe_only_expansions() {
        let mut writer = Writer::new();
        writer.fixed_bytes(MAGIC);
        writer.u32(1);
        writer.u32(0);
        let mut bytes = writer.finish();
        bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
        assert_eq!(
            decode(&bytes).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn rejects_impossible_counts_and_trailing_data_after_checksum_validation() {
        for (count, trailing) in [(u32::MAX, false), (0, true)] {
            let mut writer = Writer::new();
            writer.fixed_bytes(MAGIC);
            writer.u32(VERSION);
            writer.u32(count);
            if trailing {
                writer.u8(1);
            }
            let mut bytes = writer.finish();
            bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
            assert_eq!(
                decode(&bytes).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }
}
