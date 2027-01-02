//! SYMS envelope and platform-independent record primitives.

use std::sync::Arc;
use symrs_core::check_cancelled;

use super::graph::{Dictionary, Node};
use super::{
    Result,
    StreamError::{self, Capacity, Invalid},
};

#[repr(u16)]
pub(super) enum Kind {
    Expr = 1,
    Polynomial = 2,
    Json = 3,
}

const HEADER: usize = 20;
const VERSION: u16 = 1;

pub(super) fn write(
    kind: Kind,
    previous: u32,
    root: usize,
    nodes: &[Arc<Node>],
) -> Result<(Vec<u8>, u32)> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"SYMS");
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(kind as u16).to_le_bytes());
    bytes.extend_from_slice(&previous.to_le_bytes());
    bytes.resize(HEADER, 0);
    put(&mut bytes, root);
    for node in nodes {
        check_cancelled()?;
        bytes.push(node.tag);
        put(&mut bytes, node.children.len());
        for &id in &node.children {
            check_cancelled()?;
            put(&mut bytes, id);
        }
        put_blob(&mut bytes, &node.data)?;
    }
    let length = u64::try_from(bytes.len() - HEADER).map_err(|_| Capacity)?;
    bytes[12..HEADER].copy_from_slice(&length.to_le_bytes());
    let checksum = crc32(&bytes)?;
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok((bytes, checksum))
}

pub(super) fn read(
    bytes: &[u8],
    kind: Kind,
    previous: u32,
    dict: &mut Dictionary,
) -> Result<(usize, u32)> {
    let (frame, crc) = bytes
        .split_last_chunk::<4>()
        .ok_or(Invalid("missing checksum"))?;
    let checksum = u32::from_le_bytes(*crc);
    let mut input = frame;
    if take::<4>(&mut input)? != *b"SYMS" {
        return Err(Invalid("bad magic"));
    }
    let version = u16::from_le_bytes(take(&mut input)?);
    if version != VERSION {
        return Err(StreamError::Version(version));
    }
    if u16::from_le_bytes(take(&mut input)?) != kind as u16 {
        return Err(StreamError::Kind);
    }
    if u32::from_le_bytes(take(&mut input)?) != previous {
        return Err(StreamError::History);
    }
    let length = u64::from_le_bytes(take(&mut input)?);
    if usize::try_from(length) != Ok(input.len()) {
        return Err(Invalid("payload length"));
    }
    if crc32(frame)? != checksum {
        return Err(StreamError::Checksum);
    }
    let root = get(&mut input)?;
    while !input.is_empty() {
        let [tag] = take(&mut input)?;
        let count = get(&mut input)?;
        if count > input.len() {
            return Err(Invalid("truncated child list"));
        }
        let mut children = Vec::new();
        let next = dict.stats().nodes;
        for _ in 0..count {
            check_cancelled()?;
            let id = get(&mut input)?;
            if id >= next {
                return Err(Invalid("forward reference"));
            }
            children.push(id);
        }
        let data = blob(&mut input)?.to_vec();
        if dict.intern(Node {
            tag,
            children,
            data,
        })? != next
        {
            return Err(Invalid("duplicate definition"));
        }
    }
    Ok((root, checksum))
}

pub(super) fn put_blob(bytes: &mut Vec<u8>, value: &[u8]) -> Result<()> {
    put(bytes, value.len());
    bytes.try_reserve(value.len()).map_err(|_| Capacity)?;
    bytes.extend_from_slice(value);
    Ok(())
}

pub(super) fn blob<'a>(input: &mut &'a [u8]) -> Result<&'a [u8]> {
    let len = get(input)?;
    input.split_off(..len).ok_or(Invalid("truncated data"))
}

pub(super) fn put(bytes: &mut Vec<u8>, mut n: usize) {
    while n >= 128 {
        bytes.push(n as u8 | 128);
        n >>= 7;
    }
    bytes.push(n as u8);
}

pub(super) fn get(input: &mut &[u8]) -> Result<usize> {
    let mut result = 0;
    for shift in (0..usize::BITS).step_by(7) {
        let [byte] = take(input)?;
        let digit = usize::from(byte & 127);
        if digit > usize::MAX >> shift {
            return Err(Capacity);
        }
        result |= digit << shift;
        if byte < 128 {
            if byte == 0 && shift != 0 {
                return Err(Invalid("overlong integer"));
            }
            return Ok(result);
        }
    }
    Err(Capacity)
}

fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = input
        .split_first_chunk::<N>()
        .ok_or(Invalid("truncated frame"))?;
    *input = rest;
    Ok(*head)
}

pub(super) fn crc32(bytes: &[u8]) -> Result<u32> {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut crc = i as u32;
            let mut bit = 0;
            while bit < 8 {
                crc = (crc >> 1) ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
                bit += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    };
    let mut crc = u32::MAX;
    for chunk in bytes.chunks(4096) {
        check_cancelled()?;
        for &byte in chunk {
            crc = (crc >> 8) ^ TABLE[usize::from(crc as u8 ^ byte)];
        }
    }
    Ok(!crc)
}
