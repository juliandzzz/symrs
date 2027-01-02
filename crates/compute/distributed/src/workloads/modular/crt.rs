//! Pairwise-coprime integer images form an associative CRT reduction.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_traits::Signed;
use symrs_algebra::modular::Zp64;

use crate::coordination::broadcast_root_status;
use crate::scheduler::{Reduction, ScheduleOptions, distributed_map_reduce};
use crate::wire::WireCodec;
use crate::{Communicator, DistError, Result};

// None is the monoid identity, not an image of width zero.
type Image = Option<(BigInt, Vec<BigInt>)>;

/// Simultaneous integer CRT lift. Each coordinate is in `[0, modulus)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrtBatch {
    pub residues: Vec<BigInt>,
    /// Product of primes for which the evaluator returned an image.
    pub modulus: BigInt,
}

/// Sweep distinct primes and reconstruct a vector modulo their combined modulus.
///
/// Rank zero supplies the primes and receives the lift. Supply the same evaluator
/// on every rank; return `None` to skip an unusable prime. At least one image
/// must remain, with the same coordinate count and canonical residues in each.
/// Ranks fold local field images before a rank-ordered tree reduction; rank zero
/// never gathers the full matrix of prime-by-coordinate images.
///
/// # Errors
/// Returns an error on invalid primes, evaluator or wire failures, inconsistent image
/// lengths, noncanonical residues, or when no usable prime remains.
pub fn distributed_zp64_crt_batch(
    comm: &(impl Communicator + ?Sized),
    primes: &[u64],
    evaluate: impl Fn(Zp64) -> Result<Option<Vec<u64>>> + Sync,
    options: &ScheduleOptions,
) -> Result<Option<CrtBatch>> {
    let validated = if comm.rank() == 0 {
        validate_primes(primes)
    } else {
        Ok(())
    };
    broadcast_root_status(comm, validated.as_ref().err())?;
    validated?;
    let batch = distributed_map_reduce(
        comm,
        primes,
        u64::CODEC,
        |&prime| {
            let field = prime_field(prime)?;
            prime_image(field, evaluate(field)?)
        },
        Reduction::new(Image::CODEC, || None, merge_images),
        options,
    )?;
    let result = batch
        .map(|image| {
            image
                .map(|(modulus, residues)| CrtBatch { modulus, residues })
                .ok_or_else(|| {
                    DistError::Workload(
                        "insufficient combined modulus: no usable prime images".into(),
                    )
                })
        })
        .transpose();
    broadcast_root_status(comm, result.as_ref().err())?;
    result
}

fn prime_image(field: Zp64, values: Option<Vec<u64>>) -> Result<Image> {
    values
        .map(|values| {
            let prime = field.characteristic();
            if values.iter().any(|&v| v >= prime) {
                return Err(DistError::Workload(format!(
                    "noncanonical image residue at prime {prime}"
                )));
            }
            Ok((
                BigInt::from(prime),
                values.into_iter().map(BigInt::from).collect(),
            ))
        })
        .transpose()
}

fn merge_images(left: Image, right: Image) -> Result<Image> {
    let (m, mut a, n, b) = match (left, right) {
        (Some((m, a)), Some((n, b))) => (m, a, n, b),
        (left, right) => return Ok(left.or(right)),
    };
    if a.len() != b.len() {
        return Err(DistError::Workload(
            "inconsistent image length in CRT reduction".into(),
        ));
    }
    if !m.is_positive() || !n.is_positive() {
        return Err(DistError::Workload(
            "nonpositive partial CRT modulus".into(),
        ));
    }
    let inverse = m
        .modinv(&n)
        .ok_or_else(|| DistError::Workload("non-coprime partial CRT moduli".into()))?;
    for (x, y) in a.iter_mut().zip(b) {
        // x + m*k must equal y mod n. The same inverse serves every coordinate.
        let mut k = (y - &*x) * &inverse % &n;
        if k.is_negative() {
            k += &n;
        }
        *x += &m * k;
    }
    Ok(Some((m * n, a)))
}

fn validate_primes(primes: &[u64]) -> Result<()> {
    if primes.is_empty() {
        return Err(DistError::Workload(
            "provide at least one Zp64 prime".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for &prime in primes {
        if !seen.insert(prime) {
            return Err(DistError::Workload(format!("duplicate prime {prime}")));
        }
        prime_field(prime)?;
    }
    Ok(())
}

pub(super) fn prime_field(prime: u64) -> Result<Zp64> {
    Zp64::new(prime).ok_or_else(|| DistError::Workload(format!("{prime} is not a Zp64 prime")))
}
