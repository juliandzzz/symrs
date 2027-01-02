//! Exact integer and rational workloads distributed by prime or input pair.

mod compact;
mod crt;
mod reconstruct;

pub use compact::{
    distributed_compact_poly_gcd, distributed_compact_poly_gcd_batch,
    distributed_compact_poly_gcd_batch_with_limits, distributed_compact_poly_gcd_with_limits,
};
pub use crt::{CrtBatch, distributed_zp64_crt_batch};
pub use reconstruct::{distributed_blackbox_reconstruct, distributed_sparse_rational_solve};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::{Zp64, reconstruct_rational};

use crate::coordination::{broadcast_root_status, prepare_on_each_rank};
use crate::scheduler::ScheduleOptions;
use crate::wire::WireCodec;
use crate::{Communicator, DistError, Result};

/// Solve a nonsingular square sparse system over the rationals.
///
/// Only rank zero supplies the triplets, right-hand side and distinct primes.
/// The row and column indices are zero-based, and both dimensions equal `rhs.len()`.
/// Duplicate triplets add. Other ranks pass empty slices; only rank zero receives
/// the solution. Each rank solves its batch of prime images using the scheduler's
/// Rayon threshold. Primes at which any denominator vanishes or the matrix loses
/// rank are skipped.
///
/// # Errors
/// Returns an error on invalid inputs, wire or transport failures, or if the selected
/// primes do not yield a full-rank image and enough modulus to recover a solution
/// that satisfies every rational equation exactly.
pub fn distributed_modular_linear_solve(
    comm: &impl Communicator,
    triplets: &[(usize, usize, BigRational)],
    rhs: &[BigRational],
    primes: &[u64],
    options: &ScheduleOptions,
) -> Result<Option<Vec<BigRational>>> {
    let system = prepare_on_each_rank(
        comm,
        || LinearSystem::encode(triplets, rhs),
        LinearSystem::decode,
    )?;
    reconstruct(
        comm,
        primes,
        |field| Ok(system.image(field)),
        options,
        |candidate| {
            if system.certifies(candidate) {
                Ok(())
            } else {
                Err(DistError::Workload(
                    "insufficient combined modulus: reconstructed solution failed \
                     exact A*x=b verification"
                        .into(),
                ))
            }
        },
    )
}

/// Evaluate independent finite-field images and lift each coordinate by CRT/Wang.
///
/// Rank zero supplies the distinct primes; every rank supplies the same
/// thread-safe evaluator. Return `Ok(None)` for an unusable prime and `Ok(Some(..))`
/// for canonical residues of a fixed vector length. Only rank zero receives the lift.
/// This returns the unique bounded rational reconstruction of the supplied
/// residues, not a certificate that the lift represents an external problem.
///
/// # Errors
/// Returns an error for invalid primes, invalid or inconsistent images,
/// evaluator failure, or insufficient modulus for bounded reconstruction.
pub fn distributed_zp64_reconstruct(
    comm: &impl Communicator,
    primes: &[u64],
    evaluate: impl Fn(Zp64) -> Result<Option<Vec<u64>>> + Sync,
    options: &ScheduleOptions,
) -> Result<Option<Vec<BigRational>>> {
    reconstruct(comm, primes, evaluate, options, |_| Ok(()))
}

fn reconstruct(
    comm: &impl Communicator,
    primes: &[u64],
    evaluate: impl Fn(Zp64) -> Result<Option<Vec<u64>>> + Sync,
    options: &ScheduleOptions,
    certify: impl FnOnce(&[BigRational]) -> Result<()>,
) -> Result<Option<Vec<BigRational>>> {
    let result = distributed_zp64_crt_batch(comm, primes, evaluate, options)?
        .map(|batch| {
            let lift = batch
                .residues
                .iter()
                .enumerate()
                .map(|(coordinate, value)| {
                    reconstruct_rational(value, &batch.modulus).ok_or_else(|| {
                        DistError::Workload(format!(
                            "insufficient combined modulus ({} bits) for rational coordinate {coordinate}",
                            batch.modulus.bits()
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            certify(&lift)?;
            Ok(lift)
        })
        .transpose();
    broadcast_root_status(comm, result.as_ref().err())?;
    result
}

type WireSystem = (Vec<((u64, u64), BigRational)>, Vec<BigRational>);

struct LinearSystem {
    triplets: Vec<(usize, usize, BigRational)>,
    rhs: Vec<BigRational>,
}

impl LinearSystem {
    fn encode(triplets: &[(usize, usize, BigRational)], rhs: &[BigRational]) -> Result<Vec<u8>> {
        let entries = triplets
            .iter()
            .map(|(row, column, value)| ((*row as u64, *column as u64), value.clone()))
            .collect();
        WireSystem::CODEC.encode(&(entries, rhs.to_vec()))
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        let (entries, rhs) = WireSystem::CODEC.decode(bytes)?;
        let n = rhs.len();
        let triplets = entries
            .into_iter()
            .map(|((row, column), value)| match (usize::try_from(row), usize::try_from(column)) {
                (Ok(i), Ok(j)) if i < n && j < n => Ok((i, j, value)),
                _ => Err(DistError::Workload(format!(
                    "sparse coefficient ({row}, {column}) is out of bounds for a {n} by {n} system"
                ))),
            })
            .collect::<Result<_>>()?;
        Ok(Self { triplets, rhs })
    }

    fn image(&self, field: Zp64) -> Option<Vec<u64>> {
        let prime = BigInt::from(field.characteristic());
        let project = |value: &BigRational| {
            field.div(
                residue(value.numer(), &prime),
                residue(value.denom(), &prime),
            )
        };
        let rhs: Vec<_> = self.rhs.iter().map(project).collect::<Option<_>>()?;
        let entries: Vec<_> = self
            .triplets
            .iter()
            .map(|(row, column, value)| Some((*row, *column, project(value)?)))
            .collect::<Option<_>>()?;
        let n = rhs.len();
        let matrix = SparseMatrixZp64::from_triplets(field, n, n, entries)
            .expect("validated sparse coordinates");
        // The sparse kernel returns one solution even for consistent singular systems.
        if matrix.try_rank().ok()? != n {
            return None;
        }
        Some(
            matrix
                .solve(&rhs)
                .expect("full-rank square matrix is solvable"),
        )
    }

    fn certifies(&self, candidate: &[BigRational]) -> bool {
        if candidate.len() != self.rhs.len() {
            return false;
        }
        let mut result = vec![BigRational::zero(); self.rhs.len()];
        for (row, column, value) in &self.triplets {
            result[*row] += value * &candidate[*column];
        }
        self.rhs == result
    }
}

fn residue(value: &BigInt, prime: &BigInt) -> u64 {
    let mut residue = value % prime;
    if residue.is_negative() {
        residue += prime;
    }
    residue
        .to_u64()
        .expect("canonical residue fits the Zp64 prime")
}
