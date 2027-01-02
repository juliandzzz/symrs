//! Stream ordered point batches, retaining only the current field projection per rank.

use symrs_algebra::linear::SparseRationalProbePlan;
use symrs_algebra::modular::Zp64;
use symrs_algebra::{
    BlackBoxReconstructLimits, ModularSolveLimits, RationalFunction, RationalReconstructState,
    SparseRationalFunctionMatrix,
};
use symrs_core::Symbol;

use super::crt::prime_field;
use crate::coordination::{broadcast_root_status, prepare_on_each_rank};
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::WireCodec;
use crate::{Communicator, DistError, Result};

/// Reconstruct a vector over Q(variables) from a deterministic finite-field oracle.
///
/// Only rank zero supplies the variable order, output count and limits; other ranks
/// may pass `&[]`, `0` and default limits. Every rank supplies the same pure oracle.
/// Return `None` for a pole or an unusable specialization, otherwise one canonical
/// residue per output. The oracle can run on Rayon and must not communicate.
/// Only rank zero receives the result. Fresh-field checks are not an exact proof.
///
/// # Errors
/// Duplicate variables, exhausted limits, malformed responses, oracle failures and
/// codec errors terminate the collective. Transport failures are not recoverable.
pub fn distributed_blackbox_reconstruct(
    comm: &(impl Communicator + ?Sized),
    variables: &[Symbol],
    num_outputs: usize,
    limits: BlackBoxReconstructLimits,
    evaluate: impl Fn(Zp64, &[u64]) -> Result<Option<Vec<u64>>> + Sync,
    options: &ScheduleOptions,
) -> Result<Option<Vec<RationalFunction>>> {
    let state =
        (comm.rank() == 0).then(|| RationalReconstructState::new(variables, num_outputs, limits));
    run_batches(
        comm,
        state,
        |field| field,
        |field, point| evaluate(*field, point),
        options,
    )
}

/// Solve a full-column-rank sparse rational-function system by modular probing.
///
/// Rank zero supplies `(matrix, rhs, limits)` and receives the exact solution;
/// other ranks pass and receive `None`. Each rank compiles the system once per
/// field. Poles and rank-deficient specializations do not contribute to the lift.
///
/// # Errors
/// Invalid shapes, exhausted reconstruction budgets, failure of
/// the exact `A*x = b` check, and wire or scheduling errors fail collectively.
/// Exhaustion is not a proof of inconsistency.
pub fn distributed_sparse_rational_solve(
    comm: &(impl Communicator + ?Sized),
    input: Option<(
        &SparseRationalFunctionMatrix,
        &[RationalFunction],
        BlackBoxReconstructLimits,
    )>,
    options: &ScheduleOptions,
) -> Result<Option<Vec<RationalFunction>>> {
    let root = input.filter(|_| comm.rank() == 0);
    let mut worker_system = None;
    let plan = prepare_on_each_rank(
        comm,
        || {
            let (matrix, rhs, _) =
                root.ok_or_else(|| DistError::Workload("missing sparse rational system".into()))?;
            encode_system(matrix, rhs)
        },
        |bytes| {
            let (matrix, rhs) = match root {
                Some((matrix, rhs, _)) => (matrix, rhs),
                None => {
                    let (matrix, rhs) = worker_system.insert(decode_system(bytes)?);
                    (&*matrix, rhs.as_slice())
                }
            };
            SparseRationalProbePlan::new(matrix, rhs).ok_or_else(|| {
                DistError::Workload(
                    "expected one RHS per row and at least as many rows as columns".into(),
                )
            })
        },
    )?;
    let state = root.map(|(_, _, limits)| {
        RationalReconstructState::new(plan.variables(), plan.columns(), limits)
    });
    let solution = run_batches(
        comm,
        state,
        |field| plan.project(field),
        |projection, point| Ok(projection.as_ref().and_then(|system| system.solve(point))),
        options,
    )?;
    let failure = solution.as_ref().and_then(|values| {
        (!plan.certifies(
            values,
            ModularSolveLimits::unbounded().max_verification_terms(),
        ))
        .then(|| DistError::Workload("sparse solution failed exact A*x=b verification".into()))
    });
    broadcast_root_status(comm, failure.as_ref())?;
    Ok(solution)
}

fn run_batches<P: Sync>(
    comm: &(impl Communicator + ?Sized),
    mut state: Option<RationalReconstructState>,
    mut project: impl FnMut(Zp64) -> P,
    evaluate: impl Fn(&P, &[u64]) -> Result<Option<Vec<u64>>> + Sync,
    options: &ScheduleOptions,
) -> Result<Option<Vec<RationalFunction>>> {
    let mut responses = None;
    let mut current = None;
    loop {
        // The next characteristic doubles as the continuation signal. Never dispatch
        // a speculative batch while the coordinator is checking the previous one.
        current = prepare_on_each_rank(
            comm,
            || {
                let driver = state.as_mut().expect("only rank zero owns the driver");
                if let Some(values) = responses.take()
                    && !driver.submit(values)
                {
                    return Err(DistError::Workload(
                        "invalid probe width or noncanonical residue".into(),
                    ));
                }
                Option::<u64>::CODEC.encode(
                    &driver
                        .next_batch()
                        .map(|batch| batch.field.characteristic()),
                )
            },
            |bytes| {
                let Some(prime) = Option::<u64>::CODEC.decode(bytes)? else {
                    return Ok(None);
                };
                match current {
                    Some((old, _)) if old == prime => Ok(current),
                    _ => Ok(Some((prime, project(prime_field(prime)?)))),
                }
            },
        )?;
        let Some((_, projection)) = &current else {
            break;
        };
        let points = state
            .as_ref()
            .and_then(RationalReconstructState::next_batch)
            .map_or(&[][..], |batch| batch.points.as_slice());
        responses = distributed_rayon_map(
            comm,
            points,
            Vec::<u64>::CODEC,
            |point| evaluate(projection, point),
            Option::<Vec<u64>>::CODEC,
            options,
        )?;
    }
    let result = state
        .map(|driver| {
            driver.into_result().ok_or_else(|| {
                DistError::Workload(
                    "invalid variables or exhausted rational reconstruction limits".into(),
                )
            })
        })
        .transpose();
    broadcast_root_status(comm, result.as_ref().err())?;
    result
}

type WireSystem = (
    u64,
    (Vec<((u64, u64), RationalFunction)>, Vec<RationalFunction>),
);

fn encode_system(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
) -> Result<Vec<u8>> {
    if matrix.rows() != rhs.len() {
        return Err(DistError::Workload(
            "sparse system RHS length mismatch".into(),
        ));
    }
    let entries = matrix
        .iter_nonzero()
        .map(|(i, j, value)| ((i as u64, j as u64), value.clone()))
        .collect();
    WireSystem::CODEC.encode(&(matrix.columns() as u64, (entries, rhs.to_vec())))
}

fn decode_system(bytes: &[u8]) -> Result<(SparseRationalFunctionMatrix, Vec<RationalFunction>)> {
    let (columns, (entries, rhs)) = WireSystem::CODEC.decode(bytes)?;
    let index = |value| {
        usize::try_from(value).map_err(|_| DistError::Workload("sparse index overflow".into()))
    };
    let entries = entries
        .into_iter()
        .map(|((i, j), value)| Ok((index(i)?, index(j)?, value)))
        .collect::<Result<Vec<_>>>()?;
    let matrix = SparseRationalFunctionMatrix::from_triplets(rhs.len(), index(columns)?, entries)
        .map_err(|error| DistError::Workload(error.to_string()))?;
    Ok((matrix, rhs))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::LocalCluster;
    use crate::scheduler::ScheduleMode;

    #[test]
    fn repeated_batches_share_projections_and_respect_the_local_rayon_threshold() {
        let variables = ["a", "b", "c", "d"].map(Symbol::new);
        let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(32).unwrap())
            .with_rayon_threshold(NonZeroUsize::new(2).unwrap());
        let counts = LocalCluster::run(3, |comm| {
            let state = (comm.rank() == 0).then(|| {
                RationalReconstructState::new(&variables, 1, BlackBoxReconstructLimits::new(8, 8))
            });
            let mut fields = BTreeSet::new();
            let mut projections = 0;
            let calls = [AtomicUsize::new(0), AtomicUsize::new(0)];
            let result = run_batches(
                comm,
                state,
                |field| {
                    fields.insert(field.characteristic());
                    projections += 1;
                    field
                },
                |f, point| {
                    let parallel = rayon::current_thread_index().is_some();
                    calls[usize::from(parallel)].fetch_add(1, Ordering::Relaxed);
                    Ok(Some(vec![f.add(f.pow(point[0], 8), point[3])]))
                },
                &options,
            )
            .unwrap();
            assert_eq!(result.is_some(), comm.rank() == 0);
            assert_eq!(projections, fields.len());
            calls.map(AtomicUsize::into_inner)
        });
        assert!(counts[0][0] > 0, "single-point probes should stay serial");
        assert!(
            counts.iter().all(|rank| rank[1] > 0),
            "large batches should reach Rayon on each rank"
        );
    }
}
