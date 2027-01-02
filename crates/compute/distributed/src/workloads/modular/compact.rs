//! Certified integer polynomial GCDs, scheduled by input pair or prime field.

use symrs_algebra::modular::PrimePool;
use symrs_algebra::{CompactGcdImage, CompactGcdPlan, CompactPoly, GcdLimits, PolynomialError};
use symrs_core::WorkGuard;

use super::crt::prime_field;
use crate::collectives::broadcast_value;
use crate::coordination::broadcast_root_result;
use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::WireCodec;
use crate::{Communicator, DistError, Result};

/// Compute independent integer GCDs in input order. Rank zero supplies the
/// pairs and receives the results; all other ranks supply an empty slice.
/// Each pair uses [`CompactPoly::gcd_zp64`] in the union of its input rings.
///
/// # Errors
/// Polynomial, codec and scheduling failures terminate the batch collectively.
pub fn distributed_compact_poly_gcd_batch(
    comm: &(impl Communicator + ?Sized),
    pairs: &[(CompactPoly, CompactPoly)],
    options: &ScheduleOptions,
) -> Result<Option<Vec<CompactPoly>>> {
    distributed_compact_poly_gcd_batch_with_limits(comm, pairs, GcdLimits::unbounded(), options)
}

/// Like [`distributed_compact_poly_gcd_batch`], with rank zero’s per-pair limits.
///
/// # Errors
/// Budget exhaustion or a polynomial, codec or scheduling error fails the batch collectively.
pub fn distributed_compact_poly_gcd_batch_with_limits(
    comm: &(impl Communicator + ?Sized),
    pairs: &[(CompactPoly, CompactPoly)],
    limits: GcdLimits,
    options: &ScheduleOptions,
) -> Result<Option<Vec<CompactPoly>>> {
    let limits = broadcast_value(comm, 0, Some(&limits), &GcdLimits::CODEC)?;
    distributed_rayon_map(
        comm,
        pairs,
        <(CompactPoly, CompactPoly)>::CODEC,
        |(left, right)| {
            left.gcd_zp64_with_limits(right, limits)
                .map_err(polynomial_error)
        },
        CompactPoly::CODEC,
        options,
    )
}

/// Lift one integer GCD from distinct modular images, without a PRS fallback.
///
/// Rank zero supplies the input pair and ordered prime pool. Other ranks pass
/// `None`. The pair is broadcast once. At most one chunk per computing rank
/// is scheduled per wave. Rank zero consumes images in pool order, checking
/// the degree certificate and exact divisibility before returning the GCD.
/// Other ranks return `None`. Trivial cases do not require any primes.
///
/// # Errors
/// Missing input, an exhausted pool without a certified lift, or a codec,
/// polynomial or scheduling failure is reported collectively.
pub fn distributed_compact_poly_gcd(
    comm: &(impl Communicator + ?Sized),
    input: Option<(&(CompactPoly, CompactPoly), &PrimePool)>,
    options: &ScheduleOptions,
) -> Result<Option<CompactPoly>> {
    distributed_compact_poly_gcd_with_limits(comm, input, GcdLimits::unbounded(), options)
}

/// Like [`distributed_compact_poly_gcd`], with limits chosen by rank zero.
/// The prime budget includes unlucky attempts; no speculative wave crosses it.
///
/// # Errors
/// Returns a collective error on budget or pool exhaustion, missing input,
/// or polynomial, codec or scheduling failure.
pub fn distributed_compact_poly_gcd_with_limits(
    comm: &(impl Communicator + ?Sized),
    input: Option<(&(CompactPoly, CompactPoly), &PrimePool)>,
    limits: GcdLimits,
    options: &ScheduleOptions,
) -> Result<Option<CompactPoly>> {
    let limits = broadcast_value(comm, 0, Some(&limits), &GcdLimits::CODEC)?;
    let plan = {
        let pair = broadcast_value(
            comm,
            0,
            input.map(|(pair, _)| pair),
            &<(CompactPoly, CompactPoly)>::CODEC,
        )?;
        CompactGcdPlan::new_with_limits(&pair.0, &pair.1, limits)
    };
    let session = match plan {
        CompactGcdPlan::Trivial(gcd) => return Ok((comm.rank() == 0).then_some(gcd)),
        CompactGcdPlan::Modular(session) => session,
    };
    let mut tasks = input
        .into_iter()
        .flat_map(|(_, primes)| primes.fields())
        .enumerate()
        .map(|(index, field)| (index as u64, field.characteristic()))
        .peekable();
    let mut attempts = WorkGuard::with_limit(Some(limits.max_primes));
    let mut lifter = session.lifter();
    loop {
        let remaining = attempts.remaining().expect("prime budget is explicit");
        let (wave, schedule) = options.next_wave(comm.size(), &mut tasks.by_ref().take(remaining));
        let images = distributed_rayon_map(
            comm,
            &wave,
            <(u64, u64)>::CODEC,
            |&(attempt, prime)| {
                session
                    .try_image(prime_field(prime)?, attempt)
                    .map_err(polynomial_error)
            },
            Option::<CompactGcdImage>::CODEC,
            &schedule,
        )?;
        let mut gcd = None;
        let done = broadcast_root_result(comm, || {
            attempts
                .charge(wave.len())
                .map_err(|error| DistError::Workload(error.to_string()))?;
            let images = images.expect("rank zero receives all prime images");
            for (task, image) in wave.into_iter().zip(images) {
                let Some(image) = image else { continue };
                if task != (image.attempt, image.prime) {
                    return Err(DistError::Workload(
                        "GCD image does not match assigned prime".into(),
                    ));
                }
                if let Some(candidate) = lifter.push(image).map_err(polynomial_error)? {
                    gcd = Some(candidate);
                    return Ok(vec![1]);
                }
            }
            if attempts.remaining() == Some(0) {
                return Err(polynomial_error(PolynomialError::ResourceLimit(format!(
                    "modular GCD exhausted {} prime attempts",
                    limits.max_primes
                ))));
            }
            if tasks.peek().is_none() {
                return Err(DistError::Workload(
                    "prime pool exhausted before GCD certification".into(),
                ));
            }
            Ok(Vec::new())
        })?;
        if !done.is_empty() {
            return Ok(gcd);
        }
    }
}

fn polynomial_error(error: PolynomialError) -> DistError {
    DistError::Workload(error.to_string())
}
