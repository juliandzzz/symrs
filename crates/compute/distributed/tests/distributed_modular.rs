mod compact_gcd;
mod reconstruction;

use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::modular::{PrimePool, Zp64, large_primes};
use symrs_algebra::{
    BlackBoxReconstructLimits, CompactPoly, GcdLimits, PackedMonomial, RationalFunction,
    SparseRationalFunctionMatrix,
};
use symrs_core::Symbol;
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::modular::{
    distributed_blackbox_reconstruct, distributed_compact_poly_gcd,
    distributed_compact_poly_gcd_batch, distributed_compact_poly_gcd_batch_with_limits,
    distributed_compact_poly_gcd_with_limits, distributed_modular_linear_solve,
    distributed_sparse_rational_solve, distributed_zp64_crt_batch, distributed_zp64_reconstruct,
};
use symrs_distributed::{Communicator, DistError, LocalCluster};

#[test]
fn compact_batches_and_ordered_lifts_match_across_schedules() {
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let options = ScheduleOptions::new(mode, NonZeroUsize::new(2).unwrap())
            .with_rayon_threshold(NonZeroUsize::new(2).unwrap());
        for ranks in [1, 3, 7] {
            LocalCluster::run(ranks, |comm| compact_gcd::check_workloads(comm, &options));
        }
    }
}

#[test]
fn compact_gcd_requires_enough_independent_images_and_recovers_collectively() {
    let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::MIN);
    for (bits, count, degree) in [(96, 2, 8), (350, 6, 16), (807, 13, 32)] {
        let (pair, expected) = compact_gcd::fixture(bits, degree);
        let primes: Vec<_> = large_primes(count).collect();
        let short = PrimePool::new(&primes[..count - 1]).unwrap();
        let enough = PrimePool::new(&primes).unwrap();
        LocalCluster::run(3, |comm| {
            let root = comm.rank() == 0;
            let error =
                distributed_compact_poly_gcd(comm, root.then_some((&pair, &short)), &options)
                    .unwrap_err();
            assert!(
                matches!(error, DistError::Peer { rank: 0, message } if message.contains("prime pool exhausted"))
            );
            let result =
                distributed_compact_poly_gcd(comm, root.then_some((&pair, &enough)), &options)
                    .unwrap();
            assert_eq!(result.as_ref(), root.then_some(&expected));
        });
    }
}

#[test]
fn root_gcd_limits_cover_worker_images_and_bound_partial_waves() {
    let (pair, expected) = compact_gcd::fixture(96, 8);
    let pool = PrimePool::new(&large_primes(12).collect::<Vec<_>>()).unwrap();
    let options = ScheduleOptions::default();
    let tiny = GcdLimits::default().with_max_interpolation_bytes(8);
    let enough = GcdLimits::default()
        .with_max_interpolation_bytes(256 << 20)
        .with_max_primes(2);
    LocalCluster::run(3, |comm| {
        let root = comm.rank() == 0;
        let input = root.then_some((&pair, &pool));
        let pairs = if root {
            std::slice::from_ref(&pair)
        } else {
            &[]
        };
        let budget = if root { tiny } else { enough };
        let single =
            distributed_compact_poly_gcd_with_limits(comm, input, budget, &options).unwrap_err();
        let batch = distributed_compact_poly_gcd_batch_with_limits(comm, pairs, budget, &options)
            .unwrap_err();
        for error in [single, batch] {
            assert!(
                matches!(&error, DistError::Peer { rank: 1 | 2, message } if message.contains("resource limit") && message.contains("byte budget: 8")),
                "{error}"
            );
        }
        let no_primes = distributed_compact_poly_gcd_with_limits(
            comm,
            input,
            enough.with_max_primes(0),
            &options,
        )
        .unwrap_err();
        assert!(no_primes.to_string().contains("exhausted 0 prime attempts"));
        let short = distributed_compact_poly_gcd_with_limits(
            comm,
            input,
            enough.with_max_primes(1),
            &options,
        )
        .unwrap_err();
        assert!(
            short.to_string().contains("exhausted 1 prime attempts"),
            "{short}"
        );
        let budget = if root { enough } else { tiny };
        let single =
            distributed_compact_poly_gcd_with_limits(comm, input, budget, &options).unwrap();
        assert_eq!(single.as_ref(), root.then_some(&expected));
        let batch =
            distributed_compact_poly_gcd_batch_with_limits(comm, pairs, budget, &options).unwrap();
        assert_eq!(
            batch.as_deref(),
            root.then_some(std::slice::from_ref(&expected))
        );
    });
}

#[test]
fn worker_interpolation_limit_is_not_reported_as_an_unlucky_prime() {
    // (x + c)(x y^N + y + 1) has only six terms but a huge interpolation grid.
    let input = |c: i64| {
        let terms = [
            ([2, 100_000_000], 1),
            ([1, 100_000_000], c),
            ([1, 1], 1),
            ([1, 0], 1),
            ([0, 1], c),
            ([0, 0], c),
        ];
        CompactPoly::from_sorted_terms(
            vec![Symbol::new("x"), Symbol::new("y")],
            terms
                .into_iter()
                .map(|(e, k)| (PackedMonomial::new(&e), k.into()))
                .collect(),
        )
        .unwrap()
    };
    let pair = (input(1), input(2));
    let pool = PrimePool::new(&large_primes(1).collect::<Vec<_>>()).unwrap();
    LocalCluster::run(2, |comm| {
        let input = (comm.rank() == 0).then_some((&pair, &pool));
        let limits = GcdLimits::unbounded().with_max_interpolation_bytes(512 << 20);
        let error = distributed_compact_poly_gcd_with_limits(
            comm,
            input,
            limits,
            &ScheduleOptions::default(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, DistError::Peer { rank: 1, message } if message.contains("resource limit")),
            "{error}"
        );
    });
}

#[test]
fn compact_gcd_distinguishes_missing_input_from_trivial_empty_pool() {
    let options = ScheduleOptions::default();
    let pool = PrimePool::new(&[]).unwrap();
    let (pair, _) = compact_gcd::fixture(64, 1);
    let trivial = (pair.0.clone(), CompactPoly::default());
    LocalCluster::run(4, |comm| {
        let root = comm.rank() == 0;
        assert!(distributed_compact_poly_gcd(comm, None, &options).is_err());
        let result =
            distributed_compact_poly_gcd(comm, root.then_some((&trivial, &pool)), &options)
                .unwrap();
        assert_eq!(result, root.then(|| pair.0.neg()));
        let empty = distributed_compact_poly_gcd_batch(comm, &[], &options).unwrap();
        assert_eq!(empty, root.then(Vec::new));
    });
}

#[test]
fn blackbox_reconstruction_scales_with_sparse_support_and_stops_early() {
    let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(64).unwrap());
    for (ranks, n, degree) in [(2, 3, 5), (3, 4, 9), (5, 5, 16)] {
        let start = std::time::Instant::now();
        let counts = LocalCluster::run(ranks, |comm| {
            reconstruction::check_blackbox(comm, &options, n, degree)
        });
        assert!(counts.iter().all(|rank| !rank.is_empty()));
        let mut totals = std::collections::BTreeMap::new();
        for (prime, count) in counts.into_iter().flatten() {
            *totals.entry(prime).or_insert(0usize) += count;
        }
        let probes = totals.values().sum::<usize>();
        eprintln!(
            "{n} variables, degree {degree}+1, {ranks} ranks: {} primes, {probes} probes, {:?}",
            totals.len(),
            start.elapsed()
        );
        assert!((7..16).contains(&totals.len()));
        assert!(probes < 16_384);
    }
}

#[test]
fn sparse_rational_solve_certifies_four_parameter_systems() {
    let options = ScheduleOptions::default().with_rayon_threshold(NonZeroUsize::new(2).unwrap());
    for n in [6, 24, 96] {
        let start = std::time::Instant::now();
        LocalCluster::run(4, |comm| reconstruction::check_sparse(comm, &options, n));
        eprintln!(
            "{n}x{n}, {} entries, 4 ranks: {:?}",
            2 * n - 1,
            start.elapsed()
        );
    }
}

#[test]
fn blackbox_worker_errors_and_rejected_batches_leave_ranks_in_sync() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(8).unwrap());
    let limits = BlackBoxReconstructLimits::new(8, 3);
    LocalCluster::run(3, |comm| {
        let rank = comm.rank();
        let result = distributed_blackbox_reconstruct(
            comm,
            &vars,
            1,
            limits,
            |_, point| {
                if rank == 1 {
                    return Err(DistError::Workload("probe failed".into()));
                }
                Ok(Some(vec![point[0]]))
            },
            &options,
        );
        assert!(
            matches!(result, Err(DistError::Peer { rank: 1, message }) if message == "probe failed")
        );
        for malformed in [true, false] {
            let err = distributed_blackbox_reconstruct(
                comm,
                &vars,
                1,
                limits,
                |f, _| {
                    Ok(Some(if malformed {
                        vec![]
                    } else {
                        vec![f.characteristic()]
                    }))
                },
                &options,
            )
            .unwrap_err();
            assert!(err.to_string().contains("invalid probe"));
        }
        let exhausted = distributed_blackbox_reconstruct(
            comm,
            &vars,
            1,
            limits.with_max_primes(1),
            |_, _| Ok(None),
            &options,
        )
        .unwrap_err();
        assert!(exhausted.to_string().contains("exhausted"));
        assert_eq!(
            distributed_blackbox_reconstruct(
                comm,
                &vars,
                0,
                limits,
                |_, _| unreachable!(),
                &options
            )
            .unwrap(),
            (rank == 0).then(Vec::new)
        );
        comm.barrier().unwrap();
    });
}

#[test]
fn sparse_solve_collectively_rejects_bad_shapes_and_false_certificates() {
    let matrix = SparseRationalFunctionMatrix::zeros(1, 0).unwrap();
    let rhs = [RationalFunction::one()];
    LocalCluster::run(3, |comm| {
        let options = ScheduleOptions::default();
        let solve = |values| {
            distributed_sparse_rational_solve(
                comm,
                (comm.rank() == 0).then_some((
                    &matrix,
                    values,
                    BlackBoxReconstructLimits::default(),
                )),
                &options,
            )
        };
        assert!(distributed_sparse_rational_solve(comm, None, &options).is_err());
        assert!(
            solve(&[])
                .unwrap_err()
                .to_string()
                .contains("RHS length mismatch")
        );
        // No unknowns: reconstruction yields the empty vector, but 0 = 1 is false.
        assert!(solve(&rhs).unwrap_err().to_string().contains("A*x=b"));
        comm.barrier().unwrap();
    });
}

#[test]
fn uneven_ranks_recover_large_exact_sparse_solution() {
    let expected = vec![
        BigRational::new(BigInt::from(1) << 90, BigInt::from(113)),
        BigRational::new(BigInt::from(-37), (BigInt::from(1) << 67) + 15),
        fraction(9, 11),
    ];
    let matrix = [
        (0, 0, fraction(3, 1)),
        (0, 0, fraction(-1, 1)),
        (0, 2, fraction(1, 5)),
        (1, 1, fraction(3, 1)),
        (1, 2, fraction(7, 1)),
        (2, 2, fraction(4, 1)),
    ];
    let rhs = [
        &expected[0] * fraction(2, 1) + &expected[2] * fraction(1, 5),
        &expected[1] * fraction(3, 1) + &expected[2] * fraction(7, 1),
        &expected[2] * fraction(4, 1),
    ];
    let primes: Vec<_> = [2, 5, 11].into_iter().chain(large_primes(8)).collect();
    let options = ScheduleOptions::new(ScheduleMode::Dynamic, NonZeroUsize::new(2).unwrap())
        .with_rayon_threshold(NonZeroUsize::new(1).unwrap());
    for ranks in [1, 3, 4, 7, 13] {
        let results = LocalCluster::run(ranks, |comm| {
            if comm.rank() == 0 {
                distributed_modular_linear_solve(comm, &matrix, &rhs, &primes, &options)
            } else {
                distributed_modular_linear_solve(comm, &[], &[], &[], &options)
            }
        });
        for (rank, result) in results.into_iter().enumerate() {
            assert_eq!(result.unwrap().as_ref(), (rank == 0).then_some(&expected));
        }
    }
}

#[test]
fn independently_evaluated_prime_images_lift_in_input_order() {
    let primes = [5, 7, 11, 101, 103, 107];
    let expected = vec![fraction(-5, 7), fraction(41, 9), fraction(0, 1)];
    let evaluate = |field: Zp64| {
        let first = field.div(field.neg(field.normalize(5)), field.normalize(7));
        Ok(first.map(|first| {
            vec![
                first,
                field.div(field.normalize(41), field.normalize(9)).unwrap(),
                0,
            ]
        }))
    };
    let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(2).unwrap());
    for ranks in [1, 4] {
        for (rank, result) in LocalCluster::run(ranks, |comm| {
            let input = if comm.rank() == 0 {
                primes.as_slice()
            } else {
                &[]
            };
            distributed_zp64_reconstruct(comm, input, evaluate, &options)
        })
        .into_iter()
        .enumerate()
        {
            assert_eq!(result.unwrap().as_ref(), (rank == 0).then_some(&expected));
        }
    }
}

#[test]
fn crt_sweep_lifts_coordinates_modulo_exact_product_of_usable_primes() {
    let primes = [7, 11, 13, 17, 19];
    let modulus = 7 * 13 * 17 * 19;
    for ranks in [1, 4] {
        for (rank, batch) in LocalCluster::run(ranks, |comm| {
            distributed_zp64_crt_batch(
                comm,
                if comm.rank() == 0 { &primes } else { &[] },
                |field| {
                    Ok((field.characteristic() != 11)
                        .then(|| vec![field.neg(1), field.normalize(1000), 0]))
                },
                &ScheduleOptions::default(),
            )
        })
        .into_iter()
        .enumerate()
        {
            let batch = batch.unwrap();
            if rank == 0 {
                let batch = batch.unwrap();
                assert_eq!(batch.modulus, BigInt::from(modulus));
                assert_eq!(batch.residues, [modulus - 1, 1000, 0].map(BigInt::from));
            } else {
                assert!(batch.is_none());
            }
        }
    }
}

#[test]
fn crt_sweep_rejects_bad_images_collectively() {
    LocalCluster::run(3, |comm| {
        let primes: &[u64] = if comm.rank() == 0 { &[5, 7] } else { &[] };
        for case in 0..3 {
            let result = distributed_zp64_crt_batch(
                comm,
                primes,
                |field| {
                    Ok(match case {
                        0 => None,
                        1 => Some(vec![field.characteristic()]),
                        _ => Some(vec![0; field.characteristic() as usize]),
                    })
                },
                &ScheduleOptions::default(),
            );
            let message = result.unwrap_err().to_string();
            assert!(
                message.contains(
                    [
                        "no usable prime",
                        "noncanonical",
                        "inconsistent image length"
                    ][case]
                ),
                "{message}"
            );
        }
    });
}

#[test]
fn a_congruent_but_inexact_lift_fails_on_every_rank() {
    let options = ScheduleOptions::default();
    for result in LocalCluster::run(4, |comm| {
        if comm.rank() == 0 {
            distributed_modular_linear_solve(
                comm,
                &[(0, 0, fraction(1, 1))],
                &[fraction(101, 1)],
                &[101],
                &options,
            )
        } else {
            distributed_modular_linear_solve(comm, &[], &[], &[], &options)
        }
    }) {
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("insufficient combined modulus"),
            "{message}"
        );
        assert!(message.contains("exact A*x=b verification"), "{message}");
    }
}

#[test]
fn root_validation_failure_reaches_every_rank() {
    let options = ScheduleOptions::default();
    LocalCluster::run(4, |comm| {
        for (primes, expected) in [
            ([101, 101], "duplicate prime 101"),
            ([101, 9], "9 is not a Zp64 prime"),
        ] {
            let input: &[u64] = if comm.rank() == 0 { &primes } else { &[] };
            let result = distributed_zp64_reconstruct(
                comm,
                input,
                |_| panic!("invalid primes must not run"),
                &options,
            );
            let error = result.unwrap_err();
            assert!(
                matches!(&error, DistError::Peer { rank: 0, message } if message.contains(expected)),
                "expected {expected:?}; got {error}"
            );
        }
    });
}

#[test]
fn remote_evaluator_error_reports_the_origin_on_every_rank() {
    let results = LocalCluster::run(5, |comm| {
        let primes: &[u64] = if comm.rank() == 0 { &[5, 7, 11] } else { &[] };
        distributed_zp64_crt_batch(
            comm,
            primes,
            |field| {
                if field.characteristic() == 11 {
                    Err(DistError::Workload("prime evaluator failed".into()))
                } else {
                    Ok(Some(vec![1]))
                }
            },
            &ScheduleOptions::default(),
        )
    });
    for result in results {
        assert!(matches!(
            result,
            Err(DistError::Peer { rank: 2, message }) if message.contains("prime evaluator failed")
        ));
    }
}

#[test]
fn sparse_solve_reports_bad_systems_and_prime_failures_collectively() {
    let options = ScheduleOptions::default();
    let cases = [
        (
            (usize::MAX, 0, fraction(1, 1)),
            fraction(1, 1),
            101,
            "out of bounds",
        ),
        ((0, 1, fraction(1, 1)), fraction(1, 1), 101, "out of bounds"),
        (
            (0, 0, fraction(1, 1)),
            BigRational::new_raw(1.into(), 0.into()),
            101,
            "denominator is not positive",
        ),
        (
            (0, 0, fraction(1, 5)),
            fraction(1, 1),
            5,
            "no usable prime images",
        ),
        (
            (0, 0, fraction(1, 1)),
            fraction(1, 7),
            7,
            "no usable prime images",
        ),
        (
            (0, 0, fraction(11, 1)),
            fraction(11, 1),
            11,
            "no usable prime images",
        ),
        (
            (0, 0, fraction(0, 1)),
            fraction(0, 1),
            101,
            "no usable prime images",
        ),
        (
            (0, 0, fraction(1, 1)),
            fraction(1, 1),
            9,
            "not a Zp64 prime",
        ),
        (
            (0, 0, fraction(1, 1)),
            fraction(10, 1),
            101,
            "for rational coordinate 0",
        ),
    ];
    LocalCluster::run(5, |comm| {
        for (entry, rhs, prime, expected) in &cases {
            let result = if comm.rank() == 0 {
                distributed_modular_linear_solve(
                    comm,
                    std::slice::from_ref(entry),
                    std::slice::from_ref(rhs),
                    &[*prime],
                    &options,
                )
            } else {
                distributed_modular_linear_solve(comm, &[], &[], &[], &options)
            };
            let error = result.unwrap_err();
            assert!(
                matches!(&error, DistError::Peer { rank: 0, message } if message.contains(expected)),
                "expected {expected:?}; got {error}"
            );
        }

        let primes: &[u64] = if comm.rank() == 0 { &[101] } else { &[] };
        let result = distributed_modular_linear_solve(comm, &[], &[], primes, &options).unwrap();
        assert_eq!(result, (comm.rank() == 0).then(Vec::new));
    });
}

fn fraction(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
