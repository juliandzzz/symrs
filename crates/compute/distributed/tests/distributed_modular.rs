use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::modular::{Zp64, large_primes};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::modular::{
    distributed_modular_linear_solve, distributed_zp64_crt_batch, distributed_zp64_reconstruct,
};
use symrs_distributed::{Communicator, DistError, LocalCluster};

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
