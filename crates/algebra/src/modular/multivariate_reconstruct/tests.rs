use num_bigint::BigInt;
use num_rational::BigRational;

use super::*;

#[test]
fn reconstruction_grows_lazily_through_unbounded_and_custom_budgets() {
    const UNBOUNDED: BlackBoxReconstructLimits = BlackBoxReconstructLimits::unbounded();
    assert_eq!(BlackBoxReconstructLimits::default(), UNBOUNDED);
    assert_eq!(UNBOUNDED.max_primes, usize::MAX);
    assert_eq!(UNBOUNDED.max_total_degree, u32::MAX);
    assert_eq!(UNBOUNDED.max_terms, usize::MAX);
    assert_eq!(UNBOUNDED.max_samples_per_prime, usize::MAX);
    assert_eq!(UNBOUNDED.max_singular_samples_per_prime, usize::MAX);
    let vars = symbols(1);
    let expected = RationalFunction::variable(vars[0].clone())
        .pow(129)
        .unwrap();
    for limits in [
        BlackBoxReconstructLimits::default(),
        UNBOUNDED,
        UNBOUNDED.with_max_total_degree(129),
    ] {
        let answer = reconstruct_rational_black_box(&vars, 1, limits, |f, p| {
            Ok::<_, ()>(Some(vec![f.pow(p[0], 129)]))
        })
        .unwrap()
        .unwrap();
        assert_eq!(answer.as_slice(), std::slice::from_ref(&expected));
    }
}

#[test]
fn singular_probe_budget_applies_across_stages_without_hidden_retry_caps() {
    for arity in [1, 2] {
        let vars = symbols(arity);
        for (budget, succeeds) in [(47, false), (48, true)] {
            let limits = BlackBoxReconstructLimits::unbounded()
                .with_max_primes(4)
                .with_max_singular_samples_per_prime(budget);
            let mut misses = 48usize;
            let result = reconstruct_rational_with_batches(&vars, 1, limits, |batch| {
                Ok::<_, ()>(
                    batch
                        .points
                        .iter()
                        .map(|point| {
                            if misses == 0 {
                                Some(vec![point[0]])
                            } else {
                                misses -= 1;
                                None
                            }
                        })
                        .collect(),
                )
            })
            .unwrap();
            assert_eq!(result.is_some(), succeeds);
        }
    }
}

#[test]
fn cancellation_stops_unbounded_reconstruction_and_enters_worker_scopes() {
    let token = symrs_core::CancellationToken::new();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let result = pool.install(|| {
        symrs_core::with_cancellation(&token, || {
            reconstruct_rational_black_box(
                &symbols(1),
                1,
                BlackBoxReconstructLimits::unbounded(),
                |f, p| {
                    assert!(!symrs_core::ActiveCancellation::snapshot().is_empty());
                    Ok::<_, ()>(Some(vec![f.pow(p[0], 32)]))
                },
            )
        })
    });
    assert!(result.unwrap().is_some());
    let result = symrs_core::with_cancellation(&token, || {
        reconstruct_rational_black_box(
            &symbols(1),
            1,
            BlackBoxReconstructLimits::unbounded(),
            |_, _| {
                token.cancel();
                Ok::<_, ()>(None)
            },
        )
    });
    assert_eq!(result, Ok(None));
}

#[test]
fn shifted_block() {
    let variables = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
    let values = reconstruct_rational_black_box(
        &variables,
        2,
        BlackBoxReconstructLimits::default(),
        |f, p| {
            Ok::<_, ()>(
                f.div(f.add(f.mul(p[0], p[1]), 3), f.add(p[0], p[2]))
                    .map(|q| vec![q, p[1]]),
            )
        },
    )
    .unwrap()
    .unwrap();
    let [x, y, z] = variables.map(RationalFunction::variable);
    let three = RationalFunction::from_rational(num_rational::BigRational::from_integer(3.into()));
    let expected = x
        .mul(&y)
        .unwrap()
        .add(&three)
        .unwrap()
        .div(&x.add(&z).unwrap())
        .unwrap();
    assert_eq!(values, vec![expected, y]);
}

fn symbols(n: usize) -> Vec<Symbol> {
    (0..n).rev().map(|i| Symbol::new(format!("v{i}"))).collect()
}

fn integer(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}

#[test]
fn shifted_sparse_support_scales_with_terms_not_degree_simplex() {
    for (n, d) in [(3, 9u32), (5, 16), (6, 24)] {
        let variables = symbols(n);
        let wide = BigInt::from(1) << 108u32;
        let constant = BigRational::new(&wide + 3, &wide + 17);
        let limits = BlackBoxReconstructLimits::default()
            .with_max_terms(4)
            .with_max_total_degree(d + 5)
            .with_max_samples_per_prime(16_384);
        let mut probes = std::collections::BTreeMap::new();
        let started = std::time::Instant::now();
        let outputs = reconstruct_rational_with_batches(&variables, 3, limits, |batch| {
            let f = batch.field;
            *probes.entry(f.characteristic()).or_insert(0usize) += batch.points.len();
            let c = f
                .div(
                    f.reduce_bigint(constant.numer()),
                    f.reduce_bigint(constant.denom()),
                )
                .unwrap();
            Ok::<_, ()>(
                batch
                    .points
                    .iter()
                    .map(|x| {
                        let mixed = x
                            .iter()
                            .copied()
                            .fold(f.pow(x[0], u64::from(d) - n as u64), |p, v| f.mul(p, v));
                        let high = f.add(mixed, f.pow(x[n - 1], u64::from(d)));
                        let num = f.add(f.add(high, c), f.mul(7, f.pow(x[1], 3)));
                        let den = f.add(f.pow(x[0], 5), f.mul(x[1], x[2]));
                        Some(vec![f.div(num, den)?, f.sub(mixed, x[n - 1]), 0])
                    })
                    .collect(),
            )
        })
        .unwrap()
        .unwrap();
        eprintln!(
            "{n} variables, degree {d}+5, {} fields, {} probes (max {} per field), {:?}",
            probes.len(),
            probes.values().sum::<usize>(),
            probes.values().max().unwrap(),
            started.elapsed()
        );
        assert!(probes.len() >= 7 && probes.len() < limits.max_primes);
        let first = *probes.last_key_value().unwrap().1;
        assert!(
            probes
                .values()
                .rev()
                .skip(1)
                .all(|&count| 3 * count < first)
        );
        assert!(
            probes
                .values()
                .all(|&count| count <= limits.max_samples_per_prime)
        );
        let xs: Vec<_> = variables
            .into_iter()
            .map(RationalFunction::variable)
            .collect();
        let mixed = xs
            .iter()
            .fold(xs[0].pow(d - n as u32).unwrap(), |p, v| p.mul(v).unwrap());
        let high = mixed.add(&xs[n - 1].pow(d).unwrap()).unwrap();
        let numerator = high
            .add(&RationalFunction::from_rational(constant))
            .unwrap()
            .add(&integer(7).mul(&xs[1].pow(3).unwrap()).unwrap())
            .unwrap();
        let denominator = xs[0]
            .pow(5)
            .unwrap()
            .add(&xs[1].mul(&xs[2]).unwrap())
            .unwrap();
        assert_eq!(
            outputs,
            vec![
                numerator.div(&denominator).unwrap(),
                mixed.sub(&xs[n - 1]).unwrap(),
                integer(0)
            ]
        );
    }
}

#[test]
fn driver_retries_malformed_batches_and_stops_on_fresh_fields() {
    let vars = symbols(5);
    let mut driver = RationalReconstructState::new(&vars, 2, BlackBoxReconstructLimits::default());
    let first = driver.next_batch().unwrap().clone();
    assert_eq!(first.points, [vec![0; 5]]);
    assert!(!driver.submit(Vec::new()));
    assert!(!driver.submit(vec![Some(vec![0])]));
    assert!(!driver.submit(vec![Some(vec![first.field.characteristic(), 0])]));
    assert_eq!(driver.next_batch(), Some(&first));
    let mut counts = Vec::new();
    let mut missing = false;
    while let Some(batch) = driver.next_batch() {
        let p = batch.field.characteristic();
        if counts.last().is_none_or(|&(q, _)| q != p) {
            counts.push((p, 0));
        }
        counts.last_mut().unwrap().1 += batch.points.len();
        // Worker reconstructs the field from its wire characteristic.
        let f = Zp64::new(p).unwrap();
        let rows = batch
            .points
            .iter()
            .map(|point| {
                let sum = point.iter().fold(0, |v, &x| f.add(v, x));
                Some(vec![sum, f.div(1, f.add(2, sum))?])
            })
            .collect::<Vec<_>>();
        let mut rows = rows;
        if rows.len() > 2 && !missing {
            rows[1] = None;
            missing = true;
        }
        assert!(driver.submit(rows));
    }
    assert!(missing);
    assert_eq!(counts.len(), 4);
    assert!(counts[..2].iter().all(|&(_, count)| count > 4));
    assert!(counts[2..].iter().all(|&(_, count)| count == 1));
    let sum = vars.into_iter().fold(integer(0), |s, v| {
        s.add(&RationalFunction::variable(v)).unwrap()
    });
    let inverse = sum.add(&integer(2)).unwrap().reciprocal().unwrap();
    assert_eq!(driver.into_result().unwrap(), vec![sum, inverse]);
}

#[test]
fn constant_crt_and_univariate_pole_are_degenerate_cases() {
    let constant = BigRational::new((BigInt::from(1) << 180u32) + 7, (-47).into());
    let limits = BlackBoxReconstructLimits::default().with_max_samples_per_prime(1);
    let result = reconstruct_rational_black_box(&[], 2, limits, |f, x| {
        assert!(x.is_empty());
        Ok::<_, ()>(Some(vec![
            0,
            f.div(
                f.reduce_bigint(constant.numer()),
                f.reduce_bigint(constant.denom()),
            )
            .unwrap(),
        ]))
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        result,
        vec![integer(0), RationalFunction::from_rational(constant)]
    );
    let vars = symbols(1);
    let result =
        reconstruct_rational_black_box(&vars, 1, BlackBoxReconstructLimits::new(4, 10), |f, x| {
            Ok::<_, ()>(f.div(f.add(f.pow(x[0], 9), 3), x[0]).map(|v| vec![v]))
        })
        .unwrap()
        .unwrap();
    let x = RationalFunction::variable(vars[0].clone());
    assert_eq!(
        result,
        vec![x.pow(9).unwrap().add(&integer(3)).unwrap().div(&x).unwrap()]
    );
}

#[test]
fn limits_and_invalid_oracles_fail_closed() {
    let vars = symbols(3);
    let limits = BlackBoxReconstructLimits::new(4, 3);
    for budget in [
        limits.with_max_terms(1),
        limits.with_max_samples_per_prime(3),
        limits.with_max_total_degree(1),
        limits.with_max_primes(3),
    ] {
        let result = reconstruct_rational_black_box(&vars, 1, budget, |f, p| {
            Ok::<_, ()>(Some(vec![f.add(p[0], f.mul(p[1], p[2]))]))
        })
        .unwrap();
        assert!(result.is_none());
    }
    assert!(
        reconstruct_rational_black_box(&vars, 1, limits, |_, _| Ok::<_, ()>(None))
            .unwrap()
            .is_none()
    );
    assert!(
        reconstruct_rational_black_box(&vars, 1, limits, |_, _| Ok::<_, ()>(Some(vec![])))
            .unwrap()
            .is_none()
    );
    assert_eq!(
        reconstruct_rational_black_box(&vars, 1, limits, |_, _| Err("oracle")),
        Err("oracle")
    );
    assert!(
        RationalReconstructState::new(&[vars[0].clone(), vars[0].clone()], 1, limits)
            .next_batch()
            .is_none()
    );
    assert_eq!(
        RationalReconstructState::new(&vars, 0, limits).into_result(),
        Some(vec![])
    );
}

#[test]
fn fresh_field_disagreement_is_not_accepted_as_convergence() {
    let fields = large_prime_fields(4).collect::<Vec<_>>();
    let limits = BlackBoxReconstructLimits::new(4, 0);
    let result = reconstruct_rational_black_box(&[], 1, limits, |field, _| {
        Ok::<_, ()>(Some(vec![if field == fields[3] { 8 } else { 7 }]))
    })
    .unwrap();
    assert_eq!(result, None);
}

#[test]
fn vanished_term_in_first_image_triggers_same_field_rediscovery() {
    let vars = symbols(3);
    let first = large_prime_fields(1).next().unwrap().characteristic();
    let limits = BlackBoxReconstructLimits::new(7, 5);
    let mut counts = std::collections::BTreeMap::new();
    let result = reconstruct_rational_with_batches(&vars, 1, limits, |batch| {
        let f = batch.field;
        *counts.entry(f.characteristic()).or_insert(0usize) += batch.points.len();
        Ok::<_, ()>(
            batch
                .points
                .iter()
                .map(|p| {
                    let high = f.add(f.pow(p[0], 4), f.mul(f.normalize(first), f.pow(p[1], 4)));
                    Some(vec![f.div(f.add(high, p[2]), f.add(p[0], p[1]))?])
                })
                .collect(),
        )
    })
    .unwrap()
    .unwrap();
    let xs: Vec<_> = vars.into_iter().map(RationalFunction::variable).collect();
    let big = RationalFunction::from_rational(BigRational::from_integer(first.into()));
    let n = xs[0]
        .pow(4)
        .unwrap()
        .add(&big.mul(&xs[1].pow(4).unwrap()).unwrap())
        .unwrap()
        .add(&xs[2])
        .unwrap();
    assert_eq!(result, vec![n.div(&xs[0].add(&xs[1]).unwrap()).unwrap()]);
    let counts: Vec<_> = counts.into_values().rev().collect();
    assert_eq!(counts.len(), 7);
    // Only the first field pays for the axis scan. A changed support in the
    // next field still needs more probes than reusing the corrected support.
    assert!(counts[0] > counts[3] && counts[1] > counts[3], "{counts:?}");
}

#[test]
fn bounded_singular_oracles_exhaust_each_field_and_terminate() {
    let limits = BlackBoxReconstructLimits::default()
        .with_max_primes(3)
        .with_max_samples_per_prime(7);
    for arity in [0, 1, 3] {
        let mut probes = 0;
        let answer = reconstruct_rational_with_batches(&symbols(arity), 1, limits, |batch| {
            probes += batch.points.len();
            Ok::<_, ()>(vec![None; batch.points.len()])
        })
        .unwrap();
        assert_eq!(answer, None);
        assert_eq!(probes, if arity == 0 { 3 } else { 21 });
    }
}

#[test]
fn geometric_race_agrees_with_dense_newton_at_high_degrees() {
    let field = large_prime_fields(1).next().unwrap();
    let base = 17;
    for degree in [128, 512, 2048] {
        let probes: Vec<_> = (1..=degree + 1)
            .map(|i| {
                let x = field.pow(base, i as u64);
                let y = field.add(
                    field.pow(x, degree as u64),
                    field.add(5, field.mul(7, field.pow(x, 11))),
                );
                (x, y)
            })
            .collect();
        let moments: Vec<_> = probes[..9].iter().map(|&(_, y)| y).collect();
        let start = std::time::Instant::now();
        let sparse = [3, 5, 9]
            .into_iter()
            .find_map(|m| race::interpolate(field, base, degree, &moments[..m]))
            .unwrap();
        let sparse_time = start.elapsed();
        let start = std::time::Instant::now();
        let (_, dense) =
            crate::modular::reconstruction::interpolation_polynomials(field, &probes).unwrap();
        let dense_time = start.elapsed();
        let nonzero: Vec<_> = dense
            .into_iter()
            .enumerate()
            .filter(|&(_, v)| v != 0)
            .map(|(i, v)| (i as u32, v))
            .collect();
        assert_eq!(sparse, nonzero);
        assert_eq!(sparse, [(0, 5), (11, 7), (degree as u32, 1)]);
        eprintln!(
            "axis degree={degree}: race 9 probes {sparse_time:?}; dense {} probes {dense_time:?}",
            probes.len()
        );
    }
}

fn measured(
    variables: &[Symbol],
    outputs: usize,
    limits: BlackBoxReconstructLimits,
    oracle: impl Fn(Zp64, &[u64]) -> Option<Vec<u64>>,
) -> (Vec<RationalFunction>, Vec<usize>) {
    let mut probes = std::collections::BTreeMap::new();
    let start = std::time::Instant::now();
    let answer = reconstruct_rational_with_batches(variables, outputs, limits, |batch| {
        *probes.entry(batch.field.characteristic()).or_insert(0usize) += batch.points.len();
        Ok::<_, ()>(
            batch
                .points
                .iter()
                .map(|point| oracle(batch.field, point))
                .collect(),
        )
    })
    .unwrap()
    .unwrap();
    let counts: Vec<_> = probes.into_values().rev().collect();
    eprintln!(
        "degree budget={}: {counts:?} probes, {:?}",
        limits.max_total_degree,
        start.elapsed()
    );
    assert_eq!(counts.len(), 4);
    assert_eq!(&counts[2..], &[1, 1]);
    (answer, counts)
}

#[test]
fn sparse_slice_race_uses_linear_probes_without_factors() {
    let variables = symbols(2);
    let x = RationalFunction::variable(variables[0].clone());
    let y = RationalFunction::variable(variables[1].clone());
    for degree in [32, 64, 128] {
        let limits = BlackBoxReconstructLimits::new(4, degree + 2)
            .with_max_samples_per_prime(12 * degree as usize);
        let (answer, counts) = measured(&variables, 1, limits, |f, p| {
            let d = u64::from(degree);
            let n = f.add(f.add(f.pow(p[0], d), f.pow(p[1], d)), 3);
            Some(vec![f.div(n, f.add(1, f.mul(p[0], p[1])))?])
        });
        let n = x
            .pow(degree)
            .unwrap()
            .add(&y.pow(degree).unwrap())
            .unwrap()
            .add(&integer(3))
            .unwrap();
        let d = x.mul(&y).unwrap().add(&integer(1)).unwrap();
        assert_eq!(answer, [n.div(&d).unwrap()]);
        assert!(counts[0] < (degree as usize + 1).pow(2));
    }
}

#[test]
fn dense_slice_finishes_at_newton_bound() {
    let variables = symbols(2);
    let x = RationalFunction::variable(variables[0].clone());
    let y = RationalFunction::variable(variables[1].clone());
    for degree in [8, 16, 32] {
        let limits = BlackBoxReconstructLimits::new(4, degree);
        let (answer, counts) = measured(&variables, 1, limits, |f, p| {
            Some(vec![f.pow(f.add(p[0], p[1]), u64::from(degree))])
        });
        assert_eq!(answer, [x.add(&y).unwrap().pow(degree).unwrap()]);
        let d = degree as usize;
        // Two specializations per axis, two pilots and at most d extra directions.
        assert!(counts[0] <= 6 * (d + 2) + d * (d + 1) + 3);
    }
}

#[test]
fn axis_contents_are_removed_before_shifting_and_restored_before_crt() {
    let variables = symbols(3);
    let x = RationalFunction::variable(variables[0].clone());
    let y = RationalFunction::variable(variables[1].clone());
    let z = RationalFunction::variable(variables[2].clone());
    let denominator = z
        .sub(&integer(2))
        .unwrap()
        .pow(2)
        .unwrap()
        .mul(&x.mul(&y).unwrap().add(&integer(1)).unwrap())
        .unwrap();
    for degree in [32, 64, 128] {
        let oracle = |f: Zp64, p: &[u64]| {
            let power = f.pow(p[0], u64::from(degree));
            let n = f.mul(f.sub(power, 1), f.add(p[0], p[1]));
            let d = f.mul(f.pow(f.sub(p[2], 2), 2), f.add(1, f.mul(p[0], p[1])));
            Some(vec![f.div(n, d)?, f.mul(power, f.add(p[1], 1))])
        };
        let limits = BlackBoxReconstructLimits::new(4, degree + 5);
        let (answer, counts) = measured(&variables, 2, limits, oracle);
        let power = x.pow(degree).unwrap();
        let numerator = power
            .sub(&integer(1))
            .unwrap()
            .mul(&x.add(&y).unwrap())
            .unwrap();
        assert_eq!(
            answer,
            [
                numerator.div(&denominator).unwrap(),
                power.mul(&y.add(&integer(1)).unwrap()).unwrap()
            ]
        );
        // The large exponent appears only in the two x specializations.
        assert!(counts[0] <= 2 * degree as usize + 96, "{counts:?}");
        if degree == 32 {
            for budget in [
                limits.with_max_terms(5),
                limits.with_max_total_degree(degree + 4),
            ] {
                let result = reconstruct_rational_black_box(&variables, 2, budget, |f, p| {
                    Ok::<_, ()>(oracle(f, p))
                })
                .unwrap();
                assert!(result.is_none());
            }
        }
    }
}

#[test]
#[ignore = "FireFly 2.0 sparse rational benchmark; run sequentially with --nocapture"]
fn firefly2_sparse_f2() {
    // Klappert et al., arXiv:2004.01463, Newton/racing comparison, f₂.
    // Counts here cover the full Q lift, not just the first modular image.
    let vars = symbols(5);
    let limits = BlackBoxReconstructLimits::new(4, 320)
        .with_max_terms(3)
        .with_max_samples_per_prime(8192);
    let (answer, _) = measured(&vars, 1, limits, |f, z| {
        let n = f.add(f.add(f.pow(z[0], 100), f.pow(z[1], 200)), f.pow(z[2], 300));
        let p = z.iter().fold(1, |a, &b| f.mul(a, b));
        Some(vec![f.div(n, f.add(p, f.pow(p, 4)))?])
    });
    let z: Vec<_> = vars.into_iter().map(RationalFunction::variable).collect();
    let n = z[0]
        .pow(100)
        .unwrap()
        .add(&z[1].pow(200).unwrap())
        .unwrap()
        .add(&z[2].pow(300).unwrap())
        .unwrap();
    let p = z.iter().fold(integer(1), |a, b| a.mul(b).unwrap());
    let d = p.add(&p.pow(4).unwrap()).unwrap();
    assert_eq!(answer, [n.div(&d).unwrap()]);
}
