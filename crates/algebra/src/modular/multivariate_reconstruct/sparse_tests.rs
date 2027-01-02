//! Contracts of sparse keyed finite-field reconstruction.

use std::collections::{BTreeMap, BTreeSet};

use super::{PrimeFunction, SparseError, SparsePrimeReconstructor, SparseProbe, SupportPlan, Zp64};
use crate::modular::large_primes;

#[test]
fn support_replays_original_monomials_not_the_learning_residues() {
    fn shareable<T: Send + Sync>() {}
    shareable::<SupportPlan<(usize, usize)>>();
    shareable::<SparsePrimeReconstructor>();
    let fit = |prime, shift: &[u64], plan: Option<&SupportPlan<(usize, usize)>>| {
        let field = Zp64::new(prime).unwrap();
        let mut engine = SparsePrimeReconstructor::new(field, 3, 500, 16);
        let image = engine
            .reconstruct(shift, plan, |_, points| {
                Ok::<_, ()>(
                    points
                        .iter()
                        .map(|p| {
                            let sum = p.iter().fold(0, |s, &x| field.add(s, x));
                            let value = field.div(field.mul(p[0], p[2]), field.add(1, p[1]))?;
                            let mut row = BTreeMap::new();
                            if sum != 0 {
                                row.insert((0, 7), field.neg(sum));
                            }
                            if value != 0 {
                                row.insert((9, 2), value);
                            }
                            Some(row)
                        })
                        .collect(),
                )
            })
            .unwrap();
        assert_eq!(image.len(), 2);
        assert_eq!(image[&(0, 7)].numerator.len(), shift.len());
        assert_eq!(
            image[&(0, 7)].evaluate(field, &[1, 2, 3, 4, 5, 6]),
            Some(prime - 21)
        );
        assert_eq!(
            image[&(9, 2)].numerator,
            BTreeMap::from([(vec![1, 0, 1, 0, 0, 0], 1)])
        );
        assert_eq!(
            image[&(9, 2)].evaluate(field, &[2, 4, 6, 0, 0, 0]),
            field.div(12, 5)
        );
        (SupportPlan::learn(&image), engine.samples())
    };
    let mut primes = large_primes(2);
    let (plan, discovery) = fit(primes.next().unwrap(), &[0; 6], None);
    let second = primes.next().unwrap();
    let (learned, replay) = fit(second, &[2; 6], Some(&plan));
    assert_eq!(plan, learned);
    assert!(replay < discovery, "{replay} vs {discovery}");
    assert_eq!(fit(second, &[2; 6], Some(&plan)), (learned, replay));
}

#[test]
fn omitted_zero_is_a_regular_observation_but_singular_probes_cost_budget() {
    let field = Zp64::new(101).unwrap();
    for (budget, succeeds) in [(3, false), (4, true)] {
        let mut engine = SparsePrimeReconstructor::new(field, 0, budget, 8);
        let mut singular = true;
        let image = engine.reconstruct(&[0], None, |_, points| {
            Ok::<_, ()>(
                points
                    .iter()
                    .map(|_| {
                        if std::mem::take(&mut singular) {
                            return None;
                        }
                        Some(BTreeMap::from([(5_usize, 0)]))
                    })
                    .collect(),
            )
        });
        assert_eq!(engine.samples(), budget);
        assert_eq!(image.is_ok(), succeeds);
        if succeeds {
            assert!(image.unwrap().is_empty());
        }
    }
    for (sample, succeeds) in [(Some(BTreeMap::<usize, u64>::new()), true), (None, false)] {
        let mut engine = SparsePrimeReconstructor::new(field, 1, 1, 0);
        let image = engine.reconstruct(&[], None, |_, _| Ok::<_, ()>(vec![sample.clone()]));
        assert_eq!(image.is_ok(), succeeds);
    }
}

#[test]
fn each_line_holdout_rejects_an_unexpected_key() {
    for bad in [1, 2] {
        let mut engine = SparsePrimeReconstructor::new(Zp64::new(101).unwrap(), 0, 3, 8);
        let image = engine.reconstruct(&[0], None, |kind, points| {
            assert_eq!(kind, SparseProbe::Fit);
            Ok::<_, ()>(
                points
                    .iter()
                    .enumerate()
                    .map(|(i, _)| Some((i == bad).then_some((8_usize, 1)).into_iter().collect()))
                    .collect(),
            )
        });
        assert!(matches!(image, Err(SparseError::Unusable)));
    }
}

#[test]
fn both_fresh_checks_are_disjoint_and_reject_changed_keys() {
    for bad in [1, 2] {
        let mut engine = SparsePrimeReconstructor::new(Zp64::new(101).unwrap(), 0, 30, 8);
        let mut visited = BTreeSet::new();
        let mut checks = 0;
        let image = engine.reconstruct(&[0, 0], None, |kind, points| {
            Ok::<_, ()>(
                points
                    .iter()
                    .map(|point| {
                        let fresh = visited.insert(point.clone());
                        let mut row = BTreeMap::from([(7, 3)]);
                        if kind == SparseProbe::Verify {
                            assert!(fresh);
                            checks += 1;
                            if checks == bad {
                                row.insert(8, 1);
                            }
                        }
                        Some(row)
                    })
                    .collect(),
            )
        });
        assert!(matches!(image, Err(SparseError::Unusable)));
        assert_eq!(checks, bad);
    }
}

#[test]
fn product_tree_lines_scale_past_the_newton_crossover_and_skip_poles() {
    let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
    for degree in [33, 129, 513] {
        let mut engine = SparsePrimeReconstructor::new(field, degree, usize::MAX, 8);
        let mut skipped = false;
        let image = engine
            .reconstruct(&[0], None, |_, points| {
                Ok::<_, ()>(
                    points
                        .iter()
                        .map(|p| {
                            if !std::mem::replace(&mut skipped, true) {
                                return None;
                            }
                            let n = field.add(field.pow(p[0], u64::from(degree)), 2);
                            let d = field.add(field.pow(p[0], u64::from(degree - 1)), 3);
                            Some(BTreeMap::from([(7, field.div(n, d)?)]))
                        })
                        .collect(),
                )
            })
            .unwrap();
        assert_eq!(
            image[&7],
            PrimeFunction {
                numerator: BTreeMap::from([(vec![0], 2), (vec![degree], 1)]),
                denominator: BTreeMap::from([(vec![0], 3), (vec![degree - 1], 1)]),
            }
        );
        assert_eq!(engine.samples(), 2 * degree as usize + 4);
    }
}

#[test]
fn stale_keys_can_be_relearned_without_resetting_the_field_budget() {
    let field = Zp64::new(101).unwrap();
    let mut engine = SparsePrimeReconstructor::new(field, 1, 100, 8);
    let plan = SupportPlan::learn(&BTreeMap::<String, PrimeFunction>::new());
    let oracle = |_: SparseProbe, points: &[Vec<u64>]| {
        Ok::<_, ()>(
            points
                .iter()
                .map(|p| {
                    Some(
                        (p[0] != 0)
                            .then(|| (String::from("x"), p[0]))
                            .into_iter()
                            .collect(),
                    )
                })
                .collect(),
        )
    };
    let stale = engine.reconstruct(&[0, 0], Some(&plan), oracle);
    assert!(matches!(stale, Err(SparseError::Unusable)));
    let used = engine.samples();
    let image = engine.reconstruct(&[0, 0], None, oracle).unwrap();
    assert_eq!(image["x"].numerator, BTreeMap::from([(vec![1, 0], 1)]));
    assert!(engine.samples() > used);
}

#[test]
fn malformed_batches_and_noncanonical_residues_fail_closed() {
    let field = Zp64::new(101).unwrap();
    for invalid in [vec![], vec![Some(BTreeMap::from([(1, 101)]))]] {
        let mut engine = SparsePrimeReconstructor::new(field, 0, 1, 0);
        let result = engine.reconstruct(&[], None, |_, _| Ok::<_, ()>(invalid.clone()));
        assert!(matches!(result, Err(SparseError::Unusable)));
    }
}

#[test]
fn cancellation_and_oracle_errors_are_not_singular_points() {
    let mut engine = SparsePrimeReconstructor::new(Zp64::new(101).unwrap(), 1, 10, 4);
    let error = engine.reconstruct::<usize, _>(&[0], None, |_, _| Err("unavailable"));
    assert!(matches!(error, Err(SparseError::Oracle("unavailable"))));
    let token = symrs_core::CancellationToken::new();
    let cancelled = symrs_core::with_cancellation(&token, || {
        engine.reconstruct::<usize, _>(&[0], None, |_, points| {
            token.cancel();
            Ok::<_, ()>(vec![None; points.len()])
        })
    });
    assert!(matches!(cancelled, Err(SparseError::Cancelled(_))));
}
