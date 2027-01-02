use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::hep_ibp::{IbpReduction, distributed_ibp_sweep};
use symrs_distributed::{Communicator, DistError, LocalCluster};
use symrs_hep::ibp::{IbpSystem, IntegralFamily, IntegralId, SeedBounds};

#[test]
fn laporta_bubble_kinematics_match_closed_form_and_exact_local_reduction() {
    let s = Symbol::new("s");
    let d = Symbol::new("d");
    let family = IntegralFamily::massless_bubble(RationalFunction::variable(s.clone())).unwrap();
    let target = family.integral(&[2, 1]).unwrap();
    let master = family.integral(&[1, 1]).unwrap();
    let zero_sector = family.integral(&[-1, 1]).unwrap();
    let targets = [target.clone(), zero_sector.clone(), master.clone()];
    let system = IbpSystem::generate(&family, &targets, SeedBounds::new(3, 0)).unwrap();
    let points = [
        BTreeMap::from([(s.clone(), rational(3, 2))]),
        BTreeMap::from([(s.clone(), rational(-5, 4))]),
        BTreeMap::new(),
        BTreeMap::from([(s.clone(), rational(11, 7)), (d.clone(), rational(5, 2))]),
        BTreeMap::from([(s.clone(), rational(0, 1))]),
        BTreeMap::from([(s.clone(), rational(3, 2))]),
    ];
    let expected = points
        .iter()
        .map(|point| {
            let specialization = point
                .iter()
                .map(|(scale, value)| {
                    (
                        scale.clone(),
                        RationalFunction::from_rational(value.clone()),
                    )
                })
                .collect();
            let reference = system
                .reduce_direct_specialized(&targets, &specialization)
                .unwrap();
            assert!(reference.stats.certified);
            assert!(reference.solutions[&zero_sector].is_empty());
            if point.get(&s) == Some(&rational(0, 1)) {
                // Specialization lowers the rank of the master space. Substituting
                // into the generic solved expression would instead divide by zero.
                assert!(reference.masters.is_empty());
                assert!(reference.solutions.values().all(BTreeMap::is_empty));
            } else {
                let s_value = point.get(&s).cloned().map_or_else(
                    || RationalFunction::variable(s.clone()),
                    RationalFunction::from_rational,
                );
                let d_value = point.get(&d).cloned().map_or_else(
                    || RationalFunction::variable(d.clone()),
                    RationalFunction::from_rational,
                );
                let bubble_ratio = RationalFunction::from_rational(rational(3, 1))
                    .sub(&d_value)
                    .unwrap()
                    .div(&s_value)
                    .unwrap();
                assert_eq!(reference.masters, std::slice::from_ref(&master));
                assert_eq!(
                    reference.solutions[&target],
                    BTreeMap::from([(master.clone(), bubble_ratio)])
                );
                assert_eq!(
                    reference.solutions[&master],
                    BTreeMap::from([(master.clone(), RationalFunction::one())])
                );
            }
            IbpReduction {
                masters: reference.masters,
                solutions: reference.solutions,
            }
        })
        .collect::<Vec<_>>();

    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        for ranks in [1, 4] {
            let results = LocalCluster::run(ranks, |comm| {
                let (local_targets, local_points) = if comm.rank() == 0 {
                    (targets.as_slice(), points.as_slice())
                } else {
                    (&targets[..1], &points[..1])
                };
                distributed_ibp_sweep(comm, &system, local_targets, local_points, &schedule(mode))
                    .unwrap()
            });
            assert_eq!(results[0].as_deref().unwrap(), expected);
            assert!(results[1..].iter().all(Option::is_none));
        }
    }
}

#[test]
fn invalid_worker_target_fails_collectively_and_leaves_cluster_reusable() {
    let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
    let target = family.integral(&[2]).unwrap();
    let system = IbpSystem::generate(&family, &[target], SeedBounds::new(2, 0)).unwrap();
    let invalid = IntegralId::new(vec![2, 1]);
    let points = [BTreeMap::new()];
    let schedule = schedule(ScheduleMode::Dynamic);
    let errors = LocalCluster::run(4, |comm| {
        let result = distributed_ibp_sweep(
            comm,
            &system,
            std::slice::from_ref(&invalid),
            &points,
            &schedule,
        );
        let error = result.unwrap_err();
        assert!(matches!(error, DistError::Peer { rank, .. } if rank > 0));
        let empty = distributed_ibp_sweep(comm, &system, &[], &[], &schedule).unwrap();
        assert_eq!(empty, (comm.rank() == 0).then(Vec::new));
        error.to_string()
    });
    assert!(errors.iter().all(|error| error == &errors[0]));
    assert!(errors[0].contains("target I[2,1] is not part of the generated IBP system"));
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn schedule(mode: ScheduleMode) -> ScheduleOptions {
    let two = NonZeroUsize::new(2).unwrap();
    ScheduleOptions::new(mode, two).with_rayon_threshold(two)
}
