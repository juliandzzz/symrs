use super::*;
use crate::ibp::family::fraction;

#[test]
fn certified_import_and_conflicts_are_independent_of_insertion_order() {
    let family = IntegralFamily::massive_tadpole(RationalFunction::one());
    let specialization = BTreeMap::from([(family.dimension(), fraction(3, 1))]);
    let target = IntegralId::new(vec![3]);
    let shallow = BTreeMap::from([(IntegralId::new(vec![2]), fraction(-1, 4))]);
    let preferred = BTreeMap::from([(IntegralId::new(vec![1]), fraction(-1, 8))]);
    let solve_targets = std::slice::from_ref(&target);
    let mut certified = IbpSystem::generate(&family, solve_targets, SeedBounds::new(3, 0))
        .unwrap()
        .reduce_direct_specialized(solve_targets, &specialization)
        .unwrap();
    assert_eq!(certified.solutions[&target], preferred);

    for import_first in [true, false] {
        let cache = IbpReductionCache::new();
        if import_first {
            cache
                .insert_reduction_result(&family, &specialization, &certified)
                .unwrap();
        }
        cache
            .insert(&family, &specialization, &target, shallow.clone())
            .unwrap();
        cache
            .insert(
                &family,
                &specialization,
                &target,
                BTreeMap::from([(target.clone(), RationalFunction::one())]),
            )
            .unwrap();
        if !import_first {
            cache
                .insert_reduction_result(&family, &specialization, &certified)
                .unwrap();
        }
        assert_eq!(
            cache.lookup(&family, &specialization, &target),
            Some(preferred.clone())
        );
        assert_eq!(cache.len(), 1);
        assert!(cache.lookup(&family, &BTreeMap::new(), &target).is_none());
    }

    certified.stats.certified = false;
    let cache = IbpReductionCache::new();
    assert!(matches!(
        cache.insert_reduction_result(&family, &specialization, &certified),
        Err(IbpCacheError::UncertifiedReduction)
    ));
    assert!(cache.is_empty());
}

#[test]
fn wrong_arity_is_rejected_before_solving() {
    let family = IntegralFamily::massless_tadpole();
    let cache = IbpReductionCache::new();
    let target = IntegralId::new(vec![]);
    assert!(matches!(
        cache.reduce_with_cache(&family, std::slice::from_ref(&target), &Default::default()),
        Err(IbpCacheError::InvalidIntegral(invalid)) if invalid == target
    ));
    assert!(cache.is_empty());
}

#[test]
fn persistence_rejects_out_of_budget_coefficients_and_specializations() {
    let family = IntegralFamily::massive_tadpole(RationalFunction::one());
    let large = RationalFunction::variable(Symbol::new("x"))
        .pow(1 << 20)
        .unwrap();
    let target = IntegralId::new(vec![2]);
    let master = IntegralId::new(vec![1]);
    let cases = [
        (BTreeMap::new(), BTreeMap::from([(master, large.clone())])),
        (
            BTreeMap::from([(family.dimension(), large)]),
            BTreeMap::from([(target.clone(), RationalFunction::one())]),
        ),
    ];
    for (specialization, expansion) in cases {
        let cache = IbpReductionCache::new();
        cache
            .insert(&family, &specialization, &target, expansion)
            .unwrap();
        let error = codec::encode(&cache.state.read().unwrap()).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }
}
