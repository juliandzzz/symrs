use symrs_algebra::Symbol;
use symrs_hep::{Expr, FeynmanGraph, IbpSystem, IntegralId, ReductionResult, SeedBounds};

pub(super) fn symbolic_box_system() -> (IbpSystem, Vec<IntegralId>) {
    let graph = FeynmanGraph::massless_box();
    // In units of s, the two nonzero channel invariants are 1 and x = t/s.
    let gram = graph
        .external_gram(Some([Expr::integer(1), Expr::symbol("x")]))
        .unwrap();
    let family = graph
        .to_ibp_family(gram, vec![], Symbol::new("d"))
        .unwrap()
        .unwrap();
    for adjacent in [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]] {
        assert!(family.is_zero_sector(&family.integral(&adjacent).unwrap()));
    }
    for opposite in [[1, 0, 1, 0], [0, 1, 0, 1]] {
        assert!(!family.is_zero_sector(&family.integral(&opposite).unwrap()));
    }
    let targets = [[2, 1, 1, 1], [1, 2, 1, 1], [1, 1, 1, 1]]
        .map(|powers| family.integral(&powers).unwrap())
        .to_vec();
    (
        IbpSystem::generate(&family, &targets, SeedBounds::new(1, 0)).unwrap(),
        targets,
    )
}

pub(super) fn assert_same_reduction(actual: &ReductionResult, expected: &ReductionResult) {
    assert!(actual.stats.certified && expected.stats.certified);
    assert_eq!(actual.masters, expected.masters);
    assert_eq!(actual.solutions, expected.solutions);
}
