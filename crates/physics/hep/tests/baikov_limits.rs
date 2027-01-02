//! Resource and cancellation contracts for loop-integral geometry.

use std::time::Duration;

use symrs_algebra::RationalFunction;
use symrs_core::{CancellationToken, Expr, with_cancellation, with_timeout};
use symrs_hep::baikov::{
    BaikovError, BaikovRepresentation, KinematicPoint, LandauError, LandauLimits, MasterCountError,
    MasterCountLimits, count_lee_pomeransky_masters_with_limits, landau_singularities_with_limits,
};
use symrs_hep::{FeynmanGraph, IntegralFamily};

#[test]
fn unbounded_master_and_landau_limits_remove_nested_budgets() {
    const MASTERS: MasterCountLimits = MasterCountLimits::unbounded();
    const LANDAU: LandauLimits = LandauLimits::unbounded();
    assert_eq!(MASTERS.max_sectors, usize::MAX);
    assert_eq!(MASTERS.groebner.max_total_basis_terms, usize::MAX);
    assert_eq!(LANDAU.max_supports, usize::MAX);
    assert_eq!(LANDAU.max_projections, usize::MAX);
    assert_eq!(LANDAU.timeout, None);
    assert_eq!(LANDAU.ideal.groebner.max_reduction_steps, usize::MAX);
    assert_eq!(
        LANDAU.factorization.univariate.max_prime_candidates,
        usize::MAX
    );
    let limits = LANDAU.with_max_steps(400_000).with_max_supports(8191);
    assert_eq!(limits.ideal.groebner.max_reduction_steps, 400_000);
    assert_eq!(limits.max_supports, 8191);
    let graph = FeynmanGraph::tadpole(Expr::symbol("m"))
        .symanzik(|_| Expr::integer(0))
        .unwrap();
    let point = KinematicPoint::from([(
        symrs_core::Symbol::new("m"),
        num_rational::BigRational::from_integer(1.into()),
    )]);
    let count = |limits| count_lee_pomeransky_masters_with_limits(&graph, &point, &[], limits);
    assert_eq!(count(MASTERS).unwrap(), 1);
    assert!(matches!(
        count(MASTERS.with_max_sectors(0)),
        Err(MasterCountError::SectorBudget(0))
    ));
    assert!(landau_singularities_with_limits(&graph, limits).is_ok());
}

#[test]
fn global_scope_deadlines_and_local_projection_budgets_are_distinct() {
    let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
    let graph = FeynmanGraph::tadpole(Expr::symbol("m"))
        .symanzik(|_| Expr::integer(0))
        .unwrap();
    let solve = |limits| landau_singularities_with_limits(&graph, limits);
    let limits = LandauLimits::unbounded();
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(
            matches!(BaikovRepresentation::from_family(&family), Err(BaikovError::Cancelled(e)) if e.is_requested())
        );
        assert!(matches!(
            count_lee_pomeransky_masters_with_limits(&graph, &KinematicPoint::new(), &[], MasterCountLimits::unbounded()),
            Err(MasterCountError::Cancelled(e)) if e.is_requested()
        ));
    });
    assert!(
        matches!(with_timeout(Duration::ZERO, || solve(limits)), Err(LandauError::Cancelled(e)) if e.is_timeout())
    );
    assert!(matches!(
        solve(limits.with_timeout(Some(Duration::ZERO))),
        Err(LandauError::Timeout { .. })
    ));
}
