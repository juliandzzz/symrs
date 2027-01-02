use num_rational::BigRational;
use symrs::{Expr, Symbol, exp, ln, pi};
use symrs_diffgeom::{Chart, Signature};

use super::{
    Divergence, ExponentialFamily, ExtendedValue, FiniteLaw, InformationGeometryError, ScoringRule,
};

#[test]
fn finite_law_rejects_bad_normalization_negative_masses_and_bad_ratios() {
    assert!(FiniteLaw::new([r(2, 1)]).is_err());
    assert!(FiniteLaw::new([r(-1, 2), r(3, 2)]).is_err());
    assert!(FiniteLaw::new([BigRational::new_raw(1.into(), 0.into())]).is_err());
    assert!(FiniteLaw::new([]).is_err());
    let a = law([(1, 1)]);
    let b = law([(1, 1), (0, 1)]);
    assert!(a.divergence(&b, Divergence::KullbackLeibler).is_err());
    assert!(a.loss(ScoringRule::Brier, 1).is_err());
}

#[test]
fn kl_reverse_chi_squared_and_js_respect_directed_support() {
    let p = law([(1, 1), (0, 1), (0, 1)]);
    let q = law([(3, 4), (1, 4), (0, 1)]);
    assert_eq!(
        p.divergence(&q, Divergence::KullbackLeibler).unwrap(),
        finite(ln(e(4, 3)))
    );
    assert_eq!(
        p.divergence(&q, Divergence::ReverseKullbackLeibler)
            .unwrap(),
        ExtendedValue::PositiveInfinity
    );
    assert_eq!(
        p.divergence(&q, Divergence::ChiSquared).unwrap(),
        finite(e(1, 3))
    );
    assert_eq!(
        q.divergence(&p, Divergence::ChiSquared).unwrap(),
        ExtendedValue::PositiveInfinity
    );

    let disjoint = law([(0, 1), (1, 1), (0, 1)]);
    assert_eq!(
        p.divergence(&disjoint, Divergence::JensenShannon).unwrap(),
        finite(ln(Expr::integer(2)))
    );
    assert_eq!(
        p.divergence(&q, Divergence::JensenShannon).unwrap(),
        q.divergence(&p, Divergence::JensenShannon).unwrap()
    );
}

#[test]
fn hellinger_and_fisher_rao_use_the_same_affinity_with_distinct_scaling() {
    let p = law([(1, 1), (0, 1)]);
    let q = law([(16, 25), (9, 25)]);
    assert_eq!(
        p.divergence(&q, Divergence::SquaredHellinger).unwrap(),
        finite(e(1, 5))
    );
    assert_eq!(
        p.divergence(&q, Divergence::Hellinger).unwrap(),
        finite(Expr::pow_rational(e(1, 5), r(1, 2)).unwrap())
    );
    assert_eq!(
        p.fisher_rao_distance(&q).unwrap(),
        2 * symrs::math::real_arccos(e(4, 5))
    );
    assert_eq!(p.fisher_rao_distance(&p).unwrap(), Expr::integer(0));
    assert_eq!(p.fisher_rao_distance(&law([(0, 1), (1, 1)])).unwrap(), pi());
}

#[test]
fn renyi_and_tsallis_handle_order_one_disjoint_support_and_partial_overlap() {
    let p = law([(1, 1), (0, 1), (0, 1)]);
    let q = law([(1, 4), (3, 4), (0, 1)]);
    let disjoint = law([(0, 1), (1, 1), (0, 1)]);
    let kl = p.divergence(&q, Divergence::KullbackLeibler).unwrap();
    assert_eq!(p.divergence(&q, Divergence::Renyi(r(1, 1))).unwrap(), kl);
    assert_eq!(p.divergence(&q, Divergence::Tsallis(r(1, 1))).unwrap(), kl);
    assert_eq!(
        p.divergence(&q, Divergence::Tsallis(r(2, 1))).unwrap(),
        finite(Expr::integer(3))
    );
    assert_eq!(
        p.divergence(&q, Divergence::Renyi(r(1, 2))).unwrap(),
        finite(-2 * ln(e(1, 2)))
    );
    assert_eq!(
        p.divergence(&disjoint, Divergence::Renyi(r(1, 2))).unwrap(),
        ExtendedValue::PositiveInfinity
    );
    assert_eq!(
        p.divergence(&disjoint, Divergence::Tsallis(r(1, 2)))
            .unwrap(),
        finite(Expr::integer(2))
    );
    assert_eq!(
        q.divergence(&p, Divergence::Renyi(r(2, 1))).unwrap(),
        ExtendedValue::PositiveInfinity
    );
    assert_eq!(
        p.divergence(&p, Divergence::Renyi(r(0, 1))).unwrap(),
        finite(Expr::integer(0))
    );
    assert_eq!(
        p.divergence(&q, Divergence::Renyi(r(0, 1))).unwrap(),
        finite(ln(Expr::integer(4)))
    );
    assert_eq!(
        p.divergence(&disjoint, Divergence::Renyi(r(0, 1))).unwrap(),
        ExtendedValue::PositiveInfinity
    );
    assert!(p.divergence(&p, Divergence::Renyi(r(-1, 1))).is_err());
    assert!(p.divergence(&p, Divergence::Tsallis(r(0, 1))).is_err());
}

#[test]
fn proper_losses_reward_the_true_distribution_and_do_not_create_zero_times_infinity() {
    let truth = law([(1, 2), (1, 2), (0, 1)]);
    let report = law([(3, 4), (1, 4), (0, 1)]);
    let wrong = law([(1, 1), (0, 1), (0, 1)]);
    assert_eq!(
        truth.expected_loss(&truth, ScoringRule::Brier).unwrap(),
        finite(e(1, 2))
    );
    assert_eq!(
        report.expected_loss(&truth, ScoringRule::Brier).unwrap(),
        finite(e(5, 8))
    );
    assert_eq!(report.loss(ScoringRule::Brier, 0).unwrap(), finite(e(1, 8)));
    assert_eq!(
        truth
            .expected_loss(&truth, ScoringRule::Logarithmic)
            .unwrap(),
        finite(truth.entropy().unwrap())
    );
    assert_eq!(
        report.loss(ScoringRule::Logarithmic, 0).unwrap(),
        finite(-ln(e(3, 4)))
    );
    assert_eq!(
        wrong
            .expected_loss(&truth, ScoringRule::Logarithmic)
            .unwrap(),
        ExtendedValue::PositiveInfinity
    );
    assert_eq!(
        wrong
            .expected_loss(&wrong, ScoringRule::Logarithmic)
            .unwrap(),
        finite(Expr::integer(0))
    );
}

#[test]
fn bernoulli_log_partition_duality_and_natural_gradient_are_exact() {
    let family = binary_family();
    let zero = [r(0, 1)];
    let two = [r(2, 1)];
    let a_zero = ln(Expr::integer(2));
    let a_two = ln(1 + exp(Expr::integer(2)));
    let origin = family.at(&zero).unwrap();
    assert_eq!(origin.probabilities(), &[e(1, 2), e(1, 2)]);
    assert_eq!(origin.log_partition(), &a_zero);
    assert_eq!(origin.expectation(), vec![e(1, 2)]);
    assert_eq!(origin.dual_potential(), -&a_zero);
    assert_eq!(family.bregman(&two, &zero).unwrap(), a_two - a_zero - 1);
    let shifted = family.at(&two).unwrap();
    let direct_dual = origin.dual_potential()
        - shifted.dual_potential()
        - 2 * (&origin.expectation()[0] - &shifted.expectation()[0]);
    let computed_dual = family.dual_bregman(&zero, &two).unwrap();
    let residual = symrs::expand(&(computed_dual - direct_dual)).unwrap();
    assert_eq!(residual.as_rational(), Some(&r(0, 1)));
    assert_eq!(
        family.bregman(&two, &two).unwrap().as_rational(),
        Some(&r(0, 1))
    );
    assert_eq!(
        origin.natural_gradient(&[e(3, 2)]).unwrap(),
        vec![Expr::integer(6)]
    );
}

#[test]
fn fisher_metric_is_a_real_chart_field_and_uses_off_diagonal_covariance() {
    let family = binary_family();
    let metric = family.fisher_rao_metric().unwrap();
    assert_eq!(metric.signature().unwrap(), Signature::new(1, 0));
    assert_eq!(metric.chart().coordinates(), &[Symbol::new("theta")]);
    assert!(!family.log_partition().domain_conditions().is_empty());
    assert!(
        metric
            .component(0, 0)
            .unwrap()
            .contains_symbol(&Symbol::new("theta"))
    );

    let zero = r(0, 1);
    let one = r(1, 1);
    let chart = Chart::new(vec![Symbol::new("theta1"), Symbol::new("theta2")]).unwrap();
    let family = ExponentialFamily::new(
        chart,
        [
            (one.clone(), vec![zero.clone(), zero.clone()]),
            (one.clone(), vec![one.clone(), zero.clone()]),
            (one.clone(), vec![zero.clone(), one]),
        ],
    )
    .unwrap();
    let origin = family.at(&[zero.clone(), zero]).unwrap();
    assert_eq!(origin.expectation(), vec![e(1, 3), e(1, 3)]);
    assert_eq!(
        origin
            .natural_gradient(&[Expr::integer(1), Expr::integer(-2)])
            .unwrap(),
        vec![Expr::integer(0), Expr::integer(-9)]
    );
}

#[test]
fn family_rejects_nonminimal_statistics_invalid_carriers_and_wrong_dimension() {
    let chart = Chart::new(vec![Symbol::new("t")]).unwrap();
    assert!(
        ExponentialFamily::new(
            chart.clone(),
            [(r(1, 1), vec![r(1, 1)]), (r(1, 1), vec![r(1, 1)])]
        )
        .is_err()
    );
    assert!(
        ExponentialFamily::new(
            chart.clone(),
            [(r(1, 1), vec![r(1, 1)]), (r(0, 1), vec![r(0, 1)])]
        )
        .is_err()
    );
    assert!(matches!(
        ExponentialFamily::new(chart, [(r(1, 1), vec![])]),
        Err(InformationGeometryError::Dimension {
            expected: 1,
            actual: 0
        })
    ));
    assert!(binary_family().at(&[]).is_err());

    let plane = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let line = [
        (r(1, 1), vec![r(1, 1), r(0, 1)]),
        (r(1, 1), vec![r(0, 1), r(1, 1)]),
        (r(1, 1), vec![r(2, 1), r(-1, 1)]),
    ];
    assert!(ExponentialFamily::new(plane, line).is_err());
}

fn law<const N: usize>(masses: [(i64, i64); N]) -> FiniteLaw {
    FiniteLaw::new(masses.map(|(n, d)| r(n, d))).unwrap()
}

fn finite(value: Expr) -> ExtendedValue {
    ExtendedValue::Finite(value)
}

fn r(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn e(n: i64, d: i64) -> Expr {
    Expr::from_normalized_rational(r(n, d))
}

fn binary_family() -> ExponentialFamily {
    ExponentialFamily::new(
        Chart::new(vec![Symbol::new("theta")]).unwrap(),
        [(r(1, 1), vec![r(0, 1)]), (r(1, 1), vec![r(1, 1)])],
    )
    .unwrap()
}
