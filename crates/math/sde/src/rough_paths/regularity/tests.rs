use std::convert::Infallible;

use super::*;

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn structure(dimension: usize) -> RegularityStructure {
    RegularityStructure::parabolic(dimension, &q(1, 10)).unwrap()
}

#[test]
fn parabolic_grading_distinguishes_kpz_and_phi4_sectors() {
    let xi = RegularityTree::noise();
    let x = xi.integrate(0);
    let x2 = RegularityTree::product([&x, &x]);
    let x3 = RegularityTree::product([&x, &x, &x]);
    let nested = RegularityTree::product([&x2.integrate(0), &x]);
    assert_eq!(nested, RegularityTree::product([&x, &x2.integrate(0)]));
    for (dimension, degrees) in [
        (1, [-16, 4, 8, 12, 32]),
        (2, [-21, -1, -2, -3, 17]),
        (3, [-26, -6, -12, -18, 2]),
    ] {
        for (tree, degree) in [&xi, &x, &x2, &x3, &nested].into_iter().zip(degrees) {
            assert_eq!(structure(dimension).homogeneity(tree), q(degree, 10));
        }
    }
    assert_eq!(structure(1).homogeneity(&xi.integrate(1)), q(-3, 5));
    assert_eq!(
        RegularityStructure::parabolic(3, &q(0, 1)),
        Err(RoughPathError::NonPositiveSlack)
    );
}

#[test]
fn positive_coproduct_filters_jets_and_keeps_cut_multiplicity() {
    let limits = HopfLimits::default();
    let unit = RegularityTree::product([]);
    let x = RegularityTree::noise().integrate(0);
    let x2 = RegularityTree::product([&x, &x]);
    let (_, jet) = &x.0.branches()[0];
    let delta = structure(1).positive_coproduct(&x2, limits).unwrap();
    assert_eq!(
        delta,
        HopfElement::from_iter([
            ((x2.clone(), RegularityForest::empty()), q(1, 1)),
            (
                (x.clone(), RegularityForest::singleton(jet.clone())),
                q(2, 1)
            ),
            (
                (unit, RegularityForest::new([jet.clone(), jet.clone()])),
                q(1, 1)
            ),
        ])
    );
    let phi4 = structure(3);
    assert_eq!(
        phi4.positive_coproduct(&x2, limits).unwrap(),
        HopfElement::basis((x2.clone(), RegularityForest::empty()))
    );
    let integrated = x2.integrate(0);
    let nested = RegularityTree::product([&x, &integrated]);
    let jet = integrated.0.branches()[0].1.clone();
    assert_eq!(
        phi4.positive_coproduct(&nested, limits).unwrap(),
        HopfElement::from_iter([
            ((nested, RegularityForest::empty()), q(1, 1)),
            ((x, RegularityForest::singleton(jet)), q(1, 1)),
        ])
    );
}

#[test]
fn positive_coaction_composes_with_its_projected_jet_coproduct() {
    let kpz = structure(1);
    let limits = HopfLimits::default();
    let nested = RegularityTree::noise().integrate(0).integrate(0);
    let delta = kpz.positive_coproduct(&nested, limits).unwrap();
    let mut left = HopfElement::new();
    let mut right = HopfElement::new();
    for ((trunk, jets), weight) in delta.terms() {
        for ((new_trunk, trunk_jets), coefficient) in
            kpz.positive_coproduct(trunk, limits).unwrap().terms()
        {
            left.add_term(
                (new_trunk.clone(), trunk_jets.clone(), jets.clone()),
                weight * coefficient,
            );
        }
        for ((left_jets, right_jets), coefficient) in
            kpz.positive_jet_coproduct(jets, limits).unwrap().terms()
        {
            right.add_term(
                (trunk.clone(), left_jets.clone(), right_jets.clone()),
                weight * coefficient,
            );
        }
    }
    assert_eq!(left, right);
    assert_eq!(left.len(), 6);
    let invalid_jet = RegularityForest::singleton(nested.0);
    assert!(matches!(
        kpz.positive_jet_coproduct(&invalid_jet, limits),
        Err(HopfError::Invalid(_))
    ));
}

#[test]
fn negative_coproduct_contracts_connected_components_without_losing_boundary_edges() {
    let structure = structure(3);
    let xi = RegularityTree::noise();
    let x = xi.integrate(0);
    let x2 = RegularityTree::product([&x, &x]);
    let unit = RegularityTree::product([]);
    let bare_kernel = unit.integrate(0);
    let bare_kernel2 = RegularityTree::product([&bare_kernel, &bare_kernel]);
    let delta = structure
        .negative_coproduct(&x2, HopfLimits::default())
        .unwrap();
    assert_eq!(
        delta.coefficient(&(
            RegularityForest::new([xi.0.clone(), xi.0.clone()]),
            bare_kernel2
        )),
        q(1, 1)
    );
    assert_eq!(
        delta.coefficient(&(RegularityForest::singleton(x.0.clone()), x.clone())),
        q(2, 1)
    );
    assert_eq!(
        delta.coefficient(&(
            RegularityForest::new([x.0.clone(), x.0.clone()]),
            unit.clone()
        )),
        q(0, 1)
    );
    assert_eq!(
        delta.coefficient(&(RegularityForest::singleton(x2.0.clone()), unit)),
        q(1, 1)
    );
    let nested = RegularityTree::product([&x, &x2.integrate(0)]);
    let delta = structure
        .negative_coproduct(&nested, HopfLimits::default())
        .unwrap();
    assert_eq!(
        delta.coefficient(&(
            RegularityForest::singleton(x2.0),
            RegularityTree::product([&x, &bare_kernel])
        )),
        q(1, 1)
    );
    for ((forest, quotient), _) in delta.terms() {
        assert!(structure.all_negative(forest.trees()));
        let extracted_degree: BigRational = forest
            .trees()
            .iter()
            .map(|tree| structure.degree_of(tree))
            .sum();
        assert_eq!(
            extracted_degree + structure.homogeneity(quotient),
            structure.homogeneity(&nested)
        );
    }
}

#[test]
fn projected_negative_hopf_algebra_is_coassociative_and_multiplicative() {
    let structure = structure(3);
    let limits = HopfLimits::default();
    let hopf = NegativeHopf(&structure);
    let xi = RegularityTree::noise();
    let x = xi.integrate(0);
    let x2 = RegularityTree::product([&x, &x]);
    let a = NegativeBasis(RegularityForest::singleton(x2.0));
    let b = NegativeBasis(RegularityForest::singleton(x.0));
    assert!(hopf.verify_coassociativity(&a, limits).unwrap());
    assert!(hopf.verify_bialgebra_homomorphism(&a, &b, limits).unwrap());
    assert!(hopf.verify_antipode_axiom(&a, limits).unwrap());
    let delta = structure.negative_forest_coproduct(&a.0, limits).unwrap();
    let unit = RegularityForest::empty();
    assert_eq!(delta.coefficient(&(a.0.clone(), unit.clone())), q(1, 1));
    assert_eq!(delta.coefficient(&(unit, a.0)), q(1, 1));
    let positive = RegularityForest::singleton(RegularityTree::product([]).integrate(0).0);
    assert!(matches!(
        structure.negative_forest_coproduct(&positive, limits),
        Err(HopfError::Invalid(_))
    ));
}

#[test]
fn zero_taylor_bphz_produces_wick_and_nested_subtractions() {
    let limits = HopfLimits::default();
    let structure = structure(3);
    let unit = RegularityTree::product([]);
    let x = RegularityTree::noise().integrate(0);
    let x2 = RegularityTree::product([&x, &x]);
    let x3 = RegularityTree::product([&x, &x, &x]);
    let nested = RegularityTree::product([&x, &x2.integrate(0)]);
    let gaussian =
        |tree: &RegularityTree| Ok::<_, Infallible>(if tree == &x2 { q(2, 1) } else { q(0, 1) });
    assert_eq!(
        structure.bphz_counterterm(&x2, gaussian, limits).unwrap(),
        q(-2, 1)
    );
    assert_eq!(
        structure
            .bphz_counterterm(&nested, gaussian, limits)
            .unwrap(),
        q(0, 1)
    );
    assert_eq!(
        structure.renormalize(&x2, gaussian, limits).unwrap(),
        HopfElement::from_iter([(x2.clone(), q(1, 1)), (unit.clone(), q(-2, 1))])
    );
    assert_eq!(
        structure.renormalize(&x3, gaussian, limits).unwrap(),
        HopfElement::from_iter([(x3, q(1, 1)), (x.clone(), q(-6, 1))])
    );
    assert_eq!(
        structure.renormalize(&nested, gaussian, limits).unwrap(),
        HopfElement::from_iter([
            (nested, q(1, 1)),
            (RegularityTree::product([&unit.integrate(0), &x]), q(-2, 1))
        ])
    );
}

#[test]
fn bphz_counterterm_uses_preparation_not_just_negative_expectation() {
    let structure = structure(3);
    let xi = RegularityTree::noise();
    let xi2 = RegularityTree::product([&xi, &xi]);
    let limits = HopfLimits::default();
    let bare =
        |tree: &RegularityTree| Ok::<_, Infallible>(if tree == &xi { q(2, 1) } else { q(7, 1) });
    assert_eq!(
        structure.bphz_counterterm(&xi2, bare, limits).unwrap(),
        q(1, 1)
    );
    let error = structure
        .bphz_counterterm(&xi, |_| Err("missing expectation"), limits)
        .unwrap_err();
    assert!(matches!(
        error,
        RenormalizationError::Target("missing expectation")
    ));
    let error = structure
        .negative_coproduct(&xi2, limits.with_max_steps(0))
        .unwrap_err();
    assert!(matches!(error, HopfError::LimitExceeded("steps")));
}
