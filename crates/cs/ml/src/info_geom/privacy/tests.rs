use super::*;

#[test]
fn gaussian_rdp_accepts_fractional_orders_and_composes_exactly() {
    let order = rat(5, 2);
    let model = GaussianDp::from_gaussian_noise(&rat(3, 5), &rat(6, 5)).unwrap();
    let first = model.rdp(&order).unwrap();
    let second = RdpBound::from_assumed_guarantee(&rat(10, 4), &rat(7, 16)).unwrap();
    let identity = GaussianDp::new(&rat(0, 1)).unwrap().rdp(&order).unwrap();

    assert_eq!(model.mu_squared(), &rat(1, 4));
    assert_eq!(first.parameters(), (&order, &rat(5, 16)));
    assert_eq!(first.compose_adaptive(&identity).unwrap(), first);
    assert_eq!(
        first.compose_adaptive(&second).unwrap().parameters(),
        (&order, &rat(3, 4)),
    );
    assert_eq!(
        first.compose_adaptive(&model.rdp(&rat(2, 1)).unwrap()),
        Err(PrivacyError::RenyiOrderMismatch),
    );
}

#[test]
fn renyi_conversion_is_symbolic_and_exact_on_zero_bound() {
    let delta = rat(1, 10);
    let bound = RdpBound::from_assumed_guarantee(&rat(5, 2), &rat(1, 4)).unwrap();
    let approx = bound.to_approximate_dp(&delta).unwrap();
    let epsilon = Expr::add([exact(1, 4), Expr::mul([exact(2, 3), ln(Expr::integer(10))])]);
    assert_eq!(approx.parameters(), (&epsilon, &delta));
    assert_eq!(
        approx
            .amplify_poisson_add_remove(&rat(1, 2))
            .unwrap()
            .parameters(),
        (
            &ln(Expr::add([
                exact(1, 2),
                Expr::mul([exact(1, 2), exp(epsilon)])
            ])),
            &rat(1, 20)
        ),
    );

    let zero = RdpBound::from_assumed_guarantee(&rat(5, 2), &rat(0, 1)).unwrap();
    assert_eq!(
        zero.to_approximate_dp(&delta).unwrap().parameters(),
        (&Expr::integer(0), &delta),
    );
    for invalid_delta in [rat(-1, 10), rat(0, 1), rat(1, 1), rat(11, 10)] {
        assert_eq!(
            bound.to_approximate_dp(&invalid_delta),
            Err(PrivacyError::InvalidConversionDelta),
        );
    }
}

#[test]
fn gaussian_gdp_graph_has_correct_orientation_and_endpoints() {
    let mu = rat(3, 2);
    let model = GaussianDp::new(&mu).unwrap();
    let (alpha, beta) = model.tradeoff(GaussianThreshold::RealParameter("t"));
    let normal = Distribution::normal(Expr::integer(0), Expr::integer(1)).unwrap();
    assert_eq!(
        normal.cdf(&Expr::symbol("t")).unwrap().default(),
        Some(&alpha)
    );
    let beta_argument = Expr::mul([
        Expr::integer(-1),
        Expr::add([Expr::symbol("t"), exact(3, 2)]),
    ]);
    assert_eq!(normal.cdf(&beta_argument).unwrap().default(), Some(&beta));
    assert!(!alpha.domain_conditions().is_empty());
    assert!(!beta.domain_conditions().is_empty());

    for model in [model, GaussianDp::new(&rat(0, 1)).unwrap()] {
        assert_eq!(
            model.tradeoff(GaussianThreshold::NegativeInfinity),
            (Expr::integer(0), Expr::integer(1)),
        );
        assert_eq!(
            model.tradeoff(GaussianThreshold::PositiveInfinity),
            (Expr::integer(1), Expr::integer(0)),
        );
    }
}

#[test]
fn gaussian_gdp_identity_uses_the_exact_complement() {
    let model = GaussianDp::new(&rat(0, 1)).unwrap();
    let (alpha, beta) = model.tradeoff(GaussianThreshold::RealParameter("u"));
    assert_eq!(
        beta,
        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), alpha])]),
    );
}

#[test]
fn independent_gaussian_gdp_composition_adds_squared_shifts() {
    let zero = GaussianDp::new(&rat(0, 1)).unwrap();
    let three = GaussianDp::new(&rat(3, 1)).unwrap();
    let four = GaussianDp::new(&rat(4, 1)).unwrap();
    let five = GaussianDp::new(&rat(5, 1)).unwrap();
    assert_eq!(GaussianDp::compose_independent(&[]), zero);
    assert_eq!(GaussianDp::compose_independent(&[three, zero, four]), five);

    let one = GaussianDp::new(&rat(1, 1)).unwrap();
    let composed = GaussianDp::compose_independent(&[one.clone(), one]);
    assert_eq!(composed.mu_squared(), &rat(2, 1));
    assert_eq!(composed.rdp(&rat(3, 2)).unwrap().parameters().1, &rat(3, 2));
}

#[test]
fn poisson_gaussian_matches_second_and_third_order_binomial_moments() {
    let model = GaussianDp::new(&rat(2, 1)).unwrap();
    let second = ln(Expr::add([
        exact(8, 9),
        Expr::mul([exact(1, 9), exp(Expr::integer(4))]),
    ]));
    assert_eq!(model.poisson_mixture_forward_rdp(2, &rat(1, 3)), Ok(second));

    let third_moment = Expr::add([
        exact(1, 2),
        Expr::mul([exact(3, 8), exp(Expr::integer(4))]),
        Expr::mul([exact(1, 8), exp(Expr::integer(12))]),
    ]);
    assert_eq!(
        model.poisson_mixture_forward_rdp(3, &rat(1, 2)),
        Ok(Expr::mul([exact(1, 2), ln(third_moment)])),
    );
}

#[test]
fn poisson_gaussian_collapses_at_inclusion_and_shift_boundaries() {
    let model = GaussianDp::new(&rat(3, 2)).unwrap();
    let zero = GaussianDp::new(&rat(0, 1)).unwrap();
    assert_eq!(
        model.poisson_mixture_forward_rdp(2, &rat(0, 1)),
        Ok(Expr::integer(0))
    );
    assert_eq!(
        zero.poisson_mixture_forward_rdp(5, &rat(1, 2)),
        Ok(Expr::integer(0))
    );
    assert_eq!(
        model.poisson_mixture_forward_rdp(5, &rat(1, 1)),
        Ok(exact(45, 8))
    );
    assert_eq!(
        zero.poisson_mixture_forward_rdp(MAX_SUBSAMPLED_GAUSSIAN_ORDER, &rat(1, 2)),
        Ok(Expr::integer(0)),
    );
    for order in [i32::MIN, 1, MAX_SUBSAMPLED_GAUSSIAN_ORDER + 1, i32::MAX] {
        assert_eq!(
            model.poisson_mixture_forward_rdp(order, &rat(1, 2)),
            Err(PrivacyError::InvalidSubsampledGaussianOrder),
        );
    }
}

#[test]
fn approximate_dp_poisson_amplifies_both_parameters_and_preserves_identities() {
    let base = ApproxDpBound::from_assumed_guarantee(&rat(2, 1), &rat(1, 20)).unwrap();
    let epsilon = ln(Expr::add([
        exact(2, 3),
        Expr::mul([exact(1, 3), exp(Expr::integer(2))]),
    ]));
    let amplified = base.amplify_poisson_add_remove(&rat(1, 3)).unwrap();
    assert_eq!(amplified.parameters(), (&epsilon, &rat(1, 60)));
    assert_eq!(
        base.amplify_poisson_add_remove(&rat(1, 1)),
        Ok(base.clone())
    );
    assert_eq!(
        base.amplify_poisson_add_remove(&rat(0, 1))
            .unwrap()
            .parameters(),
        (&Expr::integer(0), &rat(0, 1)),
    );

    let pure = ApproxDpBound::from_assumed_guarantee(&rat(2, 1), &rat(0, 1)).unwrap();
    assert!(
        pure.amplify_poisson_add_remove(&rat(1, 3))
            .unwrap()
            .parameters()
            .1
            .is_zero()
    );
    let vacuous = ApproxDpBound::from_assumed_guarantee(&rat(0, 1), &rat(1, 1)).unwrap();
    assert_eq!(
        vacuous
            .amplify_poisson_add_remove(&rat(1, 3))
            .unwrap()
            .parameters(),
        (&Expr::integer(0), &rat(1, 3)),
    );
}

#[test]
fn privacy_parameters_validate_external_domains_and_normalize_raw_ratios() {
    let zero = rat(0, 1);
    let one = rat(1, 1);
    let two = rat(2, 1);
    let negative = rat(-1, 1);
    let malformed = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        GaussianDp::new(&malformed),
        Err(PrivacyError::ZeroDenominator)
    );
    assert_eq!(
        GaussianDp::new(&negative),
        Err(PrivacyError::InvalidGaussianShift)
    );
    assert_eq!(
        GaussianDp::new(&BigRational::new_raw((-4).into(), (-2).into())),
        GaussianDp::new(&two),
    );
    assert_eq!(
        GaussianDp::from_gaussian_noise(&negative, &one),
        Err(PrivacyError::InvalidSensitivity),
    );
    for scale in [&zero, &negative] {
        assert_eq!(
            GaussianDp::from_gaussian_noise(&one, scale),
            Err(PrivacyError::InvalidNoiseStdDev)
        );
    }
    assert_eq!(
        GaussianDp::from_gaussian_noise(&zero, &one),
        GaussianDp::new(&zero)
    );
    assert_eq!(
        RdpBound::from_assumed_guarantee(&one, &zero),
        Err(PrivacyError::InvalidRenyiOrder)
    );
    assert_eq!(
        RdpBound::from_assumed_guarantee(&two, &negative),
        Err(PrivacyError::InvalidEpsilon)
    );
    assert_eq!(
        ApproxDpBound::from_assumed_guarantee(&negative, &zero),
        Err(PrivacyError::InvalidEpsilon)
    );
    let model = GaussianDp::new(&one).unwrap();
    let base = ApproxDpBound::from_assumed_guarantee(&one, &zero).unwrap();
    for invalid in [&negative, &two] {
        assert_eq!(
            ApproxDpBound::from_assumed_guarantee(&one, invalid),
            Err(PrivacyError::InvalidDelta)
        );
        assert_eq!(
            base.amplify_poisson_add_remove(invalid),
            Err(PrivacyError::InvalidInclusionProbability)
        );
        assert_eq!(
            model.poisson_mixture_forward_rdp(2, invalid),
            Err(PrivacyError::InvalidInclusionProbability)
        );
    }
    assert_eq!(
        base.amplify_poisson_add_remove(&malformed),
        Err(PrivacyError::ZeroDenominator)
    );
}

fn rat(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn exact(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(rat(numerator, denominator))
}
