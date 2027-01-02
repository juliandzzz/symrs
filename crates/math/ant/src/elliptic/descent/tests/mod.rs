use super::*;
use crate::elliptic::RationalPoint;
use num_rational::BigRational;

#[test]
fn certifies_rank_zero_on_x_cubed_minus_x() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
    let descent = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    assert_eq!(descent.exact_rank(), Some(0));
    assert_eq!(
        status(&descent, true, 2),
        &DescentClassStatus::Witness {
            u: 1,
            v: 1,
            w: 2_u32.into()
        },
    );
    assert_eq!(
        status(&descent, true, -2),
        &DescentClassStatus::Obstructed(DescentObstruction::Real)
    );
}

#[test]
fn normalizes_integral_long_models_before_descent() {
    for model in [[0, 0, 2, -1, -1], [0, 6, 2, 11, 5]] {
        let curve = WeierstrassCurve::from_integers(model).unwrap();
        assert_eq!(
            curve
                .two_isogeny_descent(TwoIsogenyDescentLimits::default())
                .unwrap()
                .exact_rank(),
            Some(0)
        );
    }
    let curve = WeierstrassCurve::from_integers([1, 0, 0, -1, 0]).unwrap();
    assert_eq!(
        curve.two_isogeny_coefficients().unwrap(),
        (1.into(), (-16).into())
    );
}

#[test]
fn certifies_positive_rank_on_x_cubed_minus_two_x() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -2, 0]).unwrap();
    let descent = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    assert_eq!(descent.exact_rank(), Some(1));
    assert_eq!(
        status(&descent, false, 2),
        &DescentClassStatus::Witness {
            u: 1,
            v: 1,
            w: BigUint::ONE
        },
    );
}

#[test]
fn witnesses_fractional_point_on_model_with_quadratic_term() {
    let curve = WeierstrassCurve::from_integers([0, 3, 0, -5, 0]).unwrap();
    let descent = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    let DescentClassStatus::Witness { u, v, w } = status(&descent, false, 5) else {
        panic!("the class 5 has a witness with u = 1 and v = 2");
    };
    assert_eq!((*u, *v, w), (1, 2, &BigUint::ONE));
    let (u, v) = (BigInt::from(*u), BigInt::from(*v));
    assert!(curve.contains(&RationalPoint::Affine {
        x: BigRational::new(5 * u.pow(2), v.pow(2)),
        y: BigRational::new(5 * u * BigInt::from(w.clone()), v.pow(3)),
    }));
}

#[test]
fn derives_classes_from_witness_products() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -4, 0]).unwrap();
    let descent = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    assert_eq!(descent.exact_rank(), Some(0));
    assert_eq!(status(&descent, false, -2), &DescentClassStatus::Generated);
}

#[test]
fn admits_negative_class_when_the_quartic_has_real_points() {
    let curve = WeierstrassCurve::from_integers([0, 5, 0, 4, 0]).unwrap();
    let descent = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    assert_eq!(
        status(&descent, false, -1),
        &DescentClassStatus::Witness {
            u: 1,
            v: 1,
            w: BigUint::ZERO
        },
    );
}

#[test]
fn exhausted_witness_search_leaves_uncertified_rank_unresolved() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -2, 0]).unwrap();
    let limits = TwoIsogenyDescentLimits::default().with_max_witness_height(0);
    let descent = curve.two_isogeny_descent(limits).unwrap();
    assert_eq!(status(&descent, false, 2), &DescentClassStatus::Unresolved);
    assert_eq!(descent.rank_lower_bound(), 0);
    assert_eq!(descent.rank_upper_bound(), 1);
    assert_eq!(descent.exact_rank(), None);
}

#[test]
fn detects_an_obstruction_at_a_prime_power_even_when_reduction_mod_prime_has_points() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, 6, 0]).unwrap();
    let limits = TwoIsogenyDescentLimits::default().with_max_witness_height(0);
    let mod_two = curve
        .two_isogeny_descent(limits.with_max_local_modulus(2))
        .unwrap();
    assert_eq!(status(&mod_two, false, 2), &DescentClassStatus::Unresolved);
    let mod_sixteen = curve
        .two_isogeny_descent(limits.with_max_local_modulus(16))
        .unwrap();
    assert!(matches!(status(&mod_sixteen, false, 2),
        DescentClassStatus::Obstructed(DescentObstruction::PrimePower {prime, modulus})
        if *prime == BigUint::from(2_u32) && *modulus <= BigUint::from(16_u32)));
}

#[test]
fn local_sieve_agrees_with_primitive_residues() {
    for (p, modulus) in [(2_i64, 64_i64), (3, 27), (5, 25), (7, 49)] {
        let mut squares = vec![false; modulus as usize];
        for i in 0..modulus {
            squares[(i * i % modulus) as usize] = true;
        }
        for d in [-5_i64, -3, -2, -1, 1, 2, 3, 5, 7] {
            for a in -6..=6 {
                for c in -9..=9 {
                    if c == 0 || a * a == 4 * d * c {
                        continue;
                    }
                    let point = |u: i64, v: i64| {
                        squares[(d * u.pow(4) + a * u * u * v * v + c * v.pow(4))
                            .rem_euclid(modulus) as usize]
                    };
                    let expected = (0..modulus).any(|t| point(t, 1) || (t % p == 0 && point(1, t)));
                    let mut sieve = LocalSieve::new(BigUint::from(p as u32), Some(modulus as u32));
                    let obstruction = sieve.obstruction(&d.into(), &a.into(), &c.into()).unwrap();
                    assert_eq!(obstruction.is_none(), expected, "p={p} d={d} a={a} c={c}");
                }
            }
        }
    }
}

#[test]
fn xxz_alternate_lift_has_conductor_and_descent() {
    use crate::elliptic::MinimalModel;
    let curve = WeierstrassCurve::new(
        [
            0,
            0,
            0,
            -840_290_432_006_100,
            -9_278_808_917_841_802_820_000_i128,
        ]
        .map(|n| BigRational::from_integer(n.into())),
    )
    .unwrap();
    let start = std::time::Instant::now();
    let model = MinimalModel::new(&curve).unwrap();
    let conductor = model.conductor().unwrap();
    eprintln!("XXZ conductor {conductor} in {:?}", start.elapsed());
    let tate: BigUint = model
        .bad_reductions()
        .unwrap()
        .into_iter()
        .map(|(p, local)| BigUint::from(p).pow(local.conductor_exponent as u32))
        .product();
    assert_eq!(conductor, tate);
    assert_eq!(conductor, BigUint::from(56_378_352_532_319_294_400_u128));
    let start = std::time::Instant::now();
    let report = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::default())
        .unwrap();
    let sizes = [
        report.curve_classes().len(),
        report.isogenous_classes().len(),
    ];
    eprintln!(
        "XXZ classes {sizes:?}, rank {}..{} in {:?}",
        report.rank_lower_bound(),
        report.rank_upper_bound(),
        start.elapsed()
    );
    assert_eq!(sizes, [2048, 128]);
    assert_eq!(
        (report.rank_lower_bound(), report.rank_upper_bound()),
        (3, 7)
    );
}

#[test]
fn prime_beyond_a_word_survives_conductor_and_square_classes() {
    let p = BigUint::from(18_446_744_073_709_551_629_u128);
    let mut model = [0, 0, 0, 0, 0].map(|n| BigRational::from_integer(n.into()));
    model[3] = BigRational::from_integer(-BigInt::from(p.clone()));
    let curve = WeierstrassCurve::new(model).unwrap();
    let conductor = crate::elliptic::MinimalModel::new(&curve)
        .unwrap()
        .conductor()
        .unwrap();
    assert!(conductor.is_multiple_of(&p.pow(2)));
    let report = curve
        .two_isogeny_descent(TwoIsogenyDescentLimits::unbounded().with_max_witness_height(0))
        .unwrap();
    assert!(
        report
            .curve_classes()
            .iter()
            .any(|c| c.square_class.magnitude() == &p)
    );
}

#[test]
fn reports_all_classes_with_explicit_cancellation() {
    let mut b = 1_i64;
    for (i, p) in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
        .into_iter()
        .enumerate()
    {
        b *= p;
        if !matches!(i, 5 | 9 | 12) {
            continue;
        }
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -b, 0]).unwrap();
        let limits = TwoIsogenyDescentLimits::unbounded().with_max_witness_height(0);
        let report = curve.two_isogeny_descent(limits).unwrap();
        assert_eq!(report.curve_classes().len(), 1 << (i + 2));
        let timed = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            curve.two_isogeny_descent(limits)
        });
        assert_eq!(
            timed,
            Err(AntError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }
}

#[test]
fn rejects_other_models_without_claiming_a_rank() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, 0, -2]).unwrap();
    assert!(matches!(
        curve.two_isogeny_descent(TwoIsogenyDescentLimits::default()),
        Err(AntError::Unsupported(_)),
    ));
}

#[test]
fn honors_explicit_class_limit_but_accepts_wide_dual() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -2, 0]).unwrap();
    let limits = TwoIsogenyDescentLimits::default();
    assert!(matches!(
        curve.two_isogeny_descent(limits.with_max_square_classes(3)),
        Err(AntError::ResourceLimit(_)),
    ));
    let large_dual = WeierstrassCurve::from_integers([0, 1 << 40, 0, 1, 0]).unwrap();
    let report = large_dual.two_isogeny_descent(limits).unwrap();
    assert!(
        report
            .isogenous_classes()
            .iter()
            .any(|e| e.square_class.bits() > 64)
    );
}

fn status(descent: &TwoIsogenyDescent, isogenous: bool, d: i64) -> &DescentClassStatus {
    let classes = if isogenous {
        descent.isogenous_classes()
    } else {
        descent.curve_classes()
    };
    &classes
        .iter()
        .find(|class| class.square_class == d.into())
        .unwrap()
        .status
}
