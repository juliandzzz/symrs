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
    assert_eq!(
        status(&mod_sixteen, false, 2),
        &DescentClassStatus::Obstructed(DescentObstruction::PrimePower {
            prime: 2,
            modulus: 16
        }),
    );
}

#[test]
fn square_test_agrees_with_enumeration_at_prime_powers() {
    for (prime, modulus) in [(2, 8), (2, 64), (3, 27), (5, 25), (7, 7)] {
        let place = LocalPlace {
            field: Zp64::new(prime).unwrap(),
            modulus,
        };
        let modulus = u64::from(modulus);
        for residue in 0..modulus {
            assert_eq!(
                place.is_square(residue),
                (0..modulus).any(|x| x * x % modulus == residue)
            );
        }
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
fn reports_class_and_factoring_limits() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -2, 0]).unwrap();
    let limits = TwoIsogenyDescentLimits::default();
    assert!(matches!(
        curve.two_isogeny_descent(limits.with_max_square_classes(3)),
        Err(AntError::ResourceLimit(_)),
    ));
    let large_dual = WeierstrassCurve::from_integers([0, 1 << 40, 0, 1, 0]).unwrap();
    assert!(matches!(
        large_dual.two_isogeny_descent(limits),
        Err(AntError::ResourceLimit(_))
    ));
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
