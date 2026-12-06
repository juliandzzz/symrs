use num_rational::BigRational;

use super::*;
use KodairaSymbol::*;

#[test]
fn good_and_split_multiplicative_reduction_of_11a1() {
    let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
    assert_reduction(&curve, 2, I0, 1, 0, 0, None);
    assert_reduction(&curve, 11, I(5), 5, 1, 5, Some(true));
    assert_eq!(curve.tate_reduction(21), Err(AntError::NotPrime(21)));
}

#[test]
fn nonsplit_multiplicative_index_depends_on_parity_in_characteristic_two() {
    let odd = WeierstrassCurve::from_integers([1, 1, 0, 0, 2]).unwrap();
    let even = WeierstrassCurve::from_integers([1, 1, 0, 0, 4]).unwrap();
    assert_reduction(&odd, 2, I(1), 1, 1, 1, Some(false));
    assert_reduction(&even, 2, I(2), 2, 1, 2, Some(false));
}

#[test]
fn wild_additive_reduction_and_both_alternating_star_steps() {
    for (a, prime, kodaira, tamagawa, conductor, d) in [
        ([0, 0, 0, -1, 0], 2, III, 2, 5, 6),
        ([0, 0, 1, 0, -7], 3, IVStar, 3, 3, 9),
        ([0, 2, 4, 0, 0], 2, IStar(1), 4, 3, 8),
        ([0, 2, 4, 0, 16], 2, IStar(1), 2, 3, 8),
        ([0, 2, 0, 8, 16], 2, IStar(2), 4, 7, 13),
        ([0, 2, 8, 0, 32], 2, IStar(3), 4, 5, 12),
    ] {
        let curve = WeierstrassCurve::from_integers(a).unwrap();
        assert_reduction(&curve, prime, kodaira, tamagawa, conductor, d, None);
    }
}

#[test]
fn tame_additive_reduction_detects_component_splitting() {
    for (a, kodaira, tamagawa, d) in [
        ([0, 0, 0, 0, 5], II, 1, 2),
        ([0, 0, 0, 0, 25], IV, 3, 4),
        ([0, 0, 0, 0, 50], IV, 1, 4),
        ([0, 0, 0, 25, 125], IStar(0), 1, 6),
        ([0, 0, 0, 50, 0], IStar(0), 2, 6),
        ([0, 0, 0, -25, 0], IStar(0), 4, 6),
        ([0, 0, 0, 0, 625], IVStar, 3, 8),
        ([0, 0, 0, 125, 0], IIIStar, 2, 9),
        ([0, 0, 0, 0, 3125], IIStar, 1, 10),
    ] {
        let curve = WeierstrassCurve::from_integers(a).unwrap();
        assert_reduction(&curve, 5, kodaira, tamagawa, 2, d, None);
    }
}

#[test]
fn cubic_splitting_accepts_a_full_width_prime() {
    let p = 18_446_744_073_709_551_557;
    let mut a = std::array::from_fn(|_| BigRational::zero());
    a[3] = BigRational::from_integer(-BigInt::from(p).pow(2));
    let curve = WeierstrassCurve::new(a).unwrap();
    assert_reduction(&curve, p, IStar(0), 4, 2, 6, None);
}

#[test]
fn reports_minimal_discriminant_of_a_nonminimal_model() {
    let curve = WeierstrassCurve::from_integers([0, 0, 0, -16, 0]).unwrap();
    assert_reduction(&curve, 2, III, 2, 5, 6, None);
}

fn assert_reduction(
    curve: &WeierstrassCurve,
    prime: u64,
    kodaira: KodairaSymbol,
    tamagawa: u64,
    conductor_exponent: u64,
    discriminant_valuation: u64,
    split_multiplicative: Option<bool>,
) {
    assert_eq!(
        curve.tate_reduction(prime).unwrap(),
        LocalReduction {
            kodaira,
            tamagawa,
            conductor_exponent,
            discriminant_valuation,
            split_multiplicative
        },
        "p={prime}, coefficients={:?}",
        curve.coefficients(),
    );
}
