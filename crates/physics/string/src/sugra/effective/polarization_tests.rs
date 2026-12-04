use super::{
    DoubleTwoForm, MetricSign, PolarizationError, TwoForm, field_strength, linearized_riemann,
    t8_contract, t8_t8_r4,
};
use num_rational::BigRational;
use num_traits::Zero;
use std::array;

#[test]
fn field_strength_is_skew_and_invariant_under_longitudinal_shifts() {
    let k = [2, 3, 5].map(q);
    let e = [7, 11, 13].map(q);
    let shift = BigRational::new(2.into(), 3.into());
    let shifted = array::from_fn(|a| &e[a] + &shift * &k[a]);
    let f = field_strength(&k, &e);
    assert_eq!(f.component([0, 1]), Some(&q(1)));
    assert_eq!(f.component([0, 2]), Some(&q(-9)));
    assert_eq!(f.component([1, 2]), Some(&q(-16)));
    assert_eq!(f.component([2, 1]), Some(&q(16)));
    assert_eq!(f.component([2, 2]), Some(&q(0)));
    assert_eq!(f.component([3, 0]), None);
    assert_eq!(f, field_strength(&k, &shifted));
}

#[test]
fn t8_has_normalized_quartic_and_double_trace_terms() {
    let forms = [plane::<10>(0, 1), plane(1, 2), plane(2, 3), plane(3, 0)];
    let euclidean = [MetricSign::Positive; 10];
    let mut lorentzian = euclidean;
    lorentzian[0] = MetricSign::Negative;

    // A directed four-cycle has one surviving trace, and no paired traces.
    assert_eq!(t8_contract(&euclidean, forms.each_ref()), q(8));
    assert_eq!(t8_contract(&lorentzian, forms.each_ref()), q(-8));
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a != b && b != c && a != c {
                    let d = 6 - a - b - c;
                    let permuted = [a, b, c, d].map(|i| &forms[i]);
                    assert_eq!(t8_contract(&lorentzian, permuted), q(-8));
                }
            }
        }
    }

    // Two disjoint planes have just tr(A²)tr(B²) = 4.
    let [a, _, b, _] = &forms;
    assert_eq!(t8_contract(&euclidean, [a, a, b, b]), q(-8));
    // In the two blocks of F=E01+2E23, tr(F^4)=34, and tr(F²)=-10 or -6.
    let sum = TwoForm::try_from_components(array::from_fn(|i| {
        array::from_fn(|j| {
            a.component([i, j]).expect("valid component")
                + q(2) * b.component([i, j]).expect("valid component")
        })
    }))
    .expect("sum of two-forms");
    assert_eq!(t8_contract(&euclidean, [&sum; 4]), q(216));
    assert_eq!(t8_contract(&lorentzian, [&sum; 4]), q(600));
}

#[test]
fn linearized_curvature_matches_the_fourier_formula_and_pair_symmetries() {
    let k = [2, -1, 3, 5].map(q);
    let h = [[0, 2, 0, 3], [2, 0, -1, 0], [0, -1, 0, 4], [3, 0, 4, 0]].map(|row| row.map(q));
    // With zero diagonal and nonzero off-diagonals h requires a nondiagonal pivot.
    let curvature = linearized_riemann(&k, h.clone()).expect("symmetric polarization");
    let r = |a, b, c, d| curvature.component([a, b, c, d]).expect("valid index");
    assert_eq!(curvature.component([0, 0, 0, 4]), None);
    let h2 = BigRational::new(1.into(), 2.into());
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    let direct = &h2
                        * (&k[a] * &k[c] * &h[b][d]
                            - &k[a] * &k[d] * &h[b][c]
                            - &k[b] * &k[c] * &h[a][d]
                            + &k[b] * &k[d] * &h[a][c]);
                    let value = r(a, b, c, d);
                    assert_eq!(value, direct);
                    assert_eq!(value, -r(b, a, c, d));
                    assert_eq!(value, -r(a, b, d, c));
                    assert_eq!(value, r(c, d, a, b));
                    assert!((value + r(a, c, d, b) + r(a, d, b, c)).is_zero());
                }
            }
        }
    }
}

#[test]
fn polarized_r4_matches_independent_sectional_fixture() {
    let sign = [MetricSign::Positive; 3];
    let k0 = basis::<3>(0);
    let k1 = basis::<3>(1);
    let h_a = diagonal([q(0), q(2), q(5)]);
    let a = linearized_riemann(&k0, h_a.clone()).expect("symmetric polarization");
    let b = linearized_riemann(&k0, diagonal([q(0), q(3), q(-1)])).expect("symmetric polarization");
    let c = linearized_riemann(&k1, diagonal([q(7), q(0), q(4)])).expect("symmetric polarization");
    let d = linearized_riemann(
        &k1,
        diagonal([q(2), q(0), BigRational::new(1.into(), 2.into())]),
    )
    .expect("symmetric polarization");

    // In three Euclidean dimensions a skew matrix with axial vector v has
    // tr(F²)=-2|v|² and tr(F^4)=2|v|⁴. Polarizing 24|v|⁴ gives t8=24 for
    // four identical unit planes, 8 for two pairs of distinct planes, and zero
    // otherwise. For these supports only (01,01,01,01), (01,01,12,12),
    // (02,02,01,01), (02,02,12,12) survive. Squaring 24 or 8 and multiplying
    // by (1/2)^4 gives coefficients 36 and 4 for the respective products.
    let expected = q(36 * 6 * 14 + 4 * (6 * 2 - 5 * 14 - 5 * 2));
    assert_eq!(t8_t8_r4(&sign, [&a, &b, &c, &d]), expected);
    assert_eq!(t8_t8_r4(&sign, [&d, &a, &c, &b]), expected);

    let xi = [3, -2, 1].map(q);
    let shifted =
        array::from_fn(|i| array::from_fn(|j| &h_a[i][j] + &k0[i] * &xi[j] + &xi[i] * &k0[j]));
    let gauged = linearized_riemann(&k0, shifted).expect("symmetric polarization");
    assert_eq!(t8_t8_r4(&sign, [&gauged, &b, &c, &d]), expected);
}

#[test]
fn r4_contracts_each_pair_sector_independently() {
    let sign = [MetricSign::Positive; 4];
    // A unit directed cycle in the left sector gives +8, and two disjoint
    // pairs of planes in the right sector give -8. The distinct slots must
    // not be identified even when every input is a single separable term.
    let a = DoubleTwoForm::from_terms([(q(2), plane(0, 1), plane(0, 1))]);
    let b = DoubleTwoForm::from_terms([(q(1), plane(1, 2), plane(0, 1))]);
    let c = DoubleTwoForm::from_terms([(q(1), plane(2, 3), plane(2, 3))]);
    let d = DoubleTwoForm::from_terms([(q(1), plane(3, 0), plane(2, 3))]);
    assert_eq!(t8_t8_r4(&sign, [&a, &b, &c, &d]), q(-128));
    let zero = DoubleTwoForm::from_terms([]);
    assert!(t8_t8_r4(&sign, [&zero, &b, &c, &d]).is_zero());
}

#[test]
fn rejects_components_with_the_wrong_input_symmetry() {
    let components = [[0, 1], [0, 0]].map(|row| row.map(q));
    assert_eq!(
        TwoForm::try_from_components(components.clone()).expect_err("not skew"),
        PolarizationError::NonAntisymmetric { row: 0, column: 1 },
    );
    assert_eq!(
        linearized_riemann(&basis(0), components).expect_err("not symmetric"),
        PolarizationError::NonSymmetric { row: 0, column: 1 },
    );
    assert_eq!(
        TwoForm::try_from_components([[q(1)]]).expect_err("nonzero diagonal"),
        PolarizationError::NonAntisymmetric { row: 0, column: 0 },
    );
}

fn plane<const D: usize>(a: usize, b: usize) -> TwoForm<D> {
    field_strength(&basis(a), &basis(b))
}

fn basis<const D: usize>(axis: usize) -> [BigRational; D] {
    array::from_fn(|i| q(i32::from(i == axis)))
}

fn diagonal<const D: usize>(values: [BigRational; D]) -> [[BigRational; D]; D] {
    array::from_fn(|i| array::from_fn(|j| if i == j { values[i].clone() } else { q(0) }))
}

fn q(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}
