//! Exact crystallographic symmetry in primitive fractional coordinates.
//!
//! Real-space translations are measured in the full unitary translation
//! lattice; reciprocal coordinates pair with it without a metric or a factor
//! of 2π. Phases of Bloch translations use the convention exp(−2πi k·t).

pub mod indicators;
mod point;
mod projective;
mod seitz;
mod spin;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

pub use point::{CrystalPointGroup, PointGroup, Rotation};
pub use projective::{ProjectiveLittleGroup, Spin};
pub use seitz::{MagneticGroup, Seitz, SpatialKind};
pub use spin::{SpinDoubleCover, SpinSign};

/// A rational column vector in direct or reciprocal fractional coordinates.
pub type RationalVector = [BigRational; 3];

/// Errors in constructing or classifying lattice symmetries.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SymmetryError {
    #[error("lattice rotation must have determinant ±1")]
    NonUnimodular,
    #[error("generators do not close to a finite crystallographic point group")]
    InfinitePointGroup,
    #[error("fractional unitary translation found; a primitive translation basis is required")]
    NonPrimitiveTranslation,
    #[error("spatial classification requires a finite-order lattice rotation")]
    InfiniteOrderRotation,
    #[error("rational coordinate has a zero denominator")]
    ZeroDenominator,
}

fn normalize_vector(vector: RationalVector) -> Result<RationalVector, SymmetryError> {
    if vector.iter().any(|value| value.denom().is_zero()) {
        return Err(SymmetryError::ZeroDenominator);
    }
    Ok(vector.map(|value| {
        let (numerator, denominator) = value.into_raw();
        BigRational::new(numerator, denominator)
    }))
}

fn mod_one(value: BigRational) -> BigRational {
    let floor = value.floor().to_integer();
    value - floor
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::*;

    #[test]
    fn all_32_crystal_classes_close_with_their_expected_orders() {
        let orders = [
            1, 2, 2, 2, 4, 4, 4, 8, 4, 4, 8, 8, 8, 8, 16, 3, 6, 6, 6, 12, 6, 6, 12, 12, 12, 12, 24,
            12, 24, 24, 24, 48,
        ];
        let mut symbols = BTreeSet::new();
        let mut realization = Vec::new();
        for (class, order) in CrystalPointGroup::ALL.into_iter().zip(orders) {
            assert!(symbols.insert(class.symbol()));
            let group = class.group();
            let rotations: BTreeSet<_> = group.rotations().collect();
            assert_eq!(rotations.len(), order, "{}", class.symbol());
            for r in &rotations {
                assert!(rotations.contains(&r.inverse()));
                for s in &rotations {
                    assert!(rotations.contains(&r.multiply(s)));
                }
            }
            assert!(!realization.contains(&group));
            realization.push(group);
        }
    }

    #[test]
    fn invalid_and_infinite_point_actions_are_rejected() {
        assert_eq!(
            Rotation::new([[2, 0, 0], [0, 1, 0], [0, 0, 1]]),
            Err(SymmetryError::NonUnimodular)
        );
        let reflection = Rotation::new([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap();
        let skew_reflection = Rotation::new([[-1, 1, 0], [0, 1, 0], [0, 0, 1]]).unwrap();
        assert_eq!(skew_reflection.order(), Some(2));
        let shear = reflection.multiply(&skew_reflection);
        assert_eq!(shear.order(), None);
        assert_eq!(
            PointGroup::generated_by(&[reflection, skew_reflection]),
            Err(SymmetryError::InfinitePointGroup)
        );
        let non_crystal = Seitz::new(shear, zero(), false).unwrap();
        assert_eq!(
            non_crystal.spatial_kind(),
            Err(SymmetryError::InfiniteOrderRotation)
        );
    }

    #[test]
    fn seitz_algebra_keeps_exact_integer_carry_and_antiunitary_parity() {
        let r = Rotation::new([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).unwrap();
        let a = Seitz::new(r, [q(1, 8), q(0, 1), q(-1, 4)], true).unwrap();
        let b = Seitz::new(Rotation::identity(), [q(0, 1), q(1, 4), q(1, 2)], true).unwrap();
        assert_eq!(a.translation()[2], q(3, 4));
        assert_eq!(
            a,
            Seitz::new(a.rotation().clone(), [q(9, 8), q(-1, 1), q(3, 4)], true).unwrap()
        );
        let (ab, carry) = a.multiply_with_carry(&b);
        assert_eq!(carry, [-1, 0, 1].map(BigInt::from));
        assert_eq!(ab.translation(), &[q(7, 8), q(0, 1), q(1, 4)]);
        assert!(!ab.is_antiunitary());
        assert!(a.inverse().is_antiunitary());
        assert_eq!(a.multiply(&a.inverse()), Seitz::identity());
        assert_eq!(a.inverse().multiply(&ab), b);
    }

    #[test]
    fn classification_uses_projected_lattice_not_coordinatewise_reduction() {
        let skew_mirror = Rotation::new([[0, 1, 0], [1, 0, 0], [0, 0, 1]]).unwrap();
        let oblique_fixed =
            Seitz::new(skew_mirror.clone(), [q(1, 2), q(1, 2), q(0, 1)], false).unwrap();
        assert_eq!(
            oblique_fixed.spatial_kind().unwrap(),
            SpatialKind::Reflection
        );
        let oblique_glide =
            Seitz::new(skew_mirror.clone(), [q(1, 2), q(1, 2), q(1, 2)], false).unwrap();
        assert_eq!(oblique_glide.spatial_kind().unwrap(), SpatialKind::Glide);
        let shifted_glide = Seitz::new(skew_mirror, [q(13, 14), q(1, 14), q(-1, 2)], true).unwrap();
        assert_eq!(shifted_glide.spatial_kind().unwrap(), SpatialKind::Glide);
        let skew_half_turn = Rotation::new([[0, 1, 0], [1, 0, 0], [0, 0, -1]]).unwrap();
        let shifted_rotation =
            Seitz::new(skew_half_turn, [q(1, 2), q(1, 2), q(10, 11)], false).unwrap();
        assert_eq!(
            shifted_rotation.spatial_kind().unwrap(),
            SpatialKind::Rotation { order: 2 }
        );
        let turn = rotate(CrystalPointGroup::C2);
        let screw = Seitz::new(turn, [q(2, 11), q(1, 3), q(1, 2)], false).unwrap();
        assert_eq!(
            screw.spatial_kind().unwrap(),
            SpatialKind::Screw { order: 2 }
        );
        let inversion = Seitz::new(
            rotate(CrystalPointGroup::Ci),
            [q(1, 3), q(1, 7), q(2, 5)],
            true,
        )
        .unwrap();
        assert_eq!(inversion.spatial_kind().unwrap(), SpatialKind::Inversion);
        let rotoinversion = Seitz::new(rotate(CrystalPointGroup::S4), zero(), false).unwrap();
        assert_eq!(
            rotoinversion.spatial_kind().unwrap(),
            SpatialKind::Rotoinversion { order: 4 }
        );
    }

    #[test]
    fn magnetic_closure_requires_the_full_unitary_translation_lattice() {
        let half_translation = [q(1, 2), q(0, 1), q(0, 1)];
        let unitary = Seitz::new(Rotation::identity(), half_translation.clone(), false).unwrap();
        assert_eq!(unitary.spatial_kind().unwrap(), SpatialKind::Translation);
        assert!(matches!(
            MagneticGroup::generated_by(&[unitary]),
            Err(SymmetryError::NonPrimitiveTranslation)
        ));
        let antiunitary = Seitz::new(Rotation::identity(), half_translation, true).unwrap();
        let group = MagneticGroup::generated_by(std::slice::from_ref(&antiunitary)).unwrap();
        assert_eq!(
            group.operations(),
            &[Seitz::identity(), antiunitary.clone()]
        );
        let theta = Seitz::new(Rotation::identity(), zero(), true).unwrap();
        assert!(matches!(
            MagneticGroup::generated_by(&[theta, antiunitary]),
            Err(SymmetryError::NonPrimitiveTranslation)
        ));
    }

    #[test]
    fn hexagonal_reciprocal_action_and_spin_lift_are_exact() {
        let c3 = rotate(CrystalPointGroup::C3);
        let op = Seitz::new(c3, zero(), false).unwrap();
        let group = MagneticGroup::generated_by(std::slice::from_ref(&op)).unwrap();
        let corner = [q(1, 3), q(1, 3), q(0, 1)];
        assert_eq!(
            op.act_on_momentum(&corner).unwrap(),
            [q(-2, 3), q(1, 3), q(0, 1)]
        );
        assert_eq!(
            ProjectiveLittleGroup::new(&group, corner, Spin::Half)
                .unwrap()
                .representatives()
                .len(),
            3
        );
        let c6 = rotate(CrystalPointGroup::C6);
        let cover = SpinDoubleCover::new(&CrystalPointGroup::C6.group());
        assert_eq!(
            cover
                .quaternion_signed_squares(&c6, SpinSign::Positive)
                .unwrap(),
            [q(3, 4), q(0, 1), q(0, 1), q(1, 4)]
        );
        assert_eq!(
            cover
                .quaternion_signed_squares(&c6, SpinSign::Negative)
                .unwrap(),
            [q(-3, 4), q(0, 1), q(0, 1), q(-1, 4)]
        );
        let mut power = Rotation::identity();
        let mut negative = false;
        for _ in 0..6 {
            negative ^= cover.product_sign(&power, &c6) == Some(SpinSign::Negative);
            power = power.multiply(&c6);
        }
        assert_eq!(power, Rotation::identity());
        assert!(negative, "a full spin-half turn is −I");
    }

    #[test]
    fn huge_integral_basis_shear_preserves_the_exact_double_cover() {
        let n: BigInt = BigInt::one() << 180;
        let rotation = Rotation::new([
            [(-1).into(), 0.into(), &n * 2],
            [0.into(), (-1).into(), 0.into()],
            [0.into(), 0.into(), 1.into()],
        ])
        .unwrap();
        assert_eq!(rotation.multiply(&rotation), Rotation::identity());
        assert_eq!(rotation.inverse(), rotation);
        let point = PointGroup::generated_by(std::slice::from_ref(&rotation)).unwrap();
        let cover = SpinDoubleCover::new(&point);
        let signed = cover
            .quaternion_signed_squares(&rotation, SpinSign::Positive)
            .unwrap();
        assert!(signed[0].is_zero());
        assert_eq!(
            signed
                .iter()
                .map(num_traits::Signed::abs)
                .sum::<BigRational>(),
            q(1, 1)
        );
        assert_eq!(
            cover.product_sign(&rotation, &rotation),
            Some(SpinSign::Negative)
        );
    }

    #[test]
    fn complex_nonsymmorphic_factors_require_antiunitary_twist() {
        let screw = Seitz::new(
            rotate(CrystalPointGroup::C4),
            [q(0, 1), q(0, 1), q(1, 4)],
            false,
        )
        .unwrap();
        let c2_x = Rotation::new([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).unwrap();
        let anti = Seitz::new(c2_x, zero(), true).unwrap();
        let group = MagneticGroup::generated_by(&[screw.clone(), anti.clone()]).unwrap();
        let k = [q(0, 1), q(0, 1), q(1, 3)];
        let little = ProjectiveLittleGroup::new(&group, k.clone(), Spin::Spinless).unwrap();
        assert_eq!(little.representatives().len(), 8);
        assert!(little.verify_twisted_cocycle());
        let g = index(&little, &anti);
        let h = index(&little, &screw.inverse());
        let j = index(&little, &screw);
        let (gh, gh_turns) = little.multiply(g, h).unwrap();
        let (hj, hj_turns) = little.multiply(h, j).unwrap();
        assert_eq!((hj, hj_turns), (0, &q(2, 3)));
        let (_, gh_j) = little.multiply(gh, j).unwrap();
        let (_, g_hj) = little.multiply(g, hj).unwrap();
        let difference = gh_turns + gh_j - g_hj;
        assert!((&difference + hj_turns).is_integer());
        assert!(!(&difference - hj_turns).is_integer());
        let spinful = ProjectiveLittleGroup::new(&group, k, Spin::Half).unwrap();
        assert!(spinful.verify_twisted_cocycle());
        assert!(!spinful.certifies_kramers(index(&spinful, &anti)));
    }

    #[test]
    fn antiunitary_half_translation_reverses_the_kramers_square() {
        let theta = Seitz::new(Rotation::identity(), [q(1, 2), q(0, 1), q(0, 1)], true).unwrap();
        let group = MagneticGroup::generated_by(std::slice::from_ref(&theta)).unwrap();
        for (k, spin, kramers) in [
            (zero(), Spin::Spinless, false),
            (zero(), Spin::Half, true),
            ([q(1, 2), q(0, 1), q(0, 1)], Spin::Spinless, true),
            ([q(1, 2), q(0, 1), q(0, 1)], Spin::Half, false),
        ] {
            let little = ProjectiveLittleGroup::new(&group, k, spin).unwrap();
            assert!(little.verify_twisted_cocycle());
            assert_eq!(little.certifies_kramers(index(&little, &theta)), kramers);
        }
        let generic_k = [q(1, 3), q(0, 1), q(0, 1)];
        let little = ProjectiveLittleGroup::new(&group, generic_k.clone(), Spin::Half).unwrap();
        assert_eq!(little.representatives(), &[Seitz::identity()]);
        assert!(!little.certifies_kramers(1));
        let pt = Seitz::new(rotate(CrystalPointGroup::Ci), zero(), true).unwrap();
        let group = MagneticGroup::generated_by(std::slice::from_ref(&pt)).unwrap();
        let little = ProjectiveLittleGroup::new(&group, generic_k, Spin::Half).unwrap();
        assert!(little.certifies_kramers(index(&little, &pt)));
    }

    #[test]
    fn glide_anticommutation_certifies_band_sticking_and_can_cancel_spin_sign() {
        let mx = Rotation::new([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap();
        let my = Rotation::new([[1, 0, 0], [0, -1, 0], [0, 0, 1]]).unwrap();
        let gx = Seitz::new(mx, [q(0, 1), q(1, 2), q(0, 1)], false).unwrap();
        let gy = Seitz::new(my, [q(1, 2), q(0, 1), q(0, 1)], false).unwrap();
        let group = MagneticGroup::generated_by(&[gx.clone(), gy.clone()]).unwrap();
        let boundary = [q(1, 2), q(0, 1), q(0, 1)];
        for (k, spin, paired) in [
            (zero(), Spin::Spinless, false),
            (zero(), Spin::Half, true),
            (boundary.clone(), Spin::Spinless, true),
            (boundary, Spin::Half, false),
        ] {
            let little = ProjectiveLittleGroup::new(&group, k, spin).unwrap();
            let x = index(&little, &gx);
            let y = index(&little, &gy);
            assert!(little.verify_twisted_cocycle());
            assert_eq!(little.certifies_anticommuting_pair(x, y), paired);
            assert!(!little.certifies_anticommuting_pair(x, x));
        }
        let cover = SpinDoubleCover::new(group.point_group());
        assert_eq!(
            cover.product_sign(gx.rotation(), gx.rotation()),
            Some(SpinSign::Negative)
        );
        assert_ne!(
            cover.product_sign(gx.rotation(), gy.rotation()),
            cover.product_sign(gy.rotation(), gx.rotation())
        );
    }

    #[test]
    fn spinful_glides_and_time_reversal_force_fourfold_sticking_at_x() {
        let my = Rotation::new([[1, 0, 0], [0, -1, 0], [0, 0, 1]]).unwrap();
        let mz = Rotation::new([[1, 0, 0], [0, 1, 0], [0, 0, -1]]).unwrap();
        let x = [q(1, 2), q(0, 1), q(0, 1)];
        let a = Seitz::new(my, x.clone(), false).unwrap();
        let b = Seitz::new(mz, x.clone(), false).unwrap();
        let t = Seitz::new(Rotation::identity(), zero(), true).unwrap();
        let group = MagneticGroup::generated_by(&[a.clone(), b.clone(), t.clone()]).unwrap();
        for (k, spin, fourfold) in [
            (x.clone(), Spin::Half, true),
            (x, Spin::Spinless, false),
            (zero(), Spin::Half, false),
        ] {
            let little = ProjectiveLittleGroup::new(&group, k, spin).unwrap();
            let (a, b, t) = (index(&little, &a), index(&little, &b), index(&little, &t));
            assert!(little.verify_twisted_cocycle());
            assert_eq!(little.certifies_fourfold_sticking(a, b, t), fourfold);
            if fourfold {
                assert_eq!(little.multiply(a, a), Some((0, &q(0, 1))));
                assert_eq!(little.multiply(b, b), Some((0, &q(0, 1))));
                assert_eq!(little.multiply(t, t), Some((0, &q(1, 2))));
            }
        }
    }

    #[test]
    fn fourfold_certificate_accounts_for_antiunitary_rephasing() {
        let mx = Rotation::new([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap();
        let mz = Rotation::new([[1, 0, 0], [0, 1, 0], [0, 0, -1]]).unwrap();
        let x = [q(1, 2), q(0, 1), q(0, 1)];
        let a = Seitz::new(mx, zero(), false).unwrap();
        let b = Seitz::new(mz, [q(0, 1), q(1, 2), q(0, 1)], false).unwrap();
        let t = Seitz::new(rotate(CrystalPointGroup::Ci), x.clone(), true).unwrap();
        let group = MagneticGroup::generated_by(&[a.clone(), b.clone(), t.clone()]).unwrap();
        let little = ProjectiveLittleGroup::new(&group, x, Spin::Half).unwrap();
        let (a, b, t) = (index(&little, &a), index(&little, &b), index(&little, &t));
        let (ta, ta_turns) = little.multiply(t, a).unwrap();
        let (at, at_turns) = little.multiply(a, t).unwrap();
        assert_eq!(ta, at);
        assert_eq!(ta_turns - at_turns, q(-1, 2));
        assert_eq!(little.multiply(a, a), Some((0, &q(1, 2))));
        assert!(little.certifies_fourfold_sticking(a, b, t));
        assert!(!little.certifies_fourfold_sticking(b, a, t));
    }

    #[test]
    fn raw_rational_coordinates_are_normalized_or_rejected() {
        let raw = [
            BigRational::new_raw(2.into(), (-4).into()),
            q(0, 1),
            q(0, 1),
        ];
        let invalid = [BigRational::new_raw(1.into(), 0.into()), q(0, 1), q(0, 1)];
        let op = Seitz::new(Rotation::identity(), raw.clone(), true).unwrap();
        assert_eq!(op.translation(), &[q(1, 2), q(0, 1), q(0, 1)]);
        assert_eq!(
            op.act_on_momentum(&raw).unwrap(),
            [q(1, 2), q(0, 1), q(0, 1)]
        );
        assert_eq!(
            op.act_on_momentum(&invalid),
            Err(SymmetryError::ZeroDenominator)
        );
        assert_eq!(
            Seitz::new(Rotation::identity(), invalid.clone(), false),
            Err(SymmetryError::ZeroDenominator)
        );
        let group = MagneticGroup::generated_by(&[op]).unwrap();
        assert!(matches!(
            ProjectiveLittleGroup::new(&group, invalid, Spin::Half),
            Err(SymmetryError::ZeroDenominator)
        ));
        let little = ProjectiveLittleGroup::new(&group, raw, Spin::Half).unwrap();
        assert_eq!(little.momentum(), &[q(1, 2), q(0, 1), q(0, 1)]);
    }

    #[test]
    fn spinful_factor_system_closes_for_every_crystal_class() {
        for class in CrystalPointGroup::ALL {
            let generators: Vec<_> = class
                .generators()
                .into_iter()
                .map(|r| Seitz::new(r, zero(), false).unwrap())
                .collect();
            let group = MagneticGroup::generated_by(&generators).unwrap();
            let little = ProjectiveLittleGroup::new(&group, zero(), Spin::Half).unwrap();
            assert!(little.verify_twisted_cocycle(), "{}", class.symbol());
        }
    }

    fn rotate(class: CrystalPointGroup) -> Rotation {
        class.generators().into_iter().next().unwrap()
    }

    fn index(group: &ProjectiveLittleGroup, op: &Seitz) -> usize {
        group
            .representatives()
            .iter()
            .position(|g| g == op)
            .unwrap()
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn zero() -> RationalVector {
        std::array::from_fn(|_| BigRational::zero())
    }
}
