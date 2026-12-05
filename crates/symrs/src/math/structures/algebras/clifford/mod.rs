//! Exact Clifford products and three-dimensional projective and conformal geometry.

mod geometry;
mod multivector;

use thiserror::Error;

pub use geometry::{Cga3d, Pga3d};
pub use multivector::{MetricSignature, Multivector};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum CliffordError {
    #[error("Clifford dimension exceeds the limit of {0}")]
    DimensionLimit(usize),
    #[error("basis index {0} is outside the metric signature")]
    BasisIndex(usize),
    #[error("blade mask {0:#x} is outside the metric signature")]
    InvalidBlade(u16),
    #[error("the operation requires a common Clifford metric signature")]
    SignatureMismatch,
    #[error("Clifford computation exceeds the {resource} limit of {limit}")]
    LimitExceeded {
        resource: &'static str,
        limit: usize,
    },
    #[error("metric duality requires a nondegenerate pseudoscalar")]
    DegenerateMetric,
    #[error("no inverse of the form reverse divided by a nonzero scalar norm was certified")]
    NoReverseInverse,
    #[error("rotation requires a bivector whose square is a known rational scalar")]
    InvalidRotationPlane,
    #[error("reflection requires an invertible vector")]
    InvalidReflectionVector,
    #[error("expected a finite projective point with nonzero homogeneous weight")]
    InvalidFinitePoint,
    #[error("rational specialization violates a coefficient domain condition")]
    OutsideDomain,
    #[error("coefficient domain is not certified by rational evaluation")]
    UncertifiedRationalDomain,
    #[error("coefficient at blade {0:#x} is not rational")]
    NonRationalCoefficient(u16),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Simplification(#[from] crate::math::ElementarySimplifyError),
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use num_rational::BigRational;
    use symrs_core::{DomainCondition, Expr, Symbol, substitute};

    use super::multivector::ratio;
    use super::*;

    #[test]
    fn basis_products_are_associative_with_negative_and_null_directions() {
        let signature = MetricSignature::new(1, 1, 1).unwrap();
        assert_eq!(
            (0..3)
                .map(|i| signature.basis_square(i).unwrap())
                .collect::<Vec<_>>(),
            [1, -1, 0]
        );
        let algebra: Vec<_> = (0..8).map(|mask| blade(signature, mask)).collect();
        for a in &algebra {
            for b in &algebra {
                let ab = a.geometric_product(b).unwrap();
                for c in &algebra {
                    assert_eq!(
                        ab.geometric_product(c).unwrap(),
                        a.geometric_product(&b.geometric_product(c).unwrap())
                            .unwrap()
                    );
                }
            }
        }
        assert_eq!(
            algebra[1].geometric_product(&algebra[1]).unwrap(),
            algebra[0]
        );
        assert_eq!(
            algebra[2].geometric_product(&algebra[2]).unwrap(),
            algebra[0].scale(Expr::integer(-1))
        );
        assert!(algebra[4].geometric_product(&algebra[4]).unwrap().is_zero());
        assert!(matches!(
            algebra[4].inverse(),
            Err(CliffordError::NoReverseInverse)
        ));
    }

    #[test]
    fn grade_products_and_dualities_use_documented_signs() {
        let signature = MetricSignature::G3;
        let one = blade(signature, 0);
        let e1 = blade(signature, 1);
        let e2 = blade(signature, 2);
        let e12 = e1.outer_product(&e2).unwrap();
        assert_eq!(e1.left_contraction(&e12).unwrap(), e2);
        assert_eq!(e12.right_contraction(&e2).unwrap(), e1);
        assert_eq!(e1.inner_product(&e12).unwrap(), e2);
        assert!(one.inner_product(&e1).unwrap().is_zero());
        assert_eq!(e12.scalar_product(&e12).unwrap(), Expr::integer(-1));
        assert_eq!(e12.norm_squared(), Expr::integer(1));
        assert_eq!(e12.grade_involution(), e12);
        assert_eq!(e12.conjugate(), e12.reverse());
        assert_eq!(e12.add(&e1).unwrap().grade(1), e1);
        for signature in [
            MetricSignature::G3,
            MetricSignature::PGA_3D,
            MetricSignature::CGA_3D,
        ] {
            for mask in 0..=signature.pseudoscalar_mask() {
                let element = blade(signature, mask);
                let top = blade(signature, signature.pseudoscalar_mask());
                assert_eq!(element.outer_product(&element.dual()).unwrap(), top);
                assert_eq!(element.dual().undual(), element);
                if signature == MetricSignature::PGA_3D {
                    assert_eq!(element.metric_dual(), Err(CliffordError::DegenerateMetric));
                } else {
                    assert_eq!(
                        element.metric_dual().unwrap().metric_undual().unwrap(),
                        element
                    );
                }
            }
        }
    }

    #[test]
    fn quaternion_embedding_and_rotor_rotate_exactly() {
        let signature = MetricSignature::G3;
        let negative = Expr::integer(-1);
        let i = blade(signature, 0b110).scale(negative.clone());
        let j = blade(signature, 0b101);
        let k = blade(signature, 0b011).scale(negative);
        assert_eq!(i.geometric_product(&j).unwrap(), k);
        assert_eq!(j.geometric_product(&i).unwrap(), k.reverse());
        let plane = blade(signature, 0b011);
        let angle = Expr::symbol("theta");
        let rotation = plane.rotor(angle.clone()).unwrap();
        let half_angle = Expr::mul([ratio(1, 2), angle.clone()]);
        assert_eq!(
            rotation.coefficient(0).unwrap(),
            Expr::apply("cos", [half_angle.clone()])
        );
        assert_eq!(
            rotation.coefficient(3).unwrap(),
            Expr::mul([Expr::integer(-1), Expr::apply("sin", [half_angle])])
        );
        let rotation =
            exact_trig_values(&rotation, angle, ["cos", "sin"], [ratio(3, 5), ratio(4, 5)]);
        assert_eq!(rotation.norm_squared(), Expr::integer(1));
        assert_eq!(rotation.inverse().unwrap(), rotation.reverse());
        let result = rotation.sandwich(&blade(signature, 1)).unwrap();
        assert_eq!(
            result,
            mv(signature, [(1, ratio(-7, 25)), (2, ratio(24, 25))])
        );
    }

    #[test]
    fn spacetime_rotor_boost_preserves_interval() {
        let signature = MetricSignature::STA;
        let rapidity = Expr::symbol("eta");
        let boost = blade(signature, 0b0011).rotor(rapidity.clone()).unwrap();
        let half = Expr::mul([ratio(1, 2), rapidity.clone()]);
        assert_eq!(boost.coefficient(0).unwrap(), Expr::apply("cosh", [half]));
        let boost = exact_trig_values(
            &boost,
            rapidity,
            ["cosh", "sinh"],
            [ratio(5, 4), ratio(3, 4)],
        );
        let time = blade(signature, 1);
        let boosted = boost.sandwich(&time).unwrap();
        assert_eq!(
            boosted,
            mv(signature, [(1, ratio(17, 8)), (2, ratio(15, 8))])
        );
        assert_eq!(boosted.norm_squared(), Expr::integer(1));
        assert_eq!(
            boost.sandwich(&blade(signature, 4)).unwrap(),
            blade(signature, 4)
        );
    }

    #[test]
    fn pga_meet_join_and_motor_respect_incidence() {
        let yz = Pga3d::plane(xyz([1, 0, 0]), Expr::integer(0));
        let xz = Pga3d::plane(xyz([0, 1, 0]), Expr::integer(0));
        let xy = Pga3d::plane(xyz([0, 0, 1]), Expr::integer(0));
        let z_axis = Pga3d::meet(&yz, &xz).unwrap();
        let line = Pga3d::line(xyz([0, 0, 0]), xyz([0, 0, 1])).unwrap();
        assert_eq!(z_axis, line.scale(Expr::integer(-1)));
        let intersection = Pga3d::meet(&z_axis, &xy).unwrap();
        assert_eq!(
            Pga3d::point_coordinates(&intersection).unwrap(),
            xyz([0, 0, 0])
        );
        let off_origin = Pga3d::point(xyz([1, 1, 3]));
        let plane = Pga3d::join(&z_axis, &off_origin).unwrap();
        assert!(plane.is_pure_grade(1) && !plane.is_zero());
        assert!(Pga3d::meet(&plane, &off_origin).unwrap().is_zero());
        assert!(
            Pga3d::meet(&plane, &Pga3d::point(xyz([0, 0, 2])))
                .unwrap()
                .is_zero()
        );
        let angle = Expr::symbol("theta");
        let rotation_plane = blade(Pga3d::SIGNATURE, 3);
        let motor = Pga3d::motor(&rotation_plane, angle.clone(), xyz([2, -1, 4])).unwrap();
        let motor = exact_trig_values(
            &motor,
            angle,
            ["cos", "sin"],
            [Expr::integer(0), Expr::integer(1)],
        );
        assert_eq!(motor.norm_squared(), Expr::integer(1));
        let point = Pga3d::point(xyz([1, 2, 3]));
        assert_eq!(
            motor.sandwich(&point).unwrap(),
            Pga3d::point(xyz([1, -3, 7]))
        );
        assert_eq!(
            Pga3d::point_coordinates(&yz.reflect(&point).unwrap()).unwrap(),
            xyz([-1, 2, 3])
        );
        assert!(
            Pga3d::point_coordinates(&Pga3d::homogeneous_point(xyz([1, 0, 0]), Expr::integer(0)))
                .is_err()
        );
    }

    #[test]
    fn cga_sphere_circle_point_and_translator_exact_incidence() {
        let origin = Cga3d::origin();
        let infinity = Cga3d::infinity();
        assert_eq!(origin.norm_squared(), Expr::integer(0));
        assert_eq!(infinity.norm_squared(), Expr::integer(0));
        assert_eq!(origin.scalar_product(&infinity).unwrap(), Expr::integer(-1));
        let a = Cga3d::point(xyz([1, 0, 0]));
        let b = Cga3d::point(xyz([0, 1, 0]));
        let c = Cga3d::point(xyz([-1, 0, 0]));
        let sphere = Cga3d::sphere(xyz([0, 0, 0]), Expr::integer(1));
        let plane = Cga3d::plane(xyz([0, 0, 1]), Expr::integer(0));
        let circle = Cga3d::circle(xyz([1, 0, 0]), xyz([0, 1, 0]), xyz([-1, 0, 0])).unwrap();
        let intersection = Cga3d::meet(
            &sphere.metric_undual().unwrap(),
            &plane.metric_undual().unwrap(),
        )
        .unwrap();
        assert_eq!(circle, intersection.scale(Expr::integer(-2)));
        for point in [&a, &b, &c] {
            assert_eq!(point.norm_squared(), Expr::integer(0));
            assert_eq!(point.scalar_product(&sphere).unwrap(), Expr::integer(0));
            assert!(Cga3d::join(&circle, point).unwrap().is_zero());
        }
        assert_eq!(origin.scalar_product(&sphere).unwrap(), ratio(1, 2));
        assert!(!Cga3d::join(&circle, &origin).unwrap().is_zero());
        let line = Cga3d::line(xyz([0, 0, 0]), xyz([1, 0, 0])).unwrap();
        assert!(line.outer_product(&infinity).unwrap().is_zero());
        let translation = Cga3d::translator(xyz([3, -2, 1]));
        assert_eq!(
            translation.sandwich(&a).unwrap(),
            Cga3d::point(xyz([4, -2, 1]))
        );
        assert_eq!(
            translation.sandwich(&sphere).unwrap(),
            Cga3d::sphere(xyz([3, -2, 1]), Expr::integer(1))
        );
    }

    #[test]
    fn rational_specialization_and_zero_operations_keep_domains() {
        let signature = Pga3d::SIGNATURE;
        let x = Expr::symbol("x");
        let symbolic = mv(signature, [(1, x.clone()), (2, ratio(1, 2))]);
        let specialized = symbolic
            .specialize_rational([(Symbol::new("x"), BigRational::new(2.into(), 3.into()))])
            .unwrap();
        assert_eq!(
            specialized.rational_terms().unwrap(),
            BTreeMap::from([
                (1, BigRational::new(2.into(), 3.into())),
                (2, BigRational::new(1.into(), 2.into())),
            ])
        );
        let null = blade(signature, 8);
        let value = null.scale(Expr::pow(x.clone(), -1).unwrap());
        let zero = value.geometric_product(&null).unwrap();
        assert!(zero.is_zero());
        assert_eq!(zero.domain_conditions(), &[DomainCondition::NonZero(x)]);
        assert_eq!(value.grade(0), zero);
        let nonzero = [(Symbol::new("x"), BigRational::from_integer(2.into()))];
        assert_eq!(
            value
                .specialize_rational(nonzero)
                .unwrap()
                .rational_terms()
                .unwrap()[&8],
            BigRational::new(1.into(), 2.into())
        );
        assert_eq!(
            zero.specialize_rational([(Symbol::new("x"), BigRational::from_integer(0.into()))]),
            Err(CliffordError::OutsideDomain)
        );
        assert!(
            value
                .specialize_rational([(Symbol::new("x"), BigRational::from_integer(0.into()))])
                .is_err()
        );
    }

    #[test]
    fn invalid_inputs_and_resource_limits_are_typed() {
        assert_eq!(
            MetricSignature::new(usize::MAX, 1, 0),
            Err(CliffordError::DimensionLimit(12))
        );
        assert!(matches!(
            Multivector::basis_vector(MetricSignature::STA, 4),
            Err(CliffordError::BasisIndex(4))
        ));
        assert!(matches!(
            blade(MetricSignature::STA, 1).outer_product(&blade(MetricSignature::G3, 1)),
            Err(CliffordError::SignatureMismatch)
        ));
        let sig = MetricSignature::new(12, 0, 0).unwrap();
        let nonsimple = mv(sig, [(3, Expr::integer(1)), (12, Expr::integer(1))]);
        assert!(matches!(
            nonsimple.rotor(Expr::integer(1)),
            Err(CliffordError::InvalidRotationPlane)
        ));
        let dense = Multivector::from_terms(sig, (0..1025).map(|i| (i, Expr::integer(1)))).unwrap();
        assert!(matches!(
            dense.geometric_product(&dense),
            Err(CliffordError::LimitExceeded {
                resource: "blade pairs",
                ..
            })
        ));
    }

    #[test]
    fn parallel_products_match_the_serial_partition() {
        let sig = MetricSignature::new(4, 2, 1).unwrap();
        let terms = |range: std::ops::Range<u16>| {
            mv(
                sig,
                range.map(|mask| (mask, Expr::integer(i32::from(mask % 5) + 1))),
            )
        };
        let full = terms(0..128);
        let first = terms(0..64);
        let second = terms(64..128);
        let parallel = full.geometric_product(&full).unwrap();
        let serial = first
            .geometric_product(&full)
            .unwrap()
            .add(&second.geometric_product(&full).unwrap())
            .unwrap();
        assert_eq!(parallel, serial);
    }

    fn exact_trig_values(
        rotor: &Multivector,
        angle: Expr,
        heads: [&str; 2],
        values: [Expr; 2],
    ) -> Multivector {
        let half = Expr::mul([ratio(1, 2), angle]);
        let replacements: HashMap<_, _> = heads
            .into_iter()
            .zip(values)
            .map(|(head, value)| (Expr::apply(head, [half.clone()]), value))
            .collect();
        rotor
            .map_coefficients(|coefficient| Ok(substitute(coefficient, &replacements)?))
            .unwrap()
    }

    fn xyz(values: [i32; 3]) -> [Expr; 3] {
        values.map(Expr::integer)
    }

    fn blade(signature: MetricSignature, mask: u16) -> Multivector {
        Multivector::basis_blade(signature, mask).unwrap()
    }

    fn mv(signature: MetricSignature, terms: impl IntoIterator<Item = (u16, Expr)>) -> Multivector {
        Multivector::from_terms(signature, terms).unwrap()
    }
}
