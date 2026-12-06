use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::cyclotomic::{CyclotomicLimits, rational_ray_class_field};
use super::hilbert::{HilbertClassLimits, hilbert_class_field};
use super::ray::{RayClassLimits, RayClassModulus, ray_class_group};
use crate::number_field::NumberField;

#[test]
fn rational_ray_and_cyclotomic_models_agree_on_degree_conductor_and_splitting() {
    let q = NumberField::new(vec![0.into(), 1.into()]).unwrap();
    for modulus in 1_u64..=16 {
        for real in [false, true] {
            let alpha = q
                .element(vec![BigRational::from_integer(modulus.into())])
                .unwrap();
            let places = if real { vec![0] } else { Vec::new() };
            let modulus_ideal =
                RayClassModulus::new(q.principal_ideal(&alpha).unwrap(), places).unwrap();
            let ray = ray_class_group(&modulus_ideal, RayClassLimits::default()).unwrap();
            let model =
                rational_ray_class_field(modulus, real, CyclotomicLimits::default()).unwrap();
            assert_eq!(ray.order(), model.degree());
            assert_eq!(
                ray.conductor().finite_ideal().norm(),
                &BigInt::from(model.conductor())
            );
            assert_eq!(
                ray.conductor().real_places().is_empty(),
                model.is_totally_real()
            );
            for p in [2, 3, 5, 7, 11, 13, 17, 19] {
                let splitting = model.prime_splitting(p).unwrap();
                let prime = &q.prime_decomposition(p).unwrap()[0];
                if splitting.ramification_index == 1 {
                    let f = ray.residue_degree(prime).unwrap();
                    assert_eq!(f, BigInt::from(splitting.residue_degree));
                    assert_eq!(ray.splits_completely(prime).unwrap(), f.is_one());
                } else {
                    assert!(ray.frobenius(prime).is_err());
                }
            }
        }
    }
}

#[test]
fn imaginary_quadratic_cm_degree_matches_ordinary_ideal_class_number() {
    for d in [1, 5, 6, 14, 23] {
        let k = NumberField::new(vec![d.into(), 0.into(), 1.into()]).unwrap();
        let modulus = RayClassModulus::new(k.unit_ideal(), Vec::new()).unwrap();
        let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
        let model = hilbert_class_field(&k, HilbertClassLimits::default()).unwrap();
        assert_eq!(group.order(), model.relative_degree());
        assert_eq!(group.conductor(), &modulus);
    }
}
