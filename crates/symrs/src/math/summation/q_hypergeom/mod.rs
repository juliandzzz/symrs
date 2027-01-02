//! Exact q-hypergeometric arithmetic and certified symbolic telescoping.

mod arithmetic;
mod field;
mod gosper;
mod zeilberger;

pub use arithmetic::{q_binomial, q_factorial, q_pochhammer};
pub use field::{QHypergeometricError, QHypergeometricLimits};
pub use gosper::{QGosperCertificate, q_gosper};
pub use zeilberger::{QZeilbergerCertificate, q_zeilberger};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::Symbol;
    use crate::math::rational_function::RationalFunction as Rat;

    use super::*;

    #[test]
    fn explicit_limits_above_previous_defaults_are_preserved() {
        const LIMITS: QHypergeometricLimits = QHypergeometricLimits::new(5000, 512, 64, 65536);
        assert!(LIMITS.check_degree(5000).is_ok());
        assert!(LIMITS.check_dispersion(512).is_ok());
        assert_eq!(*LIMITS.orders().end(), 64);
        assert!(LIMITS.check_matrix(256, 256).is_ok());
        assert!(LIMITS.check_matrix(257, 256).is_err());
        assert!(
            QHypergeometricLimits::default()
                .check_matrix(usize::MAX, 2)
                .is_err()
        );
    }

    #[test]
    fn gaussian_pascal_and_finite_products() {
        let q = Symbol::new("q");
        let value = Rat::variable(q.clone());
        let limits = QHypergeometricLimits::default();
        for n in 2..8 {
            for k in 1..n {
                let a = q_binomial(n - 1, k, &q, limits).unwrap();
                let b = q_binomial(n - 1, k - 1, &q, limits).unwrap();
                assert_eq!(
                    a.add(&b.mul(&value.pow((n - k) as u32).unwrap()).unwrap())
                        .unwrap(),
                    q_binomial(n, k, &q, limits).unwrap()
                );
            }
        }
        let one = BigRational::one();
        assert_eq!(
            q_factorial(5, &q, limits)
                .unwrap()
                .evaluate(&HashMap::from([(q.clone(), one)]))
                .unwrap(),
            BigRational::from_integer(120.into())
        );
        let poch = q_pochhammer(&value, &q, 2, limits).unwrap();
        assert_eq!(
            poch,
            Rat::one()
                .sub(&value)
                .unwrap()
                .mul(&Rat::one().sub(&value.pow(2).unwrap()).unwrap())
                .unwrap()
        );
    }

    #[test]
    fn q_gosper_extracts_orbit_and_certifies_exact_sum() {
        let q = Symbol::new("q");
        let k = Symbol::new("K");
        let qv = Rat::variable(q.clone());
        let kv = Rat::variable(k.clone());
        let ratio = qv
            .mul(
                &Rat::one()
                    .sub(&qv.pow(2).unwrap().mul(&kv).unwrap())
                    .unwrap(),
            )
            .unwrap()
            .div(&Rat::one().sub(&kv).unwrap())
            .unwrap();
        let certificate = q_gosper(&ratio, &q, &k, QHypergeometricLimits::default()).unwrap();
        assert!(certificate.verify().unwrap());
        let mut t = BigRational::one();
        let mut sum = BigRational::zero();
        let half = BigRational::new(1.into(), 2.into());
        let eval = |r: &Rat, i| {
            r.evaluate(&HashMap::from([
                (q.clone(), half.clone()),
                (k.clone(), half.pow(i)),
            ]))
            .unwrap()
        };
        for i in 1..6 {
            sum += &t;
            t *= eval(&ratio, i);
        }
        assert_eq!(
            sum,
            eval(certificate.multiplier(), 6) * t - eval(certificate.multiplier(), 1)
        );
        assert!(matches!(
            q_gosper(&Rat::one(), &q, &k, QHypergeometricLimits::default()),
            Err(QHypergeometricError::NoRationalAntidifference)
        ));
    }

    #[test]
    fn q_gosper_retains_the_resonant_negative_laurent_degree() {
        let q = Symbol::new("q");
        let k = Symbol::new("K");
        let index = Rat::variable(k.clone());
        let ratio = Rat::variable(q.clone())
            .mul(&Rat::one().add(&index).unwrap())
            .unwrap();
        let certificate = q_gosper(&ratio, &q, &k, QHypergeometricLimits::default()).unwrap();
        assert_eq!(certificate.multiplier(), &index.reciprocal().unwrap());
        assert!(certificate.verify().unwrap());
    }

    #[test]
    fn terminating_q_chu_vandermonde_has_a_certified_telescoper() {
        // 2phi1(q^-n,2;3;q,q) = 2^n (3/2;q)_n/(3;q)_n.
        let q = Symbol::new("q");
        let n = Symbol::new("N");
        let k = Symbol::new("K");
        let qv = Rat::variable(q.clone());
        let nv = Rat::variable(n.clone());
        let kv = Rat::variable(k.clone());
        let qn = qv.mul(&nv).unwrap();
        let literal = |i: i32| Rat::from_rational(BigRational::from_integer(i.into()));
        let one_minus = |v: &Rat| Rat::one().sub(v).unwrap();
        let n_ratio = qn
            .sub(&Rat::one())
            .unwrap()
            .div(&qn.sub(&kv).unwrap())
            .unwrap();
        let k_ratio = qv
            .mul(&one_minus(&kv.div(&nv).unwrap()))
            .unwrap()
            .mul(&one_minus(&literal(2).mul(&kv).unwrap()))
            .unwrap()
            .div(&one_minus(&literal(3).mul(&kv).unwrap()))
            .unwrap()
            .div(&one_minus(&qv.mul(&kv).unwrap()))
            .unwrap();
        let certificate = q_zeilberger(
            &n_ratio,
            &k_ratio,
            &q,
            &n,
            &k,
            QHypergeometricLimits::default(),
        )
        .unwrap();
        assert!(certificate.verify().unwrap());
        let three_n = literal(3).mul(&nv).unwrap();
        let expected = literal(2)
            .sub(&three_n)
            .unwrap()
            .div(&one_minus(&three_n))
            .unwrap();
        assert_eq!(
            certificate.coefficients().cloned().collect::<Vec<_>>(),
            vec![expected.neg(), Rat::one()]
        );
        let q_value = BigRational::new(2.into(), 3.into());
        let mut closed = BigRational::one();
        for upper in 0..5 {
            let mut term = BigRational::one();
            let mut sum = term.clone();
            let mut substitutions = HashMap::from([
                (q.clone(), q_value.clone()),
                (n.clone(), q_value.pow(upper)),
            ]);
            for index in 0..upper {
                substitutions.insert(k.clone(), q_value.pow(index));
                term *= k_ratio.evaluate(&substitutions).unwrap();
                sum += &term;
            }
            assert_eq!(sum, closed);
            closed *= expected.evaluate(&substitutions).unwrap();
        }
    }

    #[test]
    fn q_gosper_accepts_an_independent_coefficient_field_parameter() {
        let q = Symbol::new("q");
        let k = Symbol::new("K");
        let a = Symbol::new("a");
        let ratio = Rat::variable(q.clone())
            .mul(
                &Rat::one()
                    .add(
                        &Rat::variable(a.clone())
                            .mul(&Rat::variable(k.clone()))
                            .unwrap(),
                    )
                    .unwrap(),
            )
            .unwrap();
        let certificate = q_gosper(&ratio, &q, &k, QHypergeometricLimits::default()).unwrap();
        assert!(certificate.verify().unwrap());
        let expected = Rat::one()
            .div(&Rat::variable(a).mul(&Rat::variable(k)).unwrap())
            .unwrap();
        assert_eq!(certificate.multiplier(), &expected);
    }
}
