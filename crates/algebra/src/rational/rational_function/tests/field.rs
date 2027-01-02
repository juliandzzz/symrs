use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use super::support::*;
use super::*;

#[test]
fn quotient_derivative_reduces_common_factors_and_handles_independent_variables() {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let a = RationalFunction::variable(x.clone());
    let b = RationalFunction::variable(y.clone());
    let f = a.div(&b.pow(2).unwrap()).unwrap();
    assert_eq!(
        f.partial_derivative(&x).unwrap(),
        b.pow(2).unwrap().reciprocal().unwrap()
    );
    let expected = a.add(&a).unwrap().neg().div(&b.pow(3).unwrap()).unwrap();
    assert_eq!(f.partial_derivative(&y).unwrap(), expected);
    assert!(f.partial_derivative(&Symbol::new("z")).unwrap().is_zero());
    let g = a.div(&a.add(&b).unwrap()).unwrap();
    assert_eq!(
        g.partial_derivative(&x).unwrap(),
        b.div(&a.add(&b).unwrap().pow(2).unwrap()).unwrap()
    );
}

#[test]
fn exact_arithmetic_substitution_and_poles() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let difference_xy = difference(x.clone(), y.clone());
    let quotient = RationalFunction::new(
        polynomial(&difference(
            Expr::pow(x.clone(), 2).expect("square"),
            Expr::pow(y.clone(), 2).expect("square"),
        )),
        polynomial(&difference_xy),
    )
    .expect("nonzero denominator");
    let values = eval_values(2, 3);
    assert_eq!(
        quotient.evaluate(&values),
        Ok(BigRational::from_integer(5.into()))
    );
    let replacements = HashMap::from([
        (
            Symbol::new("x"),
            RationalFunction::from_rational(BigRational::new(1.into(), 2.into())),
        ),
        (
            Symbol::new("y"),
            RationalFunction::from_rational(BigRational::new(3.into(), 2.into())),
        ),
    ]);
    assert_eq!(
        quotient
            .substitute(&replacements)
            .expect("exact substitution")
            .as_rational(),
        Some(BigRational::from_integer(2.into()))
    );

    let first = RationalFunction::new(
        polynomial(&Expr::add([x.clone(), Expr::integer(1)])),
        polynomial(&Expr::add([y.clone(), Expr::integer(1)])),
    )
    .expect("first rational function");
    let second = RationalFunction::new(
        polynomial(&Expr::add([y, Expr::integer(2)])),
        polynomial(&Expr::add([x.clone(), Expr::integer(2)])),
    )
    .expect("second rational function");
    let left_value = first.evaluate(&values).expect("defined first value");
    let right_value = second.evaluate(&values).expect("defined second value");
    assert_eq!(
        first.add(&second).expect("sum").evaluate(&values),
        Ok(left_value.clone() + right_value.clone())
    );
    assert_eq!(
        first.sub(&second).expect("difference").evaluate(&values),
        Ok(left_value.clone() - right_value.clone())
    );
    assert_eq!(
        first.mul(&second).expect("product").evaluate(&values),
        Ok(left_value.clone() * right_value.clone())
    );
    assert_eq!(
        first.div(&second).expect("quotient").evaluate(&values),
        Ok(left_value / right_value)
    );

    let pole = RationalFunction::new(
        Polynomial::one(),
        polynomial(&difference(x, Expr::integer(1))),
    )
    .expect("nonzero polynomial denominator");
    let at_one = HashMap::from([(Symbol::new("x"), BigRational::from_integer(1.into()))]);
    assert_eq!(
        pole.evaluate(&at_one),
        Err(RationalFunctionError::UndefinedAtPoint)
    );
    assert_eq!(
        RationalFunction::variable(Symbol::new("x")).evaluate(&HashMap::new()),
        Err(RationalFunctionError::MissingValue("x".into()))
    );
}

#[test]
fn deterministic_generated_field_properties_hold() {
    fn generated_polynomial(seed: &mut u64) -> Polynomial {
        let mut terms = BTreeMap::new();
        for x_power in 0..=2 {
            for y_power in 0..=2 {
                *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let coefficient = ((*seed >> 32) % 7) as i64 - 3;
                if coefficient != 0 {
                    terms.insert(
                        Monomial(vec![x_power, y_power].into_boxed_slice()),
                        BigRational::from_integer(coefficient.into()),
                    );
                }
            }
        }
        if terms.is_empty() {
            terms.insert(Monomial(vec![0, 0].into_boxed_slice()), BigRational::one());
        }
        Polynomial {
            variables: vec![Symbol::new("x"), Symbol::new("y")],
            terms,
        }
    }

    let common = polynomial(&Expr::add([
        Expr::symbol("x"),
        Expr::symbol("y"),
        Expr::integer(1),
    ]));
    let mut seed = 0x8d26_4f31_21a7_9b05;
    for _case in 0..24 {
        let numerator = generated_polynomial(&mut seed);
        let mut denominator = generated_polynomial(&mut seed);
        if denominator.is_zero() {
            denominator = Polynomial::one();
        }
        let reduced = RationalFunction::new(numerator.clone(), denominator.clone())
            .expect("generated denominator is nonzero");
        let expanded = RationalFunction::new(
            numerator.mul(&common).expect("bounded product"),
            denominator.mul(&common).expect("bounded product"),
        )
        .expect("common factor is nonzero");
        assert_eq!(reduced, expanded);
        assert_eq!(
            RationalFunction::new(reduced.numerator().clone(), reduced.denominator().clone(),)
                .expect("normalization is idempotent"),
            reduced
        );

        let left = RationalFunction::from_polynomial(numerator.clone());
        let right = RationalFunction::from_polynomial(denominator.clone());
        assert_eq!(
            left.add(&right).expect("sum"),
            right.add(&left).expect("sum")
        );
        assert_eq!(
            left.mul(&right).expect("product"),
            right.mul(&left).expect("product")
        );

        let values = eval_values(2, 3);
        let denominator_value = denominator
            .evaluate_rational(&values)
            .expect("complete exact assignment");
        if !denominator_value.is_zero() {
            let numerator_value = numerator
                .evaluate_rational(&values)
                .expect("complete exact assignment");
            assert_eq!(
                reduced.evaluate(&values),
                Ok(numerator_value / denominator_value)
            );
        }
    }
}

#[test]
fn equal_canonical_functions_hash_equally() {
    let x = polynomial(&Expr::symbol("x"));
    let positive = RationalFunction::new(x.clone(), x.clone()).expect("nonzero denominator");
    let negative = RationalFunction::new(
        x.mul(&polynomial(&Expr::integer(-1)))
            .expect("scalar product"),
        x.mul(&polynomial(&Expr::integer(-1)))
            .expect("scalar product"),
    )
    .expect("nonzero denominator");
    assert_eq!(positive, RationalFunction::one());
    assert_eq!(positive, negative);
    let mut positive_hash = std::collections::hash_map::DefaultHasher::new();
    let mut negative_hash = std::collections::hash_map::DefaultHasher::new();
    positive.hash(&mut positive_hash);
    negative.hash(&mut negative_hash);
    assert_eq!(positive_hash.finish(), negative_hash.finish());
}
