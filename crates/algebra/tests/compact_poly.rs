use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{
    CompactPoly, Monomial, Polynomial, PolynomialError, SmallInt, Symbol, Zp64, large_primes,
};

#[path = "fixtures/compact_poly.rs"]
mod fixtures;

use fixtures::compact_from;

fn poly_rational(names: &[&str], terms: &[(&[u32], BigRational)]) -> Polynomial {
    let variables = names.iter().map(Symbol::new).collect::<Vec<_>>();
    assert!(
        variables.windows(2).all(|pair| pair[0] < pair[1]),
        "fixtures use sorted names"
    );
    let mut terms_by_monomial = BTreeMap::new();
    for (exponents, coefficient) in terms {
        assert_eq!(exponents.len(), names.len(), "fixture term arity");
        let monomial = Monomial(exponents.to_vec().into_boxed_slice());
        assert!(
            terms_by_monomial
                .insert(monomial, coefficient.clone())
                .is_none()
        );
    }
    Polynomial {
        variables,
        terms: terms_by_monomial,
    }
}

fn poly(names: &[&str], terms: &[(&[u32], i64)]) -> Polynomial {
    let terms = terms
        .iter()
        .map(|(exponents, coefficient)| {
            (
                *exponents,
                BigRational::from_integer(BigInt::from(*coefficient)),
            )
        })
        .collect::<Vec<_>>();
    poly_rational(names, &terms)
}

fn poly_big(names: &[&str], terms: &[(&[u32], BigInt)]) -> Polynomial {
    let terms = terms
        .iter()
        .map(|(exponents, coefficient)| {
            (*exponents, BigRational::from_integer(coefficient.clone()))
        })
        .collect::<Vec<_>>();
    poly_rational(names, &terms)
}
fn constant_compact(names: &[&str], value: i64) -> CompactPoly {
    let (variables, _) = (names.iter().map(Symbol::new).collect::<Vec<_>>(), ());
    let exponents = vec![0_u32; variables.len()];
    compact_from(&Polynomial {
        variables,
        terms: BTreeMap::from([(
            Monomial(exponents.into_boxed_slice()),
            BigRational::from_integer(BigInt::from(value)),
        )]),
    })
}

fn zero_compact(names: &[&str]) -> CompactPoly {
    let variables = names.iter().map(Symbol::new).collect::<Vec<_>>();
    compact_from(&Polynomial {
        variables,
        terms: BTreeMap::new(),
    })
}

#[test]
fn compact_conversion_arithmetic_content_and_pow() {
    let input = poly_rational(
        &["x", "y"],
        &[
            (&[1, 0], BigRational::new(BigInt::from(1), BigInt::from(2))),
            (&[0, 1], BigRational::new(BigInt::from(-1), BigInt::from(3))),
            (&[0, 0], BigRational::new(BigInt::from(5), BigInt::from(6))),
            (&[2, 1], BigRational::new(BigInt::from(4), BigInt::from(9))),
        ],
    );
    let (compact, denominator) = CompactPoly::from_polynomial(&input);
    assert_eq!(denominator, BigInt::from(18));
    assert_eq!(
        compact.to_polynomial(),
        poly(
            &["x", "y"],
            &[(&[1, 0], 9), (&[0, 1], -6), (&[0, 0], 15), (&[2, 1], 8)]
        )
    );
    let x = compact_from(&poly(&["x"], &[(&[1], 1)]));
    let y = compact_from(&poly(&["y"], &[(&[1], 1)]));
    let sum = x.add(&y);
    assert_eq!(sum.term_count(), 2);
    assert_eq!(
        sum.to_polynomial(),
        poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 1)])
    );
    assert_eq!(
        sum.sub(&y).to_polynomial(),
        poly(&["x", "y"], &[(&[1, 0], 1)])
    );
    assert_eq!(x.sub(&x), zero_compact(&["x"]));
    assert_eq!(x.neg().to_polynomial(), poly(&["x"], &[(&[1], -1)]));
    assert_eq!(
        x.scale(&SmallInt::from(-2)).to_polynomial(),
        poly(&["x"], &[(&[1], -2)])
    );
    assert_ne!(x, compact_from(&poly(&["x", "y"], &[(&[1, 0], 1)])));
    assert_ne!(zero_compact(&["x"]), zero_compact(&[]));

    let content_poly = compact_from(&poly(
        &["x", "y"],
        &[(&[2, 0], 6), (&[1, 1], -9), (&[0, 2], 12)],
    ));
    assert_eq!(content_poly.content().to_bigint(), BigInt::from(3));
    assert_eq!(
        content_poly.primitive_part().to_polynomial(),
        poly(&["x", "y"], &[(&[2, 0], 2), (&[1, 1], -3), (&[0, 2], 4)])
    );
    assert_eq!(zero_compact(&["x", "y"]).content(), SmallInt::from(0));
    assert_eq!(
        constant_compact(&[], -6).content().to_bigint(),
        BigInt::from(6)
    );

    let base = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 1)]));
    let square = base.mul(&base).expect("small exponents");
    assert_eq!(base.pow(2).expect("second power"), square);
    let max = compact_from(&poly(&["x"], &[(&[u32::MAX], 1)]));
    assert_eq!(max.mul(&max), Err(PolynomialError::ExponentOverflow));
    assert_eq!(max.pow(2), Err(PolynomialError::ExponentOverflow));
}

#[test]
fn compact_eval_and_exact_division() {
    let field = Zp64::new(101).expect("101 is prime");
    let polynomial = compact_from(&poly(
        &["x", "y"],
        &[(&[2, 0], 2), (&[1, 1], 3), (&[0, 1], 5), (&[0, 0], 7)],
    ));
    assert_eq!(polynomial.eval_zp64(field, &[2, 3]), Some(48));
    assert_eq!(
        polynomial.eval_zp64(field, &[103, 3 + 101]),
        polynomial.eval_zp64(field, &[2, 3])
    );
    let ordered = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 2)]));
    assert_eq!(ordered.eval_zp64(field, &[3, 5]), Some(13));
    assert_eq!(ordered.eval_zp64(field, &[5, 3]), Some(11));
    assert_eq!(polynomial.eval_zp64(field, &[2]), None);
    assert_eq!(zero_compact(&[]).eval_zp64(field, &[]), Some(0));

    let numerator = compact_from(&poly(&["x", "y"], &[(&[2, 0], 1), (&[0, 2], -1)]));
    let denominator = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], -1)]));
    let quotient = numerator
        .div_exact(&denominator)
        .expect("no overflow")
        .expect("difference of squares");
    assert_eq!(
        quotient.to_polynomial(),
        poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 1)])
    );
    assert_eq!(
        quotient.mul(&denominator).expect("small exponents"),
        numerator
    );
    let remainder = compact_from(&poly(&["x"], &[(&[2], 1), (&[0], 1)]));
    let linear = compact_from(&poly(&["x"], &[(&[1], 1), (&[0], 1)]));
    assert_eq!(remainder.div_exact(&linear).expect("no overflow"), None);
    assert_eq!(
        numerator
            .div_exact(&zero_compact(&["x", "y"]))
            .expect("no overflow"),
        None
    );
    assert_eq!(
        zero_compact(&["x", "y"])
            .div_exact(&denominator)
            .expect("no overflow"),
        Some(zero_compact(&["x", "y"]))
    );
    let scaled = compact_from(&poly(&["x"], &[(&[1], 2), (&[0], 4)]));
    assert_eq!(
        scaled
            .div_exact(&constant_compact(&["x"], 2))
            .expect("no overflow")
            .expect("2 divides")
            .to_polynomial(),
        poly(&["x"], &[(&[1], 1), (&[0], 2)])
    );
    assert_eq!(
        scaled
            .div_exact(&constant_compact(&["x"], 4))
            .expect("no overflow"),
        None
    );
    let two_linear = compact_from(&poly(&["x", "y"], &[(&[1, 0], 2), (&[0, 1], 2)]));
    let monic_linear = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 1)]));
    assert_eq!(
        two_linear.div_exact(&monic_linear).expect("no overflow"),
        Some(constant_compact(&["x", "y"], 2))
    );
}

#[test]
fn compact_gcd_content_sign_and_multi_prime() {
    let g = compact_from(&poly(
        &["x", "y"],
        &[(&[1, 0], 1), (&[0, 1], 1), (&[0, 0], 1)],
    ));
    let a = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 0], 2)]));
    let b = compact_from(&poly(&["x", "y"], &[(&[0, 1], 1), (&[0, 0], 3)]));
    let left = g.mul(&a).expect("small exponents");
    let right = g.mul(&b).expect("small exponents");
    assert_eq!(left.gcd_zp64(&right).expect("gcd"), g);
    let coprime = compact_from(&poly(&["x"], &[(&[1], 1), (&[0], 1)]))
        .gcd_zp64(&compact_from(&poly(&["y"], &[(&[1], 1), (&[0], 1)])))
        .expect("coprime");
    assert_eq!(coprime, constant_compact(&["x", "y"], 1));
    assert_eq!(
        g.scale(&SmallInt::from(6))
            .mul(&a)
            .expect("small exponents")
            .gcd_zp64(
                &g.scale(&SmallInt::from(10))
                    .mul(&b)
                    .expect("small exponents")
            )
            .expect("content gcd"),
        g.scale(&SmallInt::from(2))
    );
    let zero = zero_compact(&["x", "y"]);
    assert_eq!(zero.gcd_zp64(&g.neg()).expect("zero gcd"), g);
    assert_eq!(zero.gcd_zp64(&zero).expect("zero gcd"), zero);
    assert_eq!(
        compact_from(&poly(&["x", "y"], &[(&[2, 0], 6)]))
            .gcd_zp64(&compact_from(&poly(&["x", "y"], &[(&[1, 1], 9)])))
            .expect("monomial gcd"),
        compact_from(&poly(&["x", "y"], &[(&[1, 0], 3)]))
    );
    let grlex_negative = compact_from(&poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 2], -1)]));
    assert_eq!(
        grlex_negative.gcd_zp64(&grlex_negative).expect("self gcd"),
        compact_from(&poly(&["x", "y"], &[(&[1, 0], -1), (&[0, 2], 1)]))
    );

    let first_prime = large_primes(1)
        .next()
        .expect("large prime sequence is nonempty");
    let huge_leading = BigInt::from(first_prime) * BigInt::from(3);
    assert!(huge_leading > (BigInt::one() << 63_usize));
    let g = poly_big(
        &["x", "y"],
        &[
            (&[2, 0], huge_leading.clone()),
            (&[0, 1], BigInt::one()),
            (&[0, 0], BigInt::one()),
        ],
    );
    let a = poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], 2), (&[0, 0], 3)]);
    let b = poly(&["x", "y"], &[(&[1, 0], 1), (&[0, 1], -2), (&[0, 0], 5)]);
    let g_compact = compact_from(&g);
    let left = g_compact.mul(&compact_from(&a)).expect("small exponents");
    let right = g_compact.mul(&compact_from(&b)).expect("small exponents");
    let gcd = left.gcd_zp64(&right).expect("multi-prime gcd");
    assert_eq!(gcd, g_compact);
    assert_eq!(gcd.content(), SmallInt::from(1));
    let leading = gcd
        .to_polynomial()
        .terms()
        .find(|(exponents, _)| exponents.iter().copied().eq([2, 0]))
        .map(|(_, coefficient)| coefficient.clone())
        .expect("leading term present");
    assert!(leading.numer() > &(BigInt::one() << 63_usize));
}

#[test]
fn compact_large_support_and_huge_coefficients() {
    let count = 70;
    let variables = (0..count)
        .map(|index| Symbol::new(format!("v{index:02}")))
        .collect::<Vec<_>>();
    let mut terms = BTreeMap::new();
    for index in 0..count {
        let mut exponents = vec![0_u32; count];
        exponents[index] = 1;
        terms.insert(Monomial(exponents.into_boxed_slice()), BigRational::one());
    }
    let sum = Polynomial { variables, terms };
    let compact = compact_from(&sum);
    assert_eq!(compact.variables().len(), count);
    assert_eq!(compact.term_count(), count);
    let square = compact.mul(&compact).expect("wide multiplication");
    assert_eq!(
        square.to_polynomial(),
        sum.mul(&sum).expect("rational polynomial multiplication")
    );
    assert_eq!(square.term_count(), count * (count + 1) / 2);
    let huge = (BigInt::one() << 100_usize) + BigInt::from(9);
    let huge_polynomial = poly_big(&["x"], &[(&[1], huge.clone()), (&[0], BigInt::one())]);
    let compact_huge = compact_from(&huge_polynomial);
    assert_eq!(compact_huge.to_polynomial(), huge_polynomial);
    assert_eq!(compact_huge.content().to_bigint(), BigInt::one());
}
