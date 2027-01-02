use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::{BinaryPrecision, radical_roots};
use symrs::{DomainCondition, ExactConstant, Expr, ExprView, substitute};
use symrs_algebra::{
    UniPolynomial,
    ball::{ComplexBall, RealBall, certify_polynomial_roots, enclose_expr},
};

#[test]
fn linear_ignores_trailing_zeros_and_quadratic_preserves_repetition() {
    assert_eq!(
        roots([2, -3, 0, 0]),
        vec![(Expr::rational(2, 3).unwrap(), 1)]
    );
    assert_eq!(roots([8, -8, 2]), vec![(Expr::integer(2), 2)]);
    assert_eq!(roots([0, 0, 0, 5]), vec![(Expr::integer(0), 3)]);
}

#[test]
fn invalid_polynomial_degrees_have_no_result() {
    assert!(radical_roots(&[]).is_none());
    assert!(radical_roots(&[Expr::integer(0)]).is_none());
    assert!(radical_roots(&[Expr::integer(1)]).is_none());
    assert!(radical_roots(&[0, 0, 0, 0, 0, 1].map(Expr::integer)).is_none());
}

#[test]
fn rational_factorization_preserves_exact_simple_and_multiple_roots() {
    let result = roots([12, -17, -1, 5, 1]); // (x-1)^2 * (x+3) * (x+4)
    assert_eq!(result.len(), 3);
    for (value, multiplicity) in [(-4, 1), (-3, 1), (1, 2)] {
        assert!(
            result.contains(&(Expr::integer(value), multiplicity)),
            "{result:?}"
        );
    }
    let sqrt_two = Expr::pow_rational(
        Expr::integer(2),
        Expr::rational(1, 2).unwrap().as_rational().unwrap().clone(),
    )
    .unwrap();
    let result = roots([4, 0, -4, 0, 1]);
    assert_eq!(
        result,
        vec![
            (sqrt_two.clone(), 2),
            (Expr::mul([Expr::integer(-1), sqrt_two]), 2)
        ]
    );
}

#[test]
fn quadratic_returns_exact_imaginary_conjugates() {
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert_eq!(
        roots([1, 0, 1]),
        vec![
            (imaginary.clone(), 1),
            (Expr::mul([Expr::integer(-1), imaginary]), 1)
        ]
    );
}

#[test]
fn symbolic_square_free_decomposition_recovers_distinct_multiplicities() {
    // (x-a)^3(x-2), over Q(a), without relying on factored input syntax.
    let a = Expr::symbol("a");
    let a2 = Expr::pow(a.clone(), 2).unwrap();
    let a3 = Expr::pow(a.clone(), 3).unwrap();
    let coefficients = [
        Expr::mul([Expr::integer(2), a3.clone()]),
        Expr::add([
            Expr::mul([Expr::integer(-6), a2.clone()]),
            Expr::mul([Expr::integer(-1), a3]),
        ]),
        Expr::add([
            Expr::mul([Expr::integer(6), a.clone()]),
            Expr::mul([Expr::integer(3), a2]),
        ]),
        Expr::add([Expr::integer(-2), Expr::mul([Expr::integer(-3), a.clone()])]),
        Expr::integer(1),
    ];
    let result = radical_roots(&coefficients).unwrap();
    assert_eq!(result, vec![(Expr::integer(2), 1), (a, 3)]);
}

#[test]
fn symbolic_branches_retain_input_conditions_without_excluding_the_complex_cut() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let trailing_zero = Expr::integer(0).with_domain_condition(DomainCondition::NonZero(c.clone()));
    let result = radical_roots(&[a, Expr::integer(0), b.clone(), trailing_zero]).unwrap();
    assert_eq!(result.len(), 2);
    for (root, multiplicity) in result {
        assert_eq!(multiplicity, 1);
        assert!(
            root.domain_conditions()
                .contains(&DomainCondition::NonZero(b.clone()))
        );
        assert!(
            root.domain_conditions()
                .contains(&DomainCondition::NonZero(c.clone()))
        );
        assert!(
            !root
                .domain_conditions()
                .iter()
                .any(|guard| matches!(guard, DomainCondition::Predicate { .. }))
        );
        let specialized = substitute(
            &root,
            &HashMap::from([
                (Expr::symbol("a"), Expr::integer(4)),
                (b.clone(), Expr::integer(1)),
                (c.clone(), Expr::integer(1)),
            ]),
        )
        .unwrap();
        let value = evaluate(&specialized, BinaryPrecision::new(128).unwrap());
        assert!(value.real().is_exact_zero());
        assert_eq!(
            value.imaginary().midpoint().abs(),
            BigRational::from_integer(2.into())
        );
        assert!(value.is_exact());
    }
}

#[test]
fn cardano_pairs_real_cube_roots_without_reciprocals() {
    for coefficients in [[2, 0, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1], [7, 1, 3, 2]] {
        let expressions = check_roots(&coefficients.map(Expr::integer), 1);
        for (root, _) in expressions {
            assert!(!root.subexprs().any(
                |e| matches!(e.view(), ExprView::Pow { exponent, .. } if exponent.is_negative())
            ));
        }
    }
}

#[test]
fn irreducible_cubics_use_three_distinct_real_cosines() {
    for coefficients in [[1, -3, 0, 1], [2, -6, 0, 1], [-2, -6, 0, 1], [3, 0, -3, 1]] {
        let expressions = check_roots(&coefficients.map(Expr::integer), 3);
        for (root, _) in expressions {
            assert!(
                has_head(&root, "ArcCos") && has_head(&root, "cos"),
                "{root}"
            );
        }
    }
    check_roots(&[6, -7, 0, 1].map(Expr::integer), 3);
}

#[test]
fn ferrari_handles_all_real_root_counts_and_resolvent_splittings() {
    for (coefficients, real_roots) in [
        ([-1, 1, 0, 0, 1], 2),
        ([-1, -1, 0, 0, 1], 2),
        ([1, 1, -6, 0, 1], 4),
        ([1, 1, 0, 0, 1], 0),
        ([7, 8, 0, 0, 8], 0),      // positive rational resolvent root z = 2
        ([5, 8, 0, 0, 4], 0),      // negative rational resolvent root z = -1
        ([17, -32, 24, -8, 1], 0), // (x-2)^4+1
        ([1, 0, -5, 0, 1], 4),
        ([-2, 0, 0, 0, 1], 2),
        ([1, 0, 5, 0, 1], 0),
    ] {
        check_roots(&coefficients.map(Expr::integer), real_roots);
    }
}

#[test]
fn certified_roots_preserve_multiplicities_and_discriminant_boundaries() {
    check_roots(&[2, -3, 0, 1].map(Expr::integer), 2);
    check_roots(&[4, 0, -4, 0, 1].map(Expr::integer), 2);
    for bits in [12, 24, 48] {
        let scale = 1_i64 << bits;
        for (sign, count) in [(-1, 3), (1, 1)] {
            check_roots(
                &[2 * scale + sign, -3 * scale, 0, scale].map(Expr::integer),
                count,
            );
        }
    }
}

fn roots<const N: usize>(coefficients: [i64; N]) -> Vec<(Expr, usize)> {
    radical_roots(&coefficients.map(Expr::integer)).unwrap()
}

fn has_head(expr: &Expr, head: &str) -> bool {
    expr.subexprs()
        .any(|e| matches!(e.view(), ExprView::Function { function, .. } if function.name()==head))
}

fn check_roots(coefficients: &[Expr], real_count: usize) -> Vec<(Expr, usize)> {
    let precision = BinaryPrecision::new(192).unwrap();
    let polynomial = UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|c| c.as_rational().unwrap().clone()),
    );
    let mut isolated = certify_polynomial_roots(&polynomial, precision).unwrap();
    assert_eq!(
        isolated.iter().filter(|z| z.is_real()).count(),
        real_count,
        "{coefficients:?}"
    );
    let roots = radical_roots(coefficients).unwrap();
    assert_eq!(roots.len(), isolated.len());
    assert_eq!(
        roots.iter().map(|(_, n)| n).sum::<usize>(),
        coefficients.len() - 1
    );
    let tolerance = BigRational::new(1.into(), num_bigint::BigInt::one() << 110);
    for (root, multiplicity) in &roots {
        assert!(root.domain_conditions().is_empty(), "{root}");
        assert!(!has_head(root, "principal_power"), "{root}");
        let z = evaluate(root, precision);
        assert!(
            z.real().width() < tolerance && z.imaginary().width() < tolerance,
            "{root}"
        );
        let index = isolated
            .iter()
            .position(|b| b.overlaps(&z))
            .unwrap_or_else(|| panic!("no match for {root} in {coefficients:?}"));
        let certified = isolated.swap_remove(index);
        assert_eq!(z.is_real(), certified.is_real(), "{root}");
        assert_eq!(has_head(root, "I"), !certified.is_real(), "{root}");
        let mut derivative = polynomial.clone();
        for order in 0..=*multiplicity {
            let residual = derivative.coefficients().iter().rev().fold(
                ComplexBall::zero(precision),
                |v, c| {
                    v.mul(&z)
                        .add(&ComplexBall::from_real(RealBall::from_rational(
                            c, precision,
                        )))
                },
            );
            assert_eq!(
                residual.contains_zero(),
                order < *multiplicity,
                "{root}, order {order}"
            );
            derivative = derivative.derivative();
        }
    }
    assert!(isolated.is_empty());
    roots
}

// Evaluate real subexpressions through the production ball evaluator. Only
// the explicit imaginary unit and its surrounding arithmetic need lifting.
fn evaluate(expr: &Expr, precision: BinaryPrecision) -> ComplexBall {
    match expr.view() {
        ExprView::Function { function, args: [] } if function.name() == "I" => {
            ComplexBall::new(RealBall::zero(precision), RealBall::one(precision))
        }
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "principal_power" => {
            assert_eq!(exponent, &Expr::rational(1, 2).unwrap());
            evaluate(base, precision).sqrt()
        }
        ExprView::Add(terms) => terms.iter().fold(ComplexBall::zero(precision), |v, child| {
            v.add(&evaluate(child, precision))
        }),
        ExprView::Mul(factors) => factors
            .iter()
            .fold(ComplexBall::one(precision), |v, child| {
                v.mul(&evaluate(child, precision))
            }),
        _ => ComplexBall::from_real(
            enclose_expr(expr, precision).unwrap_or_else(|e| panic!("{expr}: {e}")),
        ),
    }
}
