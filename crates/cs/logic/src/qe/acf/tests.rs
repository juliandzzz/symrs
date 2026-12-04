use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::polynomial::{Monomial, Polynomial};
use symrs_core::{Expr, Symbol};

use super::AcfFormula::*;
use super::{AcfFormula, decide, eliminate_quantifiers};
use crate::{LogicError, LogicLimits};

#[test]
fn projects_the_constructible_image_not_its_closure() {
    let f = AcfFormula::exists("x", eq(product([sym("a"), sym("x")]) - sym("b")));
    for a in -1..=1 {
        for b in -1..=1 {
            assert_fiber(&f, &[("a", a), ("b", b)], a != 0 || b == 0);
        }
    }
}

#[test]
fn specializes_leading_coefficients_of_equations_and_remainders() {
    let x = sym("x");
    let p = power(x.clone(), 2) - sym("a");
    let q = sum([
        power(x.clone(), 2),
        product([sym("b"), x.clone()]),
        sym("c"),
    ]);
    let f = AcfFormula::exists("x", And(vec![eq(p), eq(q)]));
    for a in -1i64..=2 {
        for b in -1i64..=1 {
            for c in -2i64..=1 {
                let expected = if b == 0 {
                    a + c == 0
                } else {
                    (a + c).pow(2) == a * b.pow(2)
                };
                assert_fiber(&f, &[("a", a), ("b", b), ("c", c)], expected);
            }
        }
    }

    let f = AcfFormula::exists(
        "x",
        And(vec![
            eq(sum([
                product([sym("a"), power(x.clone(), 2)]),
                x.clone(),
                sym("b"),
            ])),
            eq(sum([product([sym("a"), x]), int(1)])),
        ]),
    );
    for a in -1..=1 {
        for b in -1..=1 {
            assert_fiber(&f, &[("a", a), ("b", b)], a != 0 && b == 0);
        }
    }
}

#[test]
fn intersects_all_equations_instead_of_checking_pairs_only() {
    let x = sym("x");
    let a = x.clone() - int(1);
    let b = x.clone() - int(2);
    let pairs = [
        eq(product([x.clone(), a.clone()])),
        eq(product([x.clone(), b.clone()])),
        eq(product([a.clone(), b])),
    ];
    for i in 0..pairs.len() {
        assert!(holds(AcfFormula::exists(
            "x",
            And(vec![pairs[i].clone(), pairs[(i + 1) % pairs.len()].clone()])
        )));
    }
    assert!(!holds(AcfFormula::exists("x", And(pairs.to_vec()))));
    assert!(holds(AcfFormula::exists(
        "x",
        And(vec![pairs[0].clone(), pairs[1].clone(), ne(a)])
    )));
}

#[test]
fn inequations_exclude_roots_regardless_of_multiplicity() {
    let x = sym("x");
    let minus = x.clone() - int(1);
    let plus = x.clone() + int(1);
    let repeated = eq(power(minus.clone(), 3));
    assert!(!holds(AcfFormula::exists(
        "x",
        And(vec![repeated, ne(minus.clone())])
    )));
    let p = eq(product([power(minus.clone(), 3), power(plus.clone(), 2)]));
    assert!(holds(AcfFormula::exists(
        "x",
        And(vec![p.clone(), ne(minus.clone())])
    )));
    assert!(!holds(AcfFormula::exists(
        "x",
        And(vec![p, ne(minus), ne(plus)])
    )));

    let f = AcfFormula::exists(
        "x",
        And(vec![eq(power(x.clone(), 2) - sym("a")), ne(x - sym("b"))]),
    );
    for a in -1..=1 {
        for b in -1..=1 {
            assert_fiber(&f, &[("a", a), ("b", b)], a != 0 || b != 0);
        }
    }
}

#[test]
fn modular_saturation_agrees_with_the_explicit_rabinowitsch_lift() {
    let x = sym("x");
    let a = sym("a");
    let equation = eq(product([power(x.clone() - a.clone(), 2), x.clone() + a]));
    let h = x - sym("b");
    let direct = AcfFormula::exists("x", And(vec![equation.clone(), ne(h.clone())]));
    // Eliminate x first, so that the lift is not immediately rewritten as H != 0.
    let lifted = AcfFormula::exists(
        "t",
        AcfFormula::exists(
            "x",
            And(vec![equation, eq(product([sym("t"), h]) - int(1))]),
        ),
    );
    let limits = LogicLimits::default();
    let direct = eliminate_quantifiers(&direct, &limits).unwrap();
    let lifted = eliminate_quantifiers(&lifted, &limits).unwrap();
    for a in -2..=2 {
        for b in -2..=2 {
            let values =
                HashMap::from([(Symbol::new("a"), a.into()), (Symbol::new("b"), b.into())]);
            let expected = a != b || -a != b;
            assert_eq!(evaluate(&direct, &values), expected, "direct: a={a}, b={b}");
            assert_eq!(evaluate(&lifted, &values), expected, "lifted: a={a}, b={b}");
        }
    }
}

#[test]
fn tests_inequations_on_fibers_where_all_equations_vanish() {
    let x = sym("x");
    let f = AcfFormula::exists(
        "x",
        And(vec![
            eq(product([sym("c"), x.clone()])),
            ne(sum([product([sym("a"), x.clone()]), sym("b")])),
            ne(x),
        ]),
    );
    for a in -1..=1 {
        for b in -1..=1 {
            for c in -1..=1 {
                assert_fiber(
                    &f,
                    &[("a", a), ("b", b), ("c", c)],
                    c == 0 && (a != 0 || b != 0),
                );
            }
        }
    }
}

#[test]
fn handles_alternation_boolean_duality_and_lexical_shadowing() {
    let x = sym("x");
    let y = sym("y");
    assert!(holds(AcfFormula::forall(
        "x",
        AcfFormula::exists("y", eq(power(y.clone(), 2) - x.clone()))
    )));
    assert!(holds(AcfFormula::exists(
        "x",
        eq(power(x.clone(), 2) + int(1))
    )));
    assert!(!holds(AcfFormula::exists(
        "y",
        AcfFormula::forall("x", eq(power(y.clone(), 2) - x.clone()))
    )));
    let inverse = AcfFormula::exists("y", eq(product([x.clone(), y]) - int(1)));
    assert!(holds(AcfFormula::forall(
        "x",
        And(vec![
            AcfFormula::exists("x", eq(x.clone())),
            Implies(Box::new(ne(x.clone())), Box::new(inverse)),
            Not(Box::new(AcfFormula::forall("x", ne(x.clone())))),
        ])
    )));
    assert!(holds(AcfFormula::exists(
        "x",
        And(vec![
            Or(vec![eq(x.clone()), eq(x.clone() - int(1))]),
            Or(vec![ne(x.clone()), eq(x - int(1))]),
        ])
    )));
    assert!(holds(Not(Box::new(Or(vec![])))));
    assert!(holds(And(vec![])));
}

#[test]
fn exact_rational_coefficients_survive_projection() {
    let half = Polynomial {
        variables: vec![],
        terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::new(1.into(), 2.into()))]),
    };
    let x = polynomial(sym("x"));
    let ax = polynomial(product([sym("a"), sym("x")]));
    let f = AcfFormula::exists("x", And(vec![Eq(ax - &half), Ne(x - &half)]));
    for a in -2..=2 {
        assert_fiber(&f, &[("a", a)], a != 0 && a != 1);
    }
}

#[test]
fn sparse_degree_does_not_force_dense_allocation_or_overflow() {
    let x = sym("x");
    let f = AcfFormula::exists("x", And(vec![eq(power(x.clone(), u32::MAX)), ne(x)]));
    assert!(!holds(f));
}

#[test]
fn rejects_open_sentences_and_malformed_polynomials_before_short_circuiting() {
    let limits = LogicLimits::default();
    let x = sym("x");
    let open = Or(vec![True, AcfFormula::exists("x", eq(x.clone())), ne(x)]);
    assert!(matches!(
        decide(&open, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    assert_eq!(eliminate_quantifiers(&open, &limits), Ok(True));

    let column_mismatch = Polynomial {
        variables: vec![Symbol::new("x")],
        terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::one())]),
    };
    let bad_coefficient = Polynomial {
        variables: vec![],
        terms: BTreeMap::from([(
            Monomial(Box::new([])),
            BigRational::new_raw(1.into(), 0.into()),
        )]),
    };
    for malformed in [column_mismatch, bad_coefficient] {
        let hidden = Or(vec![True, AcfFormula::exists("x", Eq(malformed))]);
        assert!(matches!(
            decide(&hidden, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            eliminate_quantifiers(&hidden, &limits),
            Err(LogicError::InvalidInput(_))
        ));
    }
    // The ambient-ring tag alone does not make a symbol free.
    assert!(holds(Eq(&polynomial(sym("x")) - &polynomial(sym("x")))));
}

#[test]
fn rejects_bounded_work_before_uncontrolled_dnf_expansion() {
    let x = sym("x");
    let choices: Vec<_> = (0..4)
        .map(|k| Or(vec![eq(x.clone() - int(k)), eq(x.clone() + int(k))]))
        .collect();
    let f = AcfFormula::exists("x", And(choices));
    let limits = LogicLimits {
        max_nodes: 40,
        ..LogicLimits::default()
    };
    assert!(matches!(
        decide(&f, &limits),
        Err(LogicError::LimitExceeded("structure size"))
    ));
    let limits = LogicLimits {
        max_steps: 0,
        ..LogicLimits::default()
    };
    assert!(matches!(
        decide(&f, &limits),
        Err(LogicError::LimitExceeded("work steps"))
    ));
    let limits = LogicLimits {
        max_depth: 1,
        ..LogicLimits::default()
    };
    assert!(matches!(
        decide(&f, &limits),
        Err(LogicError::LimitExceeded("depth"))
    ));
}

fn holds(formula: AcfFormula) -> bool {
    decide(&formula, &LogicLimits::default()).unwrap()
}

fn assert_fiber(formula: &AcfFormula, assignments: &[(&str, i64)], expected: bool) {
    let assignments = assignments
        .iter()
        .map(|(name, value)| (Symbol::new(name), BigInt::from(*value)))
        .collect();
    let projected = eliminate_quantifiers(formula, &LogicLimits::default()).unwrap();
    assert_eq!(
        evaluate(&projected, &assignments),
        expected,
        "specialization: {assignments:?}; projection: {projected:?}"
    );
}

fn evaluate(formula: &AcfFormula, assignments: &HashMap<Symbol, BigInt>) -> bool {
    match formula {
        True => true,
        False => false,
        Eq(polynomial) => polynomial.evaluate(assignments).unwrap().is_zero(),
        Ne(polynomial) => !polynomial.evaluate(assignments).unwrap().is_zero(),
        Not(child) => !evaluate(child, assignments),
        And(children) => children.iter().all(|child| evaluate(child, assignments)),
        Or(children) => children.iter().any(|child| evaluate(child, assignments)),
        Implies(left, right) => !evaluate(left, assignments) || evaluate(right, assignments),
        Exists(..) | ForAll(..) => panic!("a projection must be quantifier-free"),
    }
}

fn eq(expression: Expr) -> AcfFormula {
    Eq(polynomial(expression))
}
fn ne(expression: Expr) -> AcfFormula {
    Ne(polynomial(expression))
}
fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).unwrap()
}
fn sym(name: &str) -> Expr {
    Expr::symbol(name)
}
fn int(value: i64) -> Expr {
    Expr::integer(value)
}
fn power(base: Expr, exponent: u32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}
fn sum<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::add(terms)
}
fn product<const N: usize>(factors: [Expr; N]) -> Expr {
    Expr::mul(factors)
}
