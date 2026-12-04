use super::*;
use std::collections::BTreeMap;

use PresburgerFormula as F;

#[test]
fn symbolic_equality_projects_to_divisibility_even_with_huge_coefficients() {
    let scale = (BigInt::one() << 190usize) + BigInt::from(19);
    let body = F::eq(
        &LinearTerm::new(0, [("x", -&scale), ("y", BigInt::one())]),
        &LinearTerm::constant(0),
    );
    let quantified = F::exists("x", body);
    let projected = eliminate_quantifiers(&quantified, &LogicLimits::default()).unwrap();
    for y in [BigInt::zero(), -&scale, &scale * 2, &scale + 1, -&scale + 1] {
        assert_eq!(
            quantifier_free(&projected, &[("y", y.clone())]),
            (&y % &scale).is_zero()
        );
    }
}

#[test]
fn lcm_combines_opposite_coefficients_and_non_coprime_divisibilities() {
    let matrix = F::And(vec![
        F::le(
            &LinearTerm::new(-29, [("x", 6), ("y", 1)]),
            &LinearTerm::constant(0),
        ),
        F::le(
            &LinearTerm::new(24, [("x", -8), ("y", 1)]),
            &LinearTerm::constant(0),
        ),
        F::divides(4, LinearTerm::new(0, [("x", 3), ("y", 1)])),
        F::divides(-6, LinearTerm::new(0, [("x", -5), ("y", 1)])),
    ]);
    let projected =
        eliminate_quantifiers(&F::exists("x", matrix), &LogicLimits::default()).unwrap();
    // For these y the two inequalities imply -5 <= x <= 8.
    for y in -20..=20 {
        let expected = (-5..=8).any(|x| {
            6 * x + y <= 29 && -8 * x + y <= -24 && (3 * x + y) % 4 == 0 && (-5 * x + y) % 6 == 0
        });
        assert_eq!(
            quantifier_free(&projected, &[("y", y.into())]),
            expected,
            "y = {y}"
        );
    }
}

#[test]
fn lower_witness_search_uses_offsets_and_disequality_boundaries() {
    let x = LinearTerm::variable("x");
    let four = LinearTerm::constant(4);
    let eight = LinearTerm::constant(8);
    let body = F::And(vec![
        F::le(&four, &x),
        F::lt(&x, &eight),
        F::Not(Box::new(F::eq(&four, &x))),
        F::divides(4, LinearTerm::new(-3, [("x", 1)])),
    ]);
    let sentence = F::exists("x", body);
    assert_eq!(
        existential_witness(&sentence, &LogicLimits::default()).unwrap(),
        Some(7.into())
    );

    let sentence = F::exists(
        "x",
        F::And(vec![
            F::le(&four, &x),
            F::le(&x, &LinearTerm::constant(5)),
            F::Not(Box::new(F::eq(&x, &four))),
        ]),
    );
    assert_eq!(
        existential_witness(&sentence, &LogicLimits::default()).unwrap(),
        Some(5.into())
    );
}

#[test]
fn minus_infinity_witness_is_a_concrete_large_negative_integer() {
    let ceiling = -(BigInt::one() << 256usize);
    let body = F::And(vec![
        F::lt(
            &LinearTerm::variable("x"),
            &LinearTerm::constant(ceiling.clone()),
        ),
        F::divides(7, LinearTerm::new(1, [("x", 3)])),
        F::Not(Box::new(F::divides(5, LinearTerm::new(2, [("x", -2)])))),
    ]);
    let sentence = F::exists("x", body.clone());
    let witness = existential_witness(&sentence, &LogicLimits::default())
        .unwrap()
        .unwrap();
    assert!(witness < ceiling);
    assert!(quantifier_free(&body, &[("x", witness)]));
    assert!(decide(&sentence, &LogicLimits::default()).unwrap());
}

#[test]
fn huge_mandatory_congruences_use_a_crt_stride_in_both_cooper_branches() {
    let modulus = BigInt::one() << 190usize;
    let large: BigInt = &modulus * 3;
    let target: BigInt = BigInt::one() << 350usize;
    let x = LinearTerm::variable("x");
    let x_plus_one = LinearTerm::new(1, [("x", 1)]);
    let congruences = F::And(vec![
        F::divides(modulus, x_plus_one.clone()),
        F::divides(large.clone(), x_plus_one),
    ]);
    let limits = LogicLimits {
        max_steps: 1_000,
        ..LogicLimits::default()
    };
    let lower = F::And(vec![
        congruences.clone(),
        F::le(&LinearTerm::constant(target.clone()), &x),
    ]);
    let witness = existential_witness(&F::exists("x", lower.clone()), &limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        witness,
        (&target + BigInt::one()).div_ceil(&large) * &large - BigInt::one()
    );
    assert!(quantifier_free(&lower, &[("x", witness)]));
    let upper = F::And(vec![
        congruences.clone(),
        F::lt(&x, &LinearTerm::constant(-&target)),
    ]);
    let witness = existential_witness(&F::exists("x", upper.clone()), &limits)
        .unwrap()
        .unwrap();
    assert!(quantifier_free(&upper, &[("x", witness)]));
    let incompatible = F::exists("x", F::And(vec![congruences, F::divides(2, x)]));
    assert_eq!(existential_witness(&incompatible, &limits).unwrap(), None);
}

#[test]
fn witness_recovers_original_variable_after_coefficient_scaling() {
    let target: BigInt = BigInt::one() << 200usize;
    let body = F::And(vec![
        F::le(
            &LinearTerm::constant(target.clone()),
            &LinearTerm::variable("x"),
        ),
        F::divides(5, LinearTerm::new(-3 * &target - 3, [("x", 3)])),
    ]);
    let sentence = F::exists("x", body.clone());
    let witness = existential_witness(&sentence, &LogicLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(witness, &target + 1);
    assert!(quantifier_free(&body, &[("x", witness)]));
}

#[test]
fn quantifier_alternation_and_shadowing_do_not_capture_sibling_variables() {
    let x = LinearTerm::variable("x");
    let y = LinearTerm::variable("y");
    let inner = F::exists("x", F::eq(&x, &y));
    let parity = F::exists(
        "y",
        F::And(vec![inner, F::eq(&LinearTerm::new(0, [("y", 2)]), &x)]),
    );
    let odd = F::Not(Box::new(F::divides(2, x.clone())));
    let equivalent_to_even = F::forall(
        "x",
        F::And(vec![
            F::Implies(
                Box::new(parity.clone()),
                Box::new(F::Not(Box::new(odd.clone()))),
            ),
            F::Implies(Box::new(odd), Box::new(F::Not(Box::new(parity.clone())))),
        ]),
    );
    assert!(decide(&equivalent_to_even, &LogicLimits::default()).unwrap());
    assert!(!decide(&F::forall("x", parity.clone()), &LogicLimits::default()).unwrap());
    let inhabited = F::exists(
        "x",
        F::forall("y", F::Implies(Box::new(F::eq(&x, &y)), Box::new(parity))),
    );
    let witness = existential_witness(&inhabited, &LogicLimits::default())
        .unwrap()
        .unwrap();
    assert!((witness % BigInt::from(2)).is_zero());
}

#[test]
fn leading_existential_block_witnesses_jointly_satisfy_the_original_atoms() {
    let cutoff = -(BigInt::one() << 180usize);
    let body = F::And(vec![
        F::lt(&LinearTerm::variable("x"), &LinearTerm::constant(cutoff)),
        F::eq(
            &LinearTerm::new(0, [("x", 3), ("y", 1)]),
            &LinearTerm::constant(2),
        ),
        F::divides(5, LinearTerm::new(1, [("y", 2), ("z", 1)])),
        F::le(&LinearTerm::constant(0), &LinearTerm::variable("z")),
    ]);
    let sentence = F::exists("x", F::exists("y", F::exists("z", body.clone())));
    let limits = LogicLimits::default();
    let values = existential_witnesses(&sentence, &limits).unwrap().unwrap();
    let assignment: Vec<_> = values
        .iter()
        .map(|(variable, value)| (variable.name(), value.clone()))
        .collect();
    assert_eq!(
        assignment.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        ["x", "y", "z"]
    );
    assert!(quantifier_free(&body, &assignment));
    assert_eq!(
        existential_witness(&sentence, &limits).unwrap(),
        Some(assignment[0].1.clone())
    );
}

#[test]
fn block_witness_preserves_shadowed_binders_and_restricts_substitution_to_free_variables() {
    let x = LinearTerm::variable("x");
    let y = LinearTerm::variable("y");
    let three = LinearTerm::constant(3);
    let body = F::And(vec![
        F::eq(&x, &three),
        F::eq(&y, &x),
        F::forall(
            "x",
            F::Implies(
                Box::new(F::eq(&x, &LinearTerm::constant(4))),
                Box::new(F::lt(&y, &x)),
            ),
        ),
    ]);
    let sentence = F::exists("x", F::exists("x", F::exists("y", body)));
    let limits = LogicLimits::default();
    assert_eq!(
        existential_witnesses(&sentence, &limits).unwrap(),
        Some(vec![
            ("x".into(), 0.into()),
            ("x".into(), 3.into()),
            ("y".into(), 3.into())
        ])
    );
    assert_eq!(
        existential_witnesses(&F::exists("x", F::exists("y", F::False)), &limits).unwrap(),
        None
    );
}

#[test]
fn constant_atoms_vacuous_variables_and_integer_rounding_simplify() {
    let impossible = F::exists(
        "x",
        F::eq(&LinearTerm::new(1, [("x", 2)]), &LinearTerm::constant(0)),
    );
    assert_eq!(
        existential_witness(&impossible, &LogicLimits::default()).unwrap(),
        None
    );
    let zero_divisor = F::exists("x", F::divides(0, LinearTerm::new(1, [("x", -1)])));
    assert_eq!(
        existential_witness(&zero_divisor, &LogicLimits::default()).unwrap(),
        Some(1.into())
    );
    let vacuous = F::exists(
        "x",
        F::divides(-2, LinearTerm::new(2, [("x", 33), ("x", -33)])),
    );
    assert_eq!(
        existential_witness(&vacuous, &LogicLimits::default()).unwrap(),
        Some(0.into())
    );
    let strict = F::exists(
        "x",
        F::And(vec![
            F::lt(&LinearTerm::new(1, [("x", 2)]), &LinearTerm::constant(0)),
            F::le(&LinearTerm::constant(0), &LinearTerm::variable("x")),
        ]),
    );
    assert!(!decide(&strict, &LogicLimits::default()).unwrap());
    assert!(decide(&F::forall("x", F::And(vec![])), &LogicLimits::default()).unwrap());
    assert!(!decide(&F::exists("x", F::Or(vec![])), &LogicLimits::default()).unwrap());
}

#[test]
fn bounded_generated_matrices_match_exhaustive_integer_semantics() {
    let x = LinearTerm::variable("x");
    for n in 0..36 {
        let a = n % 6 - 3;
        let b = n / 6 - 2;
        let p = LinearTerm::new(a + b, [("x", a), ("y", -b)]);
        let q = LinearTerm::new(b - a, [("x", b), ("y", a)]);
        let r = LinearTerm::new(n % 5 - 2, [("x", 2 - a), ("y", b - 2)]);
        let cmp = F::lt(&p, &q);
        let eq = F::eq(&q, &r);
        let div = F::divides(2 + n % 3, r);
        let logical = match n % 4 {
            0 => F::Implies(Box::new(cmp), Box::new(F::Or(vec![eq, div]))),
            1 => F::Not(Box::new(F::Or(vec![cmp, eq, div]))),
            2 => F::Or(vec![eq, F::And(vec![cmp, div])]),
            _ => F::And(vec![cmp, F::Not(Box::new(F::And(vec![eq, div])))]),
        };
        let body = F::And(vec![
            F::le(&LinearTerm::constant(-5), &x),
            F::le(&x, &LinearTerm::constant(5)),
            logical,
        ]);
        let sentence = F::exists("x", body.clone());
        let projected = eliminate_quantifiers(&sentence, &LogicLimits::default()).unwrap();
        for y in -6..=6 {
            let expected =
                (-5..=5).any(|x| quantifier_free(&body, &[("x", x.into()), ("y", y.into())]));
            assert_eq!(
                quantifier_free(&projected, &[("y", y.into())]),
                expected,
                "case {n}, y = {y}"
            );
        }
    }
}

#[test]
fn refuses_open_decision_and_distinguishes_limits_from_unsatisfiability() {
    let x = LinearTerm::variable("x");
    let p = F::le(&x, &LinearTerm::variable("y"));
    let open = F::exists("x", p);
    assert!(matches!(
        decide(&open, &LogicLimits::default()),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        existential_witness(&open, &LogicLimits::default()),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        existential_witness(&F::True, &LogicLimits::default()),
        Err(LogicError::InvalidInput(_))
    ));

    let huge = BigInt::one() << 200usize;
    let periodic = F::exists(
        "x",
        F::And(vec![
            F::le(&LinearTerm::constant(0), &x),
            F::divides(huge, LinearTerm::new(0, [("x", 1), ("y", -1)])),
        ]),
    );
    let limited = LogicLimits {
        max_steps: 300,
        ..LogicLimits::default()
    };
    assert!(matches!(
        eliminate_quantifiers(&periodic, &limited),
        Err(LogicError::LimitExceeded("work steps"))
    ));
    let limited = LogicLimits {
        max_nodes: 1,
        ..LogicLimits::default()
    };
    assert!(matches!(
        eliminate_quantifiers(&open, &limited),
        Err(LogicError::LimitExceeded("structure size"))
    ));
    let limited = LogicLimits {
        max_depth: 1,
        ..LogicLimits::default()
    };
    assert!(matches!(
        eliminate_quantifiers(&open, &limited),
        Err(LogicError::LimitExceeded("depth"))
    ));
}

fn quantifier_free(formula: &F, assignment: &[(&str, BigInt)]) -> bool {
    let assignment: BTreeMap<_, _> = assignment.iter().map(|(name, n)| (*name, n)).collect();
    fn eval(formula: &F, assignment: &BTreeMap<&str, &BigInt>) -> bool {
        let value = |term: &LinearTerm| {
            term.coefficients()
                .fold(term.constant_part().clone(), |v, (var, a)| {
                    v + a * assignment[var.name()]
                })
        };
        match formula {
            F::True => true,
            F::False => false,
            F::Atom(PresburgerAtom::Le(term)) => value(term) <= BigInt::zero(),
            F::Atom(PresburgerAtom::Eq(term)) => value(term).is_zero(),
            F::Atom(PresburgerAtom::Lt(term)) => value(term) < BigInt::zero(),
            F::Atom(PresburgerAtom::Divides(d, term)) => {
                if d.is_zero() {
                    value(term).is_zero()
                } else {
                    (value(term) % d).is_zero()
                }
            }
            F::Not(child) => !eval(child, assignment),
            F::And(children) => children.iter().all(|c| eval(c, assignment)),
            F::Or(children) => children.iter().any(|c| eval(c, assignment)),
            F::Implies(p, q) => !eval(p, assignment) || eval(q, assignment),
            F::Exists(..) | F::ForAll(..) => panic!("expected a quantifier-free formula"),
        }
    }
    eval(formula, &assignment)
}
