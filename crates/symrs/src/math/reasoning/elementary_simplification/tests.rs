use num_rational::BigRational;

use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView};

use super::*;

fn sqrt(x: Expr) -> Expr {
    Expr::pow_rational(x, BigRational::new(1.into(), 2.into())).expect("valid symbolic root")
}
fn guarded(e: &Expr, name: &str, arg: &Expr) -> bool {
    e.domain_conditions().iter().any(|condition| {
        matches!(condition,
            DomainCondition::Predicate { name: predicate, args }
                if predicate.as_ref() == name && args.len() == 1 && args[0] == *arg)
    })
}

#[test]
fn elementary_constant_and_parity_rules_fire() {
    let x = Expr::symbol("x");
    assert_eq!(
        simplify_elementary(&Expr::apply("exp", [Expr::integer(0)])).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        simplify_elementary(&Expr::apply("log", [Expr::integer(1)])).unwrap(),
        Expr::integer(0)
    );
    for name in ["sin", "tan"] {
        assert_eq!(
            simplify_elementary(&Expr::apply(name, [Expr::integer(0)])).unwrap(),
            Expr::integer(0)
        );
    }
    assert_eq!(
        simplify_elementary(&Expr::apply("cos", [Expr::integer(0)])).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        simplify_elementary(&Expr::apply(
            "sin",
            [Expr::mul([Expr::integer(-1), x.clone()])]
        ))
        .unwrap(),
        Expr::mul([Expr::integer(-1), Expr::apply("sin", [x.clone()])])
    );
    assert_eq!(
        simplify_elementary(&Expr::apply(
            "cos",
            [Expr::mul([Expr::integer(-1), x.clone()])]
        ))
        .unwrap(),
        Expr::apply("cos", [x])
    );
}

#[test]
fn exp_log_and_power_rules_retain_guards() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let exp_log =
        simplify_elementary(&Expr::apply("exp", [Expr::apply("log", [x.clone()])])).unwrap();
    assert_eq!(exp_log.as_symbol().map(|s| s.name()), Some("x"));
    assert!(guarded(&exp_log, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
    assert_eq!(
        simplify_elementary(&Expr::apply("log", [Expr::apply("exp", [y.clone()])])).unwrap(),
        y
    );
    let power = Expr::pow_rational(x.clone(), BigRational::new(3.into(), 2.into())).unwrap();
    let logged = simplify_elementary(&Expr::apply("log", [power])).unwrap();
    assert!(guarded(&logged, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
    let mixed = Expr::mul([
        y.clone(),
        Expr::apply("exp", [x.clone()]),
        Expr::apply("exp", [y.clone()]),
    ]);
    let combined = simplify_elementary(&mixed).unwrap();
    assert!(
        matches!(combined.view(),ExprView::Mul(factors) if factors.iter().any(|e|e==&y) && factors.iter().any(|e|unary(e,"exp").is_some()))
    );
    let ratio = Expr::mul([
        Expr::apply("exp", [x.clone()]),
        Expr::pow(Expr::apply("exp", [y.clone()]), -1).unwrap(),
    ]);
    assert_eq!(
        simplify_elementary(&ratio).unwrap(),
        Expr::apply(
            "exp",
            [Expr::add([
                x.clone(),
                Expr::mul([Expr::integer(-1), y.clone()])
            ])]
        )
        .with_domain_condition(DomainCondition::NonZero(Expr::apply("exp", [y.clone()])))
    );
    let product = Expr::apply("log", [Expr::mul([x.clone(), y.clone()])]);
    let product_result = simplify_elementary(&product).unwrap();
    assert!(
        matches!(product_result.view(), ExprView::Add(terms) if terms.iter().any(|t|unary(t,"log")==Some(x.clone())) && terms.iter().any(|t|unary(t,"log")==Some(y.clone())))
    );
    assert!(guarded(&product_result, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
    assert!(guarded(&product_result, REAL_POSITIVE_DOMAIN_PREDICATE, &y));
    let positive_x = x.clone().with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [x.clone()],
    ));
    let positive_y = y.clone().with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [y.clone()],
    ));
    let proven =
        simplify_elementary(&Expr::apply("log", [Expr::mul([positive_x, positive_y])])).unwrap();
    assert!(matches!(proven.view(), ExprView::Add(_)));
    let symbolic = Expr::mul([
        Expr::apply("Power", [x.clone(), y.clone()]),
        Expr::apply("Power", [x.clone(), Expr::symbol("z")]),
    ]);
    assert_eq!(simplify_elementary(&symbolic).unwrap(), symbolic);
    assert_eq!(
        simplify_elementary(&Expr::pow(Expr::pow(x.clone(), 2).unwrap(), 3).unwrap()).unwrap(),
        Expr::pow(x, 6).unwrap()
    );
}

#[test]
fn hyperbolic_parity_and_pythagorean_rules_fire() {
    let x = Expr::symbol("x");
    let negative = Expr::mul([Expr::integer(-1), x.clone()]);
    assert_eq!(
        simplify_elementary(&Expr::apply("sinh", [negative.clone()])).unwrap(),
        Expr::mul([Expr::integer(-1), Expr::apply("sinh", [x.clone()])])
    );
    assert_eq!(
        simplify_elementary(&Expr::apply("tanh", [negative.clone()])).unwrap(),
        Expr::mul([Expr::integer(-1), Expr::apply("tanh", [x.clone()])])
    );
    assert_eq!(
        simplify_elementary(&Expr::apply("cosh", [negative])).unwrap(),
        Expr::apply("cosh", [x.clone()])
    );
    let identity = Expr::add([
        Expr::pow(Expr::apply("cosh", [x.clone()]), 2).unwrap(),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(Expr::apply("sinh", [x.clone()]), 2).unwrap(),
        ]),
        Expr::integer(-1),
    ]);
    assert_eq!(simplify_elementary(&identity).unwrap(), Expr::integer(0));
}

#[test]
fn trigonometric_secant_identities_reduce_exactly() {
    let x = Expr::symbol("x");
    for (numerator, denominator) in [("tan", "sec"), ("cot", "csc")] {
        let identity = Expr::add([
            Expr::integer(1),
            Expr::pow(Expr::apply(numerator, [x.clone()]), 2).unwrap(),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(Expr::apply(denominator, [x.clone()]), 2).unwrap(),
            ]),
        ]);
        assert_eq!(simplify_elementary(&identity).unwrap(), Expr::integer(0));
    }
}

#[test]
fn angle_and_double_angle_expansions_are_exact() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let angle = Expr::apply("sin", [Expr::add([x.clone(), y.clone()])]);
    let expected = Expr::add([
        Expr::mul([
            Expr::apply("sin", [x.clone()]),
            Expr::apply("cos", [y.clone()]),
        ]),
        Expr::mul([
            Expr::apply("cos", [x.clone()]),
            Expr::apply("sin", [y.clone()]),
        ]),
    ]);
    assert_eq!(simplify_elementary(&angle).unwrap(), expected);
    let double = Expr::apply("cos", [Expr::mul([Expr::integer(2), x.clone()])]);
    assert_eq!(
        simplify_elementary(&double).unwrap(),
        Expr::add([
            Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap(),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap()
            ]),
        ])
    );
    let tangent =
        simplify_elementary(&Expr::apply("tan", [Expr::add([x.clone(), y.clone()])])).unwrap();
    assert!(
        tangent
            .domain_conditions()
            .iter()
            .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
    );
    let hyperbolic_tangent =
        simplify_elementary(&Expr::apply("tanh", [Expr::add([x.clone(), y.clone()])])).unwrap();
    assert!(matches!(hyperbolic_tangent.view(), ExprView::Mul(_)));
}

#[test]
fn product_to_sum_is_one_exact_guard_preserving_pass() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let guarded_x =
        Expr::apply("sin", [x.clone()]).with_domain_condition(DomainCondition::NonZero(x.clone()));
    let product = Expr::mul([guarded_x, Expr::apply("cos", [y.clone()])]);
    let reduced = reduce_trigonometric_products(&product).unwrap();
    assert!(
        reduced
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    assert!(matches!(
        reduced.view(),
        ExprView::Mul(factors)
            if factors.iter().any(|factor| matches!(factor.view(), ExprView::Add(_)))
    ));
    let half = Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
    assert_eq!(
        reduced,
        Expr::mul([
            half.clone(),
            Expr::add([
                Expr::apply("sin", [Expr::add([x.clone(), y.clone()])]),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::apply(
                        "sin",
                        [Expr::add([
                            y.clone(),
                            Expr::mul([Expr::integer(-1), x.clone()])
                        ])],
                    ),
                ]),
            ]),
        ])
        .with_domain_condition(DomainCondition::NonZero(x.clone()))
    );
    let sin_square = Expr::mul([
        Expr::apply("sin", [y.clone()]),
        Expr::apply("sin", [y.clone()]),
    ]);
    assert_eq!(
        reduce_trigonometric_products(&sin_square).unwrap(),
        Expr::mul([
            half,
            Expr::add([
                Expr::integer(1),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::apply("cos", [Expr::mul([Expr::integer(2), y.clone()])]),
                ]),
            ]),
        ])
    );
}

#[test]
fn pythagorean_pair_only_reduces_its_terms() {
    let x = Expr::symbol("x");
    let s = Expr::apply("sin", [x.clone()]);
    let c = Expr::apply("cos", [x]);
    let pair = Expr::add([
        Expr::pow(s.clone(), 2).unwrap(),
        Expr::pow(c.clone(), 2).unwrap(),
    ]);
    assert_eq!(simplify_elementary(&pair).unwrap(), Expr::integer(1));
    let with_five = Expr::add([
        Expr::pow(s, 2).unwrap(),
        Expr::pow(c, 2).unwrap(),
        Expr::integer(5),
    ]);
    assert_eq!(simplify_elementary(&with_five).unwrap(), Expr::integer(6));
}

#[test]
fn radical_square_requires_and_retains_constructor_domain_conditions() {
    let x = Expr::symbol("x");
    let squared = Expr::pow(sqrt(x.clone()), 2).unwrap();
    let simplified = simplify_elementary(&squared).unwrap();
    assert!(guarded(
        &simplified,
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        &x
    ));
    assert!(
        simplified
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                [
                    x.clone(),
                    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
                ]
            ))
    );
    assert_eq!(
        simplified.domain_conditions(),
        squared.domain_conditions(),
        "the square-root rewrite must retain the complete source domain"
    );
    assert!(!matches!(simplified.view(),ExprView::Function{function,..} if function.name()=="abs"));
    let root_square = Expr::pow_rational(
        Expr::pow(x.clone(), 2).unwrap(),
        BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    assert!(
        !matches!(simplify_elementary(&root_square).unwrap().view(),ExprView::Function{function,..} if function.name()=="abs")
    );
}

#[test]
fn radical_square_is_refused_if_either_constructor_condition_is_missing() {
    let x = Expr::symbol("x");
    let root = sqrt(x.clone());
    let squared = Expr::pow(root.clone(), 2).unwrap();
    let ExprView::Pow { base, exponent } = squared.view() else {
        panic!("square-root power has a power head");
    };
    let required = [
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [x.clone()]),
        DomainCondition::predicate(
            REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [
                x.clone(),
                Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())),
            ],
        ),
    ];

    assert_eq!(
        square_root_square_candidate(base, exponent, squared.domain_conditions()),
        Some(x)
    );
    for missing in &required {
        let conditions = squared
            .domain_conditions()
            .iter()
            .filter(|condition| *condition != missing)
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            square_root_square_candidate(base, exponent, &conditions),
            None
        );
    }
}

#[test]
fn equivalence_decisions_are_exact_and_deterministic() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let p = Expr::add([
        Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap(),
        Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap(),
        Expr::integer(-1),
    ]);
    assert_eq!(
        decide_equivalence(&p, &Expr::integer(0)),
        EquivalenceOutcome::Equivalent
    );
    let ex = Expr::mul([
        Expr::apply("exp", [x.clone()]),
        Expr::apply("exp", [y.clone()]),
    ]);
    let ey = Expr::apply("exp", [Expr::add([x.clone(), y.clone()])]);
    assert_eq!(decide_equivalence(&ex, &ey), EquivalenceOutcome::Equivalent);
    let numerator = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let quotient = Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]);
    assert_eq!(
        decide_equivalence(&quotient, &Expr::add([x.clone(), Expr::integer(1)])),
        EquivalenceOutcome::Equivalent
    );
    assert_eq!(
        decide_equivalence(&x, &Expr::add([x.clone(), Expr::integer(1)])),
        EquivalenceOutcome::NotEquivalent
    );
    assert_eq!(
        decide_equivalence(
            &Expr::apply("sin", [x.clone()]),
            &Expr::apply("cos", [x.clone()])
        ),
        EquivalenceOutcome::Unknown
    );
    assert_eq!(
        decide_equivalence(
            &Expr::apply("sin", [x.clone()]),
            &Expr::apply("cos", [x.clone()])
        ),
        decide_equivalence(&Expr::apply("sin", [x.clone()]), &Expr::apply("cos", [x]))
    );
    assert!(is_zero_expression(&Expr::add([
        y.clone(),
        Expr::mul([Expr::integer(-1), y])
    ])));
}

#[test]
fn resource_limit_is_typed_and_unsupported_is_unknown() {
    let mut deep = Expr::symbol("x");
    for _ in 0..300 {
        deep = Expr::apply("f", [deep]);
    }
    assert!(matches!(
        simplify_elementary(&deep),
        Err(ElementarySimplifyError::ResourceLimit { .. })
    ));
    assert_eq!(
        decide_equivalence(
            &Expr::apply("opaque", [Expr::symbol("x")]),
            &Expr::symbol("x")
        ),
        EquivalenceOutcome::Unknown
    );
    assert_eq!(
        decide_equivalence(&Expr::integer(1), &Expr::integer(2)),
        EquivalenceOutcome::NotEquivalent
    );
}

#[test]
fn rational_normalization_does_not_admit_a_new_tangent_pole() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let source = Expr::apply("tan", [Expr::add([x, y])]);

    assert!(simplify_rational_then_elementary(&source).is_err());
}
