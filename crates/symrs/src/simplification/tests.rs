use num_bigint::BigInt;
use num_rational::BigRational;

use crate::math::{
    FactorizationLimits, FactorizationOutcome, PolynomialFactorization,
    factor_univariate_polynomial_with_limits, integrate_rational, solve_polynomial_system,
};
use crate::transform::{
    CheckedEvidence, TransformCandidate, TransformError, check_transform_candidate,
    check_transform_candidate_with_limits, compose_checked_transformations,
    profile_transform_candidate,
};
use crate::{
    Assumptions, DomainCondition, Expr, ExprView, Polynomial, Predicate, RationalFunction, Symbol,
};

use super::{
    SimplificationError, SimplifyGoal, SimplifyLimits, SimplifyResource, SimplifyUnsupported,
    estimate_polynomial, factor_rational_value, factorization_to_expr, map_rational_function_error,
    polynomial_value, polynomial_value_without_conditions, preserve_conditions, simplify,
    simplify_full,
};

fn verify_goal_form(
    goal: SimplifyGoal,
    source: &Expr,
    target: &Expr,
    factorization: Option<&PolynomialFactorization>,
    limits: SimplifyLimits,
) -> Result<(), SimplificationError> {
    let valid = match goal {
        SimplifyGoal::Expand => {
            let polynomial = polynomial_value(target, limits.transformation)?;
            preserve_conditions(target, polynomial.to_expr()) == *target
        }
        SimplifyGoal::Factor => {
            let factorization =
                factorization.ok_or(SimplificationError::GoalNotSatisfied(SimplifyGoal::Factor))?;
            preserve_conditions(source, factorization_to_expr(factorization)?) == *target
        }
        SimplifyGoal::Cancel | SimplifyGoal::RationalCanonical => {
            let rational = RationalFunction::from_expr_algebraic(target)
                .map_err(map_rational_function_error)?;
            let canonical = rational
                .to_expr()
                .map_err(|error| SimplificationError::CandidateGeneration(error.to_string()))?;
            preserve_conditions(target, canonical) == *target
        }
        SimplifyGoal::FactorRational => {
            let factored = factor_rational_value(source, &[], limits)?;
            preserve_conditions(source, factored) == *target
        }
    };
    if valid {
        Ok(())
    } else {
        Err(SimplificationError::GoalNotSatisfied(goal))
    }
}

#[test]
fn full_simplification_selects_the_proved_real_branch_and_keeps_guards() {
    let x = x();
    let square = Expr::pow(x.clone(), 2).unwrap();
    let root = Expr::pow_rational(square.clone(), BigRational::new(1.into(), 2.into())).unwrap();
    let abs = Expr::apply("abs", [x.clone()]);
    let guard = DomainCondition::predicate("example::restriction", [x.clone()]);
    let source = Expr::apply("pair", [root, abs]).with_domain_condition(guard.clone());
    let negative_x = Expr::mul([Expr::integer(-1), x.clone()]);
    let mut facts = Assumptions::new();
    facts
        .assume(Predicate::nonpositive(x.clone()), true)
        .unwrap();
    let actual = simplify_full(&source, Some(&facts));
    assert_eq!(
        actual.without_conditions(),
        Expr::apply("pair", [negative_x.clone(), negative_x])
    );
    assert!(actual.domain_conditions().contains(&guard));
    let unproved = simplify_full(&source, None);
    assert_eq!(unproved.without_conditions(), source.without_conditions());
    assert!(unproved.domain_conditions().contains(&guard));

    let mut facts = Assumptions::new();
    facts.assume(Predicate::positive(x.clone()), true).unwrap();
    assert_eq!(
        simplify_full(&Expr::apply("Sqrt", [square]), Some(&facts)),
        x
    );
}

#[test]
fn full_simplification_preserves_log_domains_without_assumptions() {
    let x = x();
    let y = Expr::symbol("y");
    let log = |arg| Expr::apply("log", [arg]);
    let source = Expr::add([log(x.clone()), log(y.clone())]);
    assert_eq!(simplify_full(&source, None), source);

    let mut facts = Assumptions::new();
    for value in [&x, &y] {
        facts
            .assume(Predicate::negative(value.clone()), true)
            .unwrap();
    }
    assert_eq!(simplify_full(&source, Some(&facts)), source);

    let mut facts = Assumptions::new();
    for value in [&x, &y] {
        facts
            .assume(Predicate::positive(value.clone()), true)
            .unwrap();
    }
    assert_eq!(simplify_full(&source, Some(&facts)), log(Expr::mul([x, y])));
}

fn x() -> Expr {
    Expr::symbol("x")
}

fn inverse(expression: Expr) -> Expr {
    Expr::pow(expression, BigInt::from(-1)).expect("symbolic inverse")
}

fn quotient(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([numerator, inverse(denominator)])
}

fn limits() -> SimplifyLimits {
    SimplifyLimits::default()
}

#[test]
fn expand_and_factor_select_distinct_stable_representations() {
    let x = x();
    let binomial = Expr::add([x.clone(), Expr::integer(1)]);
    let factored_source = Expr::mul([binomial.clone(), binomial.clone()]);
    let power_form = Expr::pow(binomial.clone(), 2).expect("square");
    assert_eq!(factored_source, power_form);

    let expanded =
        simplify(&factored_source, &[], SimplifyGoal::Expand, limits()).expect("expand polynomial");
    assert!(matches!(expanded.target().view(), ExprView::Add(_)));
    assert_ne!(expanded.target(), &factored_source);
    let expanded_again = simplify(expanded.target(), &[], SimplifyGoal::Expand, limits())
        .expect("expanded form is stable");
    assert_eq!(expanded_again.target(), expanded.target());
    assert!(matches!(
        expanded.evidence(),
        CheckedEvidence::RationalPolynomialIdentity(_)
    ));

    let factored = simplify(expanded.target(), &[], SimplifyGoal::Factor, limits())
        .expect("factor polynomial");
    assert!(matches!(factored.target().view(), ExprView::Pow { .. }));
    assert_ne!(factored.target(), expanded.target());
    let factored_again = simplify(factored.target(), &[], SimplifyGoal::Factor, limits())
        .expect("factored form is stable");
    assert_eq!(factored_again.target(), factored.target());
}

#[test]
fn factorization_preserves_rational_unit_and_multiplicities() {
    let x = x();
    let plus_one = Expr::add([x.clone(), Expr::integer(1)]);
    let minus_two = Expr::add([x, Expr::integer(-2)]);
    let source = Expr::mul([
        Expr::rational(3, 2).expect("rational unit"),
        Expr::pow(plus_one.clone(), 2).expect("factor power"),
        Expr::pow(minus_two.clone(), 3).expect("factor power"),
    ]);
    let result = simplify(&source, &[], SimplifyGoal::Factor, limits())
        .expect("complete rational factorization");
    let expected = Expr::mul([
        Expr::rational(3, 2).expect("rational unit"),
        Expr::pow(plus_one, 2).expect("factor power"),
        Expr::pow(minus_two, 3).expect("factor power"),
    ]);
    assert_eq!(result.target(), &expected);
    assert!(matches!(result.target().view(), ExprView::Mul(_)));
}

#[test]
fn factor_rational_composes_cancellation_and_factorization_with_domain_guards() {
    let x = x();
    // Specialize Rubi's quadratic Simp split with a=-4, b=0, c=1,
    // q=4, and integer power p=2: the two linear factors are x-2 and x+2.
    let quadratic = Expr::add([
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
        Expr::integer(-4),
    ]);
    let pole = Expr::add([x.clone(), Expr::integer(-3)]);
    let source = quotient(
        Expr::pow(quadratic.clone(), BigInt::from(3)).expect("cube"),
        Expr::mul([quadratic, pole.clone()]),
    );
    let source_conditions = source.domain_conditions().to_vec();
    let assumption = DomainCondition::NonZero(Expr::symbol("a"));

    let result = simplify(
        &source,
        std::slice::from_ref(&assumption),
        SimplifyGoal::FactorRational,
        limits(),
    )
    .expect("cancel and factor the univariate rational expression");

    let factored_numerator = Expr::mul([
        Expr::pow(Expr::add([x.clone(), Expr::integer(-2)]), BigInt::from(2))
            .expect("repeated negative root"),
        Expr::pow(Expr::add([x.clone(), Expr::integer(2)]), BigInt::from(2))
            .expect("repeated positive root"),
    ]);
    let expected = source_conditions
        .iter()
        .cloned()
        .fold(quotient(factored_numerator, pole), |target, condition| {
            target.with_domain_condition(condition)
        });
    assert_eq!(result.goal(), SimplifyGoal::FactorRational);
    assert_eq!(result.source(), &source);
    assert_eq!(result.target(), &expected);
    assert!(result.required_conditions().contains(&assumption));
    assert!(
        source_conditions
            .iter()
            .all(|condition| result.target().domain_conditions().contains(condition))
    );
    assert!(matches!(
        result.evidence(),
        CheckedEvidence::RationalPolynomialIdentity(_)
    ));
    let repeated = simplify(
        &source,
        std::slice::from_ref(&assumption),
        SimplifyGoal::FactorRational,
        limits(),
    )
    .expect("repeat the deterministic composite transformation");
    assert_eq!(repeated, result);

    let cancelled = simplify(&source, &[], SimplifyGoal::Cancel, limits())
        .expect("existing cancellation goal accepts the same rational value");
    assert_ne!(cancelled.target(), result.target());
    assert!(matches!(
        simplify(&source, &[], SimplifyGoal::Factor, limits()),
        Err(SimplificationError::Unsupported(
            SimplifyUnsupported::NonPolynomialValue
        ))
    ));

    let rational = RationalFunction::from_expr_algebraic(result.target())
        .expect("rational integrator accepts the factored result");
    let integral = integrate_rational(&rational, &Symbol::new("x"))
        .expect("integrate the factored rational result");
    integral
        .verify_derivative(&rational)
        .expect("verify the downstream antiderivative");
}

#[test]
fn factor_rational_rejects_unsupported_inputs_and_respects_limits() {
    let x = x();
    let y = Expr::symbol("y");
    let multivariate = quotient(
        Expr::mul([x.clone(), y.clone()]),
        Expr::add([x.clone(), y.clone()]),
    );
    assert!(matches!(
        simplify(&multivariate, &[], SimplifyGoal::FactorRational, limits()),
        Err(SimplificationError::Unsupported(
            SimplifyUnsupported::MultivariateFactorization
        ))
    ));

    let exponential_log = Expr::apply(
        "exp",
        [Expr::mul([
            x.clone(),
            Expr::apply("log", [Expr::add([x.clone(), Expr::integer(1)])]),
        ])],
    );
    assert!(matches!(
        simplify(
            &exponential_log,
            &[],
            SimplifyGoal::FactorRational,
            limits()
        ),
        Err(SimplificationError::Unsupported(
            SimplifyUnsupported::Function(_)
        ))
    ));

    let quadratic_ratio = quotient(
        Expr::add([
            Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
            Expr::integer(-1),
        ]),
        Expr::add([
            Expr::pow(x, BigInt::from(2)).expect("square"),
            Expr::integer(-4),
        ]),
    );
    let low_factor_limits = SimplifyLimits {
        factorization: FactorizationLimits {
            max_factorization_nodes: 0,
            ..FactorizationLimits::default()
        },
        ..limits()
    };
    assert!(matches!(
        simplify(
            &quadratic_ratio,
            &[],
            SimplifyGoal::FactorRational,
            low_factor_limits
        ),
        Err(SimplificationError::ResourceLimited(
            SimplifyResource::Factorization(_)
        ))
    ));
}

#[test]
fn cancellation_and_rational_canonicalization_keep_source_holes() {
    let x = x();
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let source = quotient(
        Expr::add([Expr::pow(x.clone(), 2).expect("square"), Expr::integer(-1)]),
        denominator.clone(),
    );
    let extra_guard = DomainCondition::NonZero(Expr::add([x.clone(), Expr::integer(2)]));
    let source = source.with_domain_condition(extra_guard.clone());
    let result =
        simplify(&source, &[], SimplifyGoal::Cancel, limits()).expect("guarded cancellation");
    let expected = Expr::add([x.clone(), Expr::integer(1)])
        .with_domain_condition(DomainCondition::NonZero(denominator.clone()))
        .with_domain_condition(extra_guard.clone());
    assert_eq!(result.target(), &expected);
    assert!(
        result
            .required_conditions()
            .contains(&DomainCondition::NonZero(denominator.clone()))
    );
    assert!(result.required_conditions().contains(&extra_guard));

    let canonical = simplify(&source, &[], SimplifyGoal::RationalCanonical, limits())
        .expect("canonical rational expression");
    assert_eq!(canonical.target(), result.target());
    let stable = simplify(
        result.target(),
        &[],
        SimplifyGoal::RationalCanonical,
        limits(),
    )
    .expect("canonical result is stable");
    assert_eq!(stable.target(), result.target());
}

#[test]
fn caller_assumptions_are_retained_not_discharged() {
    let x = x();
    let assumption = DomainCondition::NonZero(Expr::symbol("a"));
    let expression = Expr::add([x, Expr::integer(1)]);
    let result = simplify(
        &expression,
        std::slice::from_ref(&assumption),
        SimplifyGoal::Expand,
        limits(),
    )
    .expect("expand under an explicit caller assumption");
    assert!(result.required_conditions().contains(&assumption));
}

#[test]
fn factor_rejects_multivariate_values_and_resource_exhaustion() {
    let multivariate = Expr::mul([Expr::symbol("x"), Expr::symbol("y")]);
    assert!(matches!(
        simplify(&multivariate, &[], SimplifyGoal::Factor, limits()),
        Err(SimplificationError::Unsupported(
            SimplifyUnsupported::MultivariateFactorization
        ))
    ));

    let square = Expr::pow(Expr::symbol("x"), 2).expect("square");
    let low_factor_limits = SimplifyLimits {
        factorization: crate::math::FactorizationLimits {
            max_degree: 0,
            ..crate::math::FactorizationLimits::default()
        },
        ..limits()
    };
    assert!(matches!(
        simplify(&square, &[], SimplifyGoal::Factor, low_factor_limits),
        Err(SimplificationError::ResourceLimited(
            SimplifyResource::Factorization(_)
        ))
    ));

    let low_expression_limits = SimplifyLimits {
        transformation: crate::transform::TransformLimits {
            max_expression_nodes: 1,
            ..crate::transform::TransformLimits::default()
        },
        ..limits()
    };
    assert!(matches!(
        simplify(&square, &[], SimplifyGoal::Expand, low_expression_limits),
        Err(SimplificationError::ResourceLimited(
            SimplifyResource::Transformation(_)
        ))
    ));
}

#[test]
fn unsupported_functions_do_not_return_goal_success() {
    let function = Expr::apply("sin", [Expr::symbol("x")]);
    assert!(matches!(
        simplify(&function, &[], SimplifyGoal::Expand, limits()),
        Err(SimplificationError::Unsupported(
            SimplifyUnsupported::Function(_)
        ))
    ));
}

#[test]
fn checked_goals_compose_with_intersected_conditions() {
    let x = x();
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let source = quotient(
        Expr::add([Expr::pow(x.clone(), 2).expect("square"), Expr::integer(-1)]),
        denominator.clone(),
    );
    let first = simplify(&source, &[], SimplifyGoal::Cancel, limits()).expect("first guarded step");
    let middle = first.target().clone();
    let x_over_x = quotient(x.clone(), x.clone());
    let second_target = Expr::add([x.clone(), x_over_x])
        .with_domain_condition(DomainCondition::NonZero(denominator.clone()));
    let required = middle
        .domain_conditions()
        .iter()
        .chain(second_target.domain_conditions())
        .cloned()
        .collect::<Vec<_>>();
    let second_candidate = TransformCandidate::new(middle, second_target, required);
    let second = check_transform_candidate(&second_candidate).expect("second checked step");
    let composed = compose_checked_transformations(first.transformation(), &second)
        .expect("shared middle expression");
    assert!(
        composed
            .required_conditions()
            .contains(&DomainCondition::NonZero(denominator))
    );
    assert!(
        composed
            .required_conditions()
            .contains(&DomainCondition::NonZero(x))
    );

    let wrong = TransformCandidate::new(Expr::symbol("z"), Expr::integer(0), []);
    assert!(matches!(
        check_transform_candidate(&wrong),
        Err(TransformError::UnprovedIdentity { .. })
    ));
}

#[test]
fn integration_client_uses_cancel_and_carries_source_restrictions() {
    let x = Expr::symbol("x");
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let source = quotient(
        Expr::add([Expr::pow(x.clone(), 2).expect("square"), Expr::integer(-1)]),
        denominator.clone(),
    );
    let simplified =
        simplify(&source, &[], SimplifyGoal::Cancel, limits()).expect("integration preparation");
    let rational =
        RationalFunction::from_expr_algebraic(simplified.target()).expect("rational integrand");
    let integral =
        integrate_rational(&rational, &Symbol::new("x")).expect("integrate reduced polynomial");
    integral
        .verify_derivative(&rational)
        .expect("exact derivative");
    let antiderivative = simplified.required_conditions().iter().cloned().fold(
        integral.to_expr().expect("expression antiderivative"),
        |expr, condition| expr.with_domain_condition(condition),
    );
    assert!(
        antiderivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(denominator))
    );
}

#[test]
fn polynomial_solver_client_selects_factored_preparation() {
    let x = Expr::symbol("x");
    let source = Expr::add([
        Expr::pow(x.clone(), 2).expect("square"),
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::integer(1),
    ]);
    let factored = simplify(&source, &[], SimplifyGoal::Factor, limits())
        .expect("factor equation before solving");
    assert!(matches!(factored.target().view(), ExprView::Pow { .. }));
    let polynomial = Polynomial::from_expr(factored.target()).expect("solver polynomial");
    let solutions = solve_polynomial_system(&[polynomial], &[Symbol::new("x")])
        .expect("exact rational solutions");
    assert_eq!(
        solutions.solutions(),
        &[vec![BigRational::from_integer(BigInt::from(-1))]]
    );
}

#[test]
fn deterministic_repeated_dispatch_returns_identical_evidence() {
    let x = x();
    let source = Expr::pow(Expr::add([x, Expr::integer(1)]), 3).expect("cube");
    let first = simplify(&source, &[], SimplifyGoal::Expand, limits()).expect("first");
    let second = simplify(&source, &[], SimplifyGoal::Expand, limits()).expect("second");
    assert_eq!(first, second);
}

#[test]
#[ignore = "run explicitly in release mode to collect phase timings"]
fn profile_goal_pipeline_phases() {
    let x = x();
    let y = Expr::symbol("y");
    for degree in [3_u32, 5, 7] {
        let expansion = Expr::pow(
            Expr::add([x.clone(), y.clone(), Expr::integer(1)]),
            BigInt::from(degree),
        )
        .expect("bounded bivariate power");
        profile_goal_case(
            &format!("expand-bivar-degree-{degree}"),
            &expansion,
            SimplifyGoal::Expand,
        );
    }
    let factor_seed = Expr::mul([
        Expr::pow(Expr::add([x.clone(), Expr::integer(1)]), BigInt::from(3))
            .expect("positive power"),
        Expr::pow(Expr::add([x.clone(), Expr::integer(-2)]), BigInt::from(2))
            .expect("positive power"),
    ]);
    let factor_input = Polynomial::from_expr(&factor_seed)
        .expect("factorable polynomial")
        .to_expr();
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let cancellation = quotient(
        Expr::add([
            Expr::pow(x.clone(), BigInt::from(5)).expect("fifth power"),
            Expr::integer(-1),
        ]),
        denominator,
    );

    profile_goal_case(
        "factor-univar-degree-5",
        &factor_input,
        SimplifyGoal::Factor,
    );
    profile_goal_case(
        "cancel-univar-degree-5",
        &cancellation,
        SimplifyGoal::Cancel,
    );

    let integration_numerator = Expr::add([
        Expr::integer(1),
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
        Expr::mul([
            Expr::integer(2),
            Expr::pow(x.clone(), BigInt::from(3)).expect("cube"),
        ]),
        Expr::pow(x.clone(), BigInt::from(4)).expect("fourth power"),
    ]);
    let integration_denominator = (-2..2)
        .map(|root| Expr::pow(x.clone() + Expr::integer(-root), 2).expect("repeated pole"))
        .product::<Expr>();
    let removable_factor = Expr::add([
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
        Expr::integer(1),
    ]);
    let integration_preparation = quotient(
        Expr::mul([integration_numerator, removable_factor.clone()]),
        Expr::mul([integration_denominator, removable_factor]),
    );
    profile_goal_case(
        "integration-four-repeated-poles",
        &integration_preparation,
        SimplifyGoal::Cancel,
    );
    profile_goal_case(
        "factor-rational-after-cancellation",
        &integration_preparation,
        SimplifyGoal::FactorRational,
    );
}

fn profile_goal_case(name: &str, expression: &Expr, goal: SimplifyGoal) {
    use std::time::Duration;

    const SAMPLES: usize = 5;
    const ITERATIONS: usize = 20;
    let limits = limits();
    let mut value_projection = Duration::ZERO;
    let mut polynomial_estimate = Duration::ZERO;
    let mut polynomial_conversion = Duration::ZERO;
    let mut factorization_time = Duration::ZERO;
    let mut rational_conversion = Duration::ZERO;
    let mut rational_reconstruction = Duration::ZERO;
    let mut proposal_generation = Duration::ZERO;
    let mut reconstruction = Duration::ZERO;
    let mut factorization = None;
    let raw_target = match goal {
        SimplifyGoal::Expand | SimplifyGoal::Factor => {
            value_projection = median_time(|| {
                std::hint::black_box(
                    polynomial_value_without_conditions(expression)
                        .expect("polynomial value projection"),
                );
            });
            let value = polynomial_value_without_conditions(expression)
                .expect("polynomial value projection");
            polynomial_estimate = median_time(|| {
                std::hint::black_box(
                    estimate_polynomial(&value, limits.transformation)
                        .expect("polynomial estimate"),
                );
            });
            polynomial_conversion = median_time(|| {
                std::hint::black_box(Polynomial::from_expr(&value).expect("polynomial conversion"));
            });
            let polynomial = Polynomial::from_expr(&value).expect("polynomial conversion");
            if goal == SimplifyGoal::Expand {
                reconstruction = median_time(|| {
                    std::hint::black_box(polynomial.to_expr());
                });
                polynomial.to_expr()
            } else {
                factorization_time = median_time(|| {
                    std::hint::black_box(
                        factor_univariate_polynomial_with_limits(&polynomial, limits.factorization)
                            .expect("factorization attempt"),
                    );
                });
                let value = factor_univariate_polynomial_with_limits(
                    &polynomial,
                    FactorizationLimits::default(),
                )
                .expect("factorization attempt");
                let complete = match value {
                    FactorizationOutcome::Complete(value) => value,
                    other => panic!("expected complete profile factorization, got {other:?}"),
                };
                reconstruction = median_time(|| {
                    std::hint::black_box(
                        factorization_to_expr(&complete).expect("factor expression"),
                    );
                });
                let target = factorization_to_expr(&complete).expect("factor expression");
                factorization = Some(complete);
                target
            }
        }
        SimplifyGoal::Cancel | SimplifyGoal::RationalCanonical => {
            rational_conversion = median_time(|| {
                std::hint::black_box(
                    RationalFunction::from_expr_algebraic(expression).expect("rational conversion"),
                );
            });
            let rational =
                RationalFunction::from_expr_algebraic(expression).expect("rational conversion");
            rational_reconstruction = median_time(|| {
                std::hint::black_box(rational.to_expr().expect("rational reconstruction"));
            });
            proposal_generation = median_time(|| {
                std::hint::black_box(
                    crate::transform::propose_rational_cancellation_with_limits(
                        expression,
                        limits.transformation,
                    )
                    .expect("rational proposal"),
                );
            });
            crate::transform::propose_rational_cancellation_with_limits(
                expression,
                limits.transformation,
            )
            .expect("rational proposal")
            .target()
            .clone()
        }
        SimplifyGoal::FactorRational => {
            proposal_generation = median_time(|| {
                std::hint::black_box(
                    factor_rational_value(expression, &[], limits)
                        .expect("bounded rational factorization"),
                );
            });
            factor_rational_value(expression, &[], limits).expect("bounded rational factorization")
        }
    };

    let guard_propagation = median_time(|| {
        std::hint::black_box(preserve_conditions(expression, raw_target.clone()));
    });
    let target = preserve_conditions(expression, raw_target);
    let goal_verification = median_time(|| {
        verify_goal_form(goal, expression, &target, factorization.as_ref(), limits)
            .expect("generated target satisfies its goal");
    });
    let condition_collection = median_time(|| {
        let conditions = expression
            .domain_conditions()
            .iter()
            .chain(target.domain_conditions())
            .cloned()
            .collect::<Vec<_>>();
        std::hint::black_box(conditions);
    });
    let required_conditions = expression
        .domain_conditions()
        .iter()
        .chain(target.domain_conditions())
        .cloned()
        .collect::<Vec<_>>();
    let candidate_construction = median_time(|| {
        std::hint::black_box(TransformCandidate::new(
            expression.clone(),
            target.clone(),
            required_conditions.clone(),
        ));
    });
    let candidate =
        TransformCandidate::new(expression.clone(), target.clone(), required_conditions);

    let (profiled, _) = profile_transform_candidate(&candidate, limits.transformation)
        .expect("profile checker acceptance");
    let checked = check_transform_candidate_with_limits(&candidate, limits.transformation)
        .expect("regular checker acceptance");
    assert_eq!(profiled, checked, "phase profiler must match the checker");
    let checker_phases = median_transform_profile(&candidate, limits.transformation);
    let result = simplify(expression, &[], goal, limits).expect("full simplification");
    assert_eq!(result.target(), &target);
    assert_eq!(result.required_conditions(), checked.required_conditions());
    assert_eq!(result.evidence(), checked.evidence());

    let checker_total = median_time(|| {
        std::hint::black_box(
            check_transform_candidate_with_limits(&candidate, limits.transformation)
                .expect("regular checker acceptance"),
        );
    });
    let simplify_total = median_time(|| {
        std::hint::black_box(simplify(expression, &[], goal, limits).expect("full simplification"));
    });
    let result_assembly = median_result_assembly(goal, &candidate, limits.transformation);
    let second_candidate = TransformCandidate::new(
        target.clone(),
        target.clone(),
        checked.required_conditions().to_vec(),
    );
    let second = check_transform_candidate_with_limits(&second_candidate, limits.transformation)
        .expect("identity intermediate");
    let composition = median_time(|| {
        std::hint::black_box(
            compose_checked_transformations(&checked, &second).expect("compatible checked steps"),
        );
    });

    println!(
        "PROFILE {name}: projection={:.2}us estimate={:.2}us polynomial_convert={:.2}us factor={:.2}us rational_convert={:.2}us rational_rebuild={:.2}us rational_proposal={:.2}us target_rebuild={:.2}us guard_propagate={:.2}us legacy_goal_verify={:.2}us guard_collect={:.2}us candidate_new={:.2}us check_guards={:.2}us check_endpoint_convert={:.2}us check_cross_products={:.2}us evidence={:.2}us check_total={:.2}us result_assembly={:.3}us composition={:.2}us simplify_total={:.2}us (median of {SAMPLES}x{ITERATIONS})",
        value_projection.as_secs_f64() * 1e6,
        polynomial_estimate.as_secs_f64() * 1e6,
        polynomial_conversion.as_secs_f64() * 1e6,
        factorization_time.as_secs_f64() * 1e6,
        rational_conversion.as_secs_f64() * 1e6,
        rational_reconstruction.as_secs_f64() * 1e6,
        proposal_generation.as_secs_f64() * 1e6,
        reconstruction.as_secs_f64() * 1e6,
        guard_propagation.as_secs_f64() * 1e6,
        goal_verification.as_secs_f64() * 1e6,
        condition_collection.as_secs_f64() * 1e6,
        candidate_construction.as_secs_f64() * 1e6,
        checker_phases.condition_validation.as_secs_f64() * 1e6,
        checker_phases.endpoint_conversion.as_secs_f64() * 1e6,
        checker_phases.exact_cross_products.as_secs_f64() * 1e6,
        checker_phases.evidence_assembly.as_secs_f64() * 1e6,
        checker_total.as_secs_f64() * 1e6,
        result_assembly.as_secs_f64() * 1e6,
        composition.as_secs_f64() * 1e6,
        simplify_total.as_secs_f64() * 1e6,
    );
}

fn median_time(mut operation: impl FnMut()) -> std::time::Duration {
    use std::time::Instant;

    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..20 {
            operation();
        }
        samples.push(start.elapsed() / 20);
    }
    median_duration(samples)
}

fn median_duration(mut samples: Vec<std::time::Duration>) -> std::time::Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn median_transform_profile(
    candidate: &TransformCandidate,
    transform_limits: crate::transform::TransformLimits,
) -> crate::transform::TransformProfile {
    const SAMPLES: usize = 5;
    const ITERATIONS: usize = 20;
    let mut condition_validation = Vec::with_capacity(SAMPLES);
    let mut endpoint_conversion = Vec::with_capacity(SAMPLES);
    let mut exact_cross_products = Vec::with_capacity(SAMPLES);
    let mut evidence_assembly = Vec::with_capacity(SAMPLES);
    let mut total = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let mut sums = crate::transform::TransformProfile::default();
        for _ in 0..ITERATIONS {
            let (_, phases) = profile_transform_candidate(candidate, transform_limits)
                .expect("profile checker acceptance");
            sums.condition_validation += phases.condition_validation;
            sums.endpoint_conversion += phases.endpoint_conversion;
            sums.exact_cross_products += phases.exact_cross_products;
            sums.evidence_assembly += phases.evidence_assembly;
            sums.total += phases.total;
        }
        condition_validation.push(sums.condition_validation / ITERATIONS as u32);
        endpoint_conversion.push(sums.endpoint_conversion / ITERATIONS as u32);
        exact_cross_products.push(sums.exact_cross_products / ITERATIONS as u32);
        evidence_assembly.push(sums.evidence_assembly / ITERATIONS as u32);
        total.push(sums.total / ITERATIONS as u32);
    }
    crate::transform::TransformProfile {
        condition_validation: median_duration(condition_validation),
        endpoint_conversion: median_duration(endpoint_conversion),
        exact_cross_products: median_duration(exact_cross_products),
        evidence_assembly: median_duration(evidence_assembly),
        total: median_duration(total),
    }
}

fn median_result_assembly(
    goal: SimplifyGoal,
    candidate: &TransformCandidate,
    transform_limits: crate::transform::TransformLimits,
) -> std::time::Duration {
    use std::time::Instant;

    let mut samples = Vec::with_capacity(100);
    for _ in 0..5 {
        for _ in 0..20 {
            let transformation = check_transform_candidate_with_limits(candidate, transform_limits)
                .expect("result assembly input");
            let start = Instant::now();
            let result = super::SimplificationResult {
                goal,
                transformation,
            };
            samples.push(start.elapsed());
            std::hint::black_box(result);
        }
    }
    median_duration(samples)
}
