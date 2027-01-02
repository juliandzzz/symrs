use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use crate::math::{
    IntegrationReductionLimits, NativeIntegrationFailure, NativeIntegrationStrategy,
    NativeIntegrationTrace, ReductionCandidate, ReductionCheckError, ResidualIntegral,
    ResidualResolutionMethod, check_reduction, check_reduction_with_limits, integrate_native,
    integrate_native_with_limits, resolve_checked_reduction,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::reduction::{IntegrationReductionResource, NativeIntegrationExecution};

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn positive(expression: Expr) -> DomainCondition {
    DomainCondition::predicate(crate::math::REAL_POSITIVE_DOMAIN_PREDICATE, [expression])
}

fn exact_rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn complete(execution: &NativeIntegrationExecution) -> &crate::math::CertifiedAntiderivative {
    execution
        .outcome()
        .as_ref()
        .expect("native integration completes")
}

fn assert_exact_completion(
    source: &Expr,
    variable: &Symbol,
    execution: &NativeIntegrationExecution,
) {
    let certificate = complete(execution);
    let rechecked = check_reduction(
        source,
        ReductionCandidate::new(
            certificate.expression().clone(),
            Vec::new(),
            certificate.validity_conditions().to_vec(),
        ),
        variable,
    );
    assert!(
        rechecked.is_ok(),
        "final derivative identity rechecks: {rechecked:?}"
    );
    assert!(execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::FinalDerivativeVerified { accepted: true, .. }
    )));
}
#[test]
fn unregistered_function_remains_an_unsuccessful_native_search() {
    let variable = Symbol::new("x");
    let source = Expr::apply("unregistered_function", [symbol("x")]);

    let execution = integrate_native(&source, &variable);

    assert_eq!(
        execution.outcome(),
        &Err(NativeIntegrationFailure::UnsupportedStrategy)
    );
    assert!(!execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::FinalDerivativeVerified { accepted: true, .. }
    )));
}

#[test]
fn recursively_reduces_x_log_and_x_log_squared_with_positive_domain() {
    let x_symbol = Symbol::new("x");
    let x = symbol("x");
    let log_x = Expr::apply("log", [x.clone()]);
    let examples = [
        Expr::mul([x.clone(), log_x.clone()]),
        Expr::mul([
            x.clone(),
            Expr::pow(log_x.clone(), BigInt::from(2)).expect("positive log power"),
        ]),
    ];

    for (power, integrand) in examples.iter().enumerate() {
        let execution = integrate_native(integrand, &x_symbol);
        assert_exact_completion(integrand, &x_symbol, &execution);
        let expected_reductions = if power == 0 { 1 } else { 2 };
        assert_eq!(
            execution
                .trace()
                .iter()
                .filter(|event| matches!(event, NativeIntegrationTrace::CandidateGenerated { .. }))
                .count(),
            expected_reductions,
        );
        assert_eq!(
            execution
                .trace()
                .iter()
                .filter(|event| matches!(
                    event,
                    NativeIntegrationTrace::ReductionChecked { accepted: true, .. }
                ))
                .count(),
            expected_reductions,
        );
        let certificate = complete(&execution);
        assert!(
            certificate
                .validity_conditions()
                .contains(&positive(x.clone()))
        );
        assert!(
            !certificate
                .validity_conditions()
                .contains(&DomainCondition::NonZero(log_x.clone()))
        );
        assert!(
            !certificate
                .validity_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );
        assert!(
            certificate
                .expression()
                .domain_conditions()
                .contains(&positive(x.clone()))
        );
        assert!(execution.trace().iter().any(|event| matches!(
            event,
            NativeIntegrationTrace::StrategySelected {
                strategy: NativeIntegrationStrategy::LogarithmicByParts,
                ..
            }
        )));
        if power == 0 {
            assert!(execution.trace().iter().any(|event| matches!(
                event,
                NativeIntegrationTrace::ResidualResolved {
                    method: ResidualResolutionMethod::RationalBackend,
                    ..
                }
            )));
        } else {
            assert!(execution.trace().iter().any(|event| matches!(
                event,
                NativeIntegrationTrace::ResidualResolved {
                    method: ResidualResolutionMethod::RecursiveNativeReduction,
                    ..
                }
            )));
        }
    }

    let squared = &examples[1];
    let execution = integrate_native(squared, &x_symbol);
    assert_eq!(
        execution
            .trace()
            .iter()
            .filter(|event| matches!(
                event,
                NativeIntegrationTrace::StrategySelected {
                    strategy: NativeIntegrationStrategy::LogarithmicByParts,
                    ..
                }
            ))
            .count(),
        2,
        "the n=2 case recursively invokes the n=1 reduction",
    );
    assert!(execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::ResidualResolved {
            method: ResidualResolutionMethod::RationalBackend,
            ..
        }
    )));
    assert!(
        execution
            .trace()
            .iter()
            .filter(|event| matches!(event, NativeIntegrationTrace::ReductionsComposed { .. }))
            .count()
            >= 2
    );
}

#[test]
fn logarithmic_derivative_is_certified_on_all_reals_only_after_positive_proof() {
    let x_symbol = Symbol::new("x");
    let x = symbol("x");
    let denominator = Expr::add([
        Expr::integer(1),
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
    ]);
    let integrand = Expr::mul([
        Expr::integer(2),
        x.clone(),
        Expr::pow(denominator.clone(), BigInt::from(-1)).expect("reciprocal"),
    ]);
    let execution = integrate_native(&integrand, &x_symbol);
    assert_exact_completion(&integrand, &x_symbol, &execution);
    let certificate = complete(&execution);
    assert!(certificate.validity_conditions().is_empty());
    assert!(certificate.expression().domain_conditions().is_empty());
    assert!(matches!(
        certificate.expression().view(),
        ExprView::Function { function, args }
            if function.name() == "log" && args == [denominator.clone()]
    ));
    assert!(execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::StrategySelected {
            strategy: NativeIntegrationStrategy::LogarithmicDerivative,
            ..
        }
    )));
    assert!(
        execution
            .trace()
            .iter()
            .any(|event| matches!(event, NativeIntegrationTrace::CandidateGenerated { .. }))
    );
    assert!(execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::ReductionChecked { accepted: true, .. }
    )));
}

#[test]
fn factored_log_ratio_has_both_native_and_rational_certificates() {
    let x_symbol = Symbol::new("x");
    let x = symbol("x");
    let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");
    let p = Expr::add([x_squared.clone(), Expr::integer(2)]);
    let q = Expr::add([x_squared, Expr::integer(3)]);
    let two_x = Expr::mul([Expr::integer(2), x.clone()]);
    let integrand = Expr::add([
        Expr::mul([
            two_x.clone(),
            Expr::pow(p.clone(), BigInt::from(-1)).expect("inverse quadratic P"),
        ]),
        Expr::mul([
            Expr::integer(-1),
            two_x,
            Expr::pow(q.clone(), BigInt::from(-1)).expect("inverse quadratic Q"),
        ]),
    ]);

    let rational = crate::RationalFunction::from_expr_algebraic(&integrand)
        .expect("exact rational backend input");
    crate::math::integrate_rational(&rational, &x_symbol)
        .expect("rational log ratio")
        .verify_derivative(&rational)
        .expect("rational certificate");

    let native = integrate_native(&integrand, &x_symbol);
    assert_exact_completion(&integrand, &x_symbol, &native);
    assert!(native.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::StrategySelected {
            strategy: NativeIntegrationStrategy::FactoredLogRatioResidual,
            integrand: selected,
        } if selected == &integrand
    )));
    assert!(native.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::ReductionChecked {
            accepted: true,
            failure: None,
        }
    )));
    assert!(
        native
            .trace()
            .iter()
            .any(|event| matches!(event, NativeIntegrationTrace::ResidualResolved { .. }))
    );
    assert!(native.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::ReductionsComposed {
            remaining_residuals: 0,
            ..
        }
    )));
    let certificate = complete(&native);
    assert!(
        certificate
            .validity_conditions()
            .contains(&DomainCondition::NonZero(p))
    );
    assert!(
        certificate
            .validity_conditions()
            .contains(&DomainCondition::NonZero(q))
    );
}

#[test]
fn factored_log_ratio_reduction_closes_for_each_target_addend() {
    let x_symbol = Symbol::new("x");
    let x = symbol("x");
    let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");
    let one_plus_square = Expr::add([Expr::integer(1), x_squared.clone()]);
    let two_plus_square = Expr::add([Expr::integer(2), x_squared]);
    let two_x = Expr::mul([Expr::integer(2), x.clone()]);
    let source = Expr::add([
        Expr::mul([
            two_x.clone(),
            Expr::pow(two_plus_square.clone(), BigInt::from(-1)).expect("inverse denominator"),
        ]),
        Expr::mul([
            Expr::integer(-1),
            two_x.clone(),
            Expr::pow(one_plus_square.clone(), BigInt::from(-1)).expect("inverse denominator"),
        ]),
    ]);
    let source_guard = DomainCondition::predicate("test::factored_ratio_split", [x.clone()]);
    let guarded_source = source.with_domain_condition(source_guard.clone());
    let certificate = crate::math::certify_factored_logarithmic_ratio(&guarded_source, &x_symbol)
        .expect("exact factored logarithmic-ratio certificate");
    let ExprView::Add(target_addends) = certificate.target().view() else {
        panic!("the factored logarithmic-ratio target is an add");
    };
    assert_eq!(target_addends.len(), 2);

    let target_addends = target_addends.to_vec();
    let expected_residuals = [
        crate::RationalFunction::from_expr_algebraic(&Expr::mul([
            two_x.clone(),
            Expr::pow(two_plus_square, BigInt::from(-1)).expect("inverse denominator"),
        ]))
        .expect("exact positive logarithmic derivative"),
        crate::RationalFunction::from_expr_algebraic(&Expr::mul([
            Expr::integer(-1),
            two_x,
            Expr::pow(one_plus_square, BigInt::from(-1)).expect("inverse denominator"),
        ]))
        .expect("exact negative logarithmic derivative"),
    ];
    let mut observed_residuals = Vec::with_capacity(target_addends.len());

    for explicit_addend in target_addends {
        let explicit_derivative = crate::differentiate(&explicit_addend, &x_symbol)
            .expect("differentiate one exact logarithm addend");
        let residual = Expr::add([
            guarded_source.clone(),
            Expr::mul([Expr::integer(-1), explicit_derivative]),
        ]);
        let residual_rational = crate::RationalFunction::from_expr_algebraic(&residual)
            .expect("split residual is rational");
        assert!(
            expected_residuals.contains(&residual_rational),
            "each target addend leaves one of the two logarithmic-derivative residuals"
        );
        assert!(
            !observed_residuals.contains(&residual_rational),
            "the two target addends yield distinct residuals"
        );
        observed_residuals.push(residual_rational);

        let checked = check_reduction(
            &guarded_source,
            ReductionCandidate::new(
                explicit_addend,
                vec![ResidualIntegral::new(BigRational::one(), residual)],
                certificate.target().domain_conditions().to_vec(),
            ),
            &x_symbol,
        )
        .expect("either addend gives an independently checked reduction");
        let execution =
            resolve_checked_reduction(checked, &x_symbol, IntegrationReductionLimits::default());
        assert_exact_completion(&guarded_source, &x_symbol, &execution);
        let completed = complete(&execution);
        assert!(completed.validity_conditions().contains(&source_guard));
        assert!(
            completed
                .expression()
                .domain_conditions()
                .contains(&source_guard)
        );
    }

    assert_eq!(observed_residuals.len(), 2);
    for expected in expected_residuals {
        assert!(observed_residuals.contains(&expected));
    }
}

#[test]
fn logarithmic_derivative_keeps_nonzero_and_source_conditions_when_needed() {
    let x_symbol = Symbol::new("x");
    let x = symbol("x");
    let denominator = Expr::add([
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
        Expr::integer(-1),
    ]);
    let source_guard = DomainCondition::predicate("test::source_guard", [x.clone()]);
    let integrand = Expr::mul([
        Expr::integer(2),
        x.clone(),
        Expr::pow(denominator.clone(), BigInt::from(-1)).expect("reciprocal"),
    ])
    .with_domain_condition(source_guard.clone());
    let execution = integrate_native(&integrand, &x_symbol);
    assert_exact_completion(&integrand, &x_symbol, &execution);
    let certificate = complete(&execution);
    assert!(
        certificate
            .validity_conditions()
            .contains(&DomainCondition::NonZero(denominator))
    );
    assert!(certificate.validity_conditions().contains(&source_guard));
}

#[test]
fn checker_rejects_invalid_missing_domain_and_unsupported_candidates() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let invalid = check_reduction(
        &x,
        ReductionCandidate::new(Expr::integer(0), Vec::new(), Vec::new()),
        &variable,
    );
    assert_eq!(invalid, Err(ReductionCheckError::InvalidIdentity));

    let log_x = Expr::apply("log", [x.clone()]);
    let antiderivative = Expr::add([
        Expr::mul([x.clone(), log_x.clone()]),
        Expr::mul([Expr::integer(-1), x.clone()]),
    ]);
    let missing = check_reduction(
        &log_x,
        ReductionCandidate::new(antiderivative, Vec::new(), Vec::new()),
        &variable,
    );
    assert!(matches!(
        missing,
        Err(ReductionCheckError::MissingDomainCondition(condition))
            if condition == positive(x.clone())
    ));

    let sine = Expr::apply("sin", [x.clone()]);
    let unsupported = check_reduction(
        &sine,
        ReductionCandidate::new(
            Expr::integer(0),
            vec![ResidualIntegral::new(BigRational::one(), sine.clone())],
            Vec::new(),
        ),
        &variable,
    );
    assert_eq!(
        unsupported,
        Err(ReductionCheckError::UnsupportedVerification)
    );
}

#[test]
fn native_verifies_rational_quartic_case_00046_with_exact_radicals() {
    let variable = Symbol::new("x");
    let source = crate::parse_expr("(((1 + (x)^2 + (4 * (x)^4)))^-1 * (1 + (2 * (x)^2)))")
        .expect("parse #00046 quartic integrand");
    let execution = integrate_native(&source, &variable);

    assert_exact_completion(&source, &variable, &execution);
    let mut has_rational_power = false;
    complete(&execution).expression().visit_unique(|node| {
        has_rational_power |= matches!(node.view(), ExprView::RationalPow { .. })
    });
    assert!(
        has_rational_power,
        "the certified primitive contains exact radicals"
    );
}

#[test]
fn checker_accepts_exact_products_of_rational_square_roots() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let sqrt_three = Expr::pow_rational(Expr::integer(3), exact_rational(1, 2))
        .expect("positive rational square root");
    let sqrt_five = Expr::pow_rational(Expr::integer(5), exact_rational(1, 2))
        .expect("positive rational square root");
    let sqrt_fifteen = Expr::pow_rational(Expr::integer(15), exact_rational(1, 2))
        .expect("positive rational square root");
    let explicit = Expr::mul([sqrt_three, sqrt_five, x]);
    let checked = check_reduction(
        &sqrt_fifteen,
        ReductionCandidate::new(explicit, Vec::new(), Vec::new()),
        &variable,
    );
    assert!(
        checked.is_ok(),
        "sqrt(3)*sqrt(5) differentiates to sqrt(15) exactly: {checked:?}"
    );
}

#[test]
fn radical_replay_is_not_limited_to_eight_generators_or_machine_words() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
    let root = |n: BigInt| Expr::pow_rational(Expr::integer(n), exact_rational(1, 2)).unwrap();
    for count in [4, 9, 16] {
        let radicand: BigInt = primes[..count].iter().copied().map(BigInt::from).product();
        let factors = Expr::mul(primes[..count].iter().map(|&p| root(p.into())));
        let candidate = ReductionCandidate::new(&x * factors, vec![], vec![]);
        check_reduction(&root(radicand), candidate, &variable).expect("exact radical product");
    }
}

#[test]
fn checker_rejects_a_wrong_rational_square_root_identity() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let sqrt_three = Expr::pow_rational(Expr::integer(3), exact_rational(1, 2))
        .expect("positive rational square root");
    let sqrt_seven = Expr::pow_rational(Expr::integer(7), exact_rational(1, 2))
        .expect("positive rational square root");
    let sqrt_fifteen = Expr::pow_rational(Expr::integer(15), exact_rational(1, 2))
        .expect("positive rational square root");
    let explicit = Expr::mul([sqrt_three, sqrt_seven, x]);
    let checked = check_reduction(
        &sqrt_fifteen,
        ReductionCandidate::new(explicit, Vec::new(), Vec::new()),
        &variable,
    );
    assert_eq!(checked, Err(ReductionCheckError::InvalidIdentity));
}

#[test]
fn checker_keeps_variable_rational_powers_unsupported() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let source =
        Expr::pow_rational(x.clone(), exact_rational(1, 2)).expect("variable rational power");
    let explicit = Expr::mul([
        Expr::rational(2, 3).expect("two thirds"),
        Expr::pow_rational(x, exact_rational(3, 2)).expect("variable rational power"),
    ]);
    let checked = check_reduction(
        &source,
        ReductionCandidate::new(explicit, Vec::new(), Vec::new()),
        &variable,
    );
    assert_eq!(checked, Err(ReductionCheckError::UnsupportedVerification));
}

#[test]
fn checker_does_not_infer_relations_between_distinct_logarithm_atoms() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");
    let log_x_squared = Expr::apply("log", [x_squared.clone()]);
    let log_abs_x = Expr::log_abs(x.clone());
    let source = Expr::mul([
        Expr::integer(2),
        log_abs_x,
        Expr::pow(x.clone(), BigInt::from(-1)).expect("reciprocal x"),
    ]);
    let explicit = Expr::mul([
        Expr::rational(1, 4).expect("quarter"),
        Expr::pow(log_x_squared, BigInt::from(2)).expect("log square"),
    ]);
    let result = check_reduction(
        &source,
        ReductionCandidate::new(
            explicit,
            Vec::new(),
            vec![DomainCondition::NonZero(x.clone()), positive(x_squared)],
        ),
        &variable,
    );
    assert_eq!(result, Err(ReductionCheckError::InvalidIdentity));
}

#[test]
fn reduction_checker_removes_a_nonzero_power_guard_implied_by_its_base() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");
    let source = Expr::mul([
        Expr::integer(2),
        Expr::pow(x.clone(), BigInt::from(-1)).expect("reciprocal x"),
    ]);
    let explicit = Expr::log_abs(x_squared.clone());
    let candidate = ReductionCandidate::new(
        explicit,
        Vec::new(),
        vec![DomainCondition::NonZero(x.clone())],
    );

    let checked = check_reduction(&source, candidate, &variable)
        .expect("the exact derivative identity holds away from x=0");

    assert_eq!(
        checked.validity_conditions(),
        &[DomainCondition::NonZero(x)]
    );
}

#[test]
fn checker_reports_work_power_and_residual_limits_separately() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let residual = ResidualIntegral::new(BigRational::one(), x.clone());

    let limits = IntegrationReductionLimits {
        max_work: 0,
        ..IntegrationReductionLimits::default()
    };
    let work_exhausted = check_reduction_with_limits(
        &x,
        ReductionCandidate::new(Expr::integer(0), vec![residual.clone()], Vec::new()),
        &variable,
        limits,
    );
    assert_eq!(
        work_exhausted,
        Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::Work
        )),
    );

    let cube = Expr::pow(x.clone(), BigInt::from(3)).expect("cube");
    let limits = IntegrationReductionLimits {
        max_integer_power: 2,
        ..IntegrationReductionLimits::default()
    };
    let power_exhausted = check_reduction_with_limits(
        &cube,
        ReductionCandidate::new(
            Expr::integer(0),
            vec![ResidualIntegral::new(BigRational::one(), cube.clone())],
            Vec::new(),
        ),
        &variable,
        limits,
    );
    assert_eq!(
        power_exhausted,
        Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::IntegerPower
        )),
    );

    let limits = IntegrationReductionLimits {
        max_residuals: 0,
        ..IntegrationReductionLimits::default()
    };
    let residual_limit = check_reduction_with_limits(
        &x,
        ReductionCandidate::new(Expr::integer(0), vec![residual], Vec::new()),
        &variable,
        limits,
    );
    assert_eq!(
        residual_limit,
        Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::ResidualCount
        )),
    );
}

#[test]
fn native_executor_reports_recursion_exhaustion_and_defers_self_residual() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let log_x = Expr::apply("log", [x.clone()]);
    let squared = Expr::mul([
        x.clone(),
        Expr::pow(log_x.clone(), BigInt::from(2)).expect("square log"),
    ]);
    let limits = IntegrationReductionLimits {
        max_recursion_depth: 0,
        ..IntegrationReductionLimits::default()
    };
    let exhausted = integrate_native_with_limits(&squared, &variable, limits);
    assert_eq!(
        exhausted.outcome(),
        &Err(NativeIntegrationFailure::RecursionDepthExceeded)
    );

    let cyclic = check_reduction(
        &log_x,
        ReductionCandidate::new(
            Expr::integer(0),
            vec![ResidualIntegral::new(BigRational::one(), log_x.clone())],
            vec![positive(x.clone())],
        ),
        &variable,
    )
    .expect("identity with an unresolved self residual is valid");
    let self_residual_execution =
        resolve_checked_reduction(cyclic, &variable, IntegrationReductionLimits::default());
    assert_eq!(
        self_residual_execution.outcome(),
        &Err(NativeIntegrationFailure::UnresolvedResidual),
        "an active input with a no-op residual remains unresolved when no later native strategy applies"
    );
}

#[test]
fn unresolved_noncyclic_residual_is_not_reported_as_completed() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let log_x = Expr::apply("log", [x.clone()]);
    let log_abs_x = Expr::log_abs(x.clone());
    let source = Expr::add([log_x.clone(), log_abs_x.clone()]);
    let checked = check_reduction(
        &source,
        ReductionCandidate::new(
            Expr::integer(0),
            vec![
                ResidualIntegral::new(BigRational::one(), log_x),
                ResidualIntegral::new(BigRational::one(), log_abs_x),
            ],
            vec![positive(x)],
        ),
        &variable,
    )
    .expect("the finite residual identity is checked");
    let execution =
        resolve_checked_reduction(checked, &variable, IntegrationReductionLimits::default());
    assert_eq!(
        execution.outcome(),
        &Err(NativeIntegrationFailure::UnresolvedResidual)
    );
}

#[test]
fn rational_residual_composition_accumulates_all_source_and_backend_conditions() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let x_minus_one = Expr::add([x.clone(), Expr::integer(-1)]);
    let denominator = Expr::mul([x.clone(), x_minus_one.clone()]);
    let extra = DomainCondition::predicate("test::accumulated", [x.clone()]);
    let source = Expr::pow(denominator, BigInt::from(-1))
        .expect("rational reciprocal")
        .with_domain_condition(extra.clone());
    let execution = integrate_native(&source, &variable);
    assert_exact_completion(&source, &variable, &execution);
    let certificate = complete(&execution);
    let conditions = certificate.validity_conditions();
    assert!(conditions.contains(&DomainCondition::NonZero(x.clone())));
    assert!(conditions.contains(&DomainCondition::NonZero(x_minus_one)));
    assert!(conditions.contains(&extra));
    assert_eq!(conditions.len(), 3);
    assert!(execution.trace().iter().any(|event| matches!(
        event,
        NativeIntegrationTrace::ResidualResolved {
            method: ResidualResolutionMethod::RationalBackend,
            ..
        }
    )));
}

#[test]
fn residual_replacement_composes_checked_contributions() {
    let variable = Symbol::new("x");
    let x = symbol("x");
    let log_x = Expr::apply("log", [x.clone()]);
    let source = Expr::mul([x.clone(), log_x.clone()]);
    let explicit = Expr::mul([
        Expr::rational(1, 2).expect("half"),
        Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
        log_x,
    ]);
    let parent = check_reduction(
        &source,
        ReductionCandidate::new(
            explicit,
            vec![ResidualIntegral::new(exact_rational(-1, 2), x.clone())],
            vec![positive(x.clone())],
        ),
        &variable,
    )
    .expect("by-parts candidate independently checked");
    let child = check_reduction(
        &x,
        ReductionCandidate::new(
            Expr::mul([
                Expr::rational(1, 2).expect("half"),
                Expr::pow(x.clone(), BigInt::from(2)).expect("square"),
            ]),
            Vec::new(),
            Vec::new(),
        ),
        &variable,
    )
    .expect("polynomial antiderivative independently checked");
    let composed = crate::math::replace_residual_with_reduction(
        &parent,
        0,
        &child,
        &variable,
        IntegrationReductionLimits::default(),
    )
    .expect("composition is checked against original source");
    assert!(composed.residuals().is_empty());
    assert_exact_completion(
        &source,
        &variable,
        &resolve_checked_reduction(composed, &variable, IntegrationReductionLimits::default()),
    );
}
