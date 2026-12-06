use symrs_core::{
    Expr, Symbol,
    pattern::{ExprHead, Pattern},
};
use symrs_integrate::{
    CompiledRule, IntegrateLimits, IntegrateOptions, IntegrateOutcome, IntegrateStop,
    NumericVerification, RulePlan, VerificationMode, integ_rule, integrate, integrate_batch,
    integrate_with_rules, rule_set, verify,
};

fn traced() -> IntegrateOptions {
    IntegrateOptions::default().with_trace(true)
}

fn literal_x(x: &Symbol) -> Pattern {
    Pattern::Literal(Expr::symbol(x.name()))
}

#[test]
fn trace_is_preorder_and_captures_immediate_rewrites() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let input = Expr::add([Expr::integer(2), x.clone()]);
    let result = integrate(&input, &variable, &traced()).unwrap();
    assert!(matches!(result.outcome(), IntegrateOutcome::Solved(_)));
    assert_eq!(result.stop(), None);
    let steps: Vec<_> = result.trace().unwrap().steps().collect();
    assert_eq!(
        steps
            .iter()
            .map(|s| (s.rule_id(), s.depth()))
            .collect::<Vec<_>>(),
        [("linearity", 0), ("constant", 1), ("power", 1)]
    );
    assert_eq!(steps[0].input(), &input);
    assert_eq!(steps[0].bindings().collect::<Vec<_>>(), [("sum", &input)]);
    assert_eq!(
        steps[0].output(),
        &Expr::add([
            Expr::apply("Integrate", [Expr::integer(2), x.clone()]),
            Expr::apply("Integrate", [x, Expr::symbol("x")]),
        ])
    );
    assert_eq!(steps[0].priority(), 950);
}

const BROAD: &[CompiledRule] = &[integ_rule!(
    "wild",
    0,
    |_| Pattern::Blank { head: None },
    |_| Some(RulePlan::new(Expr::integer(0)))
)];
const SPECIFIC: &[CompiledRule] = &[
    integ_rule!("first", 90, literal_x, |input| Some(RulePlan::new(
        input.x()
    ))),
    integ_rule!("second", 90, literal_x, |_| Some(RulePlan::new(
        Expr::integer(2)
    ))),
    integ_rule!("guard-reject", 100, literal_x, |_| None),
];
rule_set!(static ORDERED = BROAD, SPECIFIC);

#[test]
fn downvalues_use_const_rank_then_declaration_order_not_registration_order() {
    let x = Expr::symbol("t");
    let t = Symbol::new("t");
    let result = integrate_with_rules(&x, &t, &traced(), &ORDERED).unwrap();
    assert_eq!(result.outcome(), &IntegrateOutcome::Solved(x));
    let step = result.trace().unwrap().steps().next().unwrap();
    assert_eq!((step.rule_id(), step.priority()), ("first", 90));
}

#[test]
fn conditional_matching_tries_another_ac_binding_before_the_next_rule() {
    let rules = rule_set![
        &[integ_rule!(
            "ac",
            100,
            |_| Pattern::Node {
                head: ExprHead::Add,
                args: ["a", "b"]
                    .map(|name| Pattern::Capture {
                        name: name.into(),
                        pattern: Box::new(Pattern::Blank { head: None }),
                    })
                    .into(),
            },
            |input| (input.binding("a") == &input.x())
                .then(|| RulePlan::new(input.binding("b").clone()))
        )],
        BROAD
    ];
    let variable = Symbol::new("t");
    let x = Expr::symbol("t");
    let input = Expr::add([Expr::integer(5), x.clone()]);
    let result = integrate_with_rules(&input, &variable, &traced(), &rules).unwrap();
    assert_eq!(
        result.outcome(),
        &IntegrateOutcome::Solved(Expr::integer(5))
    );
    let trace = result.trace().unwrap();
    assert_eq!(
        trace.steps().next().unwrap().bindings().next(),
        Some(("a", &x))
    );
}

#[test]
fn budgets_preserve_partial_work_or_return_typed_stop() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let input = Expr::add([Expr::integer(2), x.clone()]);
    for (limits, reason, partial) in [
        (
            IntegrateLimits::new(0, 100, 8),
            IntegrateStop::DepthLimit,
            true,
        ),
        (
            IntegrateLimits::new(4, 100, 2),
            IntegrateStop::StepLimit,
            true,
        ),
        (
            IntegrateLimits::new(4, 100, 0),
            IntegrateStop::StepLimit,
            false,
        ),
        (
            IntegrateLimits::new(4, 1, 8),
            IntegrateStop::NodeLimit,
            false,
        ),
        (
            IntegrateLimits::default().with_match_states(0),
            IntegrateStop::MatchLimit,
            false,
        ),
    ] {
        let result = integrate(&input, &variable, &traced().with_limits(limits)).unwrap();
        assert_eq!(result.stop(), Some(reason));
        if partial {
            assert!(matches!(result.outcome(), IntegrateOutcome::Partial(_)));
        } else {
            assert_eq!(result.outcome(), &IntegrateOutcome::Unsolved);
        }
        assert!(result.verification().is_none());
    }
    let partial = integrate(
        &input,
        &variable,
        &traced().with_limits(IntegrateLimits::new(4, 100, 2)),
    )
    .unwrap();
    let expected = Expr::add([
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::apply("Integrate", [x.clone(), x]),
    ]);
    assert_eq!(partial.outcome(), &IntegrateOutcome::Partial(expected));
}

#[test]
fn detects_cycle_in_algebraic_value_not_guarded_wrapper() {
    let rules = rule_set![&[integ_rule!(
        "loop",
        0,
        |_| Pattern::Blank { head: None },
        |input| Some(RulePlan::integral(input.expression().clone()))
    )]];
    let input = Expr::pow(Expr::symbol("x"), -1).unwrap();
    let variable = Symbol::new("x");
    assert!(!input.domain_conditions().is_empty());
    let result = integrate_with_rules(&input, &variable, &traced(), &rules).unwrap();
    assert_eq!(result.outcome(), &IntegrateOutcome::Unsolved);
    assert_eq!(result.stop(), Some(IntegrateStop::Cycle));
    let trace = result.trace().unwrap();
    assert_eq!(trace.steps().len(), 1);
    assert!(
        trace
            .steps()
            .next()
            .unwrap()
            .input()
            .domain_conditions()
            .is_empty()
    );
}

#[test]
fn unknown_function_is_unsolved_but_linearity_keeps_known_terms() {
    let variable = Symbol::new("t");
    let x = Expr::symbol("t");
    let opaque = Expr::apply("opaque", [x.clone()]);
    let result = integrate(&opaque, &variable, &traced()).unwrap();
    assert_eq!(result.outcome(), &IntegrateOutcome::Unsolved);
    assert_eq!(result.stop(), Some(IntegrateStop::NoRule));
    let expression = Expr::add([x, opaque]);
    let result = integrate(&expression, &variable, &traced()).unwrap();
    assert!(matches!(result.outcome(), IntegrateOutcome::Partial(_)));
    assert_eq!(result.stop(), Some(IntegrateStop::NoRule));
}

#[test]
fn verifier_reports_certification_mismatch_and_insufficient_samples_separately() {
    let x = Symbol::new("x");
    let expression = Expr::symbol("x");
    let valid = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        Expr::pow(expression.clone(), 2).unwrap(),
    ]);
    let report = verify(&expression, &valid, &x, VerificationMode::Both).unwrap();
    assert_eq!(report.symbolic_certified(), Some(true));
    assert!(
        matches!(report.numeric(), Some(NumericVerification::Passed { samples, .. }) if samples >= 3)
    );
    let mismatch = verify(&expression, &expression, &x, VerificationMode::Both).unwrap();
    assert_eq!(mismatch.symbolic_certified(), Some(false));
    assert!(matches!(
        mismatch.numeric(),
        Some(NumericVerification::Mismatch { .. })
    ));
    assert!(!mismatch.is_verified());
    let unknown = Expr::apply("opaque", [expression.clone()]);
    let inconclusive = verify(&expression, &unknown, &x, VerificationMode::Numeric).unwrap();
    assert_eq!(
        inconclusive.numeric(),
        Some(NumericVerification::Inconclusive { samples: 0 })
    );
    assert!(verify(&expression, &valid, &x, VerificationMode::Off).is_none());
}

#[test]
fn exact_verifier_handles_angle_identities_without_assuming_a_radical_sign() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let sine = Expr::apply("sin", [x.clone()]);
    let cosine = Expr::apply("cos", [x.clone()]);
    let double = Expr::apply("cos", [Expr::mul([Expr::integer(2), x.clone()])]);
    let product = Expr::mul([sine, cosine]);
    let circular = verify(&double, &product, &variable, VerificationMode::Symbolic).unwrap();
    assert_eq!(circular.symbolic_certified(), Some(true));

    let square = Expr::pow(x, 2).unwrap();
    let root =
        Expr::pow_rational(square, num_rational::BigRational::new(1.into(), 2.into())).unwrap();
    let branch = verify(&Expr::integer(1), &root, &variable, VerificationMode::Both).unwrap();
    assert_eq!(branch.symbolic_certified(), Some(false));
    assert!(matches!(
        branch.numeric(),
        Some(NumericVerification::Mismatch { .. })
    ));
}

#[test]
fn rayon_batch_preserves_mixed_variables_traces_and_evidence() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let expressions: Vec<_> = (0..96)
        .map(|i| {
            let var = if i % 2 == 0 { &x } else { &t };
            let variable_expr = Expr::symbol(var.name());
            (
                Expr::add([
                    Expr::integer(i),
                    Expr::pow(variable_expr, i % 7 + 1).unwrap(),
                ]),
                var,
            )
        })
        .collect();
    let batch: Vec<_> = expressions.iter().map(|(expr, var)| (expr, *var)).collect();
    let options = traced().with_verification(VerificationMode::Both);
    let serial = integrate_batch(&batch, &options.with_parallel_threshold(usize::MAX));
    assert!(integrate_batch(&[], &options).is_empty());
    assert!(serial.iter().all(|result| {
        result
            .as_ref()
            .unwrap()
            .verification()
            .unwrap()
            .is_verified()
    }));
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let parallel =
            pool.install(|| integrate_batch(&batch, &options.with_parallel_threshold(1)));
        assert_eq!(serial, parallel);
    }
}
