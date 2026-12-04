use symrs::math::parse_mathematica;
use symrs_core::Symbol;
use symrs_integrate::{
    IntegrateOptions, IntegrateOutcome, NumericVerification, VerificationMode, integrate_rubi_ir,
};

#[test]
fn direct_rubi_source_witnesses_are_symbolically_and_numerically_certified() {
    let x = Symbol::new("x");
    let options = IntegrateOptions::default()
        .with_trace(true)
        .with_verification(VerificationMode::Both);
    for (input, first_rule, recursive_rule) in [
        (
            "Cos[Log[3*x^4]]^2/x",
            "3 Logarithms/3.5 Miscellaneous logarithms.m:46",
            "4 Trig functions/4.1 Sine/4.1.0.1 (a sin)^m (b trg)^n.m:4",
        ),
        (
            "x*Sin[2*x]*Sec[x]",
            "4 Trig functions/4.7 Miscellaneous/4.7.6 (c+d x)^m trig(a+b x)^n trig(a+b x)^p.m:31",
            "4 Trig functions/4.7 Miscellaneous/4.7.5 Inert trig functions.m:74",
        ),
    ] {
        let integrand = parse_mathematica(input).unwrap();
        let result = integrate_rubi_ir(&integrand, &x, options);
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{input}: {result:?}"
        );
        let mut steps = result.trace().unwrap().steps();
        assert_eq!(steps.next().unwrap().rule_id(), first_rule, "{input}");
        assert!(
            steps.any(|step| step.rule_id() == recursive_rule),
            "{input}"
        );
        let evidence = result.verification().unwrap();
        assert_eq!(evidence.symbolic_certified(), Some(true), "{input}");
        assert!(
            matches!(evidence.numeric(), Some(NumericVerification::Passed { .. })),
            "{input}"
        );
    }
}
