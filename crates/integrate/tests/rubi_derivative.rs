use symrs::math::parse_mathematica;
use symrs_core::{Expr, Symbol};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate_rubi_ir};

const DIRECT: &str = "9 Miscellaneous/9.1 Derivative integration rules.m:23";
const AFFINE: &str = "9 Miscellaneous/9.3 Miscellaneous integration rules.m:421";
const SINE_IBP_NEGATIVE: &str = "9 Miscellaneous/9.1 Derivative integration rules.m:53";

#[test]
fn rubi_9_1_lowers_the_order_of_an_opaque_unary_derivative() {
    let primitive = certified_primitive("Derivative[3][f][x]", &[DIRECT]);
    assert_eq!(primitive, parse_mathematica("Derivative[2][f][x]").unwrap());
}

#[test]
fn rubi_9_3_normalizes_an_affine_derivative_before_9_1_integration() {
    let primitive = certified_primitive("Derivative[3][f][1 + 2*x]", &[AFFINE, DIRECT]);
    let expected = parse_mathematica("Derivative[2][f][1 + 2*x]/2").unwrap();
    assert_eq!(primitive, expected);
}

#[test]
fn rubi_9_3_certifies_an_opaque_first_derivative_at_an_affine_argument() {
    let primitive = certified_primitive("Derivative[1][f][2 + 3*x]", &[AFFINE, DIRECT]);
    assert_eq!(primitive, parse_mathematica("f[2 + 3*x]/3").unwrap());
}

#[test]
fn rubi_9_1_integrates_a_negative_derivative_order_by_parts() {
    certified_primitive("Sin[x]*Derivative[-1][Sin][x]", &[SINE_IBP_NEGATIVE]);
}

#[test]
fn rubi_9_3_declines_derivative_normalization_without_fixed_parameters_and_nonzero_slope() {
    let variable = Symbol::new("x");
    let options = IntegrateOptions::default().with_trace(true);
    for input in [
        "Derivative[3][f][a + b*x]",
        "Derivative[x][f][1 + 2*x]",
        "Derivative[3][x][1 + 2*x]",
    ] {
        let integrand = parse_mathematica(input).unwrap();
        let result = integrate_rubi_ir(&integrand, &variable, options);
        assert!(
            result
                .trace()
                .unwrap()
                .steps()
                .all(|step| step.rule_id() != AFFINE),
            "unexpected affine normalization for {input}",
        );
    }
}

fn certified_primitive(input: &str, rules: &[&str]) -> Expr {
    let integrand = parse_mathematica(input).unwrap();
    let options = IntegrateOptions::default()
        .with_trace(true)
        .with_verification(VerificationMode::Symbolic);
    let result = integrate_rubi_ir(&integrand, &Symbol::new("x"), options);
    let IntegrateOutcome::Solved(primitive) = result.outcome() else {
        panic!("{input}: expected a complete primitive, got {result:?}");
    };
    let mut trace = result.trace().unwrap().steps();
    for (depth, &rule) in rules.iter().enumerate() {
        let step = trace.next().expect("expected rewrite");
        assert_eq!(step.rule_id(), rule, "{input}");
        assert_eq!(step.depth(), depth, "{input}");
    }
    assert_eq!(
        result.verification().unwrap().symbolic_certified(),
        Some(true),
        "{input} -> {primitive}",
    );
    primitive.clone()
}
