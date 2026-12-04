use super::*;
use crate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate};

#[test]
fn product_to_sum_accepts_distinct_offsets_and_zero_difference_slope() {
    let bx = Expr::mul([Expr::integer(3), Expr::symbol("t")]);
    let u = Expr::add([Expr::integer(2), bx.clone()]);
    let v = Expr::add([Expr::integer(-1), bx]);
    let integrand = Expr::mul([Sin.at(&u), Cos.at(&v)]);
    let options = IntegrateOptions::default()
        .with_trace(true)
        .with_verification(VerificationMode::Both);
    let result = integrate(&integrand, &Symbol::new("t"), &options).unwrap();
    assert!(
        matches!(result.outcome(), IntegrateOutcome::Solved(_)),
        "{result:?}"
    );
    assert!(result.verification().unwrap().is_verified(), "{result:?}");
    assert_eq!(
        result.trace().unwrap().steps().next().unwrap().rule_id(),
        "sin-times-cos-affine"
    );
}
#[test]
fn new_trig_families_are_solved_and_verified() {
    let x = Expr::symbol("x");
    let sin = Sin.at(&x);
    let cos = Cos.at(&x);
    let tan = Tan.at(&x);
    let cot = Cot.at(&x);
    let sec = Sec.at(&x);
    let csc = Csc.at(&x);
    let u = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(2), x.clone()])]);
    let reciprocal = |denominator: Expr| pow(denominator, -1);
    let cases = vec![
        (
            "sine arctan",
            reciprocal(Expr::add([Expr::integer(2), sin.clone()])),
            "half-angle-sine-linear",
        ),
        (
            "sine log",
            reciprocal(Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), sin.clone()]),
            ])),
            "half-angle-sine-linear",
        ),
        (
            "sine double root",
            reciprocal(Expr::add([Expr::integer(1), sin.clone()])),
            "half-angle-sine-linear",
        ),
        (
            "cosine arctan",
            reciprocal(Expr::add([Expr::integer(2), cos.clone()])),
            "half-angle-cosine-linear",
        ),
        (
            "cosine log",
            reciprocal(Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), cos.clone()]),
            ])),
            "half-angle-cosine-linear",
        ),
        (
            "cosine constant double root",
            reciprocal(Expr::add([Expr::integer(1), cos.clone()])),
            "half-angle-cosine-linear",
        ),
        (
            "mixed arctan",
            reciprocal(Expr::add([
                Expr::integer(3),
                Expr::mul([Expr::integer(2), sin.clone()]),
                cos.clone(),
            ])),
            "half-angle-sine-cosine-arctan",
        ),
        (
            "mixed linear log",
            reciprocal(Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), sin.clone()]),
                cos.clone(),
            ])),
            "half-angle-sine-cosine-log",
        ),
        (
            "mixed double root",
            reciprocal(Expr::add([
                Expr::integer(5),
                Expr::mul([Expr::integer(3), sin.clone()]),
                Expr::mul([Expr::integer(4), cos.clone()]),
            ])),
            "half-angle-sine-cosine-double-root",
        ),
        (
            "quadratic tangent arctan",
            reciprocal(Expr::add([
                Expr::mul([Expr::integer(2), pow(sin.clone(), 2)]),
                Expr::mul([Expr::integer(3), pow(cos.clone(), 2)]),
            ])),
            "half-angle-sin2-cos2",
        ),
        (
            "quadratic tangent log",
            reciprocal(Expr::add([
                Expr::mul([Expr::integer(2), pow(sin.clone(), 2)]),
                Expr::mul([Expr::integer(-3), pow(cos.clone(), 2)]),
            ])),
            "half-angle-sin2-cos2",
        ),
        (
            "quadratic sine monomial",
            reciprocal(Expr::mul([Expr::integer(3), pow(sin.clone(), 2)])),
            "half-angle-sin2-offset",
        ),
        (
            "quadratic cosine monomial",
            reciprocal(Expr::mul([Expr::integer(3), pow(cos.clone(), 2)])),
            "half-angle-cos2-offset",
        ),
        (
            "affine half angle",
            reciprocal(Expr::add([Expr::integer(2), Sin.at(&u)])),
            "half-angle-sine-linear",
        ),
        (
            "monomial sine",
            Expr::mul([x.clone(), Sin.at(&u)]),
            "monomial-times-sin-affine",
        ),
        (
            "monomial cosine",
            Expr::mul([pow(x.clone(), 3), Cos.at(&u)]),
            "monomial-times-cos-affine",
        ),
        (
            "sine negative cosine positive",
            Expr::mul([pow(sin.clone(), -2), cos.clone()]),
            "sin-cos-cot-csc-bridge",
        ),
        (
            "sine positive cosine negative",
            Expr::mul([sin.clone(), pow(cos.clone(), -2)]),
            "sin-cos-tan-sec-bridge",
        ),
        (
            "both reciprocal",
            Expr::mul([pow(sin.clone(), -2), pow(cos.clone(), -1)]),
            "sin-cos-sec-csc-bridge",
        ),
        (
            "tan signed secant",
            Expr::mul([pow(tan.clone(), 3), pow(sec.clone(), -3)]),
            "tan-sec-signed-power",
        ),
        (
            "tan unit index",
            Expr::mul([pow(tan.clone(), 2), pow(sec.clone(), -1)]),
            "tan-sec-unit-index",
        ),
        (
            "tan sign bridge",
            Expr::mul([pow(tan.clone(), -2), pow(sec.clone(), 3)]),
            "tan-sec-sign-bridge",
        ),
        (
            "cot signed cosecant",
            Expr::mul([pow(cot.clone(), 3), pow(csc.clone(), -3)]),
            "cot-csc-signed-power",
        ),
        (
            "cot unit index",
            Expr::mul([pow(cot.clone(), 2), pow(csc.clone(), -1)]),
            "cot-csc-unit-index",
        ),
        (
            "cot sign bridge",
            Expr::mul([pow(cot.clone(), -2), pow(csc.clone(), 3)]),
            "cot-csc-sign-bridge",
        ),
        (
            "secant cosecant",
            Expr::mul([pow(sec.clone(), 2), pow(csc.clone(), 3)]),
            "sec-csc-same-affine-powers",
        ),
        (
            "secant cosecant sign bridge",
            Expr::mul([pow(sec.clone(), -2), pow(csc.clone(), 3)]),
            "sec-csc-sign-bridge",
        ),
    ];
    let options = IntegrateOptions::default()
        .with_trace(true)
        .with_verification(VerificationMode::Both);
    let mut failures = Vec::new();
    for (name, integrand, rule) in cases {
        match integrate(&integrand, &Symbol::new("x"), &options) {
            Ok(result) => {
                let solved = matches!(result.outcome(), IntegrateOutcome::Solved(_));
                let verified = result
                    .verification()
                    .is_some_and(|report| report.is_verified());
                let first = result
                    .trace()
                    .and_then(|trace| trace.steps().next())
                    .map(|step| step.rule_id());
                if !solved || !verified || first != Some(rule) {
                    failures.push(format!(
                        "{name}: solved={solved} verified={verified} rule={first:?} result={result:?}"
                    ));
                }
            }
            Err(error) => failures.push(format!("{name}: {error}")),
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
