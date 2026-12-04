use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{
    CodegenError, CompiledEvaluator, emit_optimized_c, emit_optimized_rust, generate_c_source,
    generate_rust_source,
};
use crate::math::numeric::eval_optimize::optimize_for_evaluation;
use crate::math::{BinaryPrecision, HighPrecisionReal};
use crate::{DomainCondition, Expr, Symbol};

fn fixture_expression() -> Expr {
    let x = Expr::symbol("x");
    Expr::add([
        Expr::apply("log", [x.clone()]),
        Expr::pow(x.clone(), 2).expect("small integer exponent"),
        Expr::rational(1, 2).expect("nonzero denominator"),
    ])
}

fn precision() -> BinaryPrecision {
    BinaryPrecision::new(192).expect("valid test precision")
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

#[test]
fn generated_fixture_is_exact_and_matches_compiled_evaluation() {
    let expression = fixture_expression();
    let source = generate_rust_source(&expression).expect("fixture is supported");
    assert_eq!(source, include_str!("codegen_fixture.rs.txt"));
    assert_eq!(
        source,
        generate_rust_source(&expression).expect("same source")
    );

    let value =
        super::codegen_fixture::symrs_codegen_evaluate(0.5).expect("positive logarithm argument");
    let bindings = BTreeMap::from([(
        Symbol::new("x"),
        HighPrecisionReal::from_rational(&rational(1, 2), precision())
            .expect("finite rational binding"),
    )]);
    let expected = CompiledEvaluator::compile(&expression)
        .expect("compiles")
        .evaluate_real(&bindings, precision())
        .expect("valid domain")
        .to_f64()
        .expect("fits binary64");
    assert!((value - expected).abs() < 1.0e-14);
    assert_eq!(
        super::codegen_fixture::symrs_codegen_evaluate(-0.5),
        Err(super::codegen_fixture::CodegenRuntimeError::DomainViolation)
    );
}

#[test]
fn constant_only_c_output_has_valid_prototypes() {
    let expression = Expr::integer(5);
    let checked = generate_c_source(&expression).expect("constant supported");
    assert!(
        checked
            .lines()
            .any(|line| line == "int symrs_codegen_evaluate(double *out) {")
    );

    let program = optimize_for_evaluation(&expression).expect("constant optimizes");
    let optimized = emit_optimized_c(&program, "constant").expect("valid function name");
    assert!(
        optimized
            .lines()
            .any(|line| line == "double constant(void) {")
    );
}

#[test]
fn c_output_has_stable_parameter_order_and_simple_exact_guard() {
    let expression = Expr::add([Expr::apply("log", [Expr::symbol("z")]), Expr::symbol("a")]);
    let source = generate_c_source(&expression).expect("direct symbol guard is exact");
    let expected = r#"#include <math.h>
#include <stddef.h>

enum symrs_codegen_status {
    SYMRS_CODEGEN_OK = 0,
    SYMRS_CODEGEN_DOMAIN_ERROR = 1,
    SYMRS_CODEGEN_INVALID_INPUT = 2,
    SYMRS_CODEGEN_NONFINITE_RESULT = 3,
    SYMRS_CODEGEN_BAD_OUTPUT = 4
};

int symrs_codegen_evaluate(double x0, double x1, double *out) {
    if (out == NULL) {
        return SYMRS_CODEGEN_BAD_OUTPUT;
    }
    if (!isfinite(x0)) {
        return SYMRS_CODEGEN_INVALID_INPUT;
    }
    if (!isfinite(x1)) {
        return SYMRS_CODEGEN_INVALID_INPUT;
    }
    double r0 = x0;
    double r1 = x1;
    if (r1 <= 0.0) {
        return SYMRS_CODEGEN_DOMAIN_ERROR;
    } /* exact guard for register 2 */
    double r2 = log(r1);
    double r3 = r0 + r2;
    if (!isfinite(r3)) {
        return SYMRS_CODEGEN_NONFINITE_RESULT;
    }
    *out = r3;
    return SYMRS_CODEGEN_OK;
}
"#;
    assert_eq!(source, expected);
    assert!(source.contains("int symrs_codegen_evaluate(double x0, double x1, double *out)"));
    assert!(source.contains("if (r1 <= 0.0)"));
    assert_eq!(source, generate_c_source(&expression).expect("same source"));
}

#[test]
fn rejects_unknown_function_heads() {
    let fallback = Expr::apply("unsupported_function", [Expr::symbol("x")]);
    assert_eq!(
        generate_rust_source(&fallback),
        Err(CodegenError::UnsupportedExpression)
    );
}

#[test]
fn rejects_unsupported_function_arities() {
    let wrong_arity = Expr::apply("sin", [Expr::symbol("x"), Expr::symbol("y")]);
    assert_eq!(
        generate_rust_source(&wrong_arity),
        Err(CodegenError::UnsupportedExpression)
    );
}

#[test]
fn rejects_explicitly_guarded_expressions() {
    let x = Expr::symbol("x");
    let guarded = x.with_domain_condition(DomainCondition::NonZero(Expr::symbol("y")));
    assert_eq!(
        generate_rust_source(&guarded),
        Err(CodegenError::UnsupportedExpression)
    );
}

#[test]
fn rejects_negative_powers_which_compile_to_fallback() {
    let reciprocal = Expr::pow(Expr::symbol("x"), -1).expect("small exponent");
    assert_eq!(
        generate_rust_source(&reciprocal),
        Err(CodegenError::UnsupportedExpression)
    );
    assert_eq!(
        generate_c_source(&reciprocal),
        Err(CodegenError::UnsupportedExpression)
    );
}

#[test]
fn rejects_unrepresentable_compound_guards() {
    let compound_guard = Expr::apply("log", [Expr::add([Expr::symbol("x"), Expr::integer(1)])]);
    let error = CodegenError::UnrepresentableExactGuard {
        backend: "Rust",
        function: "log",
    };
    assert_eq!(generate_rust_source(&compound_guard), Err(error.clone()));
    assert_eq!(
        generate_c_source(&compound_guard),
        Err(CodegenError::UnrepresentableExactGuard {
            backend: "C",
            function: "log",
        })
    );
}

#[test]
fn rejects_rationals_outside_binary64_range() {
    let tiny = BigRational::new(BigInt::from(1), BigInt::from(1) << 2_000);
    let expression = Expr::from_rational(tiny).expect("valid exact rational");
    assert!(matches!(
        generate_rust_source(&expression),
        Err(CodegenError::UnrepresentableRational { .. })
    ));
}

#[test]
fn source_order_does_not_depend_on_hash_iteration() {
    let expression = Expr::add([Expr::symbol("z"), Expr::symbol("a"), Expr::symbol("m")]);
    let first = generate_rust_source(&expression).expect("supported");
    let second = generate_rust_source(&expression).expect("supported");
    assert_eq!(first, second);
    let c = generate_c_source(&expression).expect("C output is supported");
    assert!(c.contains("double x0"));
    assert!(c.contains("double x1"));
    assert!(c.contains("double x2"));
}

fn expanded_quartic() -> Expr {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let base = Expr::add([x, y, z, Expr::integer(1)]);
    let powered = Expr::pow(base, 4).expect("supported exponent");
    crate::math::Polynomial::from_expr(&powered)
        .expect("expanded polynomial")
        .to_expr()
}

#[test]
fn optimized_codegen_reduces_multiplication_operators() {
    let expression = expanded_quartic();
    let program = optimize_for_evaluation(&expression).expect("optimizes");
    let rust = emit_optimized_rust(&program, "symrs_optimized_evaluate").expect("valid name");
    let c = emit_optimized_c(&program, "symrs_optimized_evaluate").expect("valid name");
    assert!(rust.contains("pub fn symrs_optimized_evaluate("));
    assert!(c.contains("double symrs_optimized_evaluate("));
    let naive = generate_rust_source(&expression).expect("naive codegen supports the sum");
    assert!(rust.matches('*').count() < naive.matches('*').count());
    assert!(c.matches('*').count() < naive.matches('*').count());
}

#[test]
fn optimized_codegen_is_deterministic() {
    let expression = expanded_quartic();
    let program = optimize_for_evaluation(&expression).expect("optimizes");
    assert_eq!(
        emit_optimized_rust(&program, "evaluate").expect("valid name"),
        emit_optimized_rust(&program, "evaluate").expect("valid name")
    );
    assert_eq!(
        emit_optimized_c(&program, "evaluate").expect("valid name"),
        emit_optimized_c(&program, "evaluate").expect("valid name")
    );
}

#[test]
fn optimized_codegen_rejects_invalid_function_names() {
    let program = optimize_for_evaluation(&Expr::symbol("x")).expect("optimizes");
    assert!(matches!(
        emit_optimized_rust(&program, "1bad"),
        Err(CodegenError::InvalidFunctionName { .. })
    ));
    assert!(matches!(
        emit_optimized_c(&program, "bad name"),
        Err(CodegenError::InvalidFunctionName { .. })
    ));
}

#[test]
fn negative_power_lowers_reciprocal_first_and_small_c_powers_avoid_pow() {
    assert_eq!(super::rust_power(0, -3), "(1.0_f64 / r0).powi(3)");
    assert_eq!(super::rust_power(0, -1), "(1.0_f64 / r0)");
    assert_eq!(super::rust_power(0, 2), "r0.powi(2)");
    assert_eq!(
        super::c_power(0, -3),
        "((1.0 / r0) * (1.0 / r0) * (1.0 / r0))"
    );
    assert_eq!(super::c_power(0, -4), "pow(1.0 / r0, 4.0)");
    assert_eq!(super::c_power(0, 2), "(r0 * r0)");

    // Verify (-2^348)^(-3) = -2^-1044 yields exact IEEE-754 subnormal bits.
    let x_val = -(2.0_f64.powi(348));
    let exact_bits: u64 = 0x8000_0000_4000_0000;
    let recip_first = (1.0_f64 / x_val).powi(3);
    assert_eq!(recip_first.to_bits(), exact_bits);
    let c_equiv = (1.0 / x_val) * (1.0 / x_val) * (1.0 / x_val);
    assert_eq!(c_equiv.to_bits(), exact_bits);

    let x = Expr::symbol("x");
    let sq = Expr::pow(x, 2).expect("supported exponent");
    let c_checked = generate_c_source(&sq).expect("checked c");
    let c_opt = emit_optimized_c(&optimize_for_evaluation(&sq).expect("opt"), "eval_sq")
        .expect("valid name");
    assert!(c_checked.contains("(r0 * r0)"), "c_checked={c_checked}");
    assert!(!c_checked.contains("pow("), "c_checked={c_checked}");
    assert!(c_opt.contains("r0 * r0"), "c_opt={c_opt}");
    assert!(!c_opt.contains("pow("), "c_opt={c_opt}");
}
