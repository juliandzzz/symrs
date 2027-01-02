//! End-to-end tests for affine windows, code generation and guard propagation.

use super::*;
use std::process::Command;

fn fixture(stages: usize) -> StageProgram {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    StageProgram::compile(
        &["x", "y", "t"].map(Symbol::new),
        &[
            &x * &y + Expr::apply("sin", [t]),
            Expr::pow(x.clone(), 4).unwrap(),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow_rational(
                x.clone(),
                num_rational::BigRational::new((-3).into(), 2.into()),
            )
            .unwrap(),
            Expr::pow_rational(x, num_rational::BigRational::new(1.into(), 2.into())).unwrap(),
        ],
        &[
            StageInput {
                offset: 1,
                stride: 1,
            },
            StageInput {
                offset: 2,
                stride: 1,
            },
            StageInput {
                offset: 0,
                stride: 0,
            },
        ],
        stages,
    )
    .unwrap()
}

#[test]
fn one_body_for_overlapping_windows_and_shared_roots() {
    let p = fixture(2053);
    let c = p.emit_c("mapped").unwrap();
    assert_eq!(p.instruction_count(), fixture(20).instruction_count());
    assert_eq!(c.matches("for (").count(), 1);
    assert_eq!(c.matches("sqrt(").count(), 1);
    assert_eq!(c.matches("1.0 /").count(), 1);
    assert!(c.contains("fma("));
    assert!(c.find("sin(").unwrap() < c.find("for (").unwrap());
    assert_eq!(c, fixture(2053).emit_c("mapped").unwrap());
    assert!(!c.contains("malloc") && !c.contains("calloc") && !c.contains("realloc"));
    let input: Vec<_> = (0..p.input_len()).map(|i| 0.5 + i as f64 / 100.0).collect();
    let mut interpreted = vec![0.0; p.output_len()];
    let mut native = interpreted.clone();
    p.evaluate(&input, &mut interpreted).unwrap();
    let kernel = p.native().unwrap();
    kernel.evaluate(&input, &mut native).unwrap();
    for (k, row) in native.as_chunks::<5>().0.iter().enumerate() {
        let x = input[k + 1];
        let oracle = [
            x * input[k + 2] + input[0].sin(),
            x.powi(4),
            x * x,
            x.powf(-1.5),
            x.sqrt(),
        ];
        for (i, (a, b)) in row.iter().zip(oracle).enumerate() {
            assert!((a - b).abs() <= 2e-15 * b.abs());
            assert!((interpreted[5 * k + i] - b).abs() <= 2e-15 * b.abs());
        }
    }
    assert!(kernel.evaluate(&input[1..], &mut native).is_err());
}

#[test]
fn compiled_rust_kernel_allocates_nothing_and_matches_oracle() {
    let dir = native::BuildDir::new().unwrap();
    let path = dir.0.join("kernel.rs");
    let exe = dir.0.join("kernel");
    let mut source = fixture(100).emit_rust("mapped").unwrap();
    source.push_str(
        r#"
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
static COUNT: AtomicUsize = AtomicUsize::new(0);
struct Allocator;
// SAFETY: all allocations and deallocations forward unchanged to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.fetch_add(1,SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p,layout) }
    }
}
#[global_allocator] static ALLOCATOR: Allocator = Allocator;
fn main() {
    let input = std::hint::black_box([4.0;102]);
    let mut output = [0.0;500];
    let start = COUNT.load(SeqCst);
    assert!(mapped(&input, &mut output));
    assert_eq!(COUNT.load(SeqCst), start);
    for row in output.chunks_exact(5) {
        assert_eq!(row, [16.0+4.0f64.sin(),256.0,16.0,0.125,2.0]);
    }
}
"#,
    );
    std::fs::write(&path, source).unwrap();
    let compile = Command::new("rustc")
        .arg("--edition=2024")
        .arg("-O")
        .arg(path)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    assert!(Command::new(exe).status().unwrap().success());
}

#[test]
fn invalid_sizes_and_cancelled_terms_cannot_escape_validation() {
    let x = Expr::symbol("x");
    let symbols = [Symbol::new("x")];
    let load = [StageInput {
        offset: 0,
        stride: 1,
    }];
    let one = Expr::integer(1).with_conditions([crate::DomainCondition::NonZero(x)]);
    let compile = |n| StageProgram::compile(&symbols, std::slice::from_ref(&one), &load, n);
    assert!(compile(usize::MAX).is_err());
    let empty = compile(0).unwrap();
    empty.evaluate(&[], &mut []).unwrap();
    assert_eq!(empty.input_len(), 0);
    let p = compile(2).unwrap();
    assert!(p.emit_c("return").is_err());
    assert!(p.emit_rust("test(){}").is_err());
    let mut output = [0.0; 2];
    assert!(
        p.evaluate_with_scratch(&[1.0, 2.0], &mut output, &mut [])
            .is_err()
    );
    assert!(p.evaluate(&[1.0, 0.0], &mut output).is_err());
    let k = p.native().unwrap();
    assert!(k.evaluate(&[1.0, 0.0], &mut output).is_err());
    k.evaluate(&[1.0, -1.0], &mut output).unwrap();
    assert_eq!(output, [1.0; 2]);
}

#[test]
fn nested_scalar_stages_do_not_depend_on_the_native_stack() {
    let mut expr = Expr::symbol("u");
    let mut expected = 0.4f64;
    for _ in 0..4096 {
        expr = Expr::apply("sin", [expr]);
        expected = expected.sin();
    }
    let p = StageProgram::compile(
        &[Symbol::new("u")],
        &[expr],
        &[StageInput {
            offset: 0,
            stride: 1,
        }],
        2,
    )
    .unwrap();
    let mut y = [0.0; 2];
    p.evaluate(&[0.4, -0.4], &mut y).unwrap();
    assert_eq!(y, [expected, -expected]);
}

#[test]
fn hyperbolic_activation_derivatives_remain_finite_in_the_tails() {
    let x = Expr::symbol("u");
    let activation = Expr::apply("tanh", [x]);
    let u = Symbol::new("u");
    let first = crate::math::differentiate(&activation, &u).unwrap();
    let second = crate::math::differentiate(&first, &u).unwrap();
    let p = StageProgram::compile(
        &[u],
        &[first, second],
        &[StageInput {
            offset: 0,
            stride: 1,
        }],
        4,
    )
    .unwrap();
    let mut y = [0.0; 8];
    let points = [-800.0, 0.0, 1.0, 800.0];
    p.evaluate(&points, &mut y).unwrap();
    for (&x, &[d1, d2]) in points.iter().zip(y.as_chunks::<2>().0) {
        let derivative = 1.0 - x.tanh().powi(2);
        assert!((d1 - derivative).abs() < 4e-16);
        assert!((d2 + 2.0 * x.tanh() * derivative).abs() < 5e-16);
    }
}
