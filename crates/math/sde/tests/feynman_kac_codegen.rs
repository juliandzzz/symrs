use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use symrs::{Expr, Symbol, SymbolicExprMatrix};
use symrs_sde::codegen::{
    FeynmanKacKernel, SdeScheme, SymbolicStep, TerminalPayoff, TerminalWeight,
};
use symrs_sde::{SdeConvention, SdeSystem, bel_delta_weight};

const PATHS: usize = 90_000;
const STEPS: usize = 24;
const SEED: u64 = 20_261_203;

#[test]
fn generated_milstein_kernels_price_a_call_and_bel_delta() {
    let kernel = black_scholes_kernel();
    let estimate = kernel
        .run(&[100.0], &[0.05, 0.2, 100.0], 0.0..1.0, STEPS, PATHS, SEED)
        .unwrap();
    let reference = (estimate.0, estimate.1.unwrap());
    assert_black_scholes(reference);

    let scratch = Scratch::new();
    let generated_rust = kernel.emit_rust().unwrap();
    let rust_main = format!(
        r#"
fn main() {{
    let (price, delta) = symrs_feynman_kac(&[100.0], &[0.05, 0.2, 100.0], 0.0, 1.0, {STEPS}, {PATHS}, {SEED}).unwrap();
    println!("{{price:.17}} {{:.17}}", delta.unwrap());
}}
"#
    );
    let rust_file = scratch.write("kernel.rs", &(generated_rust + &rust_main));
    let rust_bin = scratch.0.join("rust-kernel");
    checked(
        Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .args(["--edition=2024", "-Dwarnings", "-O"])
            .arg(rust_file)
            .arg("-o")
            .arg(&rust_bin),
    );
    compare(run(&rust_bin), reference);

    #[cfg(unix)]
    {
        let generated_c = kernel.emit_c99().unwrap();
        let c_main = format!(
            r#"
#include <stdio.h>
int main(void) {{
    double price, delta;
    if (symrs_feynman_kac((double[]){{100.0}}, (double[]){{0.05, 0.2, 100.0}}, 0.0, 1.0, {STEPS}, {PATHS}, {SEED}, &price, &delta) != 0) return 1;
    printf("%.17g %.17g\n", price, delta);
    return 0;
}}
"#
        );
        let c_file = scratch.write("kernel.c", &(generated_c + &c_main));
        let c_bin = scratch.0.join("c-kernel");
        checked(
            Command::new("cc")
                .args([
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                ])
                .arg(c_file)
                .arg("-lm")
                .arg("-o")
                .arg(&c_bin),
        );
        compare(run(&c_bin), reference);
    }
}

fn black_scholes_kernel() -> FeynmanKacKernel {
    let x = Expr::symbol("x");
    let x0 = Expr::symbol("x0");
    let volatility = Expr::symbol("volatility");
    let rate = Expr::symbol("rate");
    let horizon = Expr::symbol("horizon");
    let model = SdeSystem::scalar(
        Symbol::new("x"),
        Symbol::new("t"),
        SdeConvention::Ito,
        Expr::mul([rate.clone(), x.clone()]),
        Expr::mul([volatility, x.clone()]),
    )
    .unwrap();
    let step = SymbolicStep::new(
        &model,
        SdeScheme::Milstein,
        Symbol::new("dt"),
        vec![Symbol::new("dW")],
    )
    .unwrap();
    // The GBM flow derivative X_t/X_0 makes the adapted BEL integrand constant.
    let jacobian = SymbolicExprMatrix::from_rows(vec![vec![Expr::mul([
        x.clone(),
        Expr::pow(x0, -1).unwrap(),
    ])]])
    .unwrap();
    let bel = bel_delta_weight(&model, &jacobian, &[Expr::integer(1)], &horizon).unwrap();
    let integrand = bel.integrand();
    let constant_along_path = symrs::substitute(
        &integrand
            .entry(0, 0)
            .unwrap()
            .with_conditions(integrand.domain_conditions().iter().cloned()),
        &[(x.clone(), Expr::symbol("x0"))].into_iter().collect(),
    )
    .unwrap();
    let weight = TerminalWeight::new(
        Expr::mul([constant_along_path, Expr::symbol("brownian")]),
        vec![Symbol::new("x0")],
        Symbol::new("horizon"),
        vec![Symbol::new("brownian")],
    );
    FeynmanKacKernel::new(
        &step,
        &[
            Symbol::new("rate"),
            Symbol::new("volatility"),
            Symbol::new("strike"),
        ],
        &rate,
        TerminalPayoff::PositivePart(Expr::add([
            x,
            Expr::mul([Expr::integer(-1), Expr::symbol("strike")]),
        ])),
        Some(weight),
    )
    .unwrap()
}

fn assert_black_scholes((price, delta): (f64, f64)) {
    // S=K=100, r=.05, sigma=.2, T=1 gives d1=.35 and d2=.15.
    assert!(
        (price - 10.450_583_572_185_565).abs() < 0.19,
        "Milstein price: {price}"
    );
    assert!(
        (delta - 0.636_830_651_175_619_1).abs() < 0.018,
        "BEL Delta: {delta}"
    );
}

fn compare(generated: (f64, f64), runner: (f64, f64)) {
    assert_black_scholes(generated);
    assert!(
        (generated.0 - runner.0).abs() < 1e-10,
        "generated price {}, runner {}",
        generated.0,
        runner.0
    );
    assert!(
        (generated.1 - runner.1).abs() < 1e-10,
        "generated delta {}, runner {}",
        generated.1,
        runner.1
    );
}

fn run(binary: &Path) -> (f64, f64) {
    let output = checked(&mut Command::new(binary));
    let values: Vec<f64> = output
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let [price, delta] = values[..] else {
        panic!("expected a price and Delta, got {output}");
    };
    (price, delta)
}

fn checked(command: &mut Command) -> String {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("sde-feynman-kac-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove test-generated sources and binaries");
    }
}
