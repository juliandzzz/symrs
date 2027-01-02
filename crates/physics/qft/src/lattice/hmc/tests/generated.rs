use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

#[test]
#[ignore = "requires a C99 compiler and rustc on PATH"]
fn emitted_c99_and_rust_match_direct_force() {
    static STAMP: AtomicU64 = AtomicU64::new(0);
    let stamp = STAMP.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("symrs-hmc-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let left = custom_action()
        .force(&TARGET, 0, MultiplicationSide::Left)
        .unwrap();
    let right = LoopGaugeAction::rectangular(SHAPE.to_vec(), q(5, 3), q(-1, 12))
        .unwrap()
        .force(&TARGET, 0, MultiplicationSide::Right)
        .unwrap();
    let zero = LoopGaugeAction::new(SHAPE.to_vec(), vec![])
        .unwrap()
        .force(&TARGET, 0, MultiplicationSide::Left)
        .unwrap();
    let cases = [
        fixture(2, "custom_left", &left),
        fixture(3, "rectangle_right", &right),
        fixture(2, "zero_force", &zero),
    ];
    let c = c_driver(&cases);
    let rust = rust_driver(&cases);
    compile_and_run(
        &dir,
        "cc",
        "fixture.c",
        &c,
        &[
            "-O2",
            "-std=c99",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
        ],
    );
    compile_and_run(
        &dir,
        "rustc",
        "fixture.rs",
        &rust,
        &["--edition=2024", "-O", "-D", "warnings"],
    );
    fs::remove_dir(&dir).unwrap();
}

struct Fixture {
    name: &'static str,
    packed_input: Vec<f64>,
    output: Vec<f64>,
    c: String,
    rust: String,
}

fn fixture(colors: usize, name: &'static str, force: &GaugeForce) -> Fixture {
    let field = test_field(colors);
    let packed_input = force
        .links()
        .iter()
        .flat_map(|&id| field.links()[id].entries().iter().flatten().copied())
        .collect();
    let output = force
        .evaluate(&field, BETA)
        .unwrap()
        .entries()
        .iter()
        .flatten()
        .copied()
        .collect();
    Fixture {
        name,
        packed_input,
        output,
        c: force.to_c(colors, name).unwrap(),
        rust: force.to_rust(colors, name).unwrap(),
    }
}

fn c_driver(cases: &[Fixture]) -> String {
    let mut source = String::from(
        "#include <math.h>
",
    );
    for case in cases {
        source.push_str(&case.c);
    }
    source.push_str(
        "int main(void) {
",
    );
    for (i, case) in cases.iter().enumerate() {
        let n = case.output.len();
        writeln!(
            source,
            "    const double links{i}[] = {{{}}};",
            literals(&case.packed_input)
        )
        .unwrap();
        writeln!(
            source,
            "    const double expected{i}[] = {{{}}};",
            literals(&case.output)
        )
        .unwrap();
        writeln!(
            source,
            "    double out{i}[{n}]; {}(links{i}, {BETA:.17e}, out{i});",
            case.name
        )
        .unwrap();
        writeln!(source, "    for (size_t j = 0; j < {n}; ++j) if (!(fabs(out{i}[j] - expected{i}[j]) <= 2e-14)) return {} ;", i + 1).unwrap();
    }
    source.push_str(
        "    return 0;
}
",
    );
    source
}

fn rust_driver(cases: &[Fixture]) -> String {
    let mut source = String::new();
    for case in cases {
        source.push_str(&case.rust);
    }
    source.push_str(
        "fn main() {
",
    );
    for case in cases {
        writeln!(
            source,
            "    let out = {}(&[{}], {BETA:.17e});",
            case.name,
            literals(&case.packed_input)
        )
        .unwrap();
        writeln!(source, "    let expected = [{}];", literals(&case.output)).unwrap();
        source.push_str(
            "    for (x, y) in out.into_iter().zip(expected) { assert!((x - y).abs() <= 2e-14); }
",
        );
    }
    source.push_str(
        "}
",
    );
    source
}

fn literals(values: &[f64]) -> String {
    values
        .iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn compile_and_run(dir: &Path, compiler: &str, filename: &str, source: &str, args: &[&str]) {
    fs::write(dir.join(filename), source).unwrap();
    let binary = dir.join(compiler);
    let output = Command::new(compiler)
        .current_dir(dir)
        .args(args)
        .arg(filename)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{compiler}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = Command::new(&binary).output().unwrap();
    assert!(
        output.status.success(),
        "{compiler} fixture {:?}: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    fs::remove_file(dir.join(filename)).unwrap();
    fs::remove_file(binary).unwrap();
}
