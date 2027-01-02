//! Native sparse codegen audit against dense symbolic derivatives at binary64 inputs.

#![allow(clippy::mutable_key_type)] // Expr's cached structural hash cannot affect equality.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::{BinaryPrecision, HighPrecisionReal, differentiate, evaluate_real};
use symrs_core::{Expr, Symbol, substitute};
use symrs_sparse_ad::ad::{SparseMatrix, sparse_hessian, sparse_jacobian};
use symrs_sparse_ad::kernel::{KernelLanguage, SparseStorage, generate_sparse_kernel};
use symrs_sparse_ad::kkt::{MultipleShooting, ShootingStage};

#[test]
fn native_robotics_and_shooting_derivatives_match_dense_oracles() {
    let [a, b] = ["a", "b"].map(Expr::symbol);
    let angles = symbols(["a", "b"]);
    let elbow = Expr::add([a.clone(), b.clone()]);
    let tip = ["cos", "sin"].map(|f| {
        Expr::add([
            Expr::apply(f, [a.clone()]),
            Expr::mul([ratio(3, 4), Expr::apply(f, [elbow.clone()])]),
        ])
    });
    let tracking = Expr::add([
        pow(Expr::add([tip[0].clone(), ratio(-1, 2)]), 2),
        pow(Expr::add([tip[1].clone(), ratio(1, 4)]), 2),
    ]);
    let (robot_inputs, robot_points) = (symbols(["b", "a"]), [[0.625, -0.75], [-0.5, 1.0]]);

    let [x0, u0, x1, u1, x2] = ["x0", "u0", "x1", "u1", "x2"].map(Expr::symbol);
    let mut shooting = MultipleShooting::new(symbols(["x0"]), vec![ratio(1, 2)], vec![]).unwrap();
    shooting
        .push_stage(ShootingStage::new(
            symbols(["u0"]),
            symbols(["x1"]),
            vec![Expr::add([
                x0,
                Expr::mul([ratio(2, 3), pow(u0.clone(), 3)]),
            ])],
            pow(u0, 4),
        ))
        .unwrap();
    shooting
        .push_stage(ShootingStage::new(
            symbols(["u1"]),
            symbols(["x2"]),
            vec![Expr::add([x1.clone(), Expr::mul([x1, pow(u1.clone(), 2)])])],
            Expr::mul([ratio(5, 7), pow(u1, 2)]),
        ))
        .unwrap();
    let problem = shooting
        .build(pow(Expr::add([x2, ratio(-5, 4)]), 2))
        .unwrap();
    let multipliers = symbols(["l0", "l1", "l2"]);
    let kkt = problem.kkt(&multipliers, &[]).unwrap();
    let lagrangian = Expr::add(
        std::iter::once(problem.objective().clone()).chain(
            multipliers
                .iter()
                .zip(problem.equalities())
                .map(|(l, h)| Expr::mul([Expr::symbol(l.name()), h.clone()])),
        ),
    );
    let mut residual = gradient(&lagrangian, problem.variables());
    residual.extend_from_slice(problem.equalities());
    let mut shooting_inputs = kkt.variables().to_vec();
    shooting_inputs.reverse();
    let shooting_points = [
        [0.75, -0.375, 0.25, 1.375, -0.75, 0.625, -0.5, 0.5],
        [-0.25, 0.625, -0.75, 0.875, 0.5, -0.375, 0.625, 0.75],
    ];

    let cases = [
        Audit::new(
            "robot_jac",
            sparse_jacobian(&tip, &angles).unwrap(),
            &tip,
            &angles,
            &robot_inputs,
            &robot_points,
            SparseStorage::Csr,
        ),
        Audit::new(
            "robot_hess",
            sparse_hessian(&tracking, &angles).unwrap(),
            &gradient(&tracking, &angles),
            &angles,
            &robot_inputs,
            &robot_points,
            SparseStorage::Coo,
        ),
        Audit::new(
            "shooting_kkt",
            kkt.jacobian().unwrap(),
            &residual,
            kkt.variables(),
            &shooting_inputs,
            &shooting_points,
            SparseStorage::Csr,
        ),
        Audit::new(
            "shooting_hess",
            kkt.lagrangian_hessian().unwrap(),
            &gradient(&lagrangian, problem.variables()),
            problem.variables(),
            &shooting_inputs,
            &shooting_points,
            SparseStorage::Coo,
        ),
    ];
    assert!(cases[0].exact_count < cases[0].reference.len());
    assert!(cases[1].exact_count < cases[1].reference.len());
    for case in &cases[2..] {
        assert_eq!(case.exact_count, case.reference.len());
    }
    run_native(&cases, |name, stats| {
        assert!(stats.max_relative < 1e-12, "{name}: {stats:?}");
        assert_eq!(stats.sign_disagreements, 0, "{name}: {stats:?}");
    });
}

#[test]
fn native_cancellation_and_near_singular_division_are_measured_separately() {
    let [a, b, d, z] = ["a", "b", "d", "z"].map(Expr::symbol);
    let variables = symbols(["z"]);
    let cancellation = [Expr::mul([
        z.clone(),
        Expr::add([Expr::apply("cos", [a.clone()]), Expr::integer(-1)]),
    ])];
    let cancellation_inputs = symbols(["a"]);
    let cancellation_case = Audit::new(
        "cancellation",
        sparse_jacobian(&cancellation, &variables).unwrap(),
        &cancellation,
        &variables,
        &cancellation_inputs,
        &[[2.0_f64.powi(-30)], [-2.0_f64.powi(-35)]],
        SparseStorage::Csr,
    );

    // One near-pole denominator, both integer parities, and a repeated nested
    // sum used across powers. The points are exact binary64 dyadics.
    let sum = Expr::add([a.clone(), b.clone()]);
    let difference = Expr::add([a, Expr::mul([Expr::integer(-1), b])]);
    let division = [Expr::mul([
        z,
        Expr::add([
            Expr::mul([pow(sum.clone(), 3), difference, pow(d.clone(), -3)]),
            Expr::mul([pow(sum, 2), pow(d, -2)]),
        ]),
    ])];
    let division_inputs = symbols(["d", "b", "a"]);
    let division_case = Audit::new(
        "near_pole",
        sparse_jacobian(&division, &variables).unwrap(),
        &division,
        &variables,
        &division_inputs,
        &[
            [3.0 * 2.0_f64.powi(-44), 0.25, -1.375],
            [-5.0 * 2.0_f64.powi(-45), -0.625, -0.875],
        ],
        SparseStorage::Coo,
    )
    .with_pole(0);
    assert_eq!(division_case.exact_count, division_case.reference.len());
    run_native(
        &[cancellation_case, division_case],
        |name, stats| match name {
            "cancellation" => {
                assert!(stats.max_relative <= 1.0, "{stats:?}");
                assert_eq!(stats.sign_disagreements, stats.zero_losses, "{stats:?}");
            }
            "near_pole" => {
                assert!(stats.max_relative < 1e-12, "{stats:?}");
                assert_eq!(stats.sign_disagreements, 0, "{stats:?}");
            }
            _ => unreachable!("non-stress case {name}"),
        },
    );
}

struct Audit<'a> {
    name: &'static str,
    matrix: SparseMatrix,
    inputs: &'a [Symbol],
    batch: Vec<f64>,
    points: usize,
    reference: Vec<BigRational>,
    exact_count: usize,
    storage: SparseStorage,
    pole: Option<usize>,
}

impl<'a> Audit<'a> {
    fn new<const N: usize>(
        name: &'static str,
        matrix: SparseMatrix,
        rows: &[Expr],
        columns: &[Symbol],
        inputs: &'a [Symbol],
        points: &[[f64; N]],
        storage: SparseStorage,
    ) -> Self {
        assert_eq!(inputs.len(), N);
        let batch = (0..N)
            .flat_map(|i| points.iter().map(move |p| p[i]))
            .collect();
        let oracles = points
            .iter()
            .map(|p| Oracle::new(inputs, p))
            .collect::<Vec<_>>();
        let pattern = matrix.pattern();
        assert_eq!(
            (pattern.rows(), pattern.cols()),
            (rows.len(), columns.len())
        );
        let mut reference = Vec::new();
        let mut exact_count = 0;
        for (row, expression) in rows.iter().enumerate() {
            let range = pattern.row_offsets()[row]..pattern.row_offsets()[row + 1];
            let stored_columns = &pattern.column_indices()[range];
            for (column, derivative) in gradient(expression, columns).iter().enumerate() {
                for oracle in &oracles {
                    let (value, exact) = oracle.evaluate(derivative);
                    if stored_columns.binary_search(&column).is_ok() {
                        reference.push(value);
                        exact_count += usize::from(exact);
                    } else {
                        assert!(value.is_zero(), "{name} missing ({row}, {column}): {value}");
                    }
                }
            }
        }
        Self {
            name,
            matrix,
            inputs,
            batch,
            points: points.len(),
            reference,
            exact_count,
            storage,
            pole: None,
        }
    }

    fn with_pole(mut self, column: usize) -> Self {
        self.pole = Some(column);
        self
    }
}

struct Oracle {
    bindings: BTreeMap<Symbol, HighPrecisionReal>,
    substitution: HashMap<Expr, Expr>,
}

impl Oracle {
    fn new(inputs: &[Symbol], point: &[f64]) -> Self {
        let bindings = inputs
            .iter()
            .zip(point)
            .map(|(symbol, &value)| {
                (
                    symbol.clone(),
                    HighPrecisionReal::from_f64(value, Self::precision()).unwrap(),
                )
            })
            .collect();
        let substitution = inputs
            .iter()
            .zip(point)
            .map(|(symbol, &value)| {
                (
                    Expr::symbol(symbol.name()),
                    Expr::from_normalized_rational(BigRational::from_float(value).unwrap()),
                )
            })
            .collect();
        Self {
            bindings,
            substitution,
        }
    }

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(256).unwrap()
    }

    fn evaluate(&self, expression: &Expr) -> (BigRational, bool) {
        let evaluated = evaluate_real(expression, &self.bindings, Self::precision())
            .unwrap_or_else(|error| panic!("256-bit evaluation of {expression}: {error}"))
            .to_rational();
        let substituted = substitute(expression, &self.substitution).unwrap();
        if let Some(exact) = substituted.as_rational() {
            let tolerance = (exact.abs() + BigRational::from_integer(1.into()))
                / num_bigint::BigInt::from(2).pow(180);
            assert!(
                (&evaluated - exact).abs() <= tolerance,
                "256-bit oracle mismatch for {expression}"
            );
            (exact.clone(), true)
        } else {
            (evaluated, false)
        }
    }
}

#[derive(Debug, Default)]
struct PrecisionStats {
    max_relative: f64,
    max_ulp: u64,
    sign_disagreements: usize,
    zero_losses: usize,
}

impl PrecisionStats {
    fn record(&mut self, actual: f64, reference: &BigRational) {
        let actual_exact = BigRational::from_float(actual).expect("native output must be finite");
        let rounded = reference.to_f64().unwrap();
        let relative = if reference.is_zero() {
            if actual_exact.is_zero() {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            ((&actual_exact - reference) / reference)
                .abs()
                .to_f64()
                .unwrap()
        };
        self.max_relative = self.max_relative.max(relative);
        self.max_ulp = self.max_ulp.max(ulp_key(actual).abs_diff(ulp_key(rounded)));
        let zero = BigRational::zero();
        self.sign_disagreements += usize::from(actual_exact.cmp(&zero) != reference.cmp(&zero));
        self.zero_losses += usize::from(actual_exact.is_zero() && !reference.is_zero());
    }
}

fn run_native(cases: &[Audit<'_>], check: impl Fn(&str, PrecisionStats)) {
    let temp = NativeTemp::new();
    for language in [KernelLanguage::C99, KernelLanguage::Rust] {
        let source = native_source(cases, language);
        let stdout = temp.compile_and_run(language, &source);
        let mut lines = stdout.lines();
        for case in cases {
            let mut stats = PrecisionStats::default();
            for reference in &case.reference {
                let bits =
                    u64::from_str_radix(lines.next().expect("missing native output"), 16).unwrap();
                stats.record(f64::from_bits(bits), reference);
            }
            eprintln!(
                "{language:?} {} (n={}, exact={}): {stats:?}",
                case.name,
                case.reference.len(),
                case.exact_count
            );
            check(case.name, stats);
        }
        assert!(lines.next().is_none(), "extra native output");
    }
}

fn native_source(cases: &[Audit<'_>], language: KernelLanguage) -> String {
    let mut source = String::new();
    let mut main = String::new();
    for case in cases {
        let kernel =
            generate_sparse_kernel(&case.matrix, case.inputs, case.name, language, case.storage)
                .unwrap_or_else(|error| panic!("{language:?} {}: {error:?}", case.name));
        source.push_str(kernel.source());
        let name = kernel.namespace();
        let (points, batch, n, nnz, count) = (
            case.points,
            &case.batch,
            case.batch.len(),
            case.matrix.values().len(),
            case.reference.len(),
        );
        let single = batch.iter().step_by(points).copied().collect::<Vec<_>>();
        match language {
            KernelLanguage::C99 => {
                let batch = format!("{batch:?}");
                let single = format!("{single:?}");
                let (batch, single) = (
                    batch.trim_matches(['[', ']']),
                    single.trim_matches(['[', ']']),
                );
                writeln!(
                    main,
                    "{{
const double input[] = {{{batch}}};
double single[] = {{{single}}};
double batch[{count}], scalar[{nnz}];"
                )
                .unwrap();
                writeln!(
                    main,
                    "assert({name}_batch(input, {n}, {points}, batch, {count}) == 0);
assert({name}_values(single, {}, scalar, {nnz}) == 0);",
                    case.inputs.len()
                )
                .unwrap();
                writeln!(main, "for (size_t i = 0; i < {nnz}; ++i) assert(memcmp(&scalar[i], &batch[i * {points}], sizeof(double)) == 0);
for (size_t i = 0; i < {count}; ++i) {{ uint64_t bits; memcpy(&bits, &batch[i], sizeof bits); printf(\"%016\" PRIx64 \"\\n\", bits); }}").unwrap();
                if let Some(column) = case.pole {
                    writeln!(
                        main,
                        "single[{column}] = -0.0;
assert({name}_values(single, {}, scalar, {nnz}) == SYMRS_CODEGEN_DOMAIN_ERROR);",
                        case.inputs.len()
                    )
                    .unwrap();
                }
            }
            KernelLanguage::Rust => {
                writeln!(main, "{{
use {name} as kernel;
let mut batch = [0.0_f64; {count}];
let mut scalar = [0.0_f64; {nnz}];
kernel::batch(&{batch:?}, {points}, &mut batch).unwrap();
kernel::values(&{single:?}, &mut scalar).unwrap();
for (i, v) in scalar.iter().enumerate() {{ assert_eq!(v.to_bits(), batch[i * {points}].to_bits()); }}
for v in batch {{ println!(\"{{:016x}}\", v.to_bits()); }}").unwrap();
                if let Some(column) = case.pole {
                    writeln!(main, "let mut single = {single:?};
single[{column}] = -0.0;
assert_eq!(kernel::values(&single, &mut scalar), Err(kernel::KernelRuntimeError::DomainViolation));").unwrap();
                }
            }
        }
        main.push_str(
            "}
",
        );
    }
    match language {
        KernelLanguage::C99 => writeln!(
            source,
            "
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
int main(void) {{
{main}return 0;
}}"
        )
        .unwrap(),
        KernelLanguage::Rust => writeln!(
            source,
            "
fn main() {{
{main}}}"
        )
        .unwrap(),
    }
    source
}

struct NativeTemp(PathBuf);

impl NativeTemp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "symrs-sparse-audit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap_or_else(|error| panic!("create {}: {error}", path.display()));
        Self(path)
    }

    fn compile_and_run(&self, language: KernelLanguage, source: &str) -> String {
        let (file, compiler, flags): (_, _, &[_]) = match language {
            KernelLanguage::C99 => (
                "kernel.c",
                "cc",
                &[
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic-errors",
                    "-O2",
                    "-ffp-contract=off",
                ],
            ),
            KernelLanguage::Rust => (
                "kernel.rs",
                "rustc",
                &["--edition=2024", "-Dwarnings", "-O"],
            ),
        };
        fs::write(self.0.join(file), source).unwrap();
        let mut command = Command::new(compiler);
        command
            .current_dir(&self.0)
            .args(flags)
            .arg(file)
            .arg("-o")
            .arg("kernel");
        if language == KernelLanguage::C99 {
            command.arg("-lm");
        }
        run(&mut command);
        let output = run(Command::new(self.0.join("kernel")).current_dir(&self.0));
        String::from_utf8(output.stdout).unwrap()
    }
}

impl Drop for NativeTemp {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!(
                "cannot remove native audit directory {}: {error}",
                self.0.display()
            );
        }
    }
}

fn run(command: &mut Command) -> std::process::Output {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(
        output.status.success(),
        "{command:?}: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn ulp_key(value: f64) -> u64 {
    let sign = 1 << 63;
    let bits = value.to_bits();
    if value.is_sign_negative() {
        sign - (bits ^ sign)
    } else {
        sign + bits
    }
}

fn gradient(expression: &Expr, columns: &[Symbol]) -> Vec<Expr> {
    columns
        .iter()
        .map(|column| differentiate(expression, column).unwrap())
        .collect()
}

fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
    names.into_iter().map(Symbol::new).collect()
}

fn pow(base: Expr, exponent: i32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
