use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use symrs_core::{DomainCondition, Expr, Symbol};

use super::super::ad::{SparseMatrix, sparse_jacobian};
use super::super::kkt::{MultipleShooting, NlpProblem, ShootingStage};
use super::{KernelError, KernelLanguage, SparseStorage, generate_sparse_kernel};

#[test]
fn generated_c99_and_rust_run_constrained_quadratic_kkt_and_hessian() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let objective = Expr::add([square(&x), scale(3, square(&y))]);
    let h = Expr::add([x.clone(), y.clone(), Expr::integer(-3)]);
    let g = Expr::add([square(&x), scale(-1, y)]);
    let problem = NlpProblem::new(symbols(["x", "y"]), objective, vec![h], vec![g]).unwrap();
    let kkt = problem.kkt(&symbols(["lambda"]), &symbols(["mu"])).unwrap();
    let jacobian = kkt.jacobian().unwrap();
    let hessian = kkt.lagrangian_hessian().unwrap();
    let input = [4.0, 0.0, 3.0, 8.0, 2.0, -1.0, 0.0, 7.0];
    let variables = symbols(["mu", "y", "x", "lambda"]);
    check_native(
        &jacobian,
        &hessian,
        &variables,
        &input,
        &[
            10., 2., 1., 1., 4., -2., 6., 6., 1., 1., -1., -1., 1., 1., 1., 1., 16., 0., -4., 0.,
            1., -7.,
        ],
        &[10., 2., 6., 6.],
    );
}

#[test]
fn generated_c99_and_rust_run_nonlinear_shooting_kkt_and_hessian() {
    let [x0, u0, x1, u1, x2] = ["x0", "u0", "x1", "u1", "x2"].map(Expr::symbol);
    let mut shooting =
        MultipleShooting::new(symbols(["x0"]), vec![Expr::symbol("p")], symbols(["p"])).unwrap();
    let transition0 = Expr::add([x0, square(&u0)]);
    let transition1 = Expr::add([x1, u1.clone()]);
    shooting
        .push_stage(ShootingStage::new(
            symbols(["u0"]),
            symbols(["x1"]),
            vec![transition0],
            square(&u0),
        ))
        .unwrap();
    shooting
        .push_stage(ShootingStage::new(
            symbols(["u1"]),
            symbols(["x2"]),
            vec![transition1],
            scale(2, square(&u1)),
        ))
        .unwrap();
    let problem = shooting.build(scale(3, square(&x2))).unwrap();
    let kkt = problem.kkt(&symbols(["l0", "l1", "l2"]), &[]).unwrap();
    let jacobian = kkt.jacobian().unwrap();
    let hessian = kkt.lagrangian_hessian().unwrap();
    assert_eq!(
        jacobian.pattern().row_offsets(),
        &[0, 2, 4, 6, 8, 10, 11, 14, 17]
    );
    assert_eq!(
        jacobian.pattern().column_indices(),
        &[5, 6, 1, 6, 6, 7, 3, 7, 4, 7, 0, 0, 1, 2, 2, 3, 4]
    );
    assert_eq!(hessian.pattern().row_offsets(), &[0, 0, 1, 1, 2, 3]);
    assert_eq!(hessian.pattern().column_indices(), &[1, 3, 4]);
    check_native(
        &jacobian,
        &hessian,
        kkt.variables(),
        &[
            0., 0., 3., -1., 1., 1., 2., 2., 3., 3., 1., 1., 4., 0., 0., 0.,
        ],
        &[
            1., 1., -1., -1., -6., 2., -6., 2., 1., 1., -1., -1., 4., 4., -1., -1., 6., 6., 1., 1.,
            1., 1., -1., -1., -6., 2., 1., 1., -1., -1., -1., -1., 1., 1.,
        ],
        &[-6., 2., 4., 4., 6., 6.],
    );
}

#[test]
fn generation_rejects_bad_names_missing_inputs_and_unhandled_guards() {
    let x = Expr::symbol("x");
    let variables = symbols(["x"]);
    let matrix = sparse_jacobian(&[square(&x)], &variables).unwrap();
    let generate = |matrix: &SparseMatrix, variables: &[Symbol], name: &str| {
        generate_sparse_kernel(
            matrix,
            variables,
            name,
            KernelLanguage::Rust,
            SparseStorage::Coo,
        )
    };
    assert!(matches!(
        generate(&matrix, &variables, "foo;bar"),
        Err(KernelError::InvalidName(_))
    ));
    assert!(matches!(
        generate(&matrix, &[], "foo"),
        Err(KernelError::UndeclaredInput { entry: 0, .. })
    ));
    assert!(matches!(
        generate(&matrix, &symbols(["x", "x"]), "foo"),
        Err(KernelError::DuplicateInput(_))
    ));
    let guarded = square(&x).with_domain_condition(DomainCondition::NonZero(x));
    let matrix = sparse_jacobian(&[guarded], &variables).unwrap();
    assert!(matches!(
        generate(&matrix, &variables, "foo"),
        Err(KernelError::Codegen { entry: 0, .. })
    ));
}

#[test]
fn compound_and_cancelled_denominator_guards_are_not_discarded() {
    let [a, b, x] = ["a", "b", "x"].map(Expr::symbol);
    let sum = Expr::add([a.clone(), b]);
    let compound = Expr::mul([x.clone(), Expr::pow(sum, -1).unwrap()]);
    let cancelled = Expr::mul([x, a.clone(), Expr::pow(a, -1).unwrap()]);
    let differentiated_by = symbols(["x"]);
    let inputs = symbols(["a", "b"]);
    for equation in [compound, cancelled] {
        let matrix = sparse_jacobian(&[equation], &differentiated_by).unwrap();
        assert_eq!(matrix.values()[0].domain_conditions().len(), 1);
        for language in [KernelLanguage::C99, KernelLanguage::Rust] {
            assert!(matches!(
                generate_sparse_kernel(&matrix, &inputs, "guard", language, SparseStorage::Csr),
                Err(KernelError::Codegen { entry: 0, .. })
            ));
        }
    }
}

#[test]
fn native_constant_functions_and_empty_patterns_have_valid_abis() {
    let x = Expr::symbol("x");
    let cosine = Expr::apply("cos", [Expr::integer(1)]);
    let variables = symbols(["x"]);
    let matrix = sparse_jacobian(&[Expr::mul([x, cosine])], &variables).unwrap();
    let empty = sparse_jacobian(&[Expr::integer(2)], &variables).unwrap();
    for language in [KernelLanguage::C99, KernelLanguage::Rust] {
        let artifact =
            generate_sparse_kernel(&matrix, &[], "constant", language, SparseStorage::Coo).unwrap();
        let empty =
            generate_sparse_kernel(&empty, &[], "empty", language, SparseStorage::Csr).unwrap();
        let mut source = [artifact.source(), empty.source()].concat();
        source.push_str(match language {
            KernelLanguage::C99 => concat!(
                "#include <assert.h>\nint main(void) {\n",
                "    double output[2];\n",
                "    assert(symrs_sparse_constant_batch(NULL, 0, 2, output, 2) == 0);\n",
                "    assert(fabs(output[0] - cos(1.0)) < 1e-12 && output[0] == output[1]);\n",
                "    assert(symrs_sparse_empty_batch(NULL, 0, 2, NULL, 0) == 0);\n",
                "    assert(symrs_sparse_empty_row_offsets[1] == 0);\n    return 0;\n}\n",
            ),
            KernelLanguage::Rust => concat!(
                "fn main() {\n    let mut output = [0.0; 2];\n",
                "    symrs_sparse_constant::batch(&[], 2, &mut output).unwrap();\n",
                "    assert!((output[0] - 1.0_f64.cos()).abs() < 1e-12 && output[0] == output[1]);\n",
                "    symrs_sparse_empty::batch(&[], 2, &mut []).unwrap();\n",
                "    assert_eq!(symrs_sparse_empty::ROW_OFFSETS, [0, 0]);\n}\n",
            ),
        });
        compile_and_run(language, &source);
    }
}

fn check_native(
    jacobian: &SparseMatrix,
    hessian: &SparseMatrix,
    variables: &[Symbol],
    input: &[f64],
    expected_jacobian: &[f64],
    expected_hessian: &[f64],
) {
    for language in [KernelLanguage::C99, KernelLanguage::Rust] {
        let mut source = String::new();
        let mut checks = String::new();
        for (matrix, storage, name, expected) in [
            (jacobian, SparseStorage::Csr, "jac", expected_jacobian),
            (hessian, SparseStorage::Coo, "hess", expected_hessian),
        ] {
            assert_eq!(expected.len(), matrix.values().len() * 2);
            let artifact = matrix
                .emit_kernel(variables, name, language, storage)
                .unwrap();
            source.push_str(artifact.source());
            checks.push_str(&native_checks(
                matrix,
                storage,
                artifact.namespace(),
                language,
                input,
                expected,
            ));
        }
        match language {
            KernelLanguage::C99 => write!(
                source,
                "\n#include <assert.h>\nint main(void) {{\n{checks}\nreturn 0;\n}}\n"
            )
            .unwrap(),
            KernelLanguage::Rust => write!(source, "\nfn main() {{\n{checks}\n}}\n").unwrap(),
        }
        compile_and_run(language, &source);
    }
}

fn native_checks(
    matrix: &SparseMatrix,
    storage: SparseStorage,
    name: &str,
    language: KernelLanguage,
    input: &[f64],
    expected: &[f64],
) -> String {
    let pattern = matrix.pattern();
    let cols = pattern.column_indices();
    let (row_key, rows) = match storage {
        SparseStorage::Csr => ("row_offsets", pattern.row_offsets().to_vec()),
        SparseStorage::Coo => (
            "row_indices",
            pattern
                .row_offsets()
                .windows(2)
                .enumerate()
                .flat_map(|(row, pair)| std::iter::repeat_n(row, pair[1] - pair[0]))
                .collect(),
        ),
    };
    let n = input.len();
    let nnz = expected.len() / 2;
    let out = expected.len();
    let scalar_in = input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p[0])
        .collect::<Vec<_>>();
    let scalar_out = expected
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p[0])
        .collect::<Vec<_>>();
    match language {
        KernelLanguage::C99 => format!(
            concat!(
                "{{ const double input[] = {{{input}}}; double output[{out}];\n",
                "const double expected[] = {{{expected}}};\n",
                "assert({name}_batch(input, {n}, 2, output, {out}) == 0);\n",
                "for (size_t i = 0; i < {out}; ++i) assert(fabs(output[i] - expected[i]) < 1e-12);\n",
                "const double single[] = {{{scalar_in}}}; const double single_expected[] = {{{scalar_out}}};\n",
                "assert({name}_values(single, {half}, output, {nnz}) == 0);\n",
                "for (size_t i = 0; i < {nnz}; ++i) assert(fabs(output[i] - single_expected[i]) < 1e-12);\n",
                "assert({name}_values(single, {half}, NULL, {nnz}) == 4);\n",
                "assert({name}_batch(NULL, 0, SIZE_MAX, NULL, 0) == 4);\n",
                "assert({name}_batch(NULL, 0, 0, NULL, 0) == 0);\n",
                "const size_t row[] = {{{rows}}}; const size_t col[] = {{{cols}}};\n",
                "for (size_t i = 0; i < {rl}; ++i) assert({name}_{row_key}[i] == row[i]);\n",
                "for (size_t i = 0; i < {nnz}; ++i) assert({name}_column_indices[i] == col[i]); }}\n"
            ),
            name = name,
            input = elements(input),
            expected = elements(expected),
            n = n,
            out = out,
            nnz = nnz,
            half = n / 2,
            rows = elements(&rows),
            rl = rows.len(),
            cols = elements(cols),
            row_key = row_key,
            scalar_in = elements(&scalar_in),
            scalar_out = elements(&scalar_out)
        ),
        KernelLanguage::Rust => format!(
            concat!(
                "{{ use {name} as kernel; let mut output = [0.0; {out}];\n",
                "kernel::batch(&{input:?}, 2, &mut output).unwrap();\n",
                "for (actual, expected) in output.into_iter().zip({expected:?}) {{ assert!((actual - expected).abs() < 1e-12); }}\n",
                "let mut scalar = [0.0; {nnz}]; kernel::values(&{scalar_in:?}, &mut scalar).unwrap();\n",
                "assert_eq!(scalar, {scalar_out:?});\n",
                "assert_eq!(kernel::values(&{scalar_in:?}, &mut []), Err(kernel::KernelRuntimeError::BadShape));\n",
                "assert_eq!(kernel::batch(&[], usize::MAX, &mut []), Err(kernel::KernelRuntimeError::BadShape));\n",
                "kernel::batch(&[], 0, &mut []).unwrap();\n",
                "assert_eq!(kernel::{row_key}, {rows:?}); assert_eq!(kernel::COLUMN_INDICES, {cols:?}); }}\n"
            ),
            name = name,
            out = out,
            input = input,
            expected = expected,
            nnz = nnz,
            scalar_in = scalar_in,
            scalar_out = scalar_out,
            row_key = row_key.to_ascii_uppercase(),
            rows = rows,
            cols = cols
        ),
    }
}

fn elements<T: std::fmt::Debug>(values: &[T]) -> String {
    format!("{values:?}").trim_matches(['[', ']']).to_owned()
}

fn compile_and_run(language: KernelLanguage, source: &str) {
    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
    let path = PathBuf::from(format!(
        "/var/tmp/symrs-sparse-native-{}-{}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path).unwrap();
    let temp = NativeTemp(path);
    let executable = temp.0.join("kernel");
    let mut compiler = match language {
        KernelLanguage::C99 => {
            let input = temp.0.join("kernel.c");
            std::fs::write(&input, source).unwrap();
            let mut cc = Command::new("cc");
            cc.args([
                "-std=c99",
                "-pedantic-errors",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
            ])
            .arg(input)
            .arg("-lm");
            cc
        }
        KernelLanguage::Rust => {
            let input = temp.0.join("kernel.rs");
            std::fs::write(&input, source).unwrap();
            let mut rustc = Command::new("rustc");
            rustc
                .args(["--edition=2024", "-D", "warnings", "-O"])
                .arg(input);
            rustc
        }
    };
    let compile = compiler.arg("-o").arg(&executable).output().unwrap();
    assert!(
        compile.status.success(),
        "{language:?} compilation failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(executable)
        .current_dir(&temp.0)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{language:?} execution failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

struct NativeTemp(PathBuf);

impl Drop for NativeTemp {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).expect("remove native kernel fixture directory");
    }
}

fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
    names.into_iter().map(Symbol::new).collect()
}

fn square(value: &Expr) -> Expr {
    Expr::pow(value.clone(), 2).unwrap()
}

fn scale(coefficient: i64, value: Expr) -> Expr {
    Expr::mul([Expr::integer(coefficient), value])
}
