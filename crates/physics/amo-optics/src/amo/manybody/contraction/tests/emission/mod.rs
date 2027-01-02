use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use num_traits::ToPrimitive as _;

use super::*;
use TensorInput::{InverseGap, SpatialDoubles, SpatialInteraction, SpinDoubles, SpinInteraction};

const NO: usize = 2;
const NV: usize = 3;
const N: usize = NO + NV;

#[test]
fn generated_c99_and_rust_compile_and_match_direct_evaluation() {
    let limits = ContractionLimits::default();
    let mixed = mixed_equation();
    let broadcast = equation(&[O, V], term(&[], &[]));
    let scalar = equation(&[], term(&[], &[]));
    let plans = plan_contractions(&mixed, limits).unwrap();
    let scratch = plans
        .iter()
        .map(|frontier| {
            let selected = super::super::ContractionPlan::select_balanced(frontier).unwrap();
            selected.scratch_at(NO, NV).to_usize().unwrap()
        })
        .max()
        .unwrap();
    assert!(scratch > 0);

    let (arrays, expected) = fixture();
    let temp = std::env::temp_dir().join(format!("symrs-contraction-{}", std::process::id()));
    std::fs::create_dir(&temp).unwrap();
    for backend in [Backend::C99, Backend::Rust] {
        let mut source = String::new();
        for (eq, name) in [
            (&mixed, "mixed"),
            (&broadcast, "broadcast"),
            (&scalar, "scalar"),
        ] {
            let kernel = match backend {
                Backend::C99 => generate_c99_kernel(eq, name, limits),
                Backend::Rust => generate_rust_kernel(eq, name, limits),
            }
            .unwrap();
            source.push_str(&kernel);
        }
        backend.harness(&mut source, &arrays, &expected, scratch);
        backend.compile_and_run(&temp, &source);
    }
    std::fs::remove_dir_all(temp).unwrap();
}

fn mixed_equation() -> TensorEquation {
    let half = |n: i64, mut term: TensorTerm| {
        term.coefficient = BigRational::new(n.into(), 2.into());
        term
    };
    TensorEquation {
        output_spaces: vec![V, O],
        terms: vec![
            half(
                -3,
                term(
                    &[O, V],
                    &[
                        (Fock, &[0, 2]),
                        (Singles, &[3, 2]),
                        (Fock, &[3, 1]),
                        (Kronecker, &[0, 3]),
                    ],
                ),
            ),
            half(1, term(&[O], &[(Fock, &[2, 2])])),
            term(&[], &[]),
            half(
                1,
                term(
                    &[O, V],
                    &[
                        (InverseGap, &[0, 3, 1, 2]),
                        (SpinDoubles, &[3, 0, 2, 1]),
                        (SpatialDoubles, &[0, 3, 2, 1]),
                    ],
                ),
            ),
            half(
                1,
                term(
                    &[O, V],
                    &[
                        (SpinInteraction, &[0, 2, 3, 1]),
                        (SpatialInteraction, &[3, 1, 0, 2]),
                    ],
                ),
            ),
            term(&[], &[(Kronecker, &[0, 1])]),
            term(&[], &[(Fock, &[0, 0])]),
        ],
    }
}

fn fixture() -> (Vec<(&'static str, Vec<f64>)>, Vec<f64>) {
    let data = |size, offset| {
        (0..size)
            .map(|p| f64::from((p + offset) % 7 - 3))
            .collect::<Vec<_>>()
    };
    let full = i32::try_from(N.pow(4)).unwrap();
    let doubles = i32::try_from((NO * NV).pow(2)).unwrap();
    let arrays = vec![
        ("fock", data(i32::try_from(N * N).unwrap(), 0)),
        ("spin_v", data(full, 1)),
        ("space_v", data(full, 2)),
        ("singles", data(i32::try_from(NO * NV).unwrap(), 3)),
        ("spin_t", data(doubles, 4)),
        ("space_t", data(doubles, 5)),
        ("gap", data(doubles, 6)),
    ];
    let global = |p, q, r, s| ((p * N + q) * N + r) * N + s;
    let local = |a, b, i, j| ((a * NV + b) * NO + i) * NO + j;
    let f = |p, q| arrays[0].1[p * N + q];
    let trace = (0..NO).map(|m| f(m, m)).sum::<f64>();
    let mut expected = Vec::new();
    for a in 0..NV {
        for i in 0..NO {
            let mut first = 0.0;
            let mut amplitudes = 0.0;
            let mut integrals = 0.0;
            for b in 0..NV {
                for m in 0..NO {
                    if a == b {
                        first += f(a + NO, m) * arrays[3].1[b * NO + m] * f(b + NO, i);
                    }
                    amplitudes += arrays[6].1[local(a, b, i, m)]
                        * arrays[4].1[local(b, a, m, i)]
                        * arrays[5].1[local(a, b, m, i)];
                    integrals += arrays[1].1[global(a + NO, m, b + NO, i)]
                        * arrays[2].1[global(b + NO, i, a + NO, m)];
                }
            }
            expected.push(
                -1.5 * first
                    + 0.5 * trace
                    + 1.0
                    + 0.5 * amplitudes
                    + 0.5 * integrals
                    + f(a + NO, a + NO),
            );
        }
    }
    (arrays, expected)
}

#[derive(Clone, Copy)]
enum Backend {
    C99,
    Rust,
}

impl Backend {
    fn harness(
        self,
        source: &mut String,
        arrays: &[(&str, Vec<f64>)],
        expected: &[f64],
        work: usize,
    ) {
        match self {
            Self::C99 => {
                source.push_str(C_MAIN_BEGIN);
                writeln!(source, "enum {{ NO = {NO}, NV = {NV}, WORK = {work} }};").unwrap();
                for (name, data) in arrays
                    .iter()
                    .map(|(name, data)| (*name, data.as_slice()))
                    .chain([("expected", expected)])
                {
                    let data = format!("{data:?}");
                    writeln!(
                        source,
                        "const double {name}[] = {{{}}};",
                        &data[1..data.len() - 1]
                    )
                    .unwrap();
                }
                source.push_str(C_MAIN_END);
            }
            Self::Rust => {
                source.push_str("fn main() {\n");
                writeln!(source, "let (no, nv, work_need) = ({NO}, {NV}, {work});").unwrap();
                for (name, data) in arrays
                    .iter()
                    .map(|(name, data)| (*name, data.as_slice()))
                    .chain([("expected", expected)])
                {
                    writeln!(source, "let {name} = {data:?};").unwrap();
                }
                source.push_str(RUST_MAIN_END);
            }
        }
    }

    fn compile_and_run(self, temp: &Path, source: &str) {
        let (filename, compiler, flags): (_, _, &[_]) = match self {
            Self::C99 => (
                "kernel.c",
                std::env::var_os("CC").unwrap_or_else(|| "cc".into()),
                &[
                    "-std=c99",
                    "-pedantic-errors",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                ],
            ),
            Self::Rust => (
                "kernel.rs",
                std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()),
                &["--edition=2024", "-D", "warnings"],
            ),
        };
        let input = temp.join(filename);
        let output = temp.join(format!("{filename}.exe"));
        std::fs::write(&input, source).unwrap();
        run(Command::new(compiler)
            .args(flags)
            .arg(input)
            .arg("-o")
            .arg(&output));
        run(&mut Command::new(output));
    }
}

fn run(command: &mut Command) {
    let result = command
        .output()
        .unwrap_or_else(|error| panic!("could not execute {command:?}: {error}"));
    assert!(
        result.status.success(),
        "{command:?} failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

const C_MAIN_BEGIN: &str = r#"#include <assert.h>
int main(void) {
"#;

const C_MAIN_END: &str = r#"
    double out[NO * NV + 1];
    double work[WORK + 1];
    for (size_t i = 0; i <= NO * NV; ++i) out[i] = 91.0;
    for (size_t i = 0; i <= WORK; ++i) work[i] = 92.0;
    #define LEN(a) (sizeof(a) / sizeof((a)[0]))
    #define TAIL spin_v, LEN(spin_v), space_v, LEN(space_v), singles, LEN(singles), spin_t, LEN(spin_t), space_t, LEN(space_t), gap, LEN(gap), out, LEN(out)
    assert(!symrs_mixed(NO, NV, fock, LEN(fock) - 1, TAIL, work, WORK));
    assert(!symrs_mixed(NO, NV, NULL, LEN(fock), TAIL, work, WORK));
    assert(!symrs_mixed(SIZE_MAX, 1, fock, LEN(fock), TAIL, work, WORK));
    assert(!symrs_mixed(NO, NV, fock, LEN(fock), TAIL, work, WORK - 1));
    for (size_t i = 0; i <= NO * NV; ++i) assert(out[i] == 91.0);
    for (size_t i = 0; i <= WORK; ++i) assert(work[i] == 92.0);
    assert(symrs_mixed(NO, NV, fock, LEN(fock), TAIL, work, WORK));
    for (size_t i = 0; i < NO * NV; ++i) assert(out[i] == expected[i]);
    assert(out[NO * NV] == 91.0 && work[WORK] == 92.0);
    assert(symrs_broadcast(SIZE_MAX, 0, NULL, 0, NULL, 0));
    assert(!symrs_broadcast(SIZE_MAX, 2, out, LEN(out), NULL, 0));
    assert(symrs_scalar(0, 0, out, 1, NULL, 0) && out[0] == 1.0);
    return 0;
}
"#;

const RUST_MAIN_END: &str = r#"
    let mut out = vec![91.0; no * nv + 1];
    let mut work = vec![92.0; work_need + 1];
    let mut mixed = |o, v, f, w| symrs_mixed(o, v, f, &spin_v, &space_v, &singles, &spin_t, &space_t, &gap, &mut out, &mut work[..w]);
    assert_eq!(mixed(no, nv, &fock[..fock.len() - 1], work_need), None);
    assert_eq!(mixed(usize::MAX, 1, &fock, work_need), None);
    assert_eq!(mixed(no, nv, &fock, work_need - 1), None);
    assert!(out.iter().all(|&x| x == 91.0));
    assert!(work.iter().all(|&x| x == 92.0));
    assert_eq!(symrs_mixed(no, nv, &fock, &spin_v, &space_v, &singles, &spin_t, &space_t, &gap, &mut out, &mut work[..work_need]), Some(()));
    assert_eq!(&out[..no * nv], &expected);
    assert_eq!((out[no * nv], work[work_need]), (91.0, 92.0));
    assert_eq!(symrs_broadcast(usize::MAX, 0, &mut [], &mut []), Some(()));
    assert_eq!(symrs_broadcast(usize::MAX, 2, &mut out, &mut []), None);
    assert_eq!(symrs_scalar(0, 0, &mut out[..1], &mut []), Some(()));
    assert_eq!(out[0], 1.0);
}
"#;
