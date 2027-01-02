//! Structural and timing regression tests for one mapped loop vs one unrolled
//! body. Both use the same StageProgram lowering, scalar AD result, input, and
//! stage-major sparse layout. No wall-clock threshold is asserted.
//! On Unix, `SYMRS_STAGE_NATIVE=3` times native mapped kernels. Add
//! `SYMRS_STAGE_FLAT_NATIVE=1` for matched unrolled builds. Prefer level 0
//! on large flat kernels if Clang optimization stalls. `SYMRS_STAGE_REPORT`
//! appends all measurements to a path for isolated test runners.

use std::{collections::HashMap, hint::black_box, io::Write, time::Instant};

use symrs::math::{differentiate, simplify_full};
use symrs_core::{Expr, Symbol, expand, substitute};

use super::{SparseMatrix, StageInput, StageMap, StageProgram, models::Model};

#[test]
fn race_car() {
    exercise("race", Model::race_car());
}

#[test]
fn neural_mpc() {
    exercise("mpc", Model::neural_mpc());
}

#[test]
fn unbumpercars() {
    exercise("cars", Model::unbumpercars());
}

fn exercise(name: &str, model: Model) {
    let mut previous: Option<[usize; 3]> = None;
    let mut previous_flat = [0; 3];
    for n in [20, 50, 100, 150] {
        let (loads, decisions) = model.layout(n);
        let start = Instant::now();
        let residuals =
            StageMap::new(&model.variables, &model.residuals, &loads, n, decisions).unwrap();
        let cost =
            StageMap::new(&model.variables, &model.lagrangian, &loads, n, decisions).unwrap();
        let jac = residuals.jacobian().unwrap();
        let hess = cost.hessian().unwrap();
        let ad_us = start.elapsed().as_micros();
        let mut counts = [0; 3];
        let mut flat_counts = [0; 3];
        if previous.is_none() {
            let vars = model.local_decisions();
            exact(jac.local(), residuals.local_outputs(), vars);
            let gradient = vars
                .iter()
                .map(|v| differentiate(&cost.local_outputs()[0], v).unwrap())
                .collect::<Vec<_>>();
            exact(hess.local(), &gradient, vars);
        }
        let input: Vec<_> = (0..decisions + n * model.residuals.shape().0)
            .map(|i| (i as f64 * 0.13).cos())
            .collect();
        for (i, label) in ["f", "J", "H"].into_iter().enumerate() {
            let start = Instant::now();
            let (mapped, local) = match i {
                0 => (residuals.compile().unwrap(), residuals.local_outputs()),
                1 => (jac.compile().unwrap(), jac.local().values()),
                _ => (hess.compile().unwrap(), hess.local().values()),
            };
            let map_us = start.elapsed().as_micros();
            let (flat, expand_us, flat_us) =
                unroll(&model.variables, &loads, local, n, input.len());
            counts[i] = mapped.instruction_count();
            flat_counts[i] = flat.instruction_count();
            assert!(flat_counts[i] > previous_flat[i] && flat_counts[i] > counts[i]);
            let (mapped_values, map_ns) = evaluate(&mapped, &input);
            let (flat_values, flat_ns) = evaluate(&flat, &input);
            assert_close(&mapped_values, &flat_values);
            let (plan_us, scatter_ns) = if i == 0 {
                (0, 0)
            } else {
                let start = Instant::now();
                let plan = if i == 1 {
                    jac.scatter_plan()
                } else {
                    hess.scatter_plan()
                }
                .unwrap();
                let plan_us = start.elapsed().as_micros();
                let mut values = vec![0.; plan.pattern().column_indices().len()];
                let ns = median_ns(|| {
                    plan.scatter(black_box(&mapped_values), black_box(&mut values))
                        .unwrap()
                });
                (plan_us, ns)
            };
            report(format!(
                "{name} {n} {label} ad_us={ad_us} lower_us={map_us}/{flat_us} expand_us={expand_us} instructions={}/{} eval_ns={map_ns}/{flat_ns} plan_us={plan_us} scatter_ns={scatter_ns}",
                counts[i], flat_counts[i]
            ));
            #[cfg(unix)]
            if let Ok(level) = std::env::var("SYMRS_STAGE_NATIVE")
                && i != 1
            {
                let level = level.parse::<u8>().unwrap();
                let (build, eval) = native(&mapped, &input, &mapped_values, level);
                report(format!(
                    "{name} {n} {label} mapped_native_us={build} mapped_native_ns={eval}"
                ));
                if std::env::var_os("SYMRS_STAGE_FLAT_NATIVE").is_none() {
                    continue;
                }
                let (flat_build, flat_eval) = native(&flat, &input, &mapped_values, level);
                report(format!(
                    "{name} {n} {label} native_us={build}/{flat_build} native_ns={eval}/{flat_eval}"
                ));
            }
        }
        if let Some(known) = previous {
            assert_eq!(counts, known);
        }
        previous = Some(counts);
        previous_flat = flat_counts;
    }
}

/// Independent scalar oracle checks every stored **and missing** local entry.
fn exact(matrix: &SparseMatrix, rows: &[Expr], vars: &[Symbol]) {
    let pattern = matrix.pattern();
    assert_eq!((pattern.rows(), pattern.cols()), (rows.len(), vars.len()));
    for (r, row) in rows.iter().enumerate() {
        for (c, var) in vars.iter().enumerate() {
            let expected = simplify_full(&differentiate(row, var).unwrap(), None);
            if let Ok(offset) = pattern.row(r).binary_search(&c) {
                let actual = &matrix.values()[pattern.row_offsets()[r] + offset];
                // Reverse accumulation can distribute an outer factor over
                // multiple paths. Compare exact coefficients and domains.
                assert_eq!(actual.domain_conditions(), expected.domain_conditions());
                assert_eq!(
                    expand(actual).unwrap(),
                    expand(&expected).unwrap(),
                    "local ({r},{c})"
                );
            } else {
                assert!(expected.is_zero(), "missing local ({r},{c}): {expected}");
            }
        }
    }
}

fn unroll(
    variables: &[Symbol],
    inputs: &[StageInput],
    outputs: &[Expr],
    n: usize,
    len: usize,
) -> (StageProgram, u128, u128) {
    let start = Instant::now();
    let flat_vars: Vec<_> = (0..len).map(|i| Symbol::new(format!("z{i:06}"))).collect();
    // One trip, so stride one and zero read the same inputs. Stride one keeps
    // flat arithmetic beside its stores instead of lifting every register
    // into the preheader of a dynamically ranged native loop.
    let flat_loads: Vec<_> = (0..len)
        .map(|offset| StageInput { offset, stride: 1 })
        .collect();
    let mut expanded = Vec::new();
    for k in 0..n {
        let substitutions: HashMap<_, _> = variables
            .iter()
            .zip(inputs)
            .map(|(var, input)| {
                let flat = &flat_vars[input.offset + k * input.stride];
                (Expr::symbol(var.name()), Expr::symbol(flat.name()))
            })
            .collect();
        expanded.extend(
            outputs
                .iter()
                .map(|expr| substitute(expr, &substitutions).unwrap()),
        );
    }
    let expand_us = start.elapsed().as_micros();
    let start = Instant::now();
    let program = StageProgram::compile(&flat_vars, &expanded, &flat_loads, 1).unwrap();
    (program, expand_us, start.elapsed().as_micros())
}

fn evaluate(program: &StageProgram, input: &[f64]) -> (Vec<f64>, u128) {
    let mut output = vec![0.; program.output_len()];
    let mut scratch = vec![0.; program.scratch_len()];
    let ns = median_ns(|| {
        program
            .evaluate_with_scratch(black_box(input), black_box(&mut output), &mut scratch)
            .unwrap()
    });
    (output, ns)
}

#[cfg(unix)]
fn native(program: &StageProgram, input: &[f64], expected: &[f64], level: u8) -> (u128, u128) {
    let start = Instant::now();
    let compiled = program.native_with_optimization(level).unwrap();
    let build = start.elapsed().as_micros();
    let mut output = vec![0.; program.output_len()];
    let ns = median_ns(|| {
        compiled
            .evaluate(black_box(input), black_box(&mut output))
            .unwrap()
    });
    assert_close(&output, expected);
    (build, ns)
}

fn median_ns(mut f: impl FnMut()) -> u128 {
    f();
    let mut samples = [0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..16 {
            f();
        }
        *sample = start.elapsed().as_nanos() / 16;
    }
    samples.sort_unstable();
    samples[3]
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1e-12 * (1.0 + e.abs()), "{a} vs {e}");
    }
}

fn report(line: String) {
    if let Some(path) = std::env::var_os("SYMRS_STAGE_REPORT") {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(file, "{line}").unwrap();
    } else {
        eprintln!("{line}");
    }
}
