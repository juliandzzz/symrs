use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::Instant;

use rayon::{ThreadPool, ThreadPoolBuilder};
use symrs::{AlgebraicRewrite, CacheGeometry, Expr, OptimizedProgram, optimize_for_evaluation};

const VARIABLES: usize = 32;
const TERMS: u32 = 768;
const SHARED_TERMS: u32 = 192;
const POINTS: usize = 16_387;
const SAMPLES: usize = 9;
const SINGLE_POINT_TERMS: u32 = 16_384;

fn main() {
    if !support::requested() {
        return;
    }

    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let rows = (0..POINTS)
        .flat_map(|point| {
            (0..VARIABLES).map(move |variable| {
                let residue = (point * (257 + 18 * variable) + 71 * variable) % 32_768;
                residue as f64 / 16_384.0 - 1.0
            })
        })
        .collect::<Vec<_>>();

    println!(
        "One Rayon worker; {POINTS} row-major points; {SAMPLES} samples per path (median [min–max])"
    );
    println!("Scalar and batch materialize outputs; streams consume borrowed chunks in place.");
    let cache = CacheGeometry::detect();
    println!(
        "L1d: {} KiB; L2: {} KiB",
        cache.l1d_bytes / 1024,
        cache.l2_bytes / 1024
    );
    pool.install(|| {
        compare("arithmetic", false, &rows);
        compare("transcendental shared DAG", true, &rows);
    });
    compare_single_point_pools(&pool);
}

fn compare(name: &str, with_sine: bool, rows: &[f64]) {
    let program = workload(with_sine);
    let counts = program.op_counts();
    assert!(
        counts.total() >= 3_000,
        "{name}: expected thousands of operations"
    );
    let expected_calls = if with_sine {
        TERMS / 4 + SHARED_TERMS + 2
    } else {
        0
    };
    assert_eq!(counts.calls, expected_calls as usize);
    if with_sine {
        assert!(program.scratch_slots() >= SHARED_TERMS as usize);
    }

    let width = program.recommended_point_block_width();
    let recommended = program.recommended_stream_chunk_size();
    let cases = [
        ("scalar loop", Evaluation::Scalar),
        ("adaptive batch", Evaluation::Batch),
        ("recommended stream", Evaluation::Stream(recommended)),
        // Odd alternatives exercise incomplete point blocks at chunk boundaries.
        (
            "small stream",
            Evaluation::Stream(NonZeroUsize::new(127).unwrap()),
        ),
        (
            "large stream",
            Evaluation::Stream(NonZeroUsize::new(8_195).unwrap()),
        ),
    ];

    // The full bit check also warms each path and its reusable worker scratch.
    let expected = scalar_loop(&program, rows);
    assert!(expected.iter().all(|value| value.is_finite()));
    for &(label, case) in &cases[1..] {
        let chunk_size = match case {
            Evaluation::Stream(chunk) => chunk.get(),
            _ => POINTS,
        };
        let mut start = 0;
        case.evaluate(&program, rows, |values| {
            assert_eq!(
                values.len(),
                (POINTS - start).min(chunk_size),
                "{name}, {label}: unexpected chunk length at point {start}",
            );
            let end = start + values.len();
            for (offset, (&actual, &reference)) in
                values.iter().zip(&expected[start..end]).enumerate()
            {
                assert_eq!(
                    actual.to_bits(),
                    reference.to_bits(),
                    "{name}, {label}, point {}",
                    start + offset
                );
            }
            start = end;
        });
        assert_eq!(start, POINTS, "{name}, {label}: output count");
    }

    let mut samples = cases.map(|_| Vec::with_capacity(SAMPLES));
    for round in 0..SAMPLES {
        for offset in 0..cases.len() {
            let index = (round + offset) % cases.len();
            let (_, case) = cases[index];
            let start = Instant::now();
            case.evaluate(&program, black_box(rows), |values| {
                black_box(values);
            });
            samples[index].push(start.elapsed());
        }
    }
    for times in &mut samples {
        times.sort_unstable();
    }
    let scalar_s = samples[0][SAMPLES / 2].as_secs_f64();
    let batch_s = samples[1][SAMPLES / 2].as_secs_f64();

    println!(
        "\n{name}: {} primitive ops/point ({} add, {} mul, {} call, {} pow), {} SSA instructions, {} scratch slots",
        counts.total(),
        counts.adds,
        counts.muls,
        counts.calls,
        counts.pows,
        program.instruction_count(),
        program.scratch_slots(),
    );
    println!("  Recommended B={width}, stream chunk={recommended} points");
    for ((label, case), times) in cases.into_iter().zip(samples) {
        let seconds = times[SAMPLES / 2].as_secs_f64();
        let setting = match case {
            Evaluation::Scalar => "B=1".to_owned(),
            Evaluation::Batch => format!("B={width}"),
            Evaluation::Stream(chunk) => {
                format!("chunk={chunk}, {} chunks", POINTS.div_ceil(chunk.get()))
            }
        };
        println!(
            "  {label:18} {setting:25} {:8.2} ms [{:.2}–{:.2}], {:6.3} Mpoints/s, {:5.2}x vs scalar, {:5.2}x vs batch",
            seconds * 1e3,
            times[0].as_secs_f64() * 1e3,
            times[SAMPLES - 1].as_secs_f64() * 1e3,
            POINTS as f64 / seconds / 1e6,
            scalar_s / seconds,
            batch_s / seconds,
        );
    }
}

fn workload(with_sine: bool) -> OptimizedProgram {
    let variables: [_; VARIABLES] =
        std::array::from_fn(|index| Expr::symbol(format!("x{index:02}")));
    let terms = (1..=TERMS).map(|term| {
        let index = term as usize % VARIABLES;
        let x = variables[index].clone();
        let y = variables[(index + 1) % VARIABLES].clone();
        let left = Expr::add([x, Expr::integer(term)]);
        let right = Expr::add([Expr::mul([Expr::integer(3), y]), Expr::integer(term + 1)]);
        let product = Expr::mul([left, right]);
        if with_sine && term % 4 == 0 {
            Expr::apply("sin", [product])
        } else {
            product
        }
    });
    let expression = if with_sine {
        let shared: Vec<_> = (1..=SHARED_TERMS)
            .map(|term| {
                let variable = variables[term as usize % VARIABLES].clone();
                Expr::apply("sin", [Expr::add([variable, Expr::integer(term)])])
            })
            .collect();
        let sum = Expr::apply("cos", [Expr::add(shared.iter().cloned())]);
        let product = Expr::apply("cos", [Expr::mul(shared)]);
        Expr::add(terms.chain([sum, product]))
    } else {
        Expr::add(terms)
    };
    let program = optimize_for_evaluation(&expression).unwrap();
    assert_eq!(program.variables().len(), VARIABLES);
    program
}

#[derive(Clone, Copy)]
enum Evaluation {
    Scalar,
    Batch,
    Stream(NonZeroUsize),
}

impl Evaluation {
    fn evaluate(self, program: &OptimizedProgram, rows: &[f64], mut emit: impl FnMut(&[f64])) {
        match self {
            Self::Scalar => emit(&scalar_loop(program, rows)),
            Self::Batch => emit(&program.eval_batch_rows_f64(rows, VARIABLES).unwrap()),
            Self::Stream(chunk) => program
                .eval_stream_rows_f64(rows, VARIABLES, chunk, emit)
                .unwrap(),
        }
    }
}

fn scalar_loop(program: &OptimizedProgram, rows: &[f64]) -> Vec<f64> {
    rows.as_chunks::<VARIABLES>()
        .0
        .iter()
        .map(|point| program.eval_point_f64(point).unwrap())
        .collect()
}

fn compare_single_point_pools(single: &ThreadPool) {
    const EVALS_PER_SAMPLE: u32 = 16;
    const POINT: [f64; 2] = [1.25, -2.125];
    const PRIVATE_CALLS: usize = 4 * SINGLE_POINT_TERMS as usize;
    const { assert!(PRIVATE_CALLS > 32_768) };

    let parallel = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let pools = [single, &parallel];
    println!(
        "\nSingle-point evaluation: {SAMPLES} samples of {EVALS_PER_SAMPLE} evaluations per pool"
    );
    for (name, expression) in single_point_workloads() {
        let program = optimize_for_evaluation(&expression).unwrap();
        let counts = program.op_counts();
        assert_eq!(
            counts.calls,
            PRIVATE_CALLS + 2,
            "{name}: expected four private calls per term and two shared calls",
        );

        let [one, four] =
            pools.map(|pool| pool.install(|| program.eval_point_f64(&POINT).unwrap()));
        assert!(one.is_finite(), "{name}: expected a finite result");
        assert_eq!(
            one.to_bits(),
            four.to_bits(),
            "{name}: 1 vs 4 Rayon workers"
        );

        let mut samples = pools.map(|_| Vec::with_capacity(SAMPLES));
        for round in 0..SAMPLES {
            for offset in 0..pools.len() {
                let index = (round + offset) % pools.len();
                samples[index].push(pools[index].install(|| {
                    let start = Instant::now();
                    for _ in 0..EVALS_PER_SAMPLE {
                        black_box(program.eval_point_f64(black_box(&POINT)).unwrap());
                    }
                    start.elapsed()
                }));
            }
        }
        let [one_us, four_us] = samples.map(|mut times| {
            times.sort_unstable();
            times[SAMPLES / 2].as_secs_f64() * 1e6 / f64::from(EVALS_PER_SAMPLE)
        });

        println!(
            "  {name}: {} primitive ops ({} calls), {} SSA instructions; \
             1 worker {one_us:.2} µs, 4 workers {four_us:.2} µs, {:.2}x median speedup",
            counts.total(),
            counts.calls,
            program.instruction_count(),
            one_us / four_us,
        );
    }
}

fn single_point_workloads() -> [(&'static str, Expr); 2] {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let sin_x = Expr::apply("sin", [x.clone()]);
    let cos_y = Expr::apply("cos", [y.clone()]);
    let radius_squared_plus_one = Expr::add([
        Expr::pow(x, 2).unwrap(),
        Expr::pow(y, 2).unwrap(),
        Expr::integer(1),
    ]);
    let sum = Expr::add((1..=SINGLE_POINT_TERMS).map(|term| {
        let phase = Expr::mul([Expr::integer(term), radius_squared_plus_one.clone()]);
        let wave = Expr::apply("sin", [phase]);
        let shifted_wave = Expr::apply("cos", [Expr::add([cos_y.clone(), wave])]);
        let envelope = Expr::apply("exp", [Expr::mul([sin_x.clone(), shifted_wave])]);
        Expr::arctan(Expr::add([cos_y.clone(), envelope]))
    }));
    let amplitude = Expr::mul([sum.clone(), Expr::pow(radius_squared_plus_one, -1).unwrap()]);
    // The denominator is >= 1 over the reals, so its nonzero guard adds no restriction.
    let amplitude = AlgebraicRewrite
        .simplify(&amplitude, &[], 0)
        .unwrap()
        .expression;
    [("shared-CSE sum", sum), ("rational amplitude", amplitude)]
}

mod support {
    pub(super) fn requested() -> bool {
        // Cargo supplies --bench; test --all-targets executes harness-free targets without it.
        std::env::args_os().skip(1).any(|arg| arg == "--bench")
    }
}
