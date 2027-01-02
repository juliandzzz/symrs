//! Compare complete direct calls on the same prebuilt inputs; never time
//! a miss as a solution. Run `cargo bench -p symrs-benches --bench integration_fast_path`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use symrs::math::risch::{RischOutcome, integrate_risch};
use symrs::math::{cert::integrate_fast, differentiate, integrate_native};
use symrs::{Expr, Symbol, exp, sin};

fn main() {
    if !symrs_benches::requested() {
        return;
    }
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let square = Expr::pow(x.clone(), 2).unwrap();
    let linear = Expr::mul([3.into(), x.clone()]);
    let affine = Expr::add([linear.clone(), 2.into()]);
    let polynomial = Expr::add([
        Expr::pow(x.clone(), 6).unwrap(),
        Expr::mul([5.into(), Expr::pow(x.clone(), 3).unwrap()]),
        Expr::mul([(-7).into(), x.clone()]),
        1.into(),
    ]);
    let log_derivative = Expr::mul([
        2.into(),
        x.clone(),
        Expr::pow(Expr::add([square.clone(), 1.into()]), -1).unwrap(),
    ]);
    println!("Median time per complete call (7 batches, inputs prebuilt; — means not solved)");
    for input in [
        x.clone(),
        affine.clone(),
        polynomial,
        sin(linear),
        exp(affine),
        Expr::mul([x, exp(square)]),
        log_derivative,
    ] {
        compare(&input, &variable);
    }
}

fn compare(input: &Expr, variable: &Symbol) {
    let direct = || integrate_fast(black_box(input), black_box(variable)).unwrap();
    let reduction = || integrate_native(black_box(input), black_box(variable));
    let risch = || integrate_risch(black_box(input), black_box(variable));
    let primitive = direct();
    assert!(primitive.verify(), "replay: {input}");
    let derivative = differentiate(primitive.expression(), variable).unwrap();
    assert_eq!(
        derivative.without_conditions(),
        input.without_conditions(),
        "derivative: {input}"
    );
    let reduction_time = reduction().outcome().is_ok().then(|| median(reduction));
    let risch_time = matches!(risch(), Ok(RischOutcome::Elementary(_))).then(|| median(risch));
    let direct_time = median(direct);
    let display = |d: Option<Duration>| d.map_or_else(|| "—".to_owned(), |d| format!("{d:.3?}"));
    println!(
        "{input}: reduction {}, Risch {}, fast {direct_time:.3?}",
        display(reduction_time),
        display(risch_time)
    );
}

fn median<T>(run: impl Fn() -> T) -> Duration {
    let start = Instant::now();
    black_box(run());
    let warmup = start.elapsed().as_nanos().max(1);
    let calls = (Duration::from_millis(5).as_nanos() / warmup).max(1) as u32;
    let mut samples = [Duration::ZERO; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(run());
        }
        *sample = start.elapsed() / calls;
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}
