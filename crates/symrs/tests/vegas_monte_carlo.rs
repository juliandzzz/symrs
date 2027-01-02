use std::f64::consts::PI;

use rayon::ThreadPoolBuilder;
use symrs::math::{NumericalIntegrator, Sample, VegasError, VegasResult, VegasRng, eval_erf_f64};

fn gaussian(x: f64, center: f64, precision: f64) -> f64 {
    (-precision * (x - center).powi(2)).exp()
}

fn exact_gaussian(center: f64, precision: f64) -> f64 {
    let scale = precision.sqrt();
    PI.sqrt() / (2.0 * scale)
        * (eval_erf_f64(center * scale).unwrap() + eval_erf_f64((1.0 - center) * scale).unwrap())
}

fn product_gaussian(x: &[f64], peaks: &[(f64, f64)]) -> f64 {
    x.iter()
        .zip(peaks)
        .map(|(&x, &(c, p))| gaussian(x, c, p))
        .product()
}

fn exact_product(peaks: &[(f64, f64)]) -> f64 {
    peaks.iter().map(|&(c, p)| exact_gaussian(c, p)).product()
}

fn within_three_sigma(result: &VegasResult, exact: f64) {
    let z = (result.avg - exact).abs() / result.err;
    let ratio = result.iterations.last().unwrap().err / result.iterations[0].err;
    eprintln!(
        "z={z:.4}, last/first stderr={ratio:.4}, chi²/dof={:.4}",
        result.chi_sq_per_dof
    );
    assert!(
        result.err > 0.0 && z < 3.0,
        "estimate {result:?}, exact {exact}"
    );
    assert!(result.chi_sq.is_finite() && result.chi_sq >= 0.0);
    assert_eq!(
        result.chi_sq_per_dof,
        result.chi_sq / (result.iterations.len() - 1) as f64
    );
    assert_eq!(
        result.evaluations,
        result
            .iterations
            .iter()
            .map(|i| i.evaluations)
            .sum::<usize>()
    );
}

#[test]
fn one_dimensional_gaussian() {
    let mut grid = NumericalIntegrator::continuous(1, 32)
        .unwrap()
        .with_seed(19);
    let result = grid
        .integrate(7, 18_000, 0.45, |s| gaussian(s.c[0], 0.5, 50.0))
        .unwrap();
    within_three_sigma(&result, exact_gaussian(0.5, 50.0));
}

#[test]
fn sharp_off_center_peaks_in_two_and_four_dimensions() {
    let d2 = [(0.23, 410.0), (0.74, 500.0)];
    let d4 = [(0.22, 145.0), (0.79, 190.0), (0.32, 170.0), (0.66, 150.0)];
    for peaks in [&d2[..], &d4[..]] {
        let mut grid = NumericalIntegrator::continuous(peaks.len(), 32)
            .unwrap()
            .with_seed(31);
        let result = grid
            .integrate(8, 48_000, 0.55, |s| product_gaussian(&s.c, peaks))
            .unwrap();
        within_three_sigma(&result, exact_product(peaks));
        assert!(result.iterations[7].err < 0.50 * result.iterations[0].err);
    }
}

#[test]
fn oscillatory_signed_integrand() {
    let mut grid = NumericalIntegrator::continuous(2, 24)
        .unwrap()
        .with_seed(33);
    let result = grid
        .integrate(6, 14_000, 0.4, |s| {
            (PI * s.c[0]).sin() * (3.0 * s.c[1]).cos()
        })
        .unwrap();
    within_three_sigma(&result, (2.0 / PI) * 3.0_f64.sin() / 3.0);
}

#[test]
fn camel_two_correlated_peaks() {
    let a = [(0.25, 300.0), (0.31, 250.0)];
    let b = [(0.78, 340.0), (0.76, 300.0)];
    let mut grid = NumericalIntegrator::continuous(2, 32)
        .unwrap()
        .with_seed(121);
    let result = grid
        .integrate(8, 20_000, 0.5, |s| {
            product_gaussian(&s.c, &a) + 0.78 * product_gaussian(&s.c, &b)
        })
        .unwrap();
    within_three_sigma(&result, exact_product(&a) + 0.78 * exact_product(&b));
    assert!(result.iterations[7].err < 0.7 * result.iterations[0].err);
}

#[test]
fn separable_map_reduces_iid_variance() {
    let mut grid = NumericalIntegrator::continuous(1, 32).unwrap();
    let g = |s: &Sample| gaussian(s.c[0], 0.29, 160.0);
    let mut rng = VegasRng::new(27);
    let mut errors = Vec::new();
    for _ in 0..6 {
        let samples = grid.sample(12_000, &mut rng).unwrap();
        let values = samples.iter().map(g).collect::<Vec<_>>();
        errors.push(grid.add_training_samples(&samples, &values).unwrap().err);
        grid.update(0.55).unwrap();
    }
    eprintln!(
        "IID importance map last/first stderr={:.4}",
        errors[5] / errors[0]
    );
    assert!(errors[5] < 0.35 * errors[0]);
}

#[test]
fn stratification_moves_samples_to_variable_regions() {
    const N: usize = 4096;
    let mut grid = NumericalIntegrator::continuous(1, 1).unwrap().with_seed(27);
    let mut allocation = [0; 2];
    let mut i = 0;
    let result = grid
        .integrate(2, N, 0.0, |s| {
            let x = s.c[0];
            let iteration = i / N;
            i += 1;
            if x >= 0.75 {
                allocation[iteration] += 1;
                (256.0 * PI * x).sin()
            } else {
                0.0
            }
        })
        .unwrap();
    within_three_sigma(&result, 0.0);
    assert_eq!(allocation[0], N / 4);
    assert!(allocation[1] > N / 2);
    assert!(result.iterations[1].err < 0.8 * result.iterations[0].err);
}

fn hierarchy() -> NumericalIntegrator {
    NumericalIntegrator::discrete(vec![
        NumericalIntegrator::continuous(1, 16).unwrap(),
        NumericalIntegrator::discrete(vec![
            NumericalIntegrator::unit(),
            NumericalIntegrator::continuous(2, 16).unwrap(),
        ])
        .unwrap(),
    ])
    .unwrap()
}

#[test]
fn nested_channel_sum_and_probability_adaptation() {
    let mut grid = hierarchy().with_seed(17);
    let peaks = [(0.35, 18.0), (0.58, 25.0)];
    let result = grid
        .integrate(8, 22_000, 0.55, |s| match s.d.as_slice() {
            [0] => 3.0 * s.c[0].powi(2),
            [1, 0] => {
                assert!(s.c.is_empty());
                -0.125
            }
            [1, 1] => product_gaussian(&s.c, &peaks),
            _ => unreachable!("invalid channel path"),
        })
        .unwrap();
    within_three_sigma(&result, 1.0 - 0.125 + exact_product(&peaks));
    assert!(result.iterations[7].err < 0.5 * result.iterations[0].err);
    let probabilities: Vec<_> = grid
        .as_discrete()
        .unwrap()
        .channel_probabilities()
        .collect();
    assert!(probabilities[0] > 0.70 && probabilities[1] > 0.0);
}

#[test]
fn grid_training_merges_exactly_in_any_order() {
    let mut original = hierarchy().with_seed(9876);
    original
        .integrate(2, 10_000, 0.65, |s| s.c.iter().copied().sum::<f64>() + 0.5)
        .unwrap();
    let snapshot = original.export_grid();
    let mut master = NumericalIntegrator::import_grid(&snapshot).unwrap();
    let mut workers = Vec::new();
    let mut all_samples = Vec::new();
    let mut all_values = Vec::new();
    for worker in 0..4 {
        let mut grid = NumericalIntegrator::import_grid(&snapshot).unwrap();
        let mut rng = VegasRng::fork(42, worker);
        let samples = grid.sample(901 + worker as usize * 157, &mut rng).unwrap();
        let values: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(i, s)| match i % 8 {
                0 => 1e190,
                1 => -1e-197,
                _ => s.c.iter().map(|&x| (x - 0.3).powi(2)).sum(),
            })
            .collect();
        grid.add_training_samples(&samples, &values).unwrap();
        let payload = grid.export_grid();
        let imported = NumericalIntegrator::import_grid(&payload).unwrap();
        assert_eq!(imported.export_grid(), payload);
        workers.push(imported);
        all_samples.extend(samples);
        all_values.extend(values);
    }
    let serial = original
        .add_training_samples(&all_samples, &all_values)
        .unwrap();
    assert!(serial.avg.is_finite() && serial.err.is_finite());
    for worker in workers.iter().rev() {
        master.merge(worker).unwrap();
    }
    assert_eq!(original.export_grid(), master.export_grid());
    original.update(0.65).unwrap();
    master.update(0.65).unwrap();
    assert_eq!(original.export_grid(), master.export_grid());
    let mut rng = VegasRng::new(4421);
    let a = original.sample(1000, &mut rng.clone()).unwrap();
    let b = master.sample(1000, &mut rng).unwrap();
    assert_eq!(a, b);
    let evaluate = |s: &Sample| s.c.iter().copied().sum();
    assert_eq!(
        original.integrate(2, 4100, 0.4, evaluate).unwrap(),
        master.integrate(2, 4100, 0.4, evaluate).unwrap()
    );
}

#[test]
fn parallel_is_bitwise_reproducible_across_pools_and_serial() {
    let source = NumericalIntegrator::continuous(3, 24)
        .unwrap()
        .with_seed(828);
    let run = |width| {
        let pool = ThreadPoolBuilder::new().num_threads(width).build().unwrap();
        let mut grid = source.clone();
        let result = pool
            .install(|| grid.integrate_parallel(4, 33_017, 0.55, integrand))
            .unwrap();
        (result, grid.export_grid())
    };
    fn integrand(s: &Sample) -> f64 {
        gaussian(s.c[0], 0.44, 27.0) * (s.c[1] * (1.0 + s.c[2])).cos()
    }
    let one = run(1);
    let four = run(4);
    let mut serial = source.clone();
    let serial_result = serial.integrate(4, 33_017, 0.55, integrand).unwrap();
    assert_eq!(one, four);
    assert_eq!(one, (serial_result, serial.export_grid()));
    let mut short = source.clone();
    let mut serial = source;
    assert_eq!(
        short.integrate_parallel(2, 41, 0.5, integrand).unwrap(),
        serial.integrate(2, 41, 0.5, integrand).unwrap()
    );
}

#[test]
fn invalid_batches_and_incompatible_merges_are_atomic() {
    let mut grid = NumericalIntegrator::continuous(1, 16).unwrap();
    let original = grid.export_grid();
    let mut samples = grid.sample(24, &mut VegasRng::new(12)).unwrap();
    assert_eq!(
        grid.add_training_samples(&samples, &[]),
        Err(VegasError::LengthMismatch)
    );
    let mut values = vec![1.0; samples.len()];
    values[23] = f64::NAN;
    assert_eq!(
        grid.add_training_samples(&samples, &values),
        Err(VegasError::NonFiniteValue)
    );
    values[23] = 1.0;
    samples[23].weight *= 2.0;
    assert_eq!(
        grid.add_training_samples(&samples, &values),
        Err(VegasError::InvalidSample)
    );
    assert_eq!(grid.export_grid(), original);
    let mut changed = grid.clone();
    changed
        .integrate(1, 4096, 0.55, |s| gaussian(s.c[0], 0.2, 100.0))
        .unwrap();
    assert_eq!(grid.merge(&changed), Err(VegasError::IncompatibleGrid));
    assert_eq!(grid.export_grid(), original);
    assert_eq!(grid.update(-0.2), Err(VegasError::InvalidDamping));
    assert_eq!(
        grid.integrate(0, 4, 0.5, |_| 1.0),
        Err(VegasError::InvalidRunSize)
    );
    assert!(NumericalIntegrator::continuous(0, 16).is_err());
    assert!(NumericalIntegrator::discrete(vec![]).is_err());
}

#[test]
fn malformed_snapshots_fail_and_unit_estimator_is_exact() {
    let mut unit = NumericalIntegrator::unit();
    let result = unit.integrate(4, 37, 1.0, |_| -1.25).unwrap();
    assert_eq!(
        (result.avg, result.err, result.chi_sq, result.chi_sq_per_dof),
        (-1.25, 0.0, 0.0, 0.0)
    );
    let mut bytes = hierarchy().export_grid();
    for cut in 0..bytes.len() {
        assert!(matches!(
            NumericalIntegrator::import_grid(&bytes[..cut]),
            Err(VegasError::InvalidSnapshot)
        ));
    }
    bytes.push(0);
    assert!(NumericalIntegrator::import_grid(&bytes).is_err());
    bytes[8] ^= 0x80;
    assert!(NumericalIntegrator::import_grid(&bytes).is_err());
}

#[test]
fn seed_reproduces_stream_and_worker_indices_separate_streams() {
    let grid = NumericalIntegrator::continuous(1, 8).unwrap();
    let a = grid.sample(64, &mut VegasRng::new(0)).unwrap();
    let b = grid.sample(64, &mut VegasRng::new(0)).unwrap();
    let independent = grid.sample(64, &mut VegasRng::fork(0, 1)).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, independent);
    assert_ne!(
        VegasRng::fork(42, 0).next_u64(),
        VegasRng::fork(42, 1).next_u64()
    );
}
