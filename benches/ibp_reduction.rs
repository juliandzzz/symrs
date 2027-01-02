use std::collections::BTreeMap;
use std::time::Instant;

use symrs_hep::ibp::{IbpSystem, IntegralFamily, IntegralId, SeedBounds};

#[path = "../crates/physics/hep/tests/ibp/fixtures/ibp_reduction.rs"]
mod fixtures;
use fixtures::{assert_exact_reductions_equal, rational};

fn main() {
    if symrs_benches::requested() {
        benchmark_ibp_modular_vs_direct();
    }
}

fn benchmark_ibp_modular_vs_direct() {
    let bubble = IntegralFamily::equal_mass_bubble(rational(2, 5), rational(7, 3))
        .expect("equal-mass bubble family");
    let bubble_targets = vec![
        bubble.integral(&[2, 1]).expect("target"),
        bubble.integral(&[2, 2]).expect("target"),
        bubble.integral(&[3, 1]).expect("target"),
    ];
    benchmark_case(
        "one-loop equal-mass bubble",
        &bubble,
        &bubble_targets,
        SeedBounds::new(3, 0),
        3,
    );

    let sunrise =
        IntegralFamily::massless_sunrise(rational(7, 5)).expect("massless sunrise family");
    let sunrise_targets = vec![
        sunrise.integral(&[2, 1, 1, 0, 0]).expect("target"),
        sunrise.integral(&[1, 1, 1, 0, 0]).expect("target"),
    ];
    benchmark_case(
        "two-loop massless sunrise",
        &sunrise,
        &sunrise_targets,
        SeedBounds::new(2, 1),
        3,
    );

    let box_family =
        IntegralFamily::massless_box(rational(7, 5), rational(11, 7)).expect("massless box family");
    let box_targets = [
        box_family.integral(&[2, 1, 1, 1]).expect("target"),
        box_family.integral(&[1, 1, 1, 1]).expect("box master"),
        box_family
            .integral(&[1, 0, 1, 0])
            .expect("s-channel master"),
        box_family
            .integral(&[0, 1, 0, 1])
            .expect("t-channel master"),
    ];
    benchmark_case(
        "one-loop massless box",
        &box_family,
        &box_targets,
        SeedBounds::new(1, 0),
        3,
    );

    let kite =
        IntegralFamily::massive_kite(rational(7, 5), rational(2, 3)).expect("massive kite family");
    let kite_targets = [
        kite.integral(&[2, 1, 1, 1, 1]).expect("dotted kite"),
        kite.integral(&[1, 1, 1, 1, 1]).expect("kite master"),
        kite.integral(&[2, 0, 0, 1, 0])
            .expect("dotted tadpole product"),
    ];
    benchmark_case(
        "two-loop massive kite",
        &kite,
        &kite_targets,
        SeedBounds::new(1, 0),
        3,
    );
}

fn benchmark_case(
    name: &str,
    family: &IntegralFamily,
    targets: &[IntegralId],
    bounds: SeedBounds,
    primes: usize,
) {
    let system = IbpSystem::generate(family, targets, bounds).expect("benchmark system");
    let direct_start = Instant::now();
    let direct = system
        .reduce_direct(targets)
        .expect("benchmark direct reduction");
    let direct_time = direct_start.elapsed();
    let modular_start = Instant::now();
    let modular = system
        .reduce_modular(targets, &BTreeMap::new(), primes)
        .expect("benchmark modular reduction");
    let modular_time = modular_start.elapsed();
    assert_exact_reductions_equal(&direct, &modular, name);
    println!(
        "{name}: {} identities, {} columns, {} masters, direct {:?}, modular {:?} ({primes} primes), speedup {:.2}x",
        system.relations().len(),
        system.columns().len(),
        modular.stats.masters,
        direct_time,
        modular_time,
        direct_time.as_secs_f64() / modular_time.as_secs_f64(),
    );
}
