//! End-to-end physics verification for Laporta IBP reduction.

use std::collections::{BTreeMap, HashMap};

use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::ibp::{
    IbpSystem, IntegralFamily, IntegralId, ReductionMethod, ReductionResult, SeedBounds,
};

#[path = "fixtures/ibp_reduction.rs"]
mod fixtures;
mod sparse_reconstruction;
mod symmetry_discovery;
mod syzygy;
use fixtures::{assert_exact_reductions_equal, assert_rational_eq, rational, sub};

fn integer(value: i64) -> RationalFunction {
    rational(value, 1)
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

fn add(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.add(right).expect("exact rational-function sum")
}

fn mul(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.mul(right).expect("exact rational-function product")
}

fn div(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.div(right).expect("exact rational-function quotient")
}

fn neg(value: &RationalFunction) -> RationalFunction {
    value.neg()
}

fn power(base: &RationalFunction, exponent: i32) -> RationalFunction {
    if exponent >= 0 {
        base.pow(u32::try_from(exponent).expect("nonnegative power"))
            .expect("exact power")
    } else {
        base.reciprocal()
            .expect("nonzero base")
            .pow(u32::try_from(-exponent).expect("positive magnitude"))
            .expect("exact power")
    }
}

fn assert_coefficient(
    result: &ReductionResult,
    target: &IntegralId,
    master: &IntegralId,
    expected: &RationalFunction,
    context: &str,
) {
    let solution = result
        .solutions
        .get(target)
        .unwrap_or_else(|| panic!("{context}: missing target {target}"));
    let coefficient = solution
        .get(master)
        .unwrap_or_else(|| panic!("{context}: missing master {master} in {target}"));
    assert_rational_eq(coefficient, expected, context);
}

fn gamma_ratio(z: &RationalFunction, count: usize) -> RationalFunction {
    let mut ratio = integer(1);
    for offset in 0..count {
        ratio = mul(
            &ratio,
            &add(z, &integer(i64::try_from(offset).expect("offset"))),
        );
    }
    ratio
}

fn inverse_gamma_ratio(z: &RationalFunction, count: usize) -> RationalFunction {
    let mut ratio = integer(1);
    for offset in 1..=count {
        ratio = div(
            &ratio,
            &sub(z, &integer(i64::try_from(offset).expect("offset"))),
        );
    }
    ratio
}

/// Exact ratio `I(a,b) / I(1,1)` for the massless one-loop bubble.
fn massless_bubble_ratio(
    a: u32,
    b: u32,
    dimension: &RationalFunction,
    s: &RationalFunction,
) -> RationalFunction {
    let shift = usize::try_from(a + b - 2).expect("total degree");
    let numerator_shift = gamma_ratio(&sub(&integer(2), &mul(&rational(1, 2), dimension)), shift);
    let denominator_shift = gamma_ratio(&sub(dimension, &integer(i64::from(a + b))), shift);
    let half = sub(&mul(&rational(1, 2), dimension), &integer(1));
    let first = inverse_gamma_ratio(&half, usize::try_from(a - 1).expect("power"));
    let second = inverse_gamma_ratio(&half, usize::try_from(b - 1).expect("power"));
    let mut ratio = mul(&numerator_shift, &denominator_shift);
    ratio = mul(&ratio, &first);
    ratio = mul(&ratio, &second);
    let exponent = 2 - i32::try_from(a + b).expect("total degree");
    ratio = mul(&ratio, &power(s, exponent));
    div(&ratio, &factorial_ratio(a, b))
}
fn factorial_ratio(a: u32, b: u32) -> RationalFunction {
    let mut denominator = integer(1);
    for value in 1..a {
        denominator = mul(&denominator, &integer(i64::from(value)));
    }
    for value in 1..b {
        denominator = mul(&denominator, &integer(i64::from(value)));
    }
    denominator
}

fn tadpole_family() -> (IntegralFamily, RationalFunction) {
    let mass_squared = variable("m2");
    (
        IntegralFamily::massive_tadpole(mass_squared.clone()).unwrap(),
        mass_squared,
    )
}

#[test]
fn massive_tadpole_recursion_matches_closed_form() {
    let (family, mass_squared) = tadpole_family();
    let dimension = variable("d");
    let targets = (2..=4)
        .map(|power| family.integral(&[power]).expect("tadpole index"))
        .collect::<Vec<_>>();
    let system =
        IbpSystem::generate(&family, &targets, SeedBounds::new(4, 0)).expect("tadpole system");
    let result = system.reduce_direct(&targets).expect("tadpole reduction");
    assert_eq!(result.masters.len(), 1);
    let master = family.integral(&[1]).expect("master index");
    assert_eq!(result.masters[0], master);
    let mut expected = integer(1);
    for a in 1..4 {
        let factor = div(
            &sub(&dimension, &integer(2 * a)),
            &mul(&integer(2 * a), &mass_squared),
        );
        expected = mul(&expected, &factor);
        assert_coefficient(
            &result,
            &targets[usize::try_from(a - 1).expect("index")],
            &master,
            &expected,
            &format!("I({}) / I(1)", a + 1),
        );
    }
    assert_eq!(result.stats.method, ReductionMethod::Direct);
    assert!(result.stats.certified);
}

#[test]
fn massless_bubble_reduces_to_single_master() {
    let external = variable("s");
    let dimension = variable("d");
    let family = IntegralFamily::massless_bubble(external.clone()).unwrap();
    let targets = vec![
        family.integral(&[2, 1]).expect("target"),
        family.integral(&[1, 2]).expect("target"),
        family.integral(&[2, 2]).expect("target"),
        family.integral(&[3, 1]).expect("target"),
    ];
    let system =
        IbpSystem::generate(&family, &targets, SeedBounds::new(3, 0)).expect("bubble system");
    let result = system.reduce_direct(&targets).expect("bubble reduction");
    let master = family.integral(&[1, 1]).expect("bubble master");
    assert_eq!(result.masters, vec![master.clone()]);
    for (a, b) in [(2, 1), (1, 2), (2, 2), (3, 1)] {
        let target = family
            .integral(&[i32::try_from(a).expect("a"), i32::try_from(b).expect("b")])
            .expect("target");
        let expected = massless_bubble_ratio(a, b, &dimension, &external);
        assert_coefficient(
            &result,
            &target,
            &master,
            &expected,
            &format!("I({a},{b}) / I(1,1)"),
        );
    }
}

#[test]
fn massless_bubble_modular_matches_direct() {
    let external = variable("s");
    let family = IntegralFamily::massless_bubble(external.clone()).unwrap();
    let target = family.integral(&[2, 1]).expect("bubble target");
    let system = IbpSystem::generate(
        &family,
        std::slice::from_ref(&target),
        SeedBounds::new(3, 0),
    )
    .expect("bubble system");
    let direct = system
        .reduce_direct(std::slice::from_ref(&target))
        .expect("direct reduction");
    let mut specialization = BTreeMap::new();
    specialization.insert(Symbol::new("s"), rational(7, 3));
    let modular = system
        .reduce_modular(std::slice::from_ref(&target), &specialization, 3)
        .expect("modular reduction");
    assert_eq!(direct.masters, modular.masters);
    let direct_coefficient = direct.solutions[&target][&direct.masters[0]].clone();
    let modular_coefficient = &modular.solutions[&target][&modular.masters[0]];
    let replacements = specialization
        .iter()
        .map(|(symbol, value)| (symbol.clone(), value.clone()))
        .collect::<HashMap<_, _>>();
    let specialized = direct_coefficient
        .substitute(&replacements)
        .expect("specialize direct coefficient");
    assert_rational_eq(
        modular_coefficient,
        &specialized,
        "bubble modular vs direct",
    );
}

#[test]
fn equal_mass_bubble_reduces_to_bubble_and_tadpole_masters() {
    let mass_squared = variable("m2");
    let external = variable("s");
    let dimension = variable("d");
    let family = IntegralFamily::equal_mass_bubble(mass_squared.clone(), external.clone()).unwrap();
    let i11 = family.integral(&[1, 1]).expect("bubble master");
    let i10 = family.integral(&[1, 0]).expect("tadpole master");
    let i21 = family.integral(&[2, 1]).expect("target");
    let i22 = family.integral(&[2, 2]).expect("target");
    let system = IbpSystem::generate(&family, &[i21.clone(), i22.clone()], SeedBounds::new(2, 0))
        .expect("equal-mass system");
    let result = system
        .reduce_direct(&[i21.clone(), i22.clone()])
        .expect("equal-mass direct reduction");
    assert_eq!(result.masters, vec![i10.clone(), i11.clone()]);
    let t2 = div(
        &sub(&dimension, &integer(2)),
        &mul(&integer(2), &mass_squared),
    );
    let t3 = div(
        &mul(&sub(&dimension, &integer(4)), &t2),
        &mul(&integer(4), &mass_squared),
    );
    let denominator = sub(&mul(&integer(4), &mass_squared), &external);
    let i21_expected = div(&sub(&dimension, &integer(3)), &denominator);
    assert_coefficient(&result, &i21, &i11, &i21_expected, "I(2,1) / I(1,1)");
    let i21_tadpole = div(&neg(&t2), &denominator);
    assert_coefficient(&result, &i21, &i10, &i21_tadpole, "I(2,1) / I(1,0)");
    let i22_factor = div(
        &add(
            &sub(&dimension, &integer(6)),
            &div(&mul(&integer(4), &mass_squared), &external),
        ),
        &denominator,
    );
    let i22_expected = mul(&i22_factor, &i21_expected);
    assert_coefficient(&result, &i22, &i11, &i22_expected, "I(2,2) / I(1,1)");
    let i22_tadpole = div(
        &neg(&add(
            &mul(
                &add(
                    &sub(&dimension, &integer(6)),
                    &div(&mul(&integer(4), &mass_squared), &external),
                ),
                &t2,
            ),
            &mul(
                &mul(
                    &div(&mul(&integer(4), &mass_squared), &external),
                    &denominator,
                ),
                &t3,
            ),
        )),
        &mul(&denominator, &denominator),
    );
    assert_coefficient(&result, &i22, &i10, &i22_tadpole, "I(2,2) / I(1,0)");
}

#[test]
fn equal_mass_bubble_modular_matches_direct() {
    let mass_squared = variable("m2");
    let external = variable("s");
    let family = IntegralFamily::equal_mass_bubble(mass_squared, external).unwrap();
    let targets = vec![
        family.integral(&[2, 1]).expect("target"),
        family.integral(&[2, 2]).expect("target"),
    ];
    let system =
        IbpSystem::generate(&family, &targets, SeedBounds::new(2, 0)).expect("equal-mass system");
    let direct = system.reduce_direct(&targets).expect("direct reduction");
    let mut specialization = BTreeMap::new();
    specialization.insert(Symbol::new("s"), rational(7, 3));
    specialization.insert(Symbol::new("m2"), rational(2, 5));
    let modular = system
        .reduce_modular(&targets, &specialization, 3)
        .expect("modular reduction");
    assert_eq!(direct.masters, modular.masters);
    let replacements = specialization
        .iter()
        .map(|(symbol, value)| (symbol.clone(), value.clone()))
        .collect::<HashMap<_, _>>();
    for target in &targets {
        for master in &direct.masters {
            let direct_coefficient = direct.solutions[target][master].clone();
            let specialized = direct_coefficient
                .substitute(&replacements)
                .expect("specialize direct coefficient");
            let modular_coefficient = &modular.solutions[target][master];
            assert_rational_eq(
                modular_coefficient,
                &specialized,
                "equal-mass modular vs direct",
            );
        }
    }
}

#[test]
fn pruned_sunrise_reduction_is_deterministic_across_thread_counts() {
    let family = IntegralFamily::massless_sunrise(rational(7, 5)).unwrap();
    let targets = [
        family.integral(&[2, 1, 1, 0, 0]).unwrap(),
        family.integral(&[1, 1, 1, 0, 0]).unwrap(),
    ];
    let system = IbpSystem::generate(&family, &targets, SeedBounds::new(2, 1)).unwrap();
    let direct = system.reduce_direct(&targets).unwrap();
    let serial = system
        .reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 1)
        .unwrap();
    let parallel = system
        .reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 4)
        .unwrap();
    assert!(serial.stats.certified && parallel.stats.certified);
    assert_eq!(serial.stats.primes, parallel.stats.primes);
    assert_eq!(serial.stats.samples, parallel.stats.samples);
    assert_eq!(serial.masters, parallel.masters);
    assert_eq!(serial.solutions, parallel.solutions);
    assert_exact_reductions_equal(&direct, &parallel, "sunrise direct vs parallel");
}

#[test]
fn massless_sunrise_reduces_to_single_master() {
    let external = variable("s");
    let dimension = variable("d");
    let family = IntegralFamily::massless_sunrise(external.clone()).unwrap();
    let master = family.integral(&[1, 1, 1, 0, 0]).expect("sunrise master");
    let target = family.integral(&[2, 1, 1, 0, 0]).expect("sunrise target");
    let system = IbpSystem::generate(
        &family,
        &[master.clone(), target.clone()],
        SeedBounds::new(2, 1),
    )
    .expect("sunrise system");
    let mut specialization = BTreeMap::new();
    specialization.insert(Symbol::new("s"), rational(7, 5));
    let result = system
        .reduce_modular(&[master.clone(), target.clone()], &specialization, 3)
        .expect("sunrise modular reduction");
    assert_eq!(result.masters, vec![master.clone()]);
    let numerator = mul(
        &sub(&dimension, &integer(3)),
        &sub(&mul(&integer(3), &dimension), &integer(8)),
    );
    let expected = div(
        &neg(&numerator),
        &mul(&rational(7, 5), &sub(&dimension, &integer(4))),
    );
    assert_coefficient(
        &result,
        &target,
        &master,
        &expected,
        "sunrise I(2,1,1,0,0) / I(1,1,1,0,0)",
    );
}
#[test]
fn massless_triangle_reduces_to_bubble_master() {
    let external = variable("s");
    let dimension = variable("d");
    let family = IntegralFamily::massless_triangle(external.clone()).unwrap();
    let master = family.integral(&[1, 0, 1]).expect("triangle bubble master");
    let i111 = family.integral(&[1, 1, 1]).expect("triangle master");
    let i211 = family.integral(&[2, 1, 1]).expect("triangle target");
    let system = IbpSystem::generate(
        &family,
        &[i111.clone(), i211.clone()],
        SeedBounds::new(2, 1),
    )
    .expect("triangle system");
    let result = system
        .reduce_direct(&[i111.clone(), i211.clone()])
        .expect("triangle reduction");
    assert_eq!(result.masters, vec![master.clone()]);
    let i111_expected = div(
        &neg(&mul(&integer(2), &sub(&dimension, &integer(3)))),
        &mul(&sub(&dimension, &integer(4)), &external),
    );
    assert_coefficient(&result, &i111, &master, &i111_expected, "triangle I(1,1,1)");
    let i211_expected = div(
        &mul(&integer(2), &sub(&dimension, &integer(3))),
        &mul(&external, &external),
    );
    assert_coefficient(&result, &i211, &master, &i211_expected, "triangle I(2,1,1)");
    assert!(family.is_zero_sector(&family.integral(&[1, 1, 0]).expect("index")));
    assert!(family.is_zero_sector(&family.integral(&[0, 1, 1]).expect("index")));
}

#[test]
fn massless_box_reduces_dots_to_the_box_and_two_channel_bubbles() {
    let s = rational(7, 5);
    let t = rational(11, 7);
    let d = variable("d");
    let family = IntegralFamily::massless_box(s.clone(), t.clone()).unwrap();
    let integral = |powers: [i32; 4]| family.integral(&powers).expect("box integral");
    let box_master = integral([1, 1, 1, 1]);
    let s_bubble = integral([1, 0, 1, 0]);
    let t_bubble = integral([0, 1, 0, 1]);
    for adjacent in [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]] {
        assert!(family.is_zero_sector(&integral(adjacent)));
    }
    assert!(!family.is_zero_sector(&s_bubble));
    assert!(!family.is_zero_sector(&t_bubble));
    let dotted = integral([2, 1, 1, 1]);
    let crossed = integral([1, 2, 1, 1]);
    let targets = [box_master.clone(), dotted.clone(), crossed.clone()];
    let system = IbpSystem::generate(&family, &targets, SeedBounds::new(1, 0)).unwrap();
    let direct = system.reduce_direct(&targets).unwrap();
    let modular = system
        .reduce_modular(&targets, &BTreeMap::new(), 3)
        .unwrap();
    assert_exact_reductions_equal(&direct, &modular, "massless box");
    let mut masters = vec![box_master.clone(), s_bubble.clone(), t_bubble.clone()];
    masters.sort();
    assert_eq!(direct.masters, masters);
    assert_coefficient(&direct, &box_master, &box_master, &integer(1), "I1111");
    let five_minus_d = sub(&integer(5), &d);
    let factor = div(
        &mul(
            &integer(4),
            &mul(&sub(&d, &integer(3)), &sub(&d, &integer(5))),
        ),
        &sub(&d, &integer(6)),
    );
    for (target, channel, crossed_channel, bubble) in
        [(&dotted, &s, &t, &t_bubble), (&crossed, &t, &s, &s_bubble)]
    {
        assert_eq!(direct.solutions[target].len(), 2);
        assert_coefficient(
            &direct,
            target,
            &box_master,
            &div(&five_minus_d, channel),
            "dot → box",
        );
        let coefficient = div(&factor, &mul(channel, &power(crossed_channel, 2)));
        assert_coefficient(&direct, target, bubble, &coefficient, "dot → bubble");
    }
}

#[test]
fn massive_kite_reduces_a_top_sector_dot_and_a_tadpole_product() {
    let m_sq = rational(2, 3);
    let s = rational(7, 5);
    let d = variable("d");
    let family = IntegralFamily::massive_kite(s.clone(), m_sq.clone()).unwrap();
    let integral = |powers: [i32; 5]| family.integral(&powers).expect("kite integral");
    let dotted = integral([2, 1, 1, 1, 1]);
    let kite = integral([1, 1, 1, 1, 1]);
    let tadpoles = integral([1, 0, 0, 1, 0]);
    let dotted_tadpoles = integral([2, 0, 0, 1, 0]);
    for scaleless in [
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 1],
    ] {
        assert!(family.is_zero_sector(&integral(scaleless)));
    }
    assert!(!family.is_zero_sector(&tadpoles));
    let targets = [dotted.clone(), kite.clone(), dotted_tadpoles.clone()];
    let system = IbpSystem::generate(&family, &targets, SeedBounds::new(1, 0)).unwrap();
    let direct = system.reduce_direct(&targets).unwrap();
    let modular = system
        .reduce_modular(&targets, &BTreeMap::new(), 3)
        .unwrap();
    assert_exact_reductions_equal(&direct, &modular, "massive kite");
    assert!(!modular.masters.contains(&dotted));
    // The undotted seed's loop-1 IBPs fix the top-sector coefficient
    // independently: drop pinched sectors and solve for the dots.
    let top_coefficient = div(
        &mul(&sub(&s, &mul(&integer(3), &m_sq)), &sub(&d, &integer(4))),
        &mul(&mul(&integer(2), &m_sq), &sub(&s, &mul(&integer(2), &m_sq))),
    );
    assert_coefficient(&modular, &dotted, &kite, &top_coefficient, "dot → kite");
    assert_eq!(modular.solutions[&dotted_tadpoles].len(), 1);
    let expected = div(&sub(&d, &integer(2)), &mul(&integer(2), &m_sq));
    assert_coefficient(
        &modular,
        &dotted_tadpoles,
        &tadpoles,
        &expected,
        "kite tadpole product",
    );
}

#[test]
fn family_dimensions_follow_sector_capacity_not_an_eight_momentum_cutoff() {
    use symrs_hep::ibp::IntegralFamilyError;

    let gram = vec![vec![integer(0); 9]; 9];
    let family = IntegralFamily::builder(1, gram)
        .complete_basis_with(Vec::new())
        .build()
        .unwrap();
    assert_eq!(family.base_line_count(), 10);
    assert_eq!(family.external_count(), 9);
    let loops = IntegralFamily::builder(9, vec![])
        .complete_basis_with(Vec::new())
        .build()
        .unwrap();
    assert_eq!(loops.base_line_count(), 45);
    for count in [11, usize::MAX] {
        assert!(matches!(
            IntegralFamily::builder(count, vec![])
                .complete_basis_with(Vec::new())
                .build(),
            Err(IntegralFamilyError::TooManyLines)
        ));
    }
}

#[test]
fn ibp_distinguishes_interrupts_and_expired_deadlines_from_reconstruction_failure() {
    use std::time::Duration;
    use symrs_core::{CancellationToken, Cancelled, with_cancellation, with_timeout};
    use symrs_hep::ibp::{IntegralFamilyError, ReductionError, SyzygyError, SyzygyIbpGenerator};

    let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
    let targets = [family.integral(&[2]).unwrap()];
    let generate = || IbpSystem::generate(&family, &targets, SeedBounds::new(2, 0));
    let system = generate().unwrap();
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(IntegralFamily::massless_tadpole(),
            Err(IntegralFamilyError::Cancelled(e)) if e.is_requested()));
        assert!(
            matches!(family.try_discover_symmetries(), Err(IntegralFamilyError::Cancelled(e)) if e.is_requested())
        );
        assert!(
            matches!(family.try_with_discovered_symmetries(), Err(IntegralFamilyError::Cancelled(e)) if e.is_requested())
        );
        assert!(matches!(generate(), Err(ReductionError::Cancelled(e)) if e.is_requested()));
        assert!(
            matches!(system.reduce_direct(&targets), Err(ReductionError::Cancelled(e)) if e.is_requested())
        );
        assert!(
            matches!(SyzygyIbpGenerator::new(&family, 1, 1), Err(SyzygyError::Cancelled(e)) if e.is_requested())
        );
    });
    let modular = || system.reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 2);
    assert!(
        matches!(with_timeout(Duration::ZERO, modular), Err(ReductionError::Cancelled(e)) if e == Cancelled::timeout())
    );
    assert_eq!(
        modular().unwrap().solutions,
        system.reduce_direct(&targets).unwrap().solutions
    );
}
