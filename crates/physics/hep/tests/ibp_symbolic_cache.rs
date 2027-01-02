//! Exact integration tests for symbolic IBP rules and cached Laporta reduction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use num_rational::BigRational;
use rayon::ThreadPoolBuilder;
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use symrs_algebra::{PolynomialError, RationalFunction, RationalFunctionError, Symbol};
use symrs_hep::ibp::{
    CacheReductionOptions, CertificationKind, IbpCacheError, IbpGenerator, IbpReductionCache,
    IbpRelation, IbpSystem, IntegralFamily, IntegralId, ReductionError, ReductionMethod,
    SeedBounds, SymbolicIndexPattern,
};

#[test]
fn symbolic_templates_match_integral_identities_across_topologies() {
    let cases: [(_, _, [&[i32]; 3]); 8] = [
        (
            "massive tadpole",
            IntegralFamily::massive_tadpole(variable("m2")).unwrap(),
            [&[3], &[0], &[-1]],
        ),
        (
            "massless tadpole",
            IntegralFamily::massless_tadpole().unwrap(),
            [&[2], &[0], &[-1]],
        ),
        (
            "massless bubble",
            IntegralFamily::massless_bubble(variable("s")).unwrap(),
            [&[2, 1], &[1, 0], &[-1, 2]],
        ),
        (
            "equal-mass bubble",
            IntegralFamily::equal_mass_bubble(variable("m2"), variable("s")).unwrap(),
            [&[2, 1], &[0, 3], &[2, -1]],
        ),
        (
            "massless triangle",
            IntegralFamily::massless_triangle(variable("s")).unwrap(),
            [&[2, 1, 1], &[1, 0, 1], &[2, -1, 1]],
        ),
        (
            "massless sunrise",
            IntegralFamily::massless_sunrise(variable("s")).unwrap(),
            [&[2, 1, 1, 0, 0], &[1, 0, 1, 0, 0], &[1, 1, 2, -1, -2]],
        ),
        (
            "massless box",
            IntegralFamily::massless_box(variable("s"), variable("t")).unwrap(),
            [&[2, 1, 1, 1], &[1, 0, 1, 0], &[2, -1, 1, 0]],
        ),
        (
            "massive kite",
            IntegralFamily::massive_kite(variable("s"), variable("m2")).unwrap(),
            [&[2, 1, 1, 1, 1], &[2, 0, 0, 1, 0], &[1, -1, 0, 2, 1]],
        ),
    ];
    for (name, family, seeds) in cases {
        let generator = IbpGenerator::new(&family).unwrap();
        let templates = generator.symbolic_templates().unwrap();
        let loops = family.loop_count();
        assert_eq!(templates.len(), loops * (loops + family.external_count()));
        for powers in seeds {
            let seed = family.integral(powers).unwrap();
            let numeric = generator.identities(&seed).unwrap();
            assert_eq!(templates.len(), numeric.len(), "{name} seed {seed}");
            for (index, (template, expected)) in templates.iter().zip(numeric).enumerate() {
                let actual = template.specialize(&seed).unwrap();
                assert_expansion_eq(
                    &actual,
                    &expected,
                    &format!("{name} seed {seed}, identity {index}"),
                );
            }
        }
    }
}

#[test]
fn tadpole_rule_has_the_closed_form_factor_and_respects_its_domain() {
    let mass = variable("m2");
    let family = IntegralFamily::massive_tadpole(mass.clone()).unwrap();
    let generator = IbpGenerator::new(&family).unwrap();
    let rule = generator
        .recurrence(&SymbolicIndexPattern::univariate(2..=4), &[vec![-1]])
        .unwrap()
        .expect("a tadpole power can be raised from the previous seed");
    let dimension = RationalFunction::variable(family.dimension());

    for power in 2..=4 {
        let previous = family.integral(&[power - 1]).unwrap();
        let target = family.integral(&[power]).unwrap();
        let actual = rule.apply(&family, &target).unwrap().unwrap();
        let twice_previous_power = number(2 * i64::from(power - 1), 1);
        let coefficient = dimension
            .sub(&twice_previous_power)
            .unwrap()
            .div(&twice_previous_power.mul(&mass).unwrap())
            .unwrap();
        assert_expansion_eq(
            &actual,
            &BTreeMap::from([(previous, coefficient)]),
            "tadpole",
        );
    }

    for power in [0, 1, 5] {
        assert!(
            rule.apply(&family, &family.integral(&[power]).unwrap())
                .unwrap()
                .is_none()
        );
    }
    let master_pattern = SymbolicIndexPattern::univariate(1..=1);
    assert!(
        generator
            .recurrence(&master_pattern, &[vec![-1]])
            .unwrap()
            .is_none()
    );

    assert_rule_matches_laporta(
        "massive tadpole",
        &family,
        SymbolicIndexPattern::univariate(2..=4),
        &[vec![-1]],
        &[&[2], &[3], &[4]],
        SeedBounds::new(1, 0),
    );
}

#[test]
fn bubble_rules_lower_dots_and_raise_negative_indices() {
    let s = number(7, 5);
    let massless = IntegralFamily::massless_bubble(s.clone()).unwrap();
    let massive = IntegralFamily::equal_mass_bubble(number(2, 3), s).unwrap();
    assert_rule_matches_laporta(
        "massless bubble",
        &massless,
        SymbolicIndexPattern::new(vec![1..=1, 2..=3]),
        &[vec![0, -1]],
        &[&[1, 2], &[1, 3]],
        SeedBounds::new(1, 0),
    );
    assert_rule_matches_laporta(
        "equal-mass bubble",
        &massive,
        SymbolicIndexPattern::new(vec![1..=1, 2..=3]),
        &[vec![0, -1]],
        &[&[1, 2], &[1, 3], &[2, 1], &[3, 1]],
        SeedBounds::new(1, 0),
    );
    assert_rule_matches_laporta(
        "equal-mass bubble numerator",
        &massive,
        SymbolicIndexPattern::new(vec![1..=1, -3..=-2]),
        &[vec![0, 0], vec![0, 1]],
        &[&[1, -3], &[1, -2]],
        SeedBounds::new(1, 3),
    );
}

#[test]
fn reusable_sunrise_rule_with_isp_shifts_matches_both_laporta_backends() {
    let family = IntegralFamily::massless_sunrise(number(7, 5)).unwrap();
    assert_rule_matches_laporta(
        "massless sunrise",
        &family,
        SymbolicIndexPattern::new(vec![2..=3, 1..=1, 1..=1, 0..=0, 0..=0]),
        &[
            vec![-1, 0, 0, 0, 0],
            vec![0, 0, 0, -1, 0],
            vec![0, 0, 0, 0, -1],
            vec![0, 0, 0, 0, 0],
        ],
        &[&[2, 1, 1, 0, 0], &[3, 1, 1, 0, 0]],
        SeedBounds::new(1, 1),
    );
}

#[test]
fn reusable_triangle_box_and_kite_dot_rules_match_both_laporta_backends() {
    let s = number(7, 5);
    let cases = [
        (
            "massless triangle",
            IntegralFamily::massless_triangle(s.clone()).unwrap(),
        ),
        (
            "massless box",
            IntegralFamily::massless_box(s.clone(), number(11, 7)).unwrap(),
        ),
        (
            "massive kite",
            IntegralFamily::massive_kite(s, number(2, 3)).unwrap(),
        ),
    ];
    for (name, family) in cases {
        let lines = family.line_count();
        let mut ranges = vec![1..=1; lines];
        ranges[0] = 2..=3;
        let mut offset = vec![0; lines];
        offset[0] = -1;
        let mut once_dotted = vec![1; lines];
        let mut twice_dotted = once_dotted.clone();
        once_dotted[0] = 2;
        twice_dotted[0] = 3;
        assert_rule_matches_laporta(
            name,
            &family,
            SymbolicIndexPattern::new(ranges),
            &[offset],
            &[&once_dotted, &twice_dotted],
            SeedBounds::new(1, 0),
        );
    }
}

#[test]
fn modular_probes_never_supply_a_direct_cache_hit() {
    // This mass looks like x at all fitting and verification primes.
    let modulus = symrs_algebra::large_primes(20)
        .map(num_bigint::BigInt::from)
        .product();
    let mass = variable("x")
        .add(&RationalFunction::from_rational(BigRational::from_integer(
            modulus,
        )))
        .unwrap();
    let family = IntegralFamily::massive_tadpole(mass).unwrap();
    let targets = [family.integral(&[2]).unwrap()];
    let mut options = CacheReductionOptions {
        bounds: SeedBounds::new(2, 0),
        method: ReductionMethod::Modular,
        prime_count: 2,
        ..Default::default()
    };
    let system = IbpSystem::generate(&family, &targets, options.bounds).unwrap();
    let exact = system.reduce_direct(&targets).unwrap();
    let probed = system
        .reduce_modular(&targets, &options.specialization, 2)
        .unwrap();
    assert!(matches!(
        probed.stats.certification,
        CertificationKind::ModularProbes { .. }
    ));
    assert_ne!(probed.solutions, exact.solutions);

    let cache = IbpReductionCache::new();
    let cold = cache
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    assert_eq!(cold.solutions, probed.solutions);
    assert_eq!(cold.certification, probed.stats.certification);
    assert!(matches!(
        cache.insert_reduction_result(&family, &options.specialization, &probed),
        Err(IbpCacheError::UncertifiedReduction)
    ));
    assert!(cache.is_empty());
    let directory = SnapshotDirectory::new();
    let path = directory.0.join("probe.bin");
    cache.save(&path).unwrap();
    let restored = IbpReductionCache::load(&path).unwrap();
    options.method = ReductionMethod::Direct;
    for cache in [cache, restored] {
        let direct = cache
            .reduce_with_cache(&family, &targets, &options)
            .unwrap();
        assert_eq!(direct.stats.laporta_targets, 1);
        assert_eq!(direct.solutions, exact.solutions);
        assert_eq!(direct.certification, CertificationKind::Exact);
    }
}

#[test]
fn composing_a_probe_only_leaf_does_not_replace_an_exact_cache_entry() {
    let mass = variable("x");
    let family = IntegralFamily::massive_tadpole(mass.clone()).unwrap();
    let parent = family.integral(&[3]).unwrap();
    let leaf = family.integral(&[2]).unwrap();
    let factor = variable("d")
        .sub(&number(4, 1))
        .unwrap()
        .div(&mass.mul(&number(4, 1)).unwrap())
        .unwrap();
    let raw = BTreeMap::from([(leaf.clone(), factor)]);
    let cache = IbpReductionCache::new();
    let options = CacheReductionOptions {
        method: ReductionMethod::Modular,
        bounds: SeedBounds::new(2, 0),
        ..Default::default()
    };
    cache
        .insert(&family, &options.specialization, &parent, raw.clone())
        .unwrap();
    let result = cache
        .reduce_with_cache(&family, &[parent.clone(), leaf.clone()], &options)
        .unwrap();
    assert!(matches!(
        result.certification,
        CertificationKind::ModularProbes { .. }
    ));
    assert_eq!(result.masters, [family.integral(&[1]).unwrap()]);
    assert_eq!(
        cache.lookup(&family, &options.specialization, &parent),
        Some(raw)
    );
    assert!(
        cache
            .lookup(&family, &options.specialization, &leaf)
            .is_none()
    );
}

#[test]
fn exact_tadpole_exponent_overflow_is_reported() {
    for (exponent, target) in [(1 << 30, 5), (1 << 31, 3)] {
        let mass = variable("x").pow(exponent).unwrap();
        let family = IntegralFamily::massive_tadpole(mass).unwrap();
        let targets = [family.integral(&[target]).unwrap()];
        let system = IbpSystem::generate(&family, &targets, SeedBounds::new(5, 0)).unwrap();
        assert!(matches!(
            system.reduce_direct(&targets),
            Err(ReductionError::Rational(RationalFunctionError::Polynomial(
                PolynomialError::ExponentOverflow
            )))
        ));
    }
}

#[test]
fn deep_cache_chain_composes_without_recursion() {
    let family = IntegralFamily::massive_tadpole(number(1, 1)).unwrap();
    let cache = IbpReductionCache::new();
    let options = CacheReductionOptions::default();
    let master = family.integral(&[1]).unwrap();
    let mut previous = master.clone();
    for n in 2..=5002 {
        let target = family.integral(&[n]).unwrap();
        cache
            .insert(
                &family,
                &options.specialization,
                &target,
                BTreeMap::from([(previous, number(-1, 1))]),
            )
            .unwrap();
        previous = target;
    }
    let result = cache
        .reduce_with_cache(&family, std::slice::from_ref(&previous), &options)
        .unwrap();
    assert_eq!(result.stats.laporta_targets, 0);
    assert_eq!(
        result.solutions[&previous],
        BTreeMap::from([(master, number(-1, 1))])
    );
}

#[test]
fn cache_reuses_symmetry_equivalent_targets_but_isolates_specializations_and_families() {
    let family = IntegralFamily::equal_mass_bubble(number(2, 3), number(7, 5)).unwrap();
    let dotted = family.integral(&[2, 1]).unwrap();
    let swapped = family.integral(&[1, 2]).unwrap();
    assert_ne!(dotted, swapped);
    assert_eq!(family.canonical(&dotted), swapped);
    let mut options = CacheReductionOptions {
        bounds: SeedBounds::new(2, 0),
        specialization: BTreeMap::from([(family.dimension(), number(7, 1))]),
        method: ReductionMethod::Modular,
        prime_count: 2,
    };
    let cache = IbpReductionCache::new();
    let cold = cache
        .reduce_with_cache(&family, std::slice::from_ref(&dotted), &options)
        .unwrap();
    assert_eq!(cold.stats.laporta_targets, 1);

    let identical_family = IntegralFamily::equal_mass_bubble(number(2, 3), number(7, 5)).unwrap();
    let warm = cache
        .reduce_with_cache(&identical_family, std::slice::from_ref(&swapped), &options)
        .unwrap();
    assert_eq!(warm.stats.hits, 1);
    assert_eq!(warm.stats.laporta_targets, 0);
    assert_eq!(warm.masters, cold.masters);
    assert_eq!(warm.solutions[&swapped], cold.solutions[&dotted]);
    assert_eq!(
        cache
            .lookup(&family, &options.specialization, &swapped)
            .as_ref(),
        Some(&cold.solutions[&dotted]),
    );

    let different_family = IntegralFamily::equal_mass_bubble(number(5, 3), number(7, 5)).unwrap();
    assert!(
        cache
            .lookup(&different_family, &options.specialization, &swapped)
            .is_none()
    );
    let first_specialization = std::mem::replace(
        &mut options.specialization,
        BTreeMap::from([(family.dimension(), number(9, 1))]),
    );
    assert!(
        cache
            .lookup(&family, &options.specialization, &swapped)
            .is_none()
    );
    let second = cache
        .reduce_with_cache(&family, std::slice::from_ref(&swapped), &options)
        .unwrap();
    assert_eq!(second.stats.laporta_targets, 1);
    assert_ne!(second.solutions[&swapped], cold.solutions[&dotted]);
    assert_eq!(
        cache
            .lookup(&family, &first_specialization, &dotted)
            .as_ref(),
        Some(&cold.solutions[&dotted]),
    );
}

#[test]
fn installed_rule_and_warm_cache_reduce_laporta_work() {
    let family = IntegralFamily::massive_tadpole(number(2, 3)).unwrap();
    let targets: Vec<_> = (2..=8)
        .map(|power| family.integral(&[power]).unwrap())
        .collect();
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(1, 0),
        method: ReductionMethod::Direct,
        ..Default::default()
    };
    let rule = IbpGenerator::new(&family)
        .unwrap()
        .recurrence(&SymbolicIndexPattern::univariate(2..=8), &[vec![-1]])
        .unwrap()
        .unwrap();
    let cache = IbpReductionCache::new();
    cache.insert_rule(&family, rule).unwrap();

    let started = Instant::now();
    let cold = IbpReductionCache::new()
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    let cold_elapsed = started.elapsed();
    let started = Instant::now();
    let recursive = cache
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    let recursive_elapsed = started.elapsed();
    let started = Instant::now();
    let warm = cache
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    eprintln!(
        "tadpole ({}) cold Laporta: {cold_elapsed:?}, recurrence: {recursive_elapsed:?}, warm cache: {:?}",
        targets.len(),
        started.elapsed(),
    );

    assert_eq!(cold.stats.laporta_targets, targets.len());
    assert!(recursive.stats.recurrence_hits > 0);
    assert!(recursive.stats.laporta_targets < cold.stats.laporta_targets);
    assert_eq!(warm.stats.hits, targets.len());
    assert_eq!(warm.stats.misses, 0);
    assert_eq!(warm.stats.laporta_targets, 0);
    for result in [&recursive, &warm] {
        assert_eq!(result.masters, cold.masters);
        for target in &targets {
            assert_expansion_eq(
                &result.solutions[target],
                &cold.solutions[target],
                "cached tadpole",
            );
        }
    }
}

#[test]
fn cache_snapshots_are_byte_identical_across_thread_counts_and_target_order() {
    let family = IntegralFamily::equal_mass_bubble(variable("m2"), variable("s")).unwrap();
    let targets = [[2, 1], [1, 3], [2, 2]].map(|powers| family.integral(&powers).unwrap());
    let mut reversed = targets.clone();
    reversed.reverse();
    let directions = [7, 11].map(|s| CacheReductionOptions {
        bounds: SeedBounds::new(2, 0),
        specialization: BTreeMap::from([
            (Symbol::new("m2"), number(2, 3)),
            (Symbol::new("s"), number(s, 5)),
        ]),
        method: ReductionMethod::Modular,
        prime_count: 4,
    });
    let directory = SnapshotDirectory::new();
    let batch = |cache: &IbpReductionCache, pool: &rayon::ThreadPool, requested: &[IntegralId]| {
        pool.install(|| {
            directions
                .par_iter()
                .map(|options| {
                    cache
                        .reduce_with_cache(&family, requested, options)
                        .unwrap()
                })
                .collect::<Vec<_>>()
        })
    };
    let run = |threads, requested: &[IntegralId]| {
        let cache = IbpReductionCache::new();
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let started = Instant::now();
        let cold = batch(&cache, &pool, requested);
        let cold_elapsed = started.elapsed();
        let started = Instant::now();
        let warm = batch(&cache, &pool, requested);
        eprintln!(
            "two directions × three targets ({threads} workers): cold {cold_elapsed:?}, warm {:?}",
            started.elapsed()
        );
        for (cold, warm) in cold.iter().zip(warm) {
            assert_eq!(cold.stats.laporta_targets, targets.len());
            assert_eq!(warm.stats.hits, targets.len());
            assert_eq!(warm.stats.laporta_targets, 0);
            assert_eq!(warm.solutions, cold.solutions);
        }
        let path = directory.0.join(format!("{threads}.bin"));
        cache.save(&path).unwrap();
        (cold, fs::read(&path).unwrap(), path)
    };

    let (serial, serial_bytes, path) = run(1, &targets);
    let (parallel, parallel_bytes, _) = run(4, &reversed);
    assert_eq!(serial, parallel);
    assert_eq!(serial_bytes, parallel_bytes);

    let loaded = IbpReductionCache::load(&path).unwrap();
    for (options, expected) in directions.iter().zip(serial) {
        let restored = loaded
            .reduce_with_cache(&family, &reversed, options)
            .unwrap();
        assert_eq!(restored.stats.hits, targets.len());
        assert_eq!(restored.stats.laporta_targets, 0);
        assert_eq!(restored.masters, expected.masters);
        assert_eq!(restored.solutions, expected.solutions);
    }
}

#[test]
fn reloaded_cache_applies_a_registered_rule_to_unseen_targets() {
    let family = IntegralFamily::massive_tadpole(variable("m2")).unwrap();
    let targets = [[3], [4]].map(|powers| family.integral(&powers).unwrap());
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(1, 0),
        specialization: BTreeMap::from([(Symbol::new("m2"), number(2, 3))]),
        method: ReductionMethod::Direct,
        ..Default::default()
    };
    let rule = IbpGenerator::new(&family)
        .unwrap()
        .recurrence(&SymbolicIndexPattern::univariate(2..=4), &[vec![-1]])
        .unwrap()
        .unwrap();
    let cache = IbpReductionCache::new();
    cache.insert_rule(&family, rule).unwrap();
    let directory = SnapshotDirectory::new();
    let path = directory.0.join("rules.bin");
    cache.save(&path).unwrap();

    let loaded = IbpReductionCache::load(&path).unwrap();
    for target in &targets {
        assert!(
            loaded
                .lookup(&family, &options.specialization, target)
                .is_none()
        );
    }
    let actual = loaded
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    let expected = IbpReductionCache::new()
        .reduce_with_cache(&family, &targets, &options)
        .unwrap();
    assert_eq!(actual.stats.recurrence_hits, targets.len());
    assert_eq!(actual.stats.laporta_targets, 1);
    assert_eq!(actual.masters, expected.masters);
    for target in &targets {
        assert_expansion_eq(
            &actual.solutions[target],
            &expected.solutions[target],
            "reloaded tadpole rule",
        );
    }
}

#[test]
fn cache_load_rejects_bad_magic_truncation_and_trailing_bytes() {
    let family = IntegralFamily::massive_tadpole(number(2, 3)).unwrap();
    let cache = IbpReductionCache::new();
    let options = CacheReductionOptions {
        method: ReductionMethod::Direct,
        ..Default::default()
    };
    cache
        .reduce_with_cache(&family, &[family.integral(&[2]).unwrap()], &options)
        .unwrap();
    let directory = SnapshotDirectory::new();
    let path = directory.0.join("valid.bin");
    cache.save(&path).unwrap();
    let bytes = fs::read(path).unwrap();
    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xff;
    let truncated = bytes[..bytes.len() - 1].to_vec();
    let mut trailing = bytes;
    trailing.push(0);
    for (case, corrupted) in [
        ("magic", bad_magic),
        ("truncated", truncated),
        ("trailing", trailing),
    ] {
        let path = directory.0.join(format!("{case}.bin"));
        fs::write(&path, corrupted).unwrap();
        assert!(
            IbpReductionCache::load(&path).is_err(),
            "accepted {case} corruption"
        );
    }
}

fn assert_rule_matches_laporta(
    name: &str,
    family: &IntegralFamily,
    pattern: SymbolicIndexPattern,
    offsets: &[Vec<i32>],
    powers: &[&[i32]],
    bounds: SeedBounds,
) {
    let rule = IbpGenerator::new(family)
        .unwrap()
        .recurrence(&pattern, offsets)
        .unwrap_or_else(|error| panic!("{name} recurrence generation failed: {error}"))
        .unwrap_or_else(|| panic!("{name}: expected an exact lowering rule"));
    let targets: Vec<_> = powers
        .iter()
        .map(|seed| family.integral(seed).unwrap())
        .collect();
    let mut queried: BTreeSet<_> = targets.iter().cloned().collect();
    let mut expansions = BTreeMap::new();
    for target in &targets {
        let expansion = rule
            .apply(family, target)
            .unwrap_or_else(|error| panic!("{name} {target}: rule application failed: {error}"))
            .unwrap_or_else(|| panic!("{name} {target}: rule did not apply"));
        assert!(
            !expansion.is_empty(),
            "{name} {target}: unexpectedly vanishing integral"
        );
        for (lower, coefficient) in &expansion {
            assert!(
                lower < &family.canonical(target),
                "{name} {target}: nonlowering term {lower}"
            );
            assert_eq!(
                family.canonical(lower),
                *lower,
                "{name} {target}: noncanonical term"
            );
            assert!(
                !family.is_zero_sector(lower),
                "{name} {target}: zero sector {lower}"
            );
            assert!(
                !coefficient.is_zero(),
                "{name} {target}: retained a zero coefficient"
            );
        }
        queried.extend(expansion.keys().cloned());
        expansions.insert(target.clone(), expansion);
    }

    let system = IbpSystem::generate(family, &targets, bounds).unwrap();
    let queried: Vec<_> = queried.into_iter().collect();
    let direct = system
        .reduce_direct(&queried)
        .unwrap_or_else(|error| panic!("{name} direct: {error}"));
    let modular = system
        .reduce_modular(&queried, &BTreeMap::new(), 3)
        .unwrap_or_else(|error| panic!("{name} modular: {error}"));
    assert!(direct.stats.certified && modular.stats.certified);
    assert_eq!(direct.masters, modular.masters, "{name}");
    for (target, expansion) in expansions {
        let context = format!("{name} {target}");
        let actual = compose_expansion(&expansion, &direct.solutions);
        assert_expansion_eq(&actual, &direct.solutions[&target], &context);
        let actual = compose_expansion(&expansion, &modular.solutions);
        assert_expansion_eq(&actual, &modular.solutions[&target], &context);
        assert_expansion_eq(
            &direct.solutions[&target],
            &modular.solutions[&target],
            &context,
        );
    }
}

fn compose_expansion(
    expansion: &IbpRelation,
    reduced: &BTreeMap<IntegralId, IbpRelation>,
) -> IbpRelation {
    let mut result = IbpRelation::new();
    for (lower, weight) in expansion {
        for (master, coefficient) in &reduced[lower] {
            let total = result
                .entry(master.clone())
                .or_insert_with(RationalFunction::zero);
            *total = total.add(&weight.mul(coefficient).unwrap()).unwrap();
        }
    }
    result.retain(|_, coefficient| !coefficient.is_zero());
    result
}

fn assert_expansion_eq(actual: &IbpRelation, expected: &IbpRelation, context: &str) {
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "{context}"
    );
    for (integral, coefficient) in actual {
        let want = &expected[integral];
        assert!(
            coefficient.sub(want).unwrap().is_zero(),
            "{context}: coefficient of {integral}: {coefficient} != {want}",
        );
    }
}

fn number(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(numerator.into(), denominator.into()))
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

struct SnapshotDirectory(PathBuf);

impl SnapshotDirectory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "symrs-hep-ibp-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for SnapshotDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
