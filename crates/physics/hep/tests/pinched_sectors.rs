//! Uncut, two-loop differential systems in non-canonical integral bases.

use std::collections::HashMap;
use std::time::Instant;

use num_rational::BigRational;
use symrs_algebra::{RationalFunction as RF, Symbol};
use symrs_hep::{
    CacheReductionOptions, DifferentialEquationSystem as DE, FeynmanGraph, IbpReductionCache,
    IntegralFamily, IntegralId, Propagator, SeedBounds,
};

fn q(n: i64, d: i64) -> RF {
    RF::from_rational(BigRational::new(n.into(), d.into()))
}

fn x() -> RF {
    RF::variable(Symbol::new("x"))
}

// Evaluate every entry against independently reduced IBP rows at x=2, d=7/2.
fn check_rows<const N: usize>(flow: &DE, rows: [(i64, [i64; N]); N]) {
    let point = HashMap::from([(Symbol::new("x"), q(2, 1)), (Symbol::new("eps"), q(1, 4))]);
    assert_eq!(flow.dimension(), N);
    for (i, (den, row)) in rows.into_iter().enumerate() {
        for (j, num) in row.into_iter().enumerate() {
            assert_eq!(
                flow.matrix()[i][j].substitute(&point).unwrap(),
                q(num, den),
                "({i}, {j})"
            );
        }
    }
}

fn kite() -> IntegralFamily {
    let mut builder = IntegralFamily::builder(2, vec![vec![x()]]);
    for (a, b, shift, mass) in [
        (1, 0, 0, 1),
        (0, 1, 0, 0),
        (1, 0, -1, 0),
        (0, 1, -1, 1),
        (1, -1, 0, 1),
    ] {
        builder = builder.base_propagator(Propagator::new(
            vec![q(a, 1), q(b, 1)],
            vec![q(shift, 1)],
            q(mass, 1),
        ));
    }
    builder.build().unwrap()
}

#[test]
fn kite_translated_tadpole_bubble() {
    let family = kite();
    let basis = [
        [1, 0, 0, 1, 0],
        [1, 1, 0, 1, 0],
        [0, 1, 1, 0, 1],
        [0, 1, 1, 0, 2],
        [1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1],
        [1, 0, 0, 1, 2],
        [1, 1, 1, 1, 1],
    ]
    .map(|powers| IntegralId::new(powers.to_vec()));
    let start = Instant::now();
    let result = DE::from_family(
        &family,
        &basis,
        Symbol::new("x"),
        Symbol::new("eps"),
        SeedBounds::new(0, 0),
    );
    eprintln!("kite DE: {:?}", start.elapsed());
    check_rows(
        &result.unwrap(),
        [
            (1, [0, 0, 0, 0, 0, 0, 0, 0]),
            (8, [-3, 1, 0, 0, 0, 0, 0, 0]),
            (4, [0, 0, 1, -2, 0, 0, 0, 0]),
            (16, [0, 0, -5, 6, 0, 0, 0, 0]),
            (4, [0, -3, 0, 0, 1, 0, 0, 0]),
            (4, [0, 0, 0, 0, 0, 1, -6, 0]),
            (112, [18, 0, 0, 0, 0, -5, -22, 0]),
            (8, [-9, 12, 5, -12, -4, 5, -20, -7]),
        ],
    );
}

fn crossed_box() -> IntegralFamily {
    let h = q(1, 2);
    let k = x().mul(&h).unwrap();
    let u = h.add(&k).unwrap().neg();
    let gram = vec![
        vec![RF::zero(), h.clone(), k.clone()],
        vec![h, RF::zero(), u.clone()],
        vec![k, u, RF::zero()],
    ];
    let mut builder = IntegralFamily::builder(2, gram).complete_basis_with(vec![]);
    for p in FeynmanGraph::crossed_double_box()
        .route_momenta()
        .unwrap()
        .to_propagators()
        .unwrap()
    {
        builder = builder.base_propagator(p);
    }
    for mask in 0..128 {
        if ![19, 42, 73, 100, 54, 85]
            .iter()
            .any(|&corner| mask & corner == corner)
        {
            builder = builder.zero_sector(mask);
        }
    }
    builder.build().unwrap()
}

fn corner(mask: u64) -> IntegralId {
    IntegralId::new((0..9).map(|i| i32::from(mask & (1 << i) != 0)).collect())
}

#[test]
fn crossed_box_dotted_pinch() {
    let family = crossed_box();
    let mut basis = [19, 42, 73, 54, 59, 62, 91, 93, 107, 119, 127]
        .map(corner)
        .to_vec();
    basis.push(IntegralId::new(vec![1, 1, 1, 1, 1, 1, 1, -1, 0]));
    let cache = IbpReductionCache::new();
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(0, 0),
        ..CacheReductionOptions::default()
    };
    let solve = |basis: &[IntegralId]| {
        DE::from_family_cached(
            &family,
            basis,
            Symbol::new("x"),
            Symbol::new("eps"),
            &cache,
            &options,
        )
    };
    let start = Instant::now();
    // An explicitly expanded basis keeps all four scalar labels. The same
    // cached raw IBP rows can then be projected onto just the twelve masters.
    let mut expanded = basis.clone();
    expanded.extend([100, 110, 109, 85].map(corner));
    let full = solve(&expanded).unwrap();
    assert_eq!(full.dimension(), 16);
    eprintln!("crossed expanded DE: {:?}", start.elapsed());
    let start = Instant::now();
    let reduced = solve(&basis).unwrap();
    eprintln!("crossed warm DE: {:?}", start.elapsed());

    assert_eq!(reduced.cache_stats().unwrap().laporta_targets, 0);
    for (row, expected) in full.matrix().iter().zip(reduced.matrix()) {
        let mut folded = row[..12].to_vec();
        for (&column, value) in [0, 4, 6, 3].iter().zip(&row[12..]) {
            folded[column] = folded[column].add(value).unwrap();
        }
        assert_eq!(&folded, expected);
    }
    check_rows(
        &reduced,
        [
            (1, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (6, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (4, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (1, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (36, [15, 5, 0, 0, -15, 0, 0, 0, 0, 0, 0, 0]),
            (72, [0, -5, 0, -3, 0, -3, 0, 0, 0, 0, 0, 0]),
            (24, [-10, 0, 5, 0, 0, 0, -10, 0, 0, 0, 0, 0]),
            (48, [0, 0, -5, 2, 0, 0, 0, -8, 0, 0, 0, 0]),
            (72, [0, -10, -15, 0, 0, 0, 0, 0, -30, 0, 0, 0]),
            (1, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (48, [150, -20, 45, -30, -24, 24, 54, 36, 0, 0, -12, -32]),
            (
                1152,
                [
                    -2325, -145, -555, -132, -132, 192, -729, -216, -21, -24, 72, -912,
                ],
            ),
        ],
    );
}

#[test]
fn scaleless_submasks_include_the_highest_line_without_enumeration() {
    let massless = Propagator::massless(vec![q(1, 1)], vec![]);
    let mut builder = IntegralFamily::builder(1, vec![]).base_propagator(Propagator::new(
        vec![q(1, 1)],
        vec![],
        q(1, 1),
    ));
    for _ in 1..64 {
        builder = builder.propagator(massless.clone());
    }
    let family = builder.build().unwrap();
    let mut powers = vec![1; 64];
    powers[0] = 0;
    assert!(family.is_zero_sector(&family.integral(&powers).unwrap()));
    powers.fill(0);
    powers[63] = 1;
    assert!(family.is_zero_sector(&family.integral(&powers).unwrap()));
    powers[0] = 1;
    assert!(!family.is_zero_sector(&family.integral(&powers).unwrap()));
}

#[test]
fn declared_alias_closes_only_the_specialized_projection() {
    let mass = Symbol::new("M");
    let family = IntegralFamily::builder(1, vec![vec![x()]])
        .base_propagator(Propagator::new(vec![q(1, 1)], vec![RF::zero()], q(1, 1)))
        .base_propagator(Propagator::new(
            vec![q(1, 1)],
            vec![q(1, 1)],
            RF::variable(mass.clone()),
        ))
        .build()
        .unwrap();
    assert!(family.discover_sector_aliases(&[1, 2]).unwrap().is_empty());
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let cache = IbpReductionCache::new();
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(0, 0),
        specialization: [(mass, q(1, 1))].into(),
        ..CacheReductionOptions::default()
    };
    let solve = |f: &IntegralFamily| {
        DE::from_family_cached(
            f,
            &basis,
            Symbol::new("x"),
            Symbol::new("eps"),
            &cache,
            &options,
        )
    };
    let mapped = family.with_sector_alias(vec![1], vec![0]).unwrap();
    let projected = solve(&mapped).unwrap();
    let expected = DE::from_family(
        &IntegralFamily::equal_mass_bubble(q(1, 1), x()).unwrap(),
        &basis,
        Symbol::new("x"),
        Symbol::new("eps"),
        options.bounds,
    )
    .unwrap();
    assert_eq!(projected.matrix(), expected.matrix());
    // Reusing the raw rows must not carry a user assertion to another family.
    assert!(matches!(
        solve(&family),
        Err(symrs_hep::FlowError::MissingMaster(_))
    ));
}
