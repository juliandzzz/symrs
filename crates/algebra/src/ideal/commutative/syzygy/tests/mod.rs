mod parametric;

use symrs_core::Expr;

use super::*;

#[test]
fn original_syzygies_include_zero_and_redundant_generators() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let f = Expr::add([power(&x, 2), y.clone()]);
    let g = Expr::add([Expr::mul([x.clone(), y.clone()]), Expr::integer(1)]);
    // The S-polynomial y f − x g = y² − x has no reducible leading term.
    let redundant = Expr::add([f.clone(), Expr::mul([x.clone(), g.clone()])]);
    let vars = symbols(&["x", "y"]);
    let inputs = [
        poly(f.clone()),
        poly(g.clone()),
        Polynomial::zero(),
        poly(redundant),
    ];
    let relations = multivariate_syzygy_generators(&inputs, &vars).unwrap();
    for relation in &relations {
        assert_eq!(relation.len(), inputs.len());
        assert!(dot(relation, inputs.iter()).is_zero());
    }
    assert!(relations.iter().any(|r| {
        r[0].is_zero() && r[1].is_zero() && r[2] == Polynomial::one() && r[3].is_zero()
    }));
    assert!(relations.iter().any(|r| {
        r[0].to_expr() == Expr::integer(-1)
            && r[1].to_expr() == neg(x.clone())
            && r[2].is_zero()
            && r[3] == Polynomial::one()
    }));
    let [f, g, minus_f, minus_g] =
        [f.clone(), g.clone(), neg(f), neg(g)].map(|e| poly(e).to_expr());
    let x = poly(x);
    // Eliminate the redundant coordinate using the preceding unit relation.
    assert!(relations.iter().any(|r| {
        let a = (&r[0] + &r[3]).to_expr();
        let b = (&r[1] + x.mul(&r[3]).unwrap()).to_expr();
        (a == g && b == minus_f) || (a == minus_g && b == f)
    }));
}

#[test]
fn koszul_resolution_has_exact_differentials_and_shifts() {
    let vars = symbols(&["x", "y", "z"]);
    let inputs = vars
        .iter()
        .map(|symbol| poly(Expr::symbol(symbol.name())))
        .collect::<Vec<_>>();
    let resolution = schreyer_resolution(&inputs, &vars).unwrap();
    check_complex(&resolution);
    assert_eq!(
        resolution.shifts().unwrap(),
        [vec![0], vec![1; 3], vec![2; 3], vec![3]]
    );
    let table = resolution.betti_table().unwrap();
    for (degree, rank) in [1, 3, 3, 1].into_iter().enumerate() {
        assert_eq!(table.get(degree, degree as u64), rank);
        assert_eq!(table.column(degree).unwrap().len(), 1);
    }
    assert_eq!(table.projective_dimension(), Some(3));
}

#[test]
fn twisted_cubic_and_monomial_ideals_have_hilbert_burch_betti_numbers() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let twisted_cubic = [
        binomial(Expr::mul([a.clone(), c.clone()]), power(&b, 2)),
        binomial(Expr::mul([a, d.clone()]), Expr::mul([b.clone(), c.clone()])),
        binomial(Expr::mul([b, d]), power(&c, 2)),
    ];
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let monomials = [
        poly(power(&x, 2)),
        poly(Expr::mul([x, y.clone()])),
        poly(power(&y, 2)),
    ];
    for (generators, vars) in [
        (&twisted_cubic, symbols(&["a", "b", "c", "d"])),
        (&monomials, symbols(&["x", "y"])),
    ] {
        let resolution = schreyer_resolution(generators, &vars).unwrap();
        check_complex(&resolution);
        let table = resolution.betti_table().unwrap();
        assert_eq!(
            [table.get(0, 0), table.get(1, 2), table.get(2, 3)],
            [1, 3, 2]
        );
        assert_eq!(table.projective_dimension(), Some(2));
        assert!((0..=2).all(|i| table.column(i).unwrap().len() == 1));
    }
}

#[test]
fn constant_differentials_cancel_extra_schreyer_summands_in_betti_table() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let vars = symbols(&["x", "y"]);
    let inputs = [
        poly(Expr::add([power(&x, 2), power(&y, 2)])),
        poly(Expr::mul([x, y])),
    ];
    let resolution = schreyer_resolution(&inputs, &vars).unwrap();
    check_complex(&resolution);
    assert_eq!(resolution.differentials()[0].column_count(), 3);
    assert_eq!(resolution.shifts().unwrap()[1], [2, 2, 3]);
    assert_eq!(resolution.shifts().unwrap()[2], [3, 4]);
    let table = resolution.betti_table().unwrap();
    assert_eq!(
        [table.get(0, 0), table.get(1, 2), table.get(2, 4)],
        [1, 2, 1]
    );
    assert_eq!([table.get(1, 3), table.get(2, 3)], [0, 0]);
    assert_eq!(table.projective_dimension(), Some(2));
}

#[test]
fn zero_and_unit_quotients_and_ungraded_resolution_have_distinct_contracts() {
    let vars = symbols(&["x"]);
    let zeros = [Polynomial::zero(), Polynomial::zero()];
    assert_eq!(
        multivariate_syzygy_generators(&zeros, &vars).unwrap(),
        [
            vec![Polynomial::one(), Polynomial::zero()],
            vec![Polynomial::zero(), Polynomial::one()],
        ]
    );
    assert!(
        multivariate_syzygy_generators(&[], &vars)
            .unwrap()
            .is_empty()
    );
    let free = schreyer_resolution(&zeros, &vars).unwrap();
    assert!(free.differentials().is_empty());
    assert_eq!(free.betti_table().unwrap().get(0, 0), 1);
    let unit = schreyer_resolution(&[Polynomial::one()], &[]).unwrap();
    assert_eq!(
        unit.differentials()[0].entry(0, 0),
        Some(&Polynomial::one())
    );
    assert_eq!(unit.betti_table().unwrap().projective_dimension(), None);
    let nonhomogeneous = [poly(Expr::add([Expr::symbol("x"), Expr::integer(1)]))];
    let ungraded = schreyer_resolution(&nonhomogeneous, &vars).unwrap();
    assert_eq!(ungraded.differentials().len(), 1);
    assert!(ungraded.shifts().is_none());
    assert!(ungraded.betti_table().is_none());
    assert_eq!(
        graded_betti_table(&nonhomogeneous, &vars),
        Err(CommutativeAlgebraError::NonHomogeneous)
    );
}

#[test]
fn division_bounds_coefficient_growth_before_the_first_pair() {
    let x = Expr::symbol("x");
    let vars = symbols(&["x"]);
    let input = [binomial(x.clone(), Expr::integer(256)), poly(power(&x, 8))];
    let limits = SyzygyLimits::new(0, 10_000, 8).with_max_coefficient_bits(16);
    let expected = CommutativeAlgebraError::Limit {
        resource: "syzygy coefficient bits",
        limit: 16,
    };
    assert_eq!(
        multivariate_syzygy_generators_with_limits(&input, &vars, limits).unwrap_err(),
        expected
    );
    assert_eq!(
        schreyer_resolution_with_limits(&input, &vars, limits).unwrap_err(),
        expected
    );
    let relations = multivariate_syzygy_generators(&input, &vars).unwrap();
    assert!(!relations.is_empty());
    for relation in relations {
        assert!(dot(&relation, input.iter()).is_zero());
    }
}

#[test]
fn explicit_bit_cap_stops_geometric_growth_in_sparse_division() {
    let x = Expr::symbol("x");
    let constant = Expr::integer(num_bigint::BigInt::from(1) << 8192usize);
    let input = [binomial(x.clone(), constant), poly(power(&x, 3))];
    let variables = symbols(&["x"]);
    assert!(multivariate_syzygy_generators(&input, &variables).is_ok());
    let limits = SyzygyLimits::unbounded().with_max_coefficient_bits(16_384);
    assert!(matches!(
        multivariate_syzygy_generators_with_limits(&input, &variables, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy coefficient bits",
            limit: 16_384
        })
    ));
}

#[test]
fn syzygy_work_counts_large_coefficients_even_below_the_bit_cap() {
    let vars = symbols(&["x"]);
    let limits = SyzygyLimits::new(0, 100, 1);
    let small = [poly(Expr::symbol("x"))];
    assert!(multivariate_syzygy_generators_with_limits(&small, &vars, limits).is_ok());
    let large = [poly(Expr::integer(
        num_bigint::BigInt::from(1) << 8192usize,
    ))];
    assert!(matches!(
        multivariate_syzygy_generators_with_limits(&large, &vars, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy work",
            limit: 100
        })
    ));
}

#[test]
fn monic_normalization_bounds_denominators_in_graded_resolutions() {
    let vars = symbols(&["x", "y"]);
    let f = poly(Expr::add([
        Expr::mul([Expr::integer(3), Expr::symbol("x")]),
        Expr::mul([
            Expr::from_normalized_rational(num_rational::BigRational::new(1.into(), 2.into())),
            Expr::symbol("y"),
        ]),
    ]));
    let limits = SyzygyLimits::default().with_max_coefficient_bits(2);
    assert!(matches!(
        graded_betti_table_with_limits(std::slice::from_ref(&f), &vars, limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy coefficient bits",
            limit: 2
        })
    ));
    let table =
        graded_betti_table_with_limits(&[f], &vars, limits.with_max_coefficient_bits(3)).unwrap();
    assert_eq!(table.get(1, 1), 1);
}

#[test]
fn exhausted_limits_and_invalid_rings_are_errors() {
    let vars = symbols(&["x", "y"]);
    let input = [poly(Expr::symbol("x")), poly(Expr::symbol("y"))];
    assert!(matches!(
        multivariate_syzygy_generators_with_limits(&input, &vars, SyzygyLimits::new(0, 1000, 8)),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy S-pairs",
            limit: 0
        })
    ));
    assert!(matches!(
        multivariate_syzygy_generators_with_limits(&input, &vars, SyzygyLimits::new(1000, 0, 8)),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy work",
            limit: 0
        })
    ));
    assert!(matches!(
        schreyer_resolution_with_limits(&input, &vars, SyzygyLimits::new(1000, 1000, 1)),
        Err(CommutativeAlgebraError::Limit {
            resource: "Schreyer differential count",
            limit: 1
        })
    ));
    assert!(matches!(
        multivariate_syzygy_generators(&input, &vars[..1]),
        Err(CommutativeAlgebraError::Ideal(
            ModuleIdealError::UndeclaredVariable(_)
        ))
    ));
    assert!(matches!(
        multivariate_syzygy_generators(&input, &symbols(&["x", "x"])),
        Err(CommutativeAlgebraError::Ideal(
            ModuleIdealError::DuplicateRingVariable(_)
        ))
    ));
}

fn check_complex(resolution: &SchreyerResolution) {
    for adjacent in resolution.differentials().windows(2) {
        let [before, after] = adjacent else {
            unreachable!()
        };
        assert_eq!(before.column_count(), after.row_count());
        for column in after.columns() {
            for row in 0..before.row_count() {
                assert!(dot(column, before.columns().iter().map(|c| &c[row])).is_zero());
            }
        }
    }
}

fn dot<'a>(left: &[Polynomial], right: impl Iterator<Item = &'a Polynomial>) -> Polynomial {
    left.iter().zip(right).map(|(a, b)| a.mul(b).unwrap()).sum()
}

fn symbols(names: &[&str]) -> Vec<Symbol> {
    names.iter().map(|name| Symbol::new(*name)).collect()
}

fn power(base: &Expr, exponent: u32) -> Expr {
    Expr::pow(base.clone(), exponent).unwrap()
}

fn poly(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}

fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

fn binomial(left: Expr, right: Expr) -> Polynomial {
    poly(Expr::add([left, neg(right)]))
}
