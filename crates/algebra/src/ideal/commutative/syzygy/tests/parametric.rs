//! End-to-end checks over Q(t,u), including the original and the monic presentations.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;

use super::*;
use crate::{
    GroebnerBasisError, GroebnerLimits, MonomialOrder, RationalFunction, commutative::HilbertLimits,
};

#[test]
fn input_denominators_zero_and_redundant_slots_survive_lifting() {
    let [x, y, z, t, u] = ["x", "y", "z", "t", "u"].map(Expr::symbol);
    let vars = symbols(&["z", "y", "x"]);
    let params = symbols(&["u", "t"]);
    let f = fraction(
        Expr::add([Expr::mul([t.clone(), x.clone()]), y.clone()]),
        u.clone(),
    );
    let g = fraction(
        Expr::add([Expr::mul([u.clone(), y]), z]),
        Expr::add([t.clone(), u]),
    );
    let redundant = Expr::add([f.clone(), Expr::mul([fraction(x, t), g.clone()])]);
    let inputs = [f, g.clone(), Expr::integer(0), redundant];
    let relations = parametric_syzygy_generators(&inputs, &vars, &params).unwrap();
    check_relations(&inputs, &relations);
    assert!(
        relations
            .iter()
            .any(|r| r[2] == Polynomial::one() && [0, 1, 3].iter().all(|&i| r[i].is_zero()))
    );
    assert!(
        relations
            .iter()
            .any(|r| !r[3].is_zero() && r[3].variables().iter().all(|v| params.contains(v)))
    );
    // Eliminate the redundant slot: a primitive Koszul generator must remain,
    // not just a polynomial multiple of it in the outer variables.
    let g = RationalFunction::from_expr_algebraic(&g).unwrap();
    assert!(relations.iter().any(|r| {
        let ratio = RationalFunction::from_polynomial(&r[0] + &r[3])
            .div(&g)
            .unwrap();
        !ratio.is_zero()
            && [ratio.numerator(), ratio.denominator()]
                .iter()
                .all(|p| p.variables().iter().all(|v| params.contains(v)))
    }));

    let ideal = ParametricIdeal::compute(
        &inputs,
        Some(&vars),
        &params,
        MonomialOrder::Lex,
        GroebnerLimits::default(),
    )
    .unwrap();
    let monic = ideal.generators().unwrap();
    assert_eq!(monic.len(), 2);
    check_relations(&monic, &ideal.syzygies().unwrap());
    let resolution = ideal.schreyer_resolution().unwrap();
    assert_eq!(resolution.variables(), symbols(&["x", "y", "z"]));
    assert_eq!(resolution.parameters(), symbols(&["t", "u"]));
    assert_eq!(
        resolution,
        parametric_schreyer_resolution(&monic, &vars, &params).unwrap()
    );
    check_complex(&resolution);
    assert_eq!(
        ideal.betti_table().unwrap(),
        *resolution.betti_table().unwrap()
    );
}

#[test]
fn independent_linear_forms_have_compatible_koszul_bases_at_scale() {
    let [t, u, z] = ["t", "u", "z"].map(Expr::symbol);
    for n in [3usize, 5, 6] {
        let mut variables = symbols(&["a", "b", "c", "d", "e", "f"][..n]);
        let forms: Vec<_> = variables
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let scale = Expr::add([t.clone(), Expr::mul([Expr::integer(i as i64), u.clone()])]);
                Expr::add([Expr::mul([scale, Expr::symbol(v.name())]), z.clone()])
            })
            .collect();
        variables.push(Symbol::new("z"));
        let mut rank = 1;
        let mut expected = vec![(0, rank)];
        for i in 1..=n {
            rank = rank * (n + 1 - i) / i;
            expected.push((i as u64, rank));
        }
        let resolution = check_profile(&forms, &variables, &expected);
        for (shifts, &(degree, rank)) in resolution.shifts().unwrap().iter().zip(&expected) {
            assert_eq!(shifts, &vec![degree; rank]);
        }
    }
}

#[test]
fn twisted_cubic_and_monomial_powers_have_hilbert_burch_tables() {
    let [a, b, c, d, t, u] = ["a", "b", "c", "d", "t", "u"].map(Expr::symbol);
    // The usual twisted cubic after a -> ta, d -> ud.
    let a = Expr::mul([t.clone(), a]);
    let d = Expr::mul([u.clone(), d]);
    let cubic = [
        Expr::add([Expr::mul([a.clone(), c.clone()]), neg(power(&b, 2))]),
        Expr::add([
            Expr::mul([a, d.clone()]),
            neg(Expr::mul([b.clone(), c.clone()])),
        ]),
        Expr::add([Expr::mul([b, d]), neg(power(&c, 2))]),
    ];
    check_profile(
        &cubic,
        &symbols(&["a", "b", "c", "d"]),
        &[(0, 1), (2, 3), (3, 2)],
    );

    let [x, y] = ["x", "y"].map(Expr::symbol);
    for degree in [4u32, 10, 20] {
        let monomials: Vec<_> = (0..=degree)
            .map(|i| {
                let scale = Expr::add([
                    t.clone(),
                    Expr::mul([Expr::integer(i64::from(i)), u.clone()]),
                ]);
                Expr::mul([
                    fraction(scale, u.clone()),
                    power(&x, degree - i),
                    power(&y, i),
                ])
            })
            .collect();
        let d = u64::from(degree);
        check_profile(
            &monomials,
            &symbols(&["x", "y"]),
            &[(0, 1), (d, degree as usize + 1), (d + 1, degree as usize)],
        );
    }
}

#[test]
fn parameter_units_cancel_the_extra_cubic_in_a_complete_intersection() {
    let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
    let row = [
        Expr::add([
            Expr::mul([Expr::add([t.clone(), u.clone()]), power(&x, 2)]),
            Expr::mul([Expr::add([t, neg(u)]), power(&y, 2)]),
        ]),
        Expr::mul([x, y]),
    ];
    let resolution = check_profile(&row, &symbols(&["x", "y"]), &[(0, 1), (2, 2), (4, 1)]);
    assert_eq!(resolution.shifts().unwrap()[1], [2, 2, 3]);
    assert_eq!(resolution.shifts().unwrap()[2], [3, 4]);
    let cancellation = resolution.differentials()[1].entry(2, 0).unwrap();
    assert_eq!(cancellation.variables(), symbols(&["t", "u"]));
}

#[test]
fn localization_distinguishes_units_zero_and_ungraded_generators() {
    let [x, t, u] = ["x", "t", "u"].map(Expr::symbol);
    let vars = symbols(&["x"]);
    let params = symbols(&["t", "u"]);
    let free = parametric_schreyer_resolution(&[], &vars, &params).unwrap();
    assert!(free.differentials().is_empty());
    assert_eq!(free.parameters(), params);
    assert_eq!(free.betti_table().unwrap().get(0, 0), 1);
    let unit =
        parametric_graded_betti_table(&[fraction(t.clone(), u.clone())], &[], &params).unwrap();
    assert_eq!(unit.projective_dimension(), None);
    let inhomogeneous = [Expr::add([x.clone(), t])];
    let resolution = parametric_schreyer_resolution(&inhomogeneous, &vars, &params).unwrap();
    assert!(resolution.shifts().is_none());
    assert!(resolution.betti_table().is_none());
    assert_eq!(
        parametric_graded_betti_table(&inhomogeneous, &vars, &params),
        Err(CommutativeAlgebraError::NonHomogeneous)
    );
    let cancelled = fraction(Expr::mul([u, power(&x, 2)]), x.clone());
    assert_eq!(
        parametric_graded_betti_table(&[cancelled], &vars, &params)
            .unwrap()
            .get(1, 1),
        1
    );
    let over_q = schreyer_resolution(&[poly(x.clone())], &vars).unwrap();
    assert!(over_q.parameters().is_empty());
    assert_eq!(
        parametric_schreyer_resolution(&[x], &vars, &[]).unwrap(),
        over_q
    );
}

#[test]
fn localized_bounds_and_invalid_symbols_fail_closed() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let vars = symbols(&["x", "y"]);
    let params = symbols(&["t", "u"]);
    assert!(matches!(
        parametric_syzygy_generators(&[fraction(t.clone(), x.clone())], &vars, &params),
        Err(CommutativeAlgebraError::Groebner(
            GroebnerBasisError::VariableDenominator(_)
        ))
    ));
    assert!(matches!(
        parametric_schreyer_resolution(&[Expr::symbol("z")], &vars, &params),
        Err(CommutativeAlgebraError::Groebner(
            GroebnerBasisError::UndeclaredSymbol(_)
        ))
    ));
    assert!(parametric_syzygy_generators(&[], &vars, &vars).is_err());
    assert!(parametric_graded_betti_table(&[], &vars, &symbols(&["t", "t"])).is_err());
    let row = [x.clone(), y.clone()];
    let tight = SyzygyLimits::new(0, 10_000, 8);
    assert!(matches!(
        parametric_syzygy_generators_with_limits(&row, &vars, &params, tight),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy S-pairs",
            ..
        })
    ));
    let ideal =
        PolynomialIdeal::over_parameters(&row, &vars, &params, GroebnerLimits::default()).unwrap();
    assert!(matches!(
        ideal.schreyer_resolution_with_limits(SyzygyLimits::new(100, 10_000, 1)),
        Err(CommutativeAlgebraError::Limit {
            resource: "Schreyer differential count",
            ..
        })
    ));
    assert!(matches!(
        ideal.betti_table_with_limits(SyzygyLimits::new(100, 0, 3)),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy work",
            ..
        })
    ));
    let three_t = Expr::mul([Expr::integer(3), t]);
    let growing = [
        Expr::add([x.clone(), Expr::mul([three_t, y])]),
        power(&x, 3),
    ];
    assert!(matches!(
        parametric_graded_betti_table_with_limits(
            &growing,
            &vars,
            &params,
            tight.with_max_coefficient_bits(3)
        ),
        Err(CommutativeAlgebraError::Limit {
            resource: "syzygy coefficient bits",
            limit: 3
        })
    ));
}

fn check_profile(row: &[Expr], vars: &[Symbol], expected: &[(u64, usize)]) -> SchreyerResolution {
    let params = symbols(&["t", "u"]);
    let resolution = parametric_schreyer_resolution(row, vars, &params).unwrap();
    check_complex(&resolution);
    let table = resolution.betti_table().unwrap();
    assert_eq!(table.projective_dimension(), Some(expected.len() - 1));
    let mut numerator = Vec::<BigInt>::new();
    for (i, &entry) in expected.iter().enumerate() {
        let column = table.column(i).unwrap();
        assert_eq!(column, &BTreeMap::from([entry]));
        for (&degree, &rank) in column {
            let degree = usize::try_from(degree).unwrap();
            if degree >= numerator.len() {
                numerator.resize(degree + 1, BigInt::zero());
            }
            if i % 2 == 0 {
                numerator[degree] += rank;
            } else {
                numerator[degree] -= rank;
            }
        }
    }
    let make = |generators: &[Expr]| {
        PolynomialIdeal::over_parameters(generators, vars, &params, GroebnerLimits::default())
            .unwrap()
    };
    let ideal = make(row);
    let hilbert = ideal
        .hilbert_series_with_limits(HilbertLimits::default())
        .unwrap();
    assert_eq!(hilbert.denominator_exponent(), vars.len());
    assert_eq!(hilbert.numerator(), numerator);
    let first: Vec<_> = resolution.differentials()[0]
        .columns()
        .iter()
        .map(|c| c[0].to_expr())
        .collect();
    assert!(ideal.same_basis(&make(&first)));
    resolution
}

fn check_relations(inputs: &[Expr], relations: &[Vec<Polynomial>]) {
    assert!(!relations.is_empty());
    for relation in relations {
        assert_eq!(relation.len(), inputs.len());
        assert!(relation.iter().any(|p| !p.is_zero()));
        let sum = Expr::add(
            inputs
                .iter()
                .zip(relation)
                .map(|(g, r)| Expr::mul([g.clone(), r.to_expr()])),
        );
        assert!(
            RationalFunction::from_expr_algebraic(&sum)
                .unwrap()
                .is_zero()
        );
    }
}

fn fraction(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()])
}

#[test]
fn syzygy_limits_builders_configure_all_fields() {
    let limits = SyzygyLimits::default()
        .with_pairs(42)
        .with_work(9_001)
        .with_differentials(7)
        .with_max_coefficient_bits(2048);
    assert_eq!(limits.pairs(), 42);
    assert_eq!(limits.work(), 9_001);
    assert_eq!(limits.differentials(), 7);
    assert_eq!(limits.max_coefficient_bits(), 2048);
}

#[test]
fn twisted_5_2_bethe_parametric_ideal_syzygies_and_schreyer_resolution_succeed_within_default_work()
{
    // Exact twisted (L=5, M=2; k) Bethe Q-system in variables (c0, c1) over Q(k).
    let k = Expr::symbol("k");
    let d = Expr::add([Expr::integer(1), neg(k.clone())]);
    let vars = symbols(&["c0", "c1"]);
    let params = symbols(&["k"]);
    let q = vec![Expr::symbol("c0"), Expr::symbol("c1"), Expr::integer(1)];
    let real_shift = |p: &[Expr], step: i64| -> Vec<Expr> {
        let mut out = vec![Expr::integer(0); p.len()];
        for (j, coeff) in p.iter().enumerate() {
            let mut binom = 1i64;
            for m in 0..=j {
                if m > 0 {
                    binom = binom * (j - m + 1) as i64 / m as i64;
                }
                let scale = binom * step.pow(m as u32);
                out[j - m] = Expr::add([
                    out[j - m].clone(),
                    Expr::mul([Expr::integer(scale), coeff.clone()]),
                ]);
            }
        }
        out
    };
    let mul_poly = |a: &[Expr], b: &[Expr]| -> Vec<Expr> {
        let mut out = vec![Expr::integer(0); a.len() + b.len() - 1];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                out[i + j] = Expr::add([out[i + j].clone(), Expr::mul([ai.clone(), bj.clone()])]);
            }
        }
        out
    };
    let n = 3usize; // L - M = 5 - 2
    let mut columns = Vec::new();
    for j in 0..=n {
        let mut basis = vec![Expr::integer(0); n - j];
        basis.push(Expr::integer(1));
        let left = mul_poly(&real_shift(&basis, 1), &real_shift(&q, -1));
        let right = mul_poly(&real_shift(&basis, -1), &real_shift(&q, 1));
        let col: Vec<Expr> = left
            .into_iter()
            .zip(right)
            .map(|(l, r)| Expr::add([l, neg(Expr::mul([k.clone(), r]))]))
            .collect();
        columns.push(col);
    }
    let mut scaled = vec![Expr::integer(1)];
    for j in 1..=n {
        let terms: Vec<Expr> = (0..j)
            .map(|r| {
                let mut factors = vec![scaled[r].clone(), columns[r][5 - j].clone()];
                if r < j - 1 {
                    factors.push(power(&d, (j - r - 1) as u32));
                }
                Expr::mul(factors)
            })
            .collect();
        scaled.push(neg(Expr::add(terms)));
    }
    let generators: Vec<Expr> = (0..2)
        .map(|i| {
            let terms: Vec<Expr> = (0..=n)
                .map(|r| {
                    let mut factors = vec![scaled[r].clone(), columns[r][i].clone()];
                    if r < n {
                        factors.push(power(&d, (n - r) as u32));
                    }
                    Expr::mul(factors)
                })
                .collect();
            Expr::add(terms)
        })
        .collect();

    let ideal = ParametricIdeal::compute(
        &generators,
        Some(&vars),
        &params,
        MonomialOrder::Lex,
        GroebnerLimits::default(),
    )
    .unwrap();
    let monic = ideal.generators().unwrap();
    assert_eq!(monic.len(), 2);

    let relations = ideal.syzygies().unwrap();
    check_relations(&monic, &relations);

    let resolution = ideal.schreyer_resolution().unwrap();
    check_complex(&resolution);
    assert_eq!(resolution.differentials().len(), 2);
    let first: Vec<_> = resolution.differentials()[0]
        .columns()
        .iter()
        .map(|col| col[0].to_expr())
        .collect();
    let rebuilt = ParametricIdeal::compute(
        &first,
        Some(&vars),
        &params,
        MonomialOrder::Lex,
        GroebnerLimits::default(),
    )
    .unwrap();
    assert_eq!(rebuilt.generators().unwrap(), monic);
}
