#![allow(clippy::mutable_key_type)]

use std::collections::{HashMap, HashSet};

use symrs_algebra::{RationalFunction, RationalFunctionMatrixError};
use symrs_core::substitute;
use symrs_hep::kinematics::{Gram4dStatus, MultiPointKinematics};
use symrs_hep::pv::{DimensionShiftError, ExternalGramError, TensorReductionError};
use symrs_hep::{Dimensions, Expr, Index, Kinematics, Momentum, TensorExpr, TensorReducer, dot};

#[test]
fn multipoint_basis_solves_every_signed_conservation_equation() {
    for n in 3..=6 {
        let masses: Vec<_> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    Expr::symbol(format!("mass_sq_{i}"))
                } else {
                    Expr::integer(i)
                }
            })
            .collect();
        let signs: Vec<_> = (0..n).map(|i| if i < 2 { -1 } else { 1 }).collect();
        let kinematics = MultiPointKinematics::new(masses.clone(), signs.clone()).unwrap();
        assert_eq!(kinematics.basis().len(), n * (n - 3) / 2);
        assert_eq!(kinematics.mass_squares(), masses);
        assert_eq!(kinematics.signs(), signs);
        for (i, p) in kinematics.momenta().iter().enumerate() {
            assert_eq!(kinematics.dot_indexed(i, i).unwrap(), masses[i]);
            let conservation = Expr::add(
                kinematics
                    .momenta()
                    .iter()
                    .zip(&signs)
                    .map(|(q, &sign)| Expr::mul([Expr::integer(sign), dot(p, q)])),
            );
            assert_exact(
                &kinematics.reduce(&conservation).unwrap(),
                &Expr::integer(0),
            );
            for (j, q) in kinematics.momenta().iter().enumerate().skip(i + 1) {
                let raw_dot = kinematics.dot(p, q).unwrap();
                assert_eq!(kinematics.reduce(&dot(q, p)).unwrap(), raw_dot);
                let pair_square = Expr::add([
                    masses[i].clone(),
                    masses[j].clone(),
                    Expr::mul([Expr::integer(2 * signs[i] * signs[j]), raw_dot]),
                ]);
                assert_exact(&pair_square, &kinematics.invariant(i, j).unwrap());
            }
        }
        for &((i, j), ref s) in kinematics.basis() {
            assert_eq!(kinematics.invariant(i, j).unwrap(), *s);
        }
    }
}

#[test]
fn four_point_crossing_agrees_with_legacy_kinematics() {
    let masses = [
        Expr::integer(2),
        Expr::symbol("b"),
        Expr::integer(1),
        Expr::symbol("c"),
    ];
    let mass_squares: Vec<_> = masses
        .iter()
        .map(|m| Expr::pow(m.clone(), 2).unwrap())
        .collect();
    let legacy = Kinematics::new(masses);
    let multi = MultiPointKinematics::with_momenta(
        legacy.momenta().to_vec(),
        mass_squares.clone(),
        vec![-1, -1, 1, 1],
    )
    .unwrap();
    assert_eq!(
        multi.basis(),
        &[((0, 1), Expr::symbol("s12")), ((1, 2), Expr::symbol("s23"))]
    );
    let to_legacy = HashMap::from([
        (Expr::symbol("s12"), legacy.s()),
        (Expr::symbol("s23"), legacy.u()),
    ]);
    let eliminate_t = HashMap::from([(
        legacy.t(),
        Expr::add(mass_squares.into_iter().chain([
            Expr::mul([Expr::integer(-1), legacy.s()]),
            Expr::mul([Expr::integer(-1), legacy.u()]),
        ])),
    )]);
    for i in 0..4 {
        for j in 0..4 {
            let old = substitute(&legacy.dot_indexed(i, j).unwrap(), &eliminate_t).unwrap();
            let new = substitute(&multi.dot_indexed(i, j).unwrap(), &to_legacy).unwrap();
            assert_exact(&new, &old);
        }
    }
}

#[test]
fn five_point_basis_is_cyclic_and_full_gram_vanishes() {
    let kinematics = MultiPointKinematics::new(vec![Expr::integer(1); 5], vec![1; 5]).unwrap();
    assert_eq!(
        kinematics.basis(),
        &[
            ((0, 1), Expr::symbol("s12")),
            ((1, 2), Expr::symbol("s23")),
            ((2, 3), Expr::symbol("s34")),
            ((3, 4), Expr::symbol("s45")),
            ((4, 0), Expr::symbol("s51"))
        ]
    );
    assert_eq!(
        kinematics.gram_determinant(&[0, 1, 2, 3, 4]).unwrap(),
        Expr::integer(0)
    );
    assert_eq!(
        kinematics.check_gram_4d(&HashMap::new()).unwrap(),
        Gram4dStatus::Satisfied
    );
}

#[test]
fn six_point_gram5_distinguishes_physical_and_generic_kinematics() {
    let vectors = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 2, -1, 1],
        [-2, -3, 0, -2],
    ];
    let minkowski = |i: usize, j: usize| {
        let a = vectors[i];
        let b = vectors[j];
        a[0] * b[0] - (1..4).map(|k| a[k] * b[k]).sum::<i32>()
    };
    let physical = MultiPointKinematics::new(
        (0..6).map(|i| Expr::integer(minkowski(i, i))).collect(),
        vec![1; 6],
    )
    .unwrap();
    assert_eq!(
        physical.check_gram_4d(&HashMap::new()).unwrap(),
        Gram4dStatus::Unresolved
    );
    let replacement: HashMap<_, _> = physical
        .basis()
        .iter()
        .map(|&((i, j), ref s)| {
            (
                s.clone(),
                Expr::integer(minkowski(i, i) + minkowski(j, j) + 2 * minkowski(i, j)),
            )
        })
        .collect();
    let legs = [0, 1, 2, 3, 4];
    let gram = physical.gram_matrix(&legs).unwrap();
    for (i, row) in gram.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            assert_eq!(
                substitute(entry, &replacement).unwrap(),
                Expr::integer(minkowski(i, j))
            );
        }
    }
    let gram5 = physical.gram_determinant(&legs).unwrap();
    assert_eq!(substitute(&gram5, &replacement).unwrap(), Expr::integer(0));
    assert_eq!(
        physical.check_gram_4d(&replacement).unwrap(),
        Gram4dStatus::Satisfied
    );

    let masses = [1, 1, 1, 1, 1, 5];
    let rank_five =
        MultiPointKinematics::new(masses.map(Expr::integer).to_vec(), vec![1; 6]).unwrap();
    let replacement: HashMap<_, _> = rank_five
        .basis()
        .iter()
        .map(|&((i, j), ref s)| {
            (
                s.clone(),
                Expr::integer(masses[i] + masses[j] - if j == 5 { 2 } else { 0 }),
            )
        })
        .collect();
    assert_eq!(
        substitute(&rank_five.gram_determinant(&legs).unwrap(), &replacement).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        rank_five.check_gram_4d(&replacement).unwrap(),
        Gram4dStatus::Violated
    );
}

#[test]
fn single_loop_ranks_five_and_six_reproduce_all_complete_contractions() {
    let q = Momentum::new("q");
    let p = Momentum::new("p");
    let gram = vec![vec![Expr::integer(2)]];
    for rank in [5, 6] {
        check_contractions(&vec![q.clone(); rank], std::slice::from_ref(&p), &gram);
    }
}

#[test]
fn mixed_loop_ranks_two_through_four_reproduce_all_complete_contractions() {
    let a = Momentum::new("q1");
    let b = Momentum::new("q2");
    let basis = [Momentum::new("p1"), Momentum::new("p2")];
    let gram = [[2, 1], [1, 3]]
        .map(|row| row.map(Expr::integer).to_vec())
        .to_vec();
    for moment in [
        vec![a.clone(), b.clone()],
        vec![a.clone(), a.clone(), b.clone()],
        vec![a.clone(), a.clone(), b.clone(), b.clone()],
    ] {
        check_contractions(&moment, &basis, &gram);
    }
}

#[test]
fn three_loop_rank_six_matches_all_transverse_pairings() {
    let a = Momentum::new("q1");
    let b = Momentum::new("q2");
    let c = Momentum::new("q3");
    check_contractions(&[a.clone(), a, b.clone(), b, c.clone(), c], &[], &[]);
}

#[test]
fn integer_transverse_dimension_uses_an_independent_tensor_basis() {
    let a = Momentum::new("a");
    let b = Momentum::new("b");
    let loops = [a.clone(), a.clone(), b.clone(), b.clone()];
    let slots = slots(&loops);
    let reducer = TensorReducer::new(Expr::integer(1), vec!["a".into(), "b".into()]);
    let reduced = reducer.reduce(&moment(&slots)).unwrap();
    let products = HashMap::from([
        (dot(&a, &a), Expr::integer(4)),
        (dot(&a, &b), Expr::integer(6)),
        (dot(&b, &b), Expr::integer(9)),
    ]);
    for (probe, expected) in contractions(&slots, &[]) {
        let actual = reduced
            .mul(&probe)
            .contract(&Dimensions::new(
                symrs_hep::Dimension::from_expr(Expr::integer(1)),
                symrs_hep::Dimension::symbolic("Nc"),
            ))
            .unwrap()
            .scalar_value()
            .unwrap();
        assert_eq!(
            substitute(&actual, &products).unwrap(),
            substitute(&expected, &products).unwrap()
        );
    }
}

#[test]
fn singular_bubble_has_pole_free_dimension_shifts() {
    let q = Momentum::new("q");
    let p = Momentum::new("p");
    let d = Expr::symbol("d");
    let reducer = TensorReducer::new(d, vec!["q".into()])
        .with_external_gram(vec![p.clone()], vec![vec![Expr::integer(0)]])
        .unwrap();
    assert_eq!(reducer.gram_determinant().unwrap(), Expr::integer(0));
    let loops = [q.clone(), q];
    let slots = slots(&loops);
    let numerator = moment(&slots);
    assert_eq!(
        reducer.reduce(&numerator),
        Err(TensorReductionError::Gram(
            RationalFunctionMatrixError::Singular
        ))
    );
    let routing = [None, Some(p.clone())];
    let terms = reducer
        .reduce_dimension_shifted(&numerator, &routing, &[2, 3])
        .unwrap();
    let [metric, vector] = terms.as_slice() else {
        panic!("expected a metric and a vector product")
    };
    assert_eq!(
        (metric.dimension_shift(), metric.propagator_powers()),
        (2, &[2, 3][..])
    );
    let (_, mu) = &slots[0];
    let (_, nu) = &slots[1];
    assert_eq!(
        metric.tensor(),
        &TensorExpr::metric(mu.clone(), nu.clone())
            .unwrap()
            .scale(Expr::rational(-1, 2).unwrap())
    );
    assert_eq!(
        (vector.dimension_shift(), vector.propagator_powers()),
        (4, &[2, 5][..])
    );
    let expected = TensorExpr::momentum(p.clone(), mu.clone())
        .mul(&TensorExpr::momentum(p.clone(), nu.clone()))
        .scale(Expr::integer(12))
        .contract(&Dimensions::symbolic())
        .unwrap();
    assert_eq!(vector.tensor(), &expected);
    let rank_one = reducer
        .reduce_dimension_shifted(&moment(&slots[..1]), &routing, &[2, 3])
        .unwrap();
    assert_eq!(
        rank_one[0].tensor(),
        &TensorExpr::momentum(p, mu.clone()).scale(Expr::integer(-3))
    );
    assert_eq!(
        (
            rank_one[0].dimension_shift(),
            rank_one[0].propagator_powers()
        ),
        (2, &[2, 4][..])
    );
}

#[test]
fn triangle_dimension_shifts_keep_mixed_offsets_and_original_trace_dimension() {
    let [q, p, k] = ["q", "p", "k"].map(Momentum::new);
    let reducer = TensorReducer::new(Expr::symbol("d"), vec!["q".into()]);
    let mu = Index::lorentz("mu");
    let traced = TensorExpr::momentum(q.clone(), mu.clone())
        .mul(&TensorExpr::momentum(q.clone(), mu.flipped()));
    let terms = reducer
        .reduce_dimension_shifted(
            &traced,
            &[None, Some(p.clone()), Some(k.clone())],
            &[1, 1, 2],
        )
        .unwrap();
    let expected = [
        (
            2,
            [1, 1, 2],
            Expr::mul([Expr::rational(-1, 2).unwrap(), Expr::symbol("d")]),
        ),
        (4, [1, 1, 4], Expr::mul([Expr::integer(6), dot(&k, &k)])),
        (4, [1, 2, 3], Expr::mul([Expr::integer(4), dot(&p, &k)])),
        (4, [1, 3, 2], Expr::mul([Expr::integer(2), dot(&p, &p)])),
    ];
    assert_eq!(terms.len(), expected.len());
    for (term, (shift, powers, coefficient)) in terms.iter().zip(expected) {
        assert_eq!(term.dimension_shift(), shift);
        assert_eq!(term.propagator_powers(), powers);
        assert_eq!(term.tensor().scalar_value().unwrap(), coefficient);
    }
    let opaque = TensorExpr::scalar(dot(&q, &q));
    assert_eq!(
        reducer.reduce_dimension_shifted(&opaque, &[None], &[1]),
        Err(DimensionShiftError::IntegratedCoefficient)
    );
}

#[test]
fn normalized_gram_entries_retain_the_full_invertibility_guard() {
    let [p, k, q] = ["p", "k", "q"].map(Momentum::new);
    let x = Expr::symbol("x");
    let gram = vec![
        vec![Expr::integer(1), Expr::integer(0)],
        vec![Expr::integer(0), x.clone()],
    ];
    let reducer = TensorReducer::new(Expr::symbol("d"), vec!["q".into()])
        .with_external_gram(vec![p, k], gram)
        .unwrap();
    let reduced = reducer
        .reduce(&TensorExpr::momentum(q, Index::lorentz("mu")))
        .unwrap();
    assert_eq!(reduced.terms().len(), 2);
    let guard = symrs_core::DomainCondition::NonZero(x);
    for term in reduced.terms() {
        assert!(term.coefficient().domain_conditions().contains(&guard));
    }
}

#[test]
fn external_gram_validation_and_symbolic_singular_detection_are_exact() {
    let [p, k, q] = ["p", "k", "q"].map(Momentum::new);
    let reducer = TensorReducer::new(Expr::symbol("d"), vec!["q".into()]);
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    assert!(matches!(
        reducer.clone().with_external_gram(vec![p.clone()], vec![]),
        Err(ExternalGramError::Shape(1))
    ));
    let xy = Expr::mul([x.clone(), y.clone()]);
    let x2 = Expr::pow(x, 2).unwrap();
    let y2 = Expr::pow(y, 2).unwrap();
    let gram = vec![vec![x2, xy.clone()], vec![xy, y2]];
    let specialized = reducer.with_external_gram(vec![p, k], gram).unwrap();
    assert_eq!(specialized.gram_determinant().unwrap(), Expr::integer(0));
    assert!(matches!(
        specialized.reduce(&TensorExpr::momentum(q, Index::lorentz("mu"))),
        Err(TensorReductionError::Gram(
            RationalFunctionMatrixError::Singular
        ))
    ));
}

fn check_contractions(loops: &[Momentum], basis: &[Momentum], gram: &[Vec<Expr>]) {
    let reducer = TensorReducer::new(
        Expr::symbol("d"),
        loops.iter().map(|q| q.name().to_owned()).collect(),
    )
    .with_external_gram(basis.to_vec(), gram.to_vec())
    .unwrap();
    let slots = slots(loops);
    let reduced = reducer.reduce(&moment(&slots)).unwrap();
    let mut products = HashMap::new();
    for (i, p) in basis.iter().enumerate() {
        for (j, k) in basis.iter().enumerate().skip(i) {
            products.insert(dot(p, k), gram[i][j].clone());
        }
    }
    let all: Vec<_> = loops.iter().chain(basis).collect();
    for (i, &p) in all.iter().enumerate() {
        for &k in &all[i..] {
            let next = products.len();
            products
                .entry(dot(p, k))
                .or_insert_with(|| Expr::symbol(format!("product_{next}")));
        }
    }
    let mut checked = HashSet::new();
    for (probe, expected) in contractions(&slots, basis) {
        let actual = reduced
            .mul(&probe)
            .contract(&Dimensions::symbolic())
            .unwrap()
            .scalar_value()
            .unwrap();
        if checked.insert((actual.clone(), expected.clone())) {
            assert_exact(
                &substitute(&actual, &products).unwrap(),
                &substitute(&expected, &products).unwrap(),
            );
        }
    }
}

fn slots(loops: &[Momentum]) -> Vec<(&Momentum, Index)> {
    loops
        .iter()
        .enumerate()
        .map(|(i, q)| (q, Index::lorentz(format!("mu{i}"))))
        .collect()
}

fn moment(slots: &[(&Momentum, Index)]) -> TensorExpr {
    slots
        .iter()
        .fold(TensorExpr::one(), |term, &(q, ref index)| {
            term.mul(&TensorExpr::momentum(q.clone(), index.clone()))
        })
}

fn contractions(slots: &[(&Momentum, Index)], basis: &[Momentum]) -> Vec<(TensorExpr, Expr)> {
    let Some((&(q, ref first), rest)) = slots.split_first() else {
        return vec![(TensorExpr::one(), Expr::integer(1))];
    };
    let mut result = Vec::new();
    for p in basis {
        let vector = TensorExpr::momentum(p.clone(), first.flipped());
        for (probe, expected) in contractions(rest, basis) {
            result.push((vector.mul(&probe), Expr::mul([dot(q, p), expected])));
        }
    }
    for (i, &(k, ref second)) in rest.iter().enumerate() {
        let unpaired: Vec<_> = rest[..i].iter().chain(&rest[i + 1..]).cloned().collect();
        let metric = TensorExpr::metric(first.flipped(), second.flipped()).unwrap();
        for (probe, expected) in contractions(&unpaired, basis) {
            result.push((metric.mul(&probe), Expr::mul([dot(q, k), expected])));
        }
    }
    result
}

fn assert_exact(actual: &Expr, expected: &Expr) {
    let lhs = RationalFunction::from_expr_algebraic(actual).unwrap();
    let rhs = RationalFunction::from_expr_algebraic(expected).unwrap();
    assert_eq!(lhs, rhs, "{actual} != {expected}");
}
