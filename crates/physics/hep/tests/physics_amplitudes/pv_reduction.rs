#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_traits::ToPrimitive;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, ExprView};
use symrs_hep::pv::{TensorReducer, TensorReductionError};
use symrs_hep::{Dimensions, Index, Momentum, TensorExpr, dot};

fn product(momentum: &Momentum, indices: &[Index]) -> TensorExpr {
    indices.iter().fold(TensorExpr::one(), |term, index| {
        term.mul(&TensorExpr::momentum(momentum.clone(), index.clone()))
    })
}

fn scalar(tensor: &TensorExpr, dimensions: &Dimensions) -> Expr {
    tensor.contract(dimensions).unwrap().scalar_value().unwrap()
}

type Denominator = BTreeMap<Expr, u32>;

fn lift(numerator: Expr, own: &Denominator, common: &Denominator) -> Expr {
    Expr::mul(
        std::iter::once(numerator).chain(common.iter().filter_map(|(base, power)| {
            let missing = power - own.get(base).copied().unwrap_or_default();
            (missing != 0).then(|| Expr::pow(base.clone(), missing).unwrap())
        })),
    )
}

// Clear denominators before expanding once as a polynomial. Normalizing a
// rational function at every intermediate node obscures small identities
// behind costly multivariate gcds.
fn fraction(expr: &Expr, dots: &mut HashMap<Expr, Expr>) -> (Expr, Denominator) {
    let numerator = match expr.view() {
        ExprView::Rational(r) => Expr::from_normalized_rational(r.clone()),
        ExprView::Symbol(s) => Expr::symbol(s.name()),
        ExprView::Function { function, args } => {
            assert_eq!(function.name(), "dot");
            let key = Expr::apply(function.name(), args.to_vec());
            let next = dots.len();
            dots.entry(key)
                .or_insert_with(|| Expr::symbol(format!("__test_dot{next}")))
                .clone()
        }
        ExprView::Pow { base, exponent } => {
            let (base, mut den) = fraction(base, dots);
            let exponent = exponent.to_i32().unwrap();
            if exponent < 0 {
                assert!(den.is_empty());
                return (
                    Expr::integer(1),
                    Denominator::from([(base, exponent.unsigned_abs())]),
                );
            }
            for power in den.values_mut() {
                *power *= exponent.unsigned_abs();
            }
            return (Expr::pow(base, exponent).unwrap(), den);
        }
        ExprView::Add(terms) => {
            let fractions: Vec<_> = terms.iter().map(|term| fraction(term, dots)).collect();
            let mut common = Denominator::new();
            for (_, den) in &fractions {
                for (base, power) in den {
                    let entry = common.entry(base.clone()).or_default();
                    *entry = (*entry).max(*power);
                }
            }
            let num = Expr::add(
                fractions
                    .into_iter()
                    .map(|(num, den)| lift(num, &den, &common)),
            );
            return (num, common);
        }
        ExprView::Mul(factors) => {
            let mut den = Denominator::new();
            let num = Expr::mul(factors.iter().map(|factor| {
                let (num, factor_den) = fraction(factor, dots);
                for (base, power) in factor_den {
                    *den.entry(base).or_default() += power;
                }
                num
            }));
            return (num, den);
        }
        ExprView::RationalPow { .. } => panic!("unexpected noninteger exponent: {expr}"),
    };
    (numerator, Denominator::new())
}

fn assert_rational_eq(actual: &Expr, expected: &Expr) {
    let difference = Expr::add([
        actual.clone(),
        Expr::mul([Expr::integer(-1), expected.clone()]),
    ]);
    let (numerator, _) = fraction(&difference, &mut HashMap::new());
    assert!(
        Polynomial::from_expr(&numerator).unwrap().is_zero(),
        "{actual} != {expected}"
    );
}

// Enumerate every complete scalar contraction by independent momentum legs
// and metric pairings, including all slot permutations of a contraction.
fn probes(indices: &[&Index], momenta: &[Momentum]) -> Vec<TensorExpr> {
    let Some((&first, rest)) = indices.split_first() else {
        return vec![TensorExpr::one()];
    };
    let mut probes_with_first = Vec::new();
    for tail in probes(rest, momenta) {
        for momentum in momenta {
            probes_with_first
                .push(tail.mul(&TensorExpr::momentum(momentum.clone(), first.flipped())));
        }
    }
    for (position, &second) in rest.iter().enumerate() {
        let unpaired: Vec<_> = rest[..position]
            .iter()
            .chain(&rest[position + 1..])
            .copied()
            .collect();
        let metric = TensorExpr::metric(first.flipped(), second.flipped()).unwrap();
        for tail in probes(&unpaired, momenta) {
            probes_with_first.push(tail.mul(&metric));
        }
    }
    probes_with_first
}

fn check_complete_contractions(external: &[Momentum], counts: &[usize]) {
    let k = Momentum::new("k");
    let d = Expr::symbol("d");
    let dims = Dimensions::symbolic();
    let reducer =
        TensorReducer::new(d, vec![String::from("k")]).with_external_momenta(external.to_vec());
    let mut indices = Vec::new();
    for (i, &expected_count) in counts.iter().enumerate() {
        indices.push(Index::lorentz(format!("mu{i}")));
        let original = product(&k, &indices);
        let projected = reducer.reduce(&original).unwrap();
        let contractions = probes(&indices.iter().collect::<Vec<_>>(), external);
        assert_eq!(contractions.len(), expected_count);
        if contractions.is_empty() {
            assert!(projected.is_zero());
        } else {
            assert!(!projected.is_zero());
            for term in projected.terms() {
                assert_eq!(
                    term.free_indices().into_iter().collect::<BTreeSet<_>>(),
                    indices.iter().cloned().collect()
                );
            }
        }
        for probe in contractions {
            let actual = scalar(&projected.mul(&probe), &dims);
            let expected = scalar(&original.mul(&probe), &dims);
            assert_rational_eq(&actual, &expected);
        }
    }
}

#[test]
fn vacuum_ranks_one_to_four_reproduce_all_traces() {
    check_complete_contractions(&[], &[0, 1, 0, 3]);
}

#[test]
fn bubble_ranks_one_to_four_reproduce_all_contractions() {
    check_complete_contractions(&[Momentum::new("p")], &[1, 2, 4, 10]);
}

#[test]
fn triangle_ranks_one_and_two_reproduce_all_contractions() {
    check_complete_contractions(&[Momentum::new("p"), Momentum::new("q")], &[2, 5]);
}

#[test]
fn rank_two_with_three_external_momenta_reproduces_all_contractions() {
    check_complete_contractions(
        &[Momentum::new("p"), Momentum::new("q"), Momentum::new("r")],
        &[3, 10],
    );
}

#[test]
fn contracted_vacuum_uses_configured_dimension_and_retains_scalar_dots() {
    let k = Momentum::new("k");
    let p = Momentum::new("p");
    let d = Expr::add([
        Expr::integer(4),
        Expr::mul([Expr::integer(-2), Expr::symbol("eps")]),
    ]);
    let reducer = TensorReducer::new(d.clone(), vec![String::from("k")]);
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz_down("nu");
    let kk = dot(&k, &k);
    let traced = reducer
        .reduce(&product(&k, &[mu.clone(), mu.flipped()]))
        .unwrap()
        .scalar_value()
        .unwrap();
    assert_rational_eq(&traced, &kk);
    let mixed = product(&k, &[mu.clone(), nu.clone()]);
    let projected = reducer.reduce(&mixed).unwrap();
    let expected = TensorExpr::delta(mu.clone(), nu.clone())
        .unwrap()
        .scale(Expr::mul([kk.clone(), Expr::pow(d.clone(), -1).unwrap()]));
    assert_eq!(projected, expected);
    let spectator = product(&p, &[mu.flipped(), nu.flipped()]);
    let actual = reducer
        .reduce(&mixed.mul(&spectator))
        .unwrap()
        .scalar_value()
        .unwrap();
    let expected = Expr::mul([kk, dot(&p, &p), Expr::pow(d, -1).unwrap()]);
    assert_rational_eq(&actual, &expected);
    let scalar_input = TensorExpr::scalar(dot(&k, &p));
    assert_eq!(reducer.reduce(&scalar_input).unwrap(), scalar_input);
}

#[test]
fn contracted_bubble_supports_spectators_and_open_indices() {
    let k = Momentum::new("k");
    let p = Momentum::new("p");
    let q = Momentum::new("q");
    let reducer = TensorReducer::new(Expr::symbol("d"), vec![String::from("k")])
        .with_external_momenta(vec![p.clone()]);
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let contracted = product(&k, &[mu.clone(), mu.flipped(), nu.clone()]);
    let projected = reducer.reduce(&contracted).unwrap();
    for term in projected.terms() {
        assert_eq!(term.free_indices(), std::slice::from_ref(&nu));
    }
    let dims = Dimensions::symbolic();
    let actual = scalar(
        &projected.mul(&TensorExpr::momentum(q.clone(), nu.flipped())),
        &dims,
    );
    let expected = Expr::mul([
        dot(&k, &k),
        dot(&k, &p),
        dot(&p, &q),
        Expr::pow(dot(&p, &p), -1).unwrap(),
    ]);
    assert_rational_eq(&actual, &expected);
}

#[test]
fn exact_full_span_needs_no_transverse_average() {
    let k = Momentum::new("k");
    let p = Momentum::new("p");
    let reducer = TensorReducer::new(Expr::integer(1), vec![String::from("k")])
        .with_external_momenta(vec![p.clone()]);
    let indices = [Index::lorentz("mu"), Index::lorentz("nu")];
    let projected = reducer.reduce(&product(&k, &indices)).unwrap();
    let [term] = projected.terms() else {
        panic!("expected one longitudinal covariant")
    };
    assert_eq!(term.factors(), product(&p, &indices).terms()[0].factors());
    let coefficient = Expr::mul([
        Expr::pow(dot(&k, &p), 2).unwrap(),
        Expr::pow(dot(&p, &p), -2).unwrap(),
    ]);
    assert_rational_eq(term.coefficient(), &coefficient);
}

#[test]
fn rejects_invalid_basis_and_selected_factors() {
    let k = Momentum::new("k");
    let p = Momentum::new("p");
    let rank_one = TensorExpr::momentum(k.clone(), Index::lorentz("mu"));
    let reducer = TensorReducer::new(Expr::integer(4), vec![String::from("k"), String::from("l")]);
    assert_eq!(
        reducer
            .clone()
            .with_external_momenta(vec![p.clone(), p.clone()])
            .reduce(&rank_one),
        Err(TensorReductionError::DuplicateExternalMomentum(p.clone()))
    );
    assert_eq!(
        reducer
            .clone()
            .with_external_momenta(vec![k.clone()])
            .reduce(&rank_one),
        Err(TensorReductionError::IntegratedExternalMomentum(k.clone()))
    );
    assert_eq!(
        reducer
            .clone()
            .with_external_gram(vec![p], vec![vec![Expr::integer(0)]])
            .unwrap()
            .reduce(&rank_one),
        Err(TensorReductionError::Gram(
            symrs_algebra::RationalFunctionMatrixError::Singular,
        ))
    );
    let spinor = TensorExpr::momentum(k.clone(), Index::spinor("alpha"));
    assert_eq!(
        reducer.reduce(&spinor),
        Err(TensorReductionError::NonLorentzMomentum(k))
    );
}

#[test]
fn formerly_rejected_rank_and_mixed_loop_inputs_are_supported() {
    let [k, l, p] = ["k", "l", "p"].map(Momentum::new);
    let reducer = TensorReducer::new(Expr::symbol("d"), vec!["k".into(), "l".into()])
        .with_external_momenta(vec![p]);
    let indices: Vec<_> = (0..5).map(|i| Index::lorentz(format!("mu{i}"))).collect();
    assert!(!reducer.reduce(&product(&k, &indices)).unwrap().is_zero());
    let mixed = product(&k, &indices[..1]).mul(&product(&l, &indices[1..2]));
    assert!(!reducer.reduce(&mixed).unwrap().is_zero());
}
