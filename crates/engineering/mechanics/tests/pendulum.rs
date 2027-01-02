//! Constrained Cartesian chains from symbolic energies through index reduction.

use std::collections::{BTreeSet, HashMap};

use symrs::{Expr, Polynomial, Symbol, traversal::substitute_symbols};
use symrs_mechanics::prelude::*;

#[test]
fn twenty_link_pendulum_reduces_at_static_equilibrium() {
    check_pendulum(20, [0, 1], 1, Expr::integer(1), false);
}

#[test]
fn tilted_chain_with_rescaled_multipliers_and_permuted_jets() {
    check_pendulum(48, [3, 4], 5, Expr::rational(3, 2).unwrap(), true);
}

fn check_pendulum(links: usize, gravity: [i64; 2], norm: i64, scale: Expr, permute: bool) {
    let g = gravity.map(|a| Expr::rational(a, norm).unwrap());
    let triples: Vec<_> = (0..links)
        .flat_map(|i| {
            ["x", "y"]
                .map(move |axis| ["", "d", "dd"].map(|d| Symbol::new(format!("{d}{axis}{i}"))))
        })
        .collect();
    let coords = triples
        .iter()
        .cloned()
        .map(|[q, v, a]| GeneralizedCoord::new(q, v, a))
        .collect();
    let q: Vec<_> = triples.iter().map(|jet| Expr::from(&jet[0])).collect();
    let v: Vec<_> = triples.iter().map(|jet| Expr::from(&jet[1])).collect();
    let lambda: Vec<_> = (0..links).map(|i| Symbol::new(format!("l{i}"))).collect();
    let delta = |x: &[Expr], i: usize| {
        if i < 2 {
            x[i].clone()
        } else {
            &x[i] - &x[i - 2]
        }
    };
    let h: Vec<_> = (0..links)
        .map(|i| {
            let dx = delta(&q, 2 * i);
            let dy = delta(&q, 2 * i + 1);
            &dx * &dx + &dy * &dy - 1
        })
        .collect();
    let half = Expr::rational(1, 2).unwrap();
    let kinetic = &half * Expr::add(v.iter().map(|w| w * w));
    let potential = Expr::add(q.iter().enumerate().map(|(i, x)| &g[i % 2] * x));
    let constraint = Expr::add(
        lambda
            .iter()
            .zip(&h)
            .map(|(l, r)| &half * &scale * Expr::from(l) * r),
    );
    let time = Symbol::new("t");
    let system =
        LagrangianSystem::from_lagrangian(kinetic - potential - constraint, coords, time.clone())
            .unwrap();
    let mut residuals = system
        .euler_lagrange(&vec![Expr::integer(0); q.len()])
        .unwrap();
    let mut rest = HashMap::new();
    for (i, [x, w, a]) in triples.iter().enumerate() {
        let mut tension = Expr::from(&lambda[i / 2]) * delta(&q, i);
        if i + 2 < q.len() {
            tension -= Expr::from(&lambda[i / 2 + 1]) * delta(&q, i + 2);
        }
        let expected = Expr::from(a) + &g[i % 2] + &scale * tension;
        assert!(
            Polynomial::from_expr(&(&residuals[i] - expected))
                .unwrap()
                .is_zero()
        );
        rest.insert(x.clone(), -Expr::integer(i / 2 + 1) * &g[i % 2]);
        rest.insert(w.clone(), Expr::integer(0));
        rest.insert(a.clone(), Expr::integer(0));
    }
    for (i, l) in lambda.iter().enumerate() {
        rest.insert(l.clone(), Expr::integer(links - i).div(&scale).unwrap());
    }

    residuals.extend(h.iter().cloned());
    let mut chains: Vec<_> = triples
        .iter()
        .map(|jet| jet.to_vec())
        .chain(lambda.iter().map(|l| vec![l.clone()]))
        .collect();
    if permute {
        residuals.reverse();
        chains.rotate_left(links + 1);
    }
    let dae = DaeSystem::new(residuals, chains, time).unwrap();
    let reduced = pantelides_reduce(&dae, PantelidesLimits::default()).unwrap();
    assert_eq!(
        (reduced.structural_index(), reduced.reduced_index()),
        (3, 1)
    );
    let jets = triples
        .iter()
        .map(|jet| &jet[2])
        .chain(&lambda)
        .collect::<BTreeSet<_>>();
    assert_eq!(reduced.highest_jets().collect::<BTreeSet<_>>(), jets);
    for (i, constraint) in h.iter().enumerate() {
        let row = if permute { links - 1 - i } else { q.len() + i };
        let history = reduced.consistency_residuals(row).unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(&history[0], constraint);
        let velocity = 2 * Expr::add([2 * i, 2 * i + 1].map(|j| delta(&q, j) * delta(&v, j)));
        assert!(
            Polynomial::from_expr(&(&history[1] - velocity))
                .unwrap()
                .is_zero()
        );
    }
    for equation in reduced.residuals() {
        assert!(
            substitute_symbols(equation, &rest, |name, args| Ok(Expr::apply(name, args)))
                .unwrap()
                .is_zero()
        );
    }
    let blt = reduced.blt();
    assert!(blt.underdetermined().is_empty());
    assert!(blt.overdetermined().is_empty());
    let jets = reduced.highest_jets().collect::<Vec<_>>();
    let mut matched_rows = BTreeSet::new();
    let mut matched_jets = BTreeSet::new();
    for block in blt.blocks() {
        for &(row, col) in block
            .evaluation_order()
            .iter()
            .chain(block.tear_residuals())
        {
            assert!(matched_rows.insert(row));
            assert!(matched_jets.insert(col));
            assert!(reduced.residuals()[row].contains_symbol(jets[col]));
        }
    }
    assert_eq!(matched_rows.len(), 3 * links);
}
