//! Verify direct Jacobian recovery against independent sparse stencils.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::{differentiate, simplify_full};
use symrs_core::{DomainCondition, Expr, Symbol};
use symrs_sparse_ad::ad::{
    SparseAdLimits, sparse_jacobian, sparse_jacobian_by_rows_with_limits,
    sparse_jacobian_with_limits,
};
use symrs_sparse_ad::kkt::NlpProblem;

#[test]
fn hub_mesh_jacobians() {
    for (n, width, permuted) in [
        (100, 10, false),
        (200, 10, false),
        (300, 15, false),
        (600, 24, false),
        (1000, 25, false),
        (713, 31, true),
    ] {
        let mut neighbors = vec![BTreeSet::new(); n];
        for i in 1..n {
            neighbors[i].insert(0);
            neighbors[0].insert(i);
            for j in [
                i.checked_sub(width),
                i.checked_sub(1).filter(|_| i % width != 0),
            ]
            .into_iter()
            .flatten()
            {
                neighbors[i].insert(j);
                neighbors[j].insert(i);
            }
        }
        let mut order: Vec<_> = (0..n).collect();
        if permuted {
            order = (1..n).step_by(2).chain((0..n).step_by(2).rev()).collect();
        }
        let vars: Vec<_> = order.iter().map(|i| Symbol::new(format!("q{i}"))).collect();
        let u: Vec<_> = (0..n)
            .map(|i| Expr::symbol(format!("q{i}")) - Expr::integer(1))
            .collect();
        let equations: Vec<_> = order
            .iter()
            .map(|&i| {
                Expr::add(
                    [u[i].clone(), Expr::pow(u[i].clone(), 3).unwrap()]
                        .into_iter()
                        .chain(neighbors[i].iter().map(|&j| &u[i] - &u[j])),
                )
            })
            .collect();
        let limits = SparseAdLimits::unbounded().with_max_work(2048 * n);
        let result = sparse_jacobian_with_limits(&equations, &vars, limits).unwrap();
        let p = result.pattern();
        let plan = p.color_jacobian().unwrap();
        assert!(plan.color_count() <= 12 && plan.reverse_color_count() == 1);
        for (row, &i) in order.iter().enumerate() {
            let entries = p.row_offsets()[row]..p.row_offsets()[row + 1];
            assert_eq!(entries.len(), neighbors[i].len() + 1);
            let diagonal = Expr::integer(neighbors[i].len() + 1)
                + Expr::integer(3) * Expr::pow(u[i].clone(), 2).unwrap();
            for slot in entries {
                let j = order[p.column_indices()[slot]];
                if i == j {
                    assert_eq!(result.values()[slot], diagonal);
                } else {
                    assert!(neighbors[i].contains(&j));
                    assert_eq!(result.values()[slot], Expr::integer(-1));
                }
            }
        }
    }
}

#[test]
fn reverse_broadcast_walks_dense_nested_output_once() {
    for n in [127, 509, 2053] {
        let vars: Vec<_> = (0..n).map(|i| Symbol::new(format!("x{i}"))).collect();
        let total = Expr::add(vars.iter().map(|x| Expr::symbol(x.name())));
        let equations = [Expr::apply("sin", [total.clone()])];
        let limits = SparseAdLimits::unbounded().with_max_work(128 * n);
        let result = sparse_jacobian_with_limits(&equations, &vars, limits).unwrap();
        let plan = result.pattern().color_jacobian().unwrap();
        assert_eq!(
            (plan.forward_color_count(), plan.reverse_color_count()),
            (0, 1)
        );
        assert_eq!(result.values().len(), n);
        let expected = Expr::apply("cos", [total]);
        assert!(result.values().iter().all(|value| *value == expected));
        assert_eq!(
            sparse_jacobian_by_rows_with_limits(&equations, &vars, limits).unwrap(),
            result
        );
    }
}

#[test]
fn transposed_partition_recovers_overlapping_rows_with_a_masked_vjp() {
    for blocks in [17, 127, 509] {
        let n = 3 * blocks + 1;
        let vars: Vec<_> = (0..n).map(|i| Symbol::new(format!("b{i}"))).collect();
        let x: Vec<_> = vars.iter().map(|x| Expr::symbol(x.name())).collect();
        let (triples, remainder) = x[1..].as_chunks::<3>();
        assert!(remainder.is_empty());
        let mut equations: Vec<_> = triples
            .iter()
            .map(|block| {
                &x[0] * &block[0]
                    + Expr::pow(block[1].clone(), 2).unwrap()
                    + Expr::apply("sin", [block[2].clone()])
            })
            .collect();
        equations.push(Expr::add(x.iter().cloned()));
        let limits = SparseAdLimits::unbounded().with_max_work(1024 * n);
        let jac = sparse_jacobian_with_limits(&equations, &vars, limits).unwrap();
        let plan = jac.pattern().color_jacobian().unwrap();
        assert_eq!(
            (plan.forward_color_count(), plan.reverse_color_count()),
            (1, 2)
        );
        assert_eq!(jac.values().len(), 4 * blocks + n);
        for (row, block) in triples.iter().enumerate() {
            assert_eq!(
                jac.values()[4 * row..4 * row + 4],
                [
                    block[0].clone(),
                    x[0].clone(),
                    Expr::integer(2) * &block[1],
                    Expr::apply("cos", [block[2].clone()])
                ]
            );
        }
        assert!(
            jac.values()[4 * blocks..]
                .iter()
                .all(|v| *v == Expr::integer(1))
        );
        if blocks == 17 {
            let problem = NlpProblem::new(vars, Expr::integer(0), equations, Vec::new()).unwrap();
            let evaluator = problem.compile_numeric(&BTreeMap::new()).unwrap();
            assert_eq!(evaluator.jacobian_coloring().unwrap(), plan);
            let inputs = vec![1.0; n];
            let values = evaluator.jacobian_values(&inputs).unwrap();
            assert_eq!(values.len(), jac.values().len());
            assert_eq!(values[..4], [1.0, 1.0, 2.0, 1.0_f64.cos()]);
        }
    }
}

#[test]
fn reverse_seeds_keep_row_domains_and_shared_subexpressions() {
    let vars: Vec<_> = (0..8).map(|i| Symbol::new(format!("v{i}"))).collect();
    let x: Vec<_> = vars.iter().map(|x| Expr::symbol(x.name())).collect();
    let common = &x[0] + &x[1];
    let guarded = Expr::apply("log", [Expr::symbol("__symrs_sparse_seed_0")]);
    let equations = [
        Expr::apply("sin", [common.clone()])
            + Expr::pow(common, 3).unwrap()
            + &x[2] * &x[3]
            + guarded,
        (Expr::apply("sqrt", [x[4].clone()])
            + Expr::pow(x[5].clone(), -2).unwrap()
            + &x[6] * &x[7])
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("parameter"))),
    ];
    let jac = sparse_jacobian(&equations, &vars).unwrap();
    assert_eq!(
        jac.pattern()
            .color_jacobian()
            .unwrap()
            .reverse_color_count(),
        1
    );
    for (row, equation) in equations.iter().enumerate() {
        for slot in jac.pattern().row_offsets()[row]..jac.pattern().row_offsets()[row + 1] {
            let variable = &vars[jac.pattern().column_indices()[slot]];
            let expected = simplify_full(&differentiate(equation, variable).unwrap(), None);
            assert_eq!(jac.values()[slot], expected, "slot {slot}");
        }
    }
}

#[test]
fn multivariate_pullbacks_preserve_active_and_inactive_domain_rules() {
    let vars: Vec<_> = (0..5).map(|i| Symbol::new(format!("p{i}"))).collect();
    let x: Vec<_> = vars.iter().map(|x| Expr::symbol(x.name())).collect();
    let shared = &x[0] * &x[1];
    let first = &shared + &x[2];
    let second = &shared + &x[3];
    for head in ["ArcTan", "real_power"] {
        let equation =
            (Expr::apply(head, [first.clone(), second.clone()]) + &x[4]).with_domain_condition(
                DomainCondition::predicate("custom_guard", [Expr::symbol("__symrs_sparse_seed_0")]),
            );
        let jac = sparse_jacobian(std::slice::from_ref(&equation), &vars).unwrap();
        assert_eq!(
            jac.pattern()
                .color_jacobian()
                .unwrap()
                .reverse_color_count(),
            1
        );
        assert_eq!(jac.values().len(), vars.len());
        // The two argument shifts give independent scalar partials. The
        // common product perturbs both, while p4 affects only the outer sum.
        let da = differentiate(&equation, &vars[2]).unwrap();
        let db = differentiate(&equation, &vars[3]).unwrap();
        let common_slope = &da + &db;
        let expected = [
            &x[1] * &common_slope,
            &x[0] * &common_slope,
            da,
            db,
            differentiate(&equation, &vars[4]).unwrap(),
        ];
        for (slot, (value, actual)) in expected.iter().zip(jac.values()).enumerate() {
            assert_eq!(actual, &simplify_full(value, None), "{head} slot {slot}");
            assert!(
                equation
                    .domain_conditions()
                    .iter()
                    .all(|guard| actual.domain_conditions().contains(guard))
            );
        }
    }
}
