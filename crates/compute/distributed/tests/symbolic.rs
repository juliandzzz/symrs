use std::num::NonZeroUsize;

use symrs::ExprExt;
use symrs_algebra::{GroebnerBasis, Polynomial};
use symrs_core::{DomainCondition, Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::wire::codecs::{MAX_VALUE_DEPTH, pair_codec};
use symrs_distributed::workloads::symbolic::{
    distributed_diff_batch, distributed_eval_grid, distributed_expand_batch, distributed_expr_map,
    distributed_factor_batch, distributed_groebner_batch, distributed_simplify_batch,
};
use symrs_distributed::{Communicator, DistError, LocalCluster};

#[test]
fn symbolic_batches_match_exact_local_operations_in_input_order() {
    let variable = Symbol::new("space::α + 1");
    let x = Expr::symbol(&variable);
    let guard = DomainCondition::NonZero(Expr::symbol("space::parameter"));
    let powers: Vec<_> = (1..=13)
        .map(|shift| {
            Expr::pow(Expr::add([x.clone(), Expr::integer(shift)]), 2)
                .unwrap()
                .with_conditions([guard.clone()])
        })
        .collect();
    let expanded: Vec<_> = powers.iter().map(|expr| expr.expand().unwrap()).collect();
    let trigonometric: Vec<_> = (1..=13)
        .map(|n| Expr::mul([Expr::integer(n), Expr::apply("Cos", [Expr::integer(0)])]))
        .collect();
    let expected = [
        powers.clone(),
        powers
            .iter()
            .map(|expr| expr.diff(&variable).unwrap())
            .collect(),
        expanded.clone(),
        trigonometric
            .iter()
            .map(|expr| expr.simplify().unwrap())
            .collect(),
        expanded.iter().map(|expr| expr.factor().unwrap()).collect(),
    ];
    let ignored = Symbol::new("not the differentiation variable");
    for size in [1, 4] {
        for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
            for threshold in [NonZeroUsize::MIN, NonZeroUsize::MAX] {
                let schedule = ScheduleOptions::new(mode, NonZeroUsize::new(3).unwrap())
                    .with_rayon_threshold(threshold);
                let results = LocalCluster::run(size, |comm| {
                    let root = comm.rank() == 0;
                    let powers = if root { &powers[..] } else { &[] };
                    let expanded = if root { &expanded[..] } else { &[] };
                    let trigonometric = if root { &trigonometric[..] } else { &[] };
                    let variable = if root { &variable } else { &ignored };
                    [
                        distributed_expr_map(comm, powers, |expr| Ok(expr.clone()), &schedule),
                        distributed_diff_batch(comm, powers, variable, &schedule),
                        distributed_expand_batch(comm, powers, &schedule),
                        distributed_simplify_batch(comm, trigonometric, &schedule),
                        distributed_factor_batch(comm, expanded, &schedule),
                    ]
                    .map(|result| result.unwrap())
                });
                for (actual, expected) in results[0].iter().zip(&expected) {
                    assert_eq!(actual.as_ref(), Some(expected));
                }
                assert!(results.iter().skip(1).flatten().all(Option::is_none));
            }
        }
    }
}

#[test]
fn evaluation_uses_root_variables_in_declared_order_and_preserves_point_order() {
    let x = Symbol::new("example::x_α");
    let y = Symbol::new("example::y");
    let expression = Expr::add([
        Expr::mul([Expr::integer(10), Expr::symbol(&x)]),
        Expr::symbol(&y),
    ]);
    let variables = [y, x];
    let points: Vec<_> = (0..17)
        .rev()
        .map(|i| vec![f64::from(i + 1), f64::from(i - 8)])
        .collect();
    let expected = points
        .iter()
        .map(|p| p[0] + 10.0 * p[1])
        .collect::<Vec<_>>();
    let ignored = Expr::apply("unsupported_placeholder", []);
    for size in [1, 4] {
        for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
            let schedule = ScheduleOptions::new(mode, NonZeroUsize::new(3).unwrap())
                .with_rayon_threshold(NonZeroUsize::MIN);
            let results = LocalCluster::run(size, |comm| {
                let (expr, vars, rows) = if comm.rank() == 0 {
                    (&expression, &variables[..], &points[..])
                } else {
                    (&ignored, &[][..], &[][..])
                };
                distributed_eval_grid(comm, expr, vars, rows, &schedule).unwrap()
            });
            assert_eq!(results[0].as_ref(), Some(&expected));
            assert!(results.iter().skip(1).all(Option::is_none));
        }
    }
}

#[test]
fn empty_batches_constant_grids_and_ieee_values_obey_their_row_counts() {
    let schedule = ScheduleOptions::default();
    let constant = Expr::integer(5);
    let variable = Symbol::new("x");
    let expr = Expr::symbol(&variable);
    let ieee_bits = [
        (-0.0_f64).to_bits(),
        f64::INFINITY.to_bits(),
        0x7ff8_0000_0000_1234,
    ];
    let points: Vec<_> = ieee_bits
        .iter()
        .map(|&bits| vec![f64::from_bits(bits)])
        .collect();
    LocalCluster::run(3, |comm| {
        let empty = distributed_expand_batch(comm, &[], &schedule).unwrap();
        let no_rows = distributed_eval_grid(comm, &constant, &[], &[], &schedule).unwrap();
        let constants =
            distributed_eval_grid(comm, &constant, &[], &[vec![], vec![]], &schedule).unwrap();
        let values = distributed_eval_grid(
            comm,
            &expr,
            std::slice::from_ref(&variable),
            &points,
            &schedule,
        )
        .unwrap();
        if comm.rank() == 0 {
            assert_eq!(empty, Some(vec![]));
            assert_eq!(no_rows, Some(vec![]));
            assert_eq!(constants, Some(vec![5.0, 5.0]));
            let result_bits: Vec<_> = values.unwrap().into_iter().map(f64::to_bits).collect();
            assert_eq!(result_bits, ieee_bits);
        } else {
            assert!(
                empty.is_none() && no_rows.is_none() && constants.is_none() && values.is_none()
            );
        }
    });
}

#[test]
fn setup_and_worker_failures_reach_every_rank_and_leave_cluster_reusable() {
    let schedule = ScheduleOptions::default();
    let variable = Symbol::new("x");
    let x = Expr::symbol(&variable);
    let one_variable = std::slice::from_ref(&variable);
    let duplicate = [variable.clone(), variable.clone()];
    let guarded = x.with_conditions([DomainCondition::NonZero(x.clone())]);
    let nonpolynomial = Expr::apply("unavailable", [x.clone()]);
    let oversized_expression =
        (0..=MAX_VALUE_DEPTH).fold(x.clone(), |expr, _| Expr::apply("nest", [expr]));
    let root_codec_error = pair_codec::<Expr, Vec<Symbol>>()
        .encode(&(oversized_expression.clone(), vec![]))
        .unwrap_err()
        .to_string();
    let setup_cases = [
        (&x, &[][..], "does not declare symbol"),
        (&x, &duplicate[..], "declared more than once"),
        (&guarded, one_variable, "carries domain conditions"),
        (
            &nonpolynomial,
            one_variable,
            "outside the optimized evaluation subset",
        ),
        (&oversized_expression, &[][..], root_codec_error.as_str()),
    ];
    let errors = LocalCluster::run(4, |comm| {
        let setup = setup_cases.map(|(expr, vars, _)| {
            distributed_eval_grid(comm, expr, vars, &[], &schedule).unwrap_err()
        });
        let arity =
            distributed_eval_grid(comm, &x, one_variable, &[vec![]], &schedule).unwrap_err();
        let factor =
            distributed_factor_batch(comm, std::slice::from_ref(&nonpolynomial), &schedule)
                .unwrap_err();
        let recovered =
            distributed_eval_grid(comm, &x, one_variable, &[vec![4.0]], &schedule).unwrap();
        (setup, arity, factor, recovered)
    });
    for (rank, (setup, arity, factor, recovered)) in errors.into_iter().enumerate() {
        for (error, (_, _, expected)) in setup.into_iter().zip(&setup_cases) {
            assert!(
                matches!(error, DistError::Peer { rank: 0, ref message } if message.contains(*expected)),
                "{error:?}"
            );
        }
        assert!(
            matches!(arity, DistError::Peer { rank, ref message } if rank > 0 && message.contains("expects 1 values but received 0")),
            "{arity:?}"
        );
        assert!(
            matches!(factor, DistError::Peer { rank, .. } if rank > 0),
            "{factor:?}"
        );
        assert_eq!(recovered, (rank == 0).then(|| vec![4.0]));
    }
}

#[test]
fn distributed_groebner_keeps_wide_ambient_rings_unbounded() {
    let ideals: Vec<_> = [4_097, 8_192]
        .into_iter()
        .map(|width| {
            let mut variables: Vec<_> = (0..width).map(|i| Symbol::new(format!("x{i}"))).collect();
            variables.sort_unstable();
            vec![
                Polynomial {
                    variables,
                    ..Polynomial::zero()
                },
                Polynomial::one(),
            ]
        })
        .collect();
    let results = LocalCluster::run(2, |comm| {
        let generators = if comm.rank() == 0 {
            ideals.as_slice()
        } else {
            &[]
        };
        distributed_groebner_batch(comm, generators, &ScheduleOptions::default()).unwrap()
    });
    assert_eq!(results[0], Some(vec![vec![Polynomial::one()]; 2]));
    assert!(results[1].is_none());
}

#[test]
fn groebner_sweep_keeps_zero_unit_and_nontrivial_ideals_in_order() {
    let x = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
    let y = Polynomial::from_expr(&Expr::symbol("y")).unwrap();
    let ideals = [
        vec![x.clone(), x.clone() - Polynomial::one()],
        vec![x.clone() - &y, y.clone()],
        vec![],
        vec![y.clone(), x],
    ];
    let expected: Vec<_> = ideals
        .iter()
        .map(|generators| {
            GroebnerBasis::compute(generators.iter().cloned())
                .unwrap()
                .cloned_polynomials_where(|_| true)
        })
        .collect();
    assert_eq!(expected[0], [Polynomial::one()]);
    assert!(expected[2].is_empty());
    assert_eq!(expected[1], expected[3]);
    let schedule = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(2).unwrap())
        .with_rayon_threshold(NonZeroUsize::MIN);
    let results = LocalCluster::run(3, |comm| {
        let generators = if comm.rank() == 0 { &ideals[..] } else { &[] };
        distributed_groebner_batch(comm, generators, &schedule).unwrap()
    });
    assert_eq!(results[0].as_ref(), Some(&expected));
    assert!(results[1..].iter().all(Option::is_none));
}
