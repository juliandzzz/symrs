use std::fmt::Debug;
use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::math::real_geometry::CadLimits;
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::reasoning::{
    SequentDecision, SmtPortfolioDecision, SmtStatus, SmtUnknownReason,
    distributed_presburger_batch, distributed_sequent_batch, distributed_smt_batch,
    distributed_smt_portfolio, distributed_tutte_batch,
};
use symrs_distributed::{Communicator, DistError, LocalCluster, Result};
use symrs_logic::LogicLimits;
use symrs_logic::qe::{LinearTerm, PresburgerFormula as P, decide_presburger};
use symrs_logic::sequent::{self, ModalFormula as M, Sequent, SequentLogic as L, SequentResult};
use symrs_tcs::TcsLimits;
use symrs_tcs::spectral_graph::{WeightedGraph, tutte_polynomial};
use symrs_verify::smt::{
    self, RelationOp, SmtBackend, SmtFormula as S, SmtLimits, SmtResult, SmtSolver, SmtUnknown,
};

#[test]
fn smt_keeps_sat_unsat_and_unknown_in_order() {
    let formulas = smt_formulas();
    let limits = SmtLimits::default();
    let expected = formulas
        .iter()
        .map(|formula| sequential_status(formula, limits))
        .collect::<Vec<_>>();
    assert_eq!(
        expected,
        [
            SmtStatus::Sat,
            SmtStatus::Unsat,
            SmtStatus::Sat,
            SmtStatus::Unsat,
            SmtStatus::Sat
        ]
    );
    assert_batches(&formulas, &expected, |comm, items, options| {
        distributed_smt_batch(comm, items, limits, options)
    });

    for (limits, reason) in [
        (
            SmtLimits::new(0, 256, CadLimits::default()),
            SmtUnknownReason::FormulaSize,
        ),
        (
            SmtLimits::new(2048, 0, CadLimits::default()),
            SmtUnknownReason::TheoryChecks,
        ),
        (
            SmtLimits::new(2048, 256, CadLimits::default().with_max_variables(0)),
            SmtUnknownReason::Theory,
        ),
    ] {
        let expected = sequential_status(&formulas[0], limits);
        assert_eq!(expected, SmtStatus::Unknown(reason));
        assert_batches(&formulas[..1], &[expected], |comm, items, options| {
            distributed_smt_batch(comm, items, limits, options)
        });
    }
}

#[test]
fn portfolio_returns_the_lowest_priority_index_certified_by_exact_backends() {
    use SmtBackend::{Cad, Calc, Nlsat};
    use SmtPortfolioDecision::{Sat, Unsat};

    let formulas = smt_formulas();
    let limits = SmtLimits::default();
    let cad_exhausted = SmtLimits::new(2048, 256, CadLimits::default().with_max_variables(0));
    let all_exhausted = SmtLimits::new(2048, 0, CadLimits::default());
    let cases: [(_, &[_], _, _); 8] = [
        (&formulas[0], &[Calc, Nlsat], limits, Some(Sat(Calc))),
        (&formulas[1], &[Calc, Cad], limits, Some(Unsat(Calc))),
        (&formulas[0], &[Cad, Nlsat], limits, Some(Sat(Cad))),
        (&formulas[0], &[Nlsat, Cad], limits, Some(Sat(Nlsat))),
        (&formulas[0], &[Cad, Nlsat], cad_exhausted, Some(Sat(Nlsat))),
        (&formulas[1], &[Nlsat, Cad], limits, Some(Unsat(Nlsat))),
        (&formulas[0], &[Cad, Nlsat], all_exhausted, None),
        (&formulas[0], &[], limits, None),
    ];
    for (formula, backends, limits, expected) in cases {
        let sequential = backends.iter().find_map(|&backend| {
            match SmtSolver::new(limits).with_backend(backend).solve(formula) {
                Ok(SmtResult::Sat(_)) => Some(Sat(backend)),
                Ok(SmtResult::Unsat) => Some(Unsat(backend)),
                Ok(SmtResult::Unknown(_)) | Err(_) => None,
            }
        });
        assert_eq!(sequential, expected);
        for (ranks, mode) in [
            (1, ScheduleMode::Static),
            (2, ScheduleMode::Dynamic),
            (4, ScheduleMode::Static),
        ] {
            let options = ScheduleOptions::new(mode, NonZeroUsize::new(2).unwrap())
                .with_rayon_threshold(NonZeroUsize::new(1).unwrap());
            let decisions = LocalCluster::run(ranks, |comm| {
                let formula = (comm.rank() == 0).then_some(formula);
                distributed_smt_portfolio(
                    comm,
                    formula,
                    root_jobs(comm, backends),
                    limits,
                    &options,
                )
                .unwrap()
            });
            assert_eq!(decisions, vec![expected; ranks]);
        }
    }
}

#[test]
fn portfolio_requires_the_root_formula_collectively() {
    LocalCluster::run(2, |comm| {
        let result = distributed_smt_portfolio(
            comm,
            None,
            &[],
            SmtLimits::default(),
            &ScheduleOptions::default(),
        );
        assert!(
            matches!(result, Err(DistError::Peer { rank: 0, message }) if message.contains("must provide the SMT portfolio formula"))
        );
    });
}

#[test]
fn presburger_matches_cooper_elimination_with_root_limits() {
    let formulas = presburger_formulas();
    let limits = LogicLimits::default();
    let expected = formulas
        .iter()
        .map(|formula| decide_presburger(formula, &limits).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(expected, [true, false, true, false]);
    assert_batches(&formulas, &expected, |comm, items, options| {
        distributed_presburger_batch(comm, items, &rank_logic_limits(comm), options)
    });
}

#[test]
fn sequent_decisions_match_sequential_proofs_and_countermodels() {
    let p = M::atom("π");
    let excluded_middle = Sequent::goal(M::Or(
        Box::new(p.clone()),
        Box::new(M::Not(Box::new(p.clone()))),
    ));
    let axiom_t = Sequent::goal(M::Imp(
        Box::new(M::Box(Box::new(p.clone()))),
        Box::new(p.clone()),
    ));
    let axiom_four = Sequent::goal(M::Imp(
        Box::new(M::Box(Box::new(p.clone()))),
        Box::new(M::Box(Box::new(M::Box(Box::new(p))))),
    ));
    let sequents = [
        (excluded_middle.clone(), L::Intuitionistic),
        (excluded_middle, L::Classical),
        (axiom_t.clone(), L::T),
        (axiom_t, L::K),
        (axiom_four.clone(), L::T),
        (axiom_four, L::S4),
    ];
    let expected = sequents
        .iter()
        .map(|(sequent, logic)| {
            match sequent::decide(sequent, *logic, &LogicLimits::default()).unwrap() {
                SequentResult::Proof(_) => SequentDecision::Valid,
                SequentResult::Countermodel(_) => SequentDecision::Invalid,
            }
        })
        .collect::<Vec<_>>();
    use SequentDecision::{Invalid, Valid};
    assert_eq!(expected, [Invalid, Valid, Valid, Invalid, Invalid, Valid]);
    assert_batches(&sequents, &expected, |comm, items, options| {
        distributed_sequent_batch(comm, items, &rank_logic_limits(comm), options)
    });
}

#[test]
fn tutte_preserves_exact_polynomials_of_multigraphs() {
    let graphs = tutte_graphs();
    let limits = TcsLimits::default();
    let expected = graphs
        .iter()
        .map(|graph| tutte_polynomial(graph, limits).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        expected
            .iter()
            .map(Polynomial::term_count)
            .collect::<Vec<_>>(),
        [3, 2, 1, 1]
    );
    assert_batches(&graphs, &expected, |comm, items, options| {
        let supplied = if comm.rank() == 0 {
            limits
        } else {
            TcsLimits {
                max_work: 0,
                ..limits
            }
        };
        distributed_tutte_batch(comm, items, supplied, options)
    });
}

#[test]
fn empty_batches_return_an_empty_vector_on_root_only() {
    assert_batches(&[], &[], |comm, items, options| {
        distributed_smt_batch(comm, items, SmtLimits::default(), options)
    });
    assert_batches(&[], &[], |comm, items, options| {
        distributed_presburger_batch(comm, items, &LogicLimits::default(), options)
    });
    assert_batches(&[], &[], |comm, items, options| {
        distributed_sequent_batch(comm, items, &LogicLimits::default(), options)
    });
    assert_batches(&[], &[], |comm, items, options| {
        distributed_tutte_batch(comm, items, TcsLimits::default(), options)
    });
}

#[test]
fn remote_domain_failures_reach_every_rank_instead_of_returning_negative_decisions() {
    let open = [P::eq(&LinearTerm::variable("x"), &LinearTerm::constant(0))];
    let sequents = [(Sequent::goal(M::Top), L::Classical)];
    let graphs = tutte_graphs();
    let options = ScheduleOptions::default();
    LocalCluster::run(3, |comm| {
        let result = distributed_presburger_batch(
            comm,
            root_jobs(comm, &open),
            &LogicLimits::default(),
            &options,
        );
        assert!(
            matches!(result, Err(DistError::Peer { rank, message }) if rank != 0 && message.contains("invalid logic input"))
        );

        let logic_limits = LogicLimits {
            max_steps: 0,
            ..LogicLimits::default()
        };
        let result =
            distributed_sequent_batch(comm, root_jobs(comm, &sequents), &logic_limits, &options);
        assert!(
            matches!(result, Err(DistError::Peer { rank, message }) if rank != 0 && message.contains("logic resource limit"))
        );

        let tcs_limits = TcsLimits {
            max_work: 0,
            ..TcsLimits::default()
        };
        let result = distributed_tutte_batch(comm, root_jobs(comm, &graphs), tcs_limits, &options);
        assert!(
            matches!(result, Err(DistError::Peer { rank, message }) if rank != 0 && message.contains("Tutte polynomial"))
        );
    });
}

fn assert_batches<I: Sync, O: Debug + PartialEq + Send>(
    inputs: &[I],
    expected: &[O],
    run: impl Fn(&dyn Communicator, &[I], &ScheduleOptions) -> Result<Option<Vec<O>>> + Sync,
) {
    for ranks in [1, 2, 4] {
        for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
            let options = ScheduleOptions::new(mode, NonZeroUsize::new(2).unwrap())
                .with_rayon_threshold(NonZeroUsize::new(2).unwrap());
            let outcomes = LocalCluster::run(ranks, |comm| {
                run(comm, root_jobs(comm, inputs), &options).unwrap()
            });
            assert_eq!(
                outcomes[0].as_deref(),
                Some(expected),
                "{ranks} ranks, {mode:?}"
            );
            assert!(outcomes[1..].iter().all(Option::is_none));
        }
    }
}

fn root_jobs<'a, I>(comm: &dyn Communicator, inputs: &'a [I]) -> &'a [I] {
    if comm.rank() == 0 { inputs } else { &[] }
}

fn rank_logic_limits(comm: &dyn Communicator) -> LogicLimits {
    if comm.rank() == 0 {
        LogicLimits::default()
    } else {
        LogicLimits {
            max_steps: 0,
            max_nodes: 0,
            max_depth: 0,
        }
    }
}

fn smt_formulas() -> Vec<S> {
    let variable: Vec<_> = [Symbol::new("x_λ")].into();
    let quadratic = Polynomial {
        variables: variable.clone(),
        terms: [
            (
                Monomial(Box::new([2])),
                BigRational::new(1.into(), 2.into()),
            ),
            (
                Monomial(Box::new([0])),
                BigRational::from_integer((-1).into()),
            ),
        ]
        .into_iter()
        .collect(),
    };
    let x = Polynomial {
        variables: variable,
        terms: [(Monomial(Box::new([1])), BigRational::from_integer(1.into()))]
            .into_iter()
            .collect(),
    };
    let sat = S::And(vec![
        S::Atom(quadratic, RelationOp::Eq),
        S::Atom(x.clone(), RelationOp::Gt),
        S::Prop("guard λ".into()),
    ]);
    let one = Polynomial::one();
    let unsat = S::And(vec![sat.clone(), S::gt(&x, &(&one + &one))]);
    let too_deep = (0..130).fold(S::True, |inner, _| S::Not(Box::new(inner)));
    vec![
        sat,
        unsat,
        S::Or(vec![S::False, S::True]),
        S::False,
        too_deep,
    ]
}

fn sequential_status(formula: &S, limits: SmtLimits) -> SmtStatus {
    match smt::solve(formula, limits) {
        SmtResult::Sat(_) => SmtStatus::Sat,
        SmtResult::Unsat => SmtStatus::Unsat,
        SmtResult::Unknown(SmtUnknown::FormulaSize) => {
            SmtStatus::Unknown(SmtUnknownReason::FormulaSize)
        }
        SmtResult::Unknown(SmtUnknown::TheoryChecks) => {
            SmtStatus::Unknown(SmtUnknownReason::TheoryChecks)
        }
        SmtResult::Unknown(SmtUnknown::Theory(_)) => SmtStatus::Unknown(SmtUnknownReason::Theory),
        other => panic!("unexpected SMT result: {other:?}"),
    }
}

fn presburger_formulas() -> Vec<P> {
    let x = LinearTerm::variable("ξ");
    let y = LinearTerm::new(1, [("ξ", 1), ("ζ", 1)]);
    let huge = (BigInt::from(1) << 170usize) * 7;
    let cap = LinearTerm::constant(huge);
    vec![
        P::forall("ξ", P::exists("ζ", P::eq(&y, &LinearTerm::constant(0)))),
        P::forall("ξ", P::divides(2, x.clone())),
        P::exists("ξ", P::And(vec![P::eq(&x, &cap), P::divides(7, x.clone())])),
        P::exists(
            "ξ",
            P::And(vec![P::eq(&x, &cap), P::Not(Box::new(P::divides(7, x)))]),
        ),
    ]
}

fn tutte_graphs() -> Vec<WeightedGraph> {
    let graph = |order, pairs: &[(usize, usize)]| {
        WeightedGraph::new(
            order,
            pairs
                .iter()
                .enumerate()
                .map(|(i, &(u, v))| {
                    let weight =
                        BigRational::new(BigInt::from(i) - 1, (BigInt::from(1) << 155usize) + 1);
                    (u, v, weight)
                })
                .collect(),
        )
        .unwrap()
    };
    vec![
        graph(3, &[(0, 1), (1, 2), (2, 0)]),
        graph(4, &[(0, 0), (0, 1), (1, 0), (1, 2)]),
        graph(4, &[(0, 1), (1, 2), (2, 3)]),
        graph(0, &[]),
    ]
}
