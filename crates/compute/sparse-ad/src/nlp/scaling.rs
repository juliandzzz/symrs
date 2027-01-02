//! End-to-end numerical scaling, excluding the independent symbolic AD compile.

use std::collections::BTreeMap;
use std::time::Instant;

use symrs_core::{Expr, Symbol};

use super::{Model, NlpOptions, NlpProblem, NlpStatus, optimize};
use crate::kkt::{MultipleShooting, ShootingStage};

#[test]
fn active_bound_chain_and_quartic_shooting() {
    for n in [40, 160, 512] {
        let chain = run(chain(n));
        for (&x, &z) in chain.primal.iter().zip(&chain.inequality_multipliers) {
            assert!((x - 1.0).abs() < 1e-8 && (z - 2.0).abs() < 1e-7);
        }
        let trajectory = run(shooting(n / 2));
        assert!((trajectory.primal[0] - 1.0).abs() < 1e-10);
        for stage in trajectory.primal.windows(3).step_by(2) {
            assert!((stage[2] - stage[0] - stage[1]).abs() < 1e-10);
        }
        assert!(trajectory.primal[n].abs() < 1e-6);
    }
}

fn run(problem: NlpProblem) -> super::NlpSolution {
    let n = problem.variables().len();
    let start = Instant::now();
    let model = Model::new(&problem, &BTreeMap::new()).unwrap();
    let compile = start.elapsed();
    let initial = vec![0.0; n];
    let options = NlpOptions::default();
    let solve = || {
        let (point, eval) = model.initialize(&initial).unwrap();
        optimize(&model, point, eval, &options).unwrap()
    };
    let solution = solve();
    assert_eq!(
        solution.status,
        NlpStatus::Converged,
        "n={n} {:?}",
        solution.residuals
    );
    assert!(solution.residuals.max() <= options.tolerance);
    assert!((3..20).contains(&solution.iterations));
    eprintln!(
        "n={n} compile={compile:?} steps={} solve={:?} err={:e}",
        solution.iterations,
        median(solve),
        solution.residuals.max()
    );
    solution
}

pub(super) fn median<T>(mut solve: impl FnMut() -> T) -> std::time::Duration {
    let mut samples = std::array::from_fn::<_, 7, _>(|_| {
        let start = Instant::now();
        std::hint::black_box(solve());
        start.elapsed()
    });
    samples.sort_unstable();
    samples[3]
}

fn chain(n: usize) -> NlpProblem {
    let vars: Vec<_> = (0..n).map(|i| Symbol::new(format!("x_{i}"))).collect();
    let x: Vec<_> = vars.iter().map(|s| Expr::symbol(s.name())).collect();
    let costs = x
        .iter()
        .map(|xi| square(Expr::add([xi.clone(), (-2).into()])));
    let coupling = x.windows(2).map(|w| {
        square(Expr::add([
            w[0].clone(),
            Expr::mul([(-1).into(), w[1].clone()]),
        ]))
    });
    let objective = Expr::add(costs.chain(coupling));
    let bounds = x
        .into_iter()
        .map(|xi| Expr::add([xi, (-1).into()]))
        .collect();
    NlpProblem::new(vars, objective, vec![], bounds).unwrap()
}

fn shooting(stages: usize) -> NlpProblem {
    let mut state = Symbol::new("state_0");
    let mut shooting = MultipleShooting::new(vec![state.clone()], vec![1.into()], vec![]).unwrap();
    for k in 0..stages {
        let control = Symbol::new(format!("control_{k}"));
        let next = Symbol::new(format!("state_{}", k + 1));
        let x = Expr::symbol(state.name());
        let u = Expr::symbol(control.name());
        let cost = Expr::add([
            square(x.clone()),
            square(u.clone()),
            Expr::pow(u.clone(), 4).unwrap(),
        ]);
        let transition = Expr::add([x, u]);
        shooting
            .push_stage(ShootingStage::new(
                vec![control],
                vec![next.clone()],
                vec![transition],
                cost,
            ))
            .unwrap();
        state = next;
    }
    shooting.build(square(Expr::symbol(state.name()))).unwrap()
}

fn square(x: Expr) -> Expr {
    Expr::pow(x, 2).unwrap()
}
