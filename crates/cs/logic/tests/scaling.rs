//! End-to-end scaling fixtures for games, completion and ordered rewriting.

use std::time::Instant;

use symrs_logic::LogicLimits;
use symrs_logic::qe::{BoolExpr, QbfFormula, decide_qbf, verify_qbf_certificate};
use symrs_logic::rewriting::{
    CompletionOutcome, Confluence, ReductionOrder, Rule, Term, check_confluence, complete,
    normalize,
};

// Enable every wire before seeing the input, then copy each input bit.
// A final adversary can probe any disabled wire. Forbidding the all-ones
// response makes the all-ones input a counterexample.
fn copy_circuit(n: usize, forbid_ones: bool) -> QbfFormula {
    let enables = n / 4;
    let width = n / 2 - enables;
    let bit = |wire, i| BoolExpr::var(format!("{wire}{i}"));
    let mut clauses = Vec::new();
    for i in 0..enables {
        clauses.push(BoolExpr::or([bit("e", i), bit("p", i)]));
    }
    for i in 0..width {
        clauses.push(BoolExpr::or([!bit("x", i), bit("y", i)]));
        clauses.push(BoolExpr::or([bit("x", i), !bit("y", i)]));
    }
    if forbid_ones {
        clauses.push(BoolExpr::or((0..width).map(|i| !bit("y", i))));
    }
    let mut game = QbfFormula::Matrix(BoolExpr::and(clauses));
    for (wire, count) in [("p", enables), ("y", width), ("x", width), ("e", enables)] {
        for i in (0..count).rev() {
            let name = format!("{wire}{i}");
            game = if wire == "e" || wire == "y" {
                QbfFormula::Exists(name, Box::new(game))
            } else {
                QbfFormula::ForAll(name, Box::new(game))
            };
        }
    }
    game
}

#[test]
fn alternating_copy_circuits() {
    let limits = LogicLimits::default();
    for n in [12, 18, 24] {
        for forbid_ones in [false, true] {
            let game = copy_circuit(n, forbid_ones);
            let start = Instant::now();
            let decision = decide_qbf(&game, &limits).unwrap();
            let solve = start.elapsed();
            assert_eq!(decision.value, !forbid_ones);
            let start = Instant::now();
            assert!(verify_qbf_certificate(&game, &decision, &limits).unwrap());
            eprintln!(
                "{n} variables, {}: solve {solve:?}, replay {:?}",
                decision.value,
                start.elapsed()
            );
        }
    }
}

#[test]
fn independent_outputs_share_only_their_own_input() {
    // Every output needs two subgames, not one per joint input valuation.
    // The full 1,024-way certificate still has to fit, including replay.
    let mut game = QbfFormula::And(
        (0..10)
            .map(|i| {
                let copy = BoolExpr::var(format!("x{i}")).equivalent(BoolExpr::var("y"));
                QbfFormula::Exists("y".into(), Box::new(QbfFormula::Matrix(copy)))
            })
            .collect(),
    );
    for i in 0..10 {
        game = QbfFormula::ForAll(format!("x{i}"), Box::new(game));
    }
    let limits = LogicLimits::default().with_max_steps(720_000);
    let decision = decide_qbf(&game, &limits).unwrap();
    assert!(decision.value && verify_qbf_certificate(&game, &decision, &limits).unwrap());
}

fn app<const N: usize>(name: &str, args: [Term; N]) -> Term {
    Term::App(name.into(), args.into())
}

#[test]
fn normal_sibling_is_not_rescanned_between_rewrites() {
    let limits = LogicLimits::default().with_max_steps(100_000);
    let x = Term::Var("x".into());
    let erase = Rule::new(&app("f", [x.clone()]), &x, &limits).unwrap();
    let row = Term::App("row".into(), vec![app("a", []); 2048]);
    let mut tail = app("b", []);
    for _ in 0..64 {
        tail = app("f", [tail]);
    }
    let term = app("pair", [row.clone(), tail]);
    let expected = app("pair", [row, app("b", [])]);
    assert_eq!(normalize(&term, &[erase], &limits).unwrap(), expected);
}

#[test]
fn involutive_monoid_with_indexed_projections() {
    let limits = LogicLimits::default();
    let x = Term::Var("x".into());
    let y = Term::Var("y".into());
    let z = Term::Var("z".into());
    let e = app("e", []);
    let mul = |a, b| app("mul", [a, b]);
    let rev = |a| app("rev", [a]);
    for count in [30, 60, 120] {
        let mut equations = vec![
            (
                mul(mul(x.clone(), y.clone()), z.clone()),
                mul(x.clone(), mul(y.clone(), z.clone())),
            ),
            (mul(e.clone(), x.clone()), x.clone()),
            (mul(x.clone(), e.clone()), x.clone()),
            (rev(rev(x.clone())), x.clone()),
            (
                rev(mul(x.clone(), y.clone())),
                mul(rev(y.clone()), rev(x.clone())),
            ),
        ];
        let labels: Vec<_> = (0..count).map(|i| format!("k{i}")).collect();
        let mut precedence = vec!["rev", "mul", "e", "project"];
        for label in &labels {
            precedence.push(label);
            equations.push((app("project", [app(label, []), x.clone()]), x.clone()));
        }
        let order = ReductionOrder::lpo(&precedence, &limits).unwrap();
        let start = Instant::now();
        let CompletionOutcome::Convergent(rules) = complete(&equations, &order, &limits).unwrap()
        else {
            panic!("expected a convergent presentation");
        };
        let completion = start.elapsed();
        assert_eq!(rules.len(), count + 6);
        assert_eq!(
            check_confluence(&rules, &order, &limits).unwrap(),
            Confluence::Confluent
        );
        assert_eq!(normalize(&rev(e.clone()), &rules, &limits).unwrap(), e);
        let mut term = rev(mul(x.clone(), y.clone()));
        for i in 0..48 {
            term = app("project", [app(&labels[i % count], []), term]);
        }
        let mut expected = mul(rev(y.clone()), rev(x.clone()));
        for _ in 0..48 {
            term = app("cons", [x.clone(), term]);
            expected = app("cons", [x.clone(), expected]);
        }
        let start = Instant::now();
        assert_eq!(normalize(&term, &rules, &limits).unwrap(), expected);
        eprintln!(
            "{} rules: complete {completion:?}, normalize {:?}",
            rules.len(),
            start.elapsed()
        );
    }
}
