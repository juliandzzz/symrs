//! Exact CTL satisfaction and path diagnostics.
use super::{KripkeStructure, Lasso, StateSet, fixed_point, shortest_path};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CtlFormula {
    Atom(String),
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    EX(Box<Self>),
    AX(Box<Self>),
    EF(Box<Self>),
    AF(Box<Self>),
    EG(Box<Self>),
    AG(Box<Self>),
    EU(Box<Self>, Box<Self>),
    AU(Box<Self>, Box<Self>),
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CtlCounterexample {
    pub initial: usize,
    /// A finite diagnostic path. For branching refutations this need not be a standalone certificate.
    pub trace: Vec<usize>,
    /// An infinite diagnostic path, when the counterexample selected a greatest-fixed-point witness.
    pub lasso: Option<Lasso>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CtlResult {
    pub satisfying: StateSet,
    pub counterexamples: Vec<CtlCounterexample>,
}

pub fn check_ctl(model: &KripkeStructure, formula: &CtlFormula) -> CtlResult {
    let mut sets = BTreeMap::new();
    let satisfying = evaluate(model, formula, &mut sets);
    let counterexamples = model
        .initial_states()
        .difference(&satisfying)
        .map(|&initial| {
            let (trace, lasso) = witness(model, formula, initial, false, &sets);
            CtlCounterexample {
                initial,
                trace,
                lasso,
            }
        })
        .collect();
    CtlResult {
        satisfying,
        counterexamples,
    }
}

fn evaluate<'a>(
    model: &KripkeStructure,
    formula: &'a CtlFormula,
    memo: &mut BTreeMap<&'a CtlFormula, StateSet>,
) -> StateSet {
    use CtlFormula as F;
    if let Some(set) = memo.get(formula) {
        return set.clone();
    }
    let mut sub = |f| evaluate(model, f, memo);
    let result = match formula {
        F::Atom(a) => model.states_with(a),
        F::Not(f) => &model.universe() - &sub(f),
        F::And(a, b) => &sub(a) & &sub(b),
        F::Or(a, b) => &sub(a) | &sub(b),
        F::EX(f) | F::AX(f) => model.pre(&sub(f), matches!(formula, F::EX(_))),
        F::EF(f) | F::AF(f) => until(
            model,
            &model.universe(),
            &sub(f),
            matches!(formula, F::EF(_)),
        ),
        F::EG(f) | F::AG(f) => {
            let valid = sub(f);
            fixed_point(model.universe(), |prev| {
                &valid & &model.pre(prev, matches!(formula, F::EG(_)))
            })
        }
        F::EU(a, b) | F::AU(a, b) => until(model, &sub(a), &sub(b), matches!(formula, F::EU(..))),
    };
    memo.insert(formula, result.clone());
    result
}
fn until(model: &KripkeStructure, a: &StateSet, b: &StateSet, exists: bool) -> StateSet {
    fixed_point(b.clone(), |prev| b | &(a & &model.pre(prev, exists)))
}
fn witness(
    model: &KripkeStructure,
    formula: &CtlFormula,
    state: usize,
    holds: bool,
    sets: &BTreeMap<&CtlFormula, StateSet>,
) -> (Vec<usize>, Option<Lasso>) {
    use CtlFormula as F;
    let has = |f: &CtlFormula| sets[f].contains(&state);
    let path = |allowed: &StateSet, goal: &StateSet| {
        let trace = shortest_path(
            state,
            model.len(),
            |x| {
                if allowed.contains(&x) {
                    model.successors[x].iter().copied().collect()
                } else {
                    Vec::new()
                }
            },
            |x| goal.contains(&x),
        );
        trace.map(|trace| (trace, None))
    };
    match formula {
        F::Not(f) => witness(model, f, state, !holds, sets),
        F::And(a, b) | F::Or(a, b) => {
            let selected = if has(a) == holds { a } else { b };
            witness(model, selected, state, holds, sets)
        }
        F::EX(f) | F::AX(f) => {
            let next = *model.successors[state]
                .iter()
                .find(|x| sets[f.as_ref()].contains(x) == holds)
                .expect("totality and next-state truth supply a diagnostic successor");
            let (mut trace, mut lasso) = witness(model, f, next, holds, sets);
            trace.insert(0, state);
            if let Some(lasso) = &mut lasso {
                lasso.prefix.insert(0, state);
            }
            (trace, lasso)
        }
        F::EF(f) | F::AF(f) if holds => {
            path(&model.universe(), &sets[f.as_ref()]).expect("eventuality witness")
        }
        F::EG(f) | F::AG(f) if !holds => {
            path(&model.universe(), &(&model.universe() - &sets[f.as_ref()]))
                .expect("invariance refutation")
        }
        F::EU(a, b) | F::AU(a, b) if holds => {
            path(&sets[a.as_ref()], &sets[b.as_ref()]).expect("until witness")
        }
        F::EG(_) | F::AG(_) => loop_witness(model, state, &sets[formula]),
        F::EF(_) | F::AF(_) => loop_witness(model, state, &(&model.universe() - &sets[formula])),
        F::EU(a, b) | F::AU(a, b) => {
            let avoids_b = &model.universe() - &sets[b.as_ref()];
            let bad = &avoids_b - &sets[a.as_ref()];
            path(&avoids_b, &bad).unwrap_or_else(|| {
                loop_witness(model, state, &(&model.universe() - &sets[formula]))
            })
        }
        F::Atom(_) => (vec![state], None),
    }
}
fn loop_witness(
    model: &KripkeStructure,
    mut state: usize,
    region: &StateSet,
) -> (Vec<usize>, Option<Lasso>) {
    let mut seen = BTreeMap::new();
    let mut walk = Vec::new();
    while !seen.contains_key(&state) {
        seen.insert(state, walk.len());
        walk.push(state);
        state = *model.successors[state]
            .intersection(region)
            .next()
            .expect("greatest fixed point has an internal successor");
    }
    let cycle = walk[seen[&state]..].to_vec();
    let prefix = walk[..seen[&state]].to_vec();
    (walk, Some(Lasso { prefix, cycle }))
}
#[cfg(test)]
mod tests {
    use super::*;
    use CtlFormula as F;
    #[test]
    fn existential_and_universal_eventuality_differ_on_a_fork() {
        let k = super::super::fork_model();
        let p = Box::new(F::Atom("p".into()));
        assert_eq!(
            check_ctl(&k, &F::EF(p.clone())).satisfying,
            StateSet::from([0, 1])
        );
        let result = check_ctl(&k, &F::AF(p));
        assert_eq!(result.satisfying, StateSet::from([1]));
        assert_eq!(
            result.counterexamples[0].lasso,
            Some(Lasso {
                prefix: vec![0],
                cycle: vec![2]
            })
        );
    }
    #[test]
    fn universal_until_fails_before_goal_even_when_goal_is_reachable() {
        let k = KripkeStructure::from_edges(
            vec![Default::default(), ["p".into()].into(), ["q".into()].into()],
            [0].into(),
            [(0, 1), (1, 2), (2, 2)],
        )
        .unwrap();
        let p = Box::new(F::Atom("p".into()));
        let q = Box::new(F::Atom("q".into()));
        assert_eq!(
            check_ctl(&k, &F::AU(p, q)).counterexamples[0].trace,
            vec![0]
        );
    }
    #[test]
    fn existential_eventuality_failure_traces_a_reachable_cycle() {
        let model = super::super::fork_model();
        let formula = F::EF(Box::new(F::Atom("absent".into())));
        let result = check_ctl(&model, &formula);
        assert!(result.satisfying.is_empty());
        assert_eq!(
            result.counterexamples[0].lasso,
            Some(Lasso {
                prefix: vec![0],
                cycle: vec![1]
            })
        );
    }
}
