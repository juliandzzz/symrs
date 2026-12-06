//! Reachable synchronous product, SCC emptiness and concrete Büchi witnesses.
use super::{StateSet, TemporalError, shortest_path};
use std::collections::BTreeMap;

/// `prefix` excludes the cycle entry; `cycle` is nonempty and wraps from last to first.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lasso {
    pub prefix: Vec<usize>,
    pub cycle: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Product {
    states: Vec<(usize, usize)>,
    edges: Vec<Vec<usize>>,
    parent: Vec<Option<usize>>,
}
impl Product {
    pub(super) fn explore(
        initial: impl IntoIterator<Item = (usize, usize)>,
        expand: impl Fn((usize, usize)) -> Vec<(usize, usize)>,
        limit: usize,
    ) -> Result<Self, TemporalError> {
        let mut product = Self::default();
        let mut index = BTreeMap::new();
        for state in initial {
            product.intern(state, None, &mut index, limit)?;
        }
        while let Some(&state) = product.states.get(product.edges.len()) {
            let from = product.edges.len();
            let successors = expand(state)
                .into_iter()
                .map(|next| product.intern(next, Some(from), &mut index, limit))
                .collect::<Result<_, _>>()?;
            product.edges.push(successors);
        }
        Ok(product)
    }
    fn intern(
        &mut self,
        state: (usize, usize),
        parent: Option<usize>,
        index: &mut BTreeMap<(usize, usize), usize>,
        limit: usize,
    ) -> Result<usize, TemporalError> {
        if let Some(&id) = index.get(&state) {
            return Ok(id);
        }
        let id = self.states.len();
        if id == limit {
            return Err(TemporalError::ProductLimit);
        }
        index.insert(state, id);
        self.states.push(state);
        self.parent.push(parent);
        Ok(id)
    }
    pub(super) fn accepting_lasso(&self, acceptance: &[StateSet]) -> Option<Lasso> {
        for component in strongly_connected(&self.edges) {
            let start = *component.first().expect("components are nonempty");
            if component.len() == 1 && !self.edges[start].contains(&start) {
                continue;
            }
            let goals: Option<Vec<_>> = acceptance
                .iter()
                .map(|set| {
                    component
                        .iter()
                        .copied()
                        .find(|&node| set.contains(&self.states[node].1))
                })
                .collect();
            if let Some(goals) = goals {
                return Some(self.lasso(&component, start, goals));
            }
        }
        None
    }
    fn lasso(&self, component: &StateSet, start: usize, goals: Vec<usize>) -> Lasso {
        let walk = |from, to| {
            shortest_path(
                from,
                self.states.len(),
                |x| {
                    self.edges[x]
                        .iter()
                        .copied()
                        .filter(|y| component.contains(y))
                        .collect()
                },
                |x| x == to,
            )
            .expect("component is strongly connected")
        };
        let mut closed_walk = vec![start];
        for target in goals.into_iter().chain([start]) {
            closed_walk.extend(
                walk(*closed_walk.last().expect("walk is nonempty"), target)
                    .into_iter()
                    .skip(1),
            );
        }
        if closed_walk.len() == 1 {
            let next = *self.edges[start]
                .iter()
                .find(|x| component.contains(x))
                .expect("cyclic component has an internal edge");
            closed_walk.extend(walk(next, start));
        }
        closed_walk.pop();
        let mut prefix: Vec<_> =
            std::iter::successors(self.parent[start], |&node| self.parent[node])
                .map(|id| self.states[id].0)
                .collect();
        prefix.reverse();
        Lasso {
            prefix,
            cycle: closed_walk
                .into_iter()
                .map(|id| self.states[id].0)
                .collect(),
        }
    }
}

fn strongly_connected(edges: &[Vec<usize>]) -> Vec<StateSet> {
    let mut reversed = vec![Vec::new(); edges.len()];
    for (x, successors) in edges.iter().enumerate() {
        for &y in successors {
            reversed[y].push(x);
        }
    }
    let mut seen = vec![false; edges.len()];
    let mut finished = Vec::new();
    let mut dfs = Vec::new();
    for x in 0..edges.len() {
        dfs.push((x, false));
        while let Some((node, exiting)) = dfs.pop() {
            if exiting {
                finished.push(node);
            } else if !seen[node] {
                seen[node] = true;
                dfs.push((node, true));
                dfs.extend(edges[node].iter().map(|&y| (y, false)));
            }
        }
    }
    seen.fill(false);
    let mut components = Vec::new();
    for x in finished.into_iter().rev() {
        if seen[x] {
            continue;
        }
        let mut component = StateSet::new();
        let mut stack = vec![x];
        while let Some(y) = stack.pop() {
            if seen[y] {
                continue;
            }
            seen[y] = true;
            component.insert(y);
            stack.extend(reversed[y].iter().copied());
        }
        components.push(component);
    }
    components
}
#[cfg(test)]
mod tests {
    use super::super::{KripkeStructure, LtlFormula, LtlLimits, check_ltl};
    use super::*;
    use LtlFormula as F;
    #[test]
    fn until_cannot_be_postponed_forever() {
        let k = super::super::fork_model();
        let f = F::Eventually(Box::new(F::Atom("p".into())));
        assert_eq!(
            check_ltl(&k, &f, Default::default()),
            Ok(Some(Lasso {
                prefix: vec![0],
                cycle: vec![2]
            }))
        );
        let self_loop =
            KripkeStructure::from_edges(vec![Default::default()], [0].into(), [(0, 0)]).unwrap();
        assert_eq!(
            check_ltl(&self_loop, &F::Not(Box::new(f)), Default::default()),
            Ok(None)
        );
    }
    #[test]
    fn accepting_cycle_visits_each_generalized_buchi_obligation() {
        let k = KripkeStructure::from_edges(
            vec![["p".into()].into(), ["q".into()].into()],
            [0].into(),
            [(0, 1), (1, 0)],
        )
        .unwrap();
        let repeated =
            |name: &str| F::Globally(Box::new(F::Eventually(Box::new(F::Atom(name.into())))));
        let f = F::And(Box::new(repeated("p")), Box::new(repeated("q")));
        assert_eq!(check_ltl(&k, &f, Default::default()), Ok(None));
        let witness = check_ltl(&k, &F::Not(Box::new(f)), Default::default())
            .unwrap()
            .unwrap();
        assert!(witness.cycle.contains(&0) && witness.cycle.contains(&1));
        let states: Vec<_> = witness
            .prefix
            .iter()
            .chain(&witness.cycle)
            .copied()
            .chain([witness.cycle[0]])
            .collect();
        assert!(
            states
                .windows(2)
                .all(|p| k.successors[p[0]].contains(&p[1]))
        );
    }
    #[test]
    fn next_reads_the_successor_valuation() {
        let k = KripkeStructure::from_edges(
            vec![Default::default(), ["p".into()].into()],
            [0].into(),
            [(0, 1), (1, 1)],
        )
        .unwrap();
        assert_eq!(
            check_ltl(
                &k,
                &F::Next(Box::new(F::Atom("p".into()))),
                Default::default()
            ),
            Ok(None)
        );
        assert_eq!(
            check_ltl(
                &k,
                &F::Next(Box::new(F::Atom("p".into()))),
                LtlLimits::default().with_max_product_states(0)
            ),
            Err(TemporalError::ProductLimit)
        );
    }
    #[test]
    fn ltl_tableau_matches_direct_semantics_on_small_deterministic_cycles() {
        let p = Box::new(F::Atom("p".into()));
        let q = Box::new(F::Atom("q".into()));
        let until = F::Until(p.clone(), q.clone());
        let release = F::Release(p.clone(), q.clone());
        let formulas = [
            until.clone(),
            release.clone(),
            F::Next(Box::new(release)),
            F::Not(Box::new(F::Or(Box::new(until), p.clone()))),
            F::And(
                Box::new(F::Globally(Box::new(F::Eventually(p)))),
                Box::new(F::Eventually(Box::new(F::Globally(q)))),
            ),
        ];
        for n in 1..=3 {
            for word in 0..1 << (2 * n) {
                let labels = (0..n)
                    .map(|i| {
                        ["p", "q"]
                            .into_iter()
                            .enumerate()
                            .filter(|(j, _)| word & (1 << (2 * i + j)) != 0)
                            .map(|(_, a)| a.to_owned())
                            .collect()
                    })
                    .collect();
                let k = KripkeStructure::from_edges(
                    labels,
                    [0].into(),
                    (0..n).map(|i| (i, (i + 1) % n)),
                )
                .unwrap();
                for f in &formulas {
                    assert_eq!(
                        check_ltl(&k, f, Default::default()).unwrap().is_none(),
                        direct_cycle(&k, f, 0),
                        "word={word} len={n} formula={f:?}"
                    );
                }
            }
        }
    }

    fn direct_cycle(model: &KripkeStructure, f: &F, index: usize) -> bool {
        let at = |i| (index + i) % model.len();
        let eval = |f| direct_cycle(model, f, index);
        let until = |left: &F, right: &F, dual: bool| {
            (0..model.len()).any(|j| {
                direct_cycle(model, right, at(j)) != dual
                    && (0..j).all(|i| direct_cycle(model, left, at(i)) != dual)
            })
        };
        match f {
            F::Atom(a) => model.propositions(index).unwrap().contains(a),
            F::Not(a) => !eval(a),
            F::And(a, b) => eval(a) && eval(b),
            F::Or(a, b) => eval(a) || eval(b),
            F::Next(a) => direct_cycle(model, a, at(1)),
            F::Until(a, b) => until(a, b, false),
            F::Release(a, b) => !until(a, b, true),
            F::Eventually(a) => (0..model.len()).any(|i| direct_cycle(model, a, at(i))),
            F::Globally(a) => (0..model.len()).all(|i| direct_cycle(model, a, at(i))),
        }
    }
}
