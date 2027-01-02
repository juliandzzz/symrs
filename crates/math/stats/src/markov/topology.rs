//! Fixed-support communication graphs and recurrent classes.

use std::collections::VecDeque;

/// A strongly connected component of the positive-support graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommunicatingClass {
    states: Vec<usize>,
    closed: bool,
    period: Option<usize>,
}

impl CommunicatingClass {
    /// States of the class in ascending order.
    pub fn states(&self) -> &[usize] {
        &self.states
    }

    /// A finite class is recurrent exactly when there are no edges leaving it.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// GCD of return lengths in the discrete chain or CTMC jump graph.
    /// A singleton with no cycle has no period in that graph.
    pub fn period(&self) -> Option<usize> {
        self.period
    }
}

/// Graph properties on the positive-support stratum of a Markov matrix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChainStructure {
    classes: Vec<CommunicatingClass>,
    predecessors: Vec<Vec<usize>>,
}

impl ChainStructure {
    /// Communicating classes ordered by their least state.
    pub fn classes(&self) -> &[CommunicatingClass] {
        &self.classes
    }

    /// Whether all states communicate.
    pub fn is_irreducible(&self) -> bool {
        self.classes.len() == 1
    }

    /// States in transient classes, ordered by state index.
    pub fn transient_states(&self) -> impl Iterator<Item = usize> + '_ {
        self.states_where(|class| !class.closed)
    }

    /// States in closed singleton classes, ordered by state index.
    pub fn absorbing_states(&self) -> impl Iterator<Item = usize> + '_ {
        self.states_where(|class| class.closed && class.states.len() == 1)
    }

    pub(super) fn closed_states(&self) -> impl Iterator<Item = &[usize]> + '_ {
        self.classes
            .iter()
            .filter(|class| class.closed)
            .map(|class| class.states.as_slice())
    }

    pub(super) fn unique_closed_states(&self) -> Option<&[usize]> {
        let mut closed = self.closed_states();
        let first = closed
            .next()
            .expect("a finite nonempty chain has a closed class");
        closed.next().is_none().then_some(first)
    }

    pub(super) fn is_absorbing(&self) -> bool {
        self.closed_states().all(|states| states.len() == 1)
    }

    pub(super) fn has_single_periodic_class(&self) -> bool {
        self.is_irreducible() && self.classes[0].period.is_some_and(|period| period > 1)
    }

    fn states_where(
        &self,
        include: impl Fn(&CommunicatingClass) -> bool,
    ) -> std::vec::IntoIter<usize> {
        let mut states: Vec<_> = self
            .classes
            .iter()
            .filter(|class| include(class))
            .flat_map(|class| class.states.iter().copied())
            .collect();
        states.sort_unstable();
        states.into_iter()
    }

    pub(super) fn from_edges(edges: Vec<Vec<usize>>) -> Result<Self, symrs_core::Cancelled> {
        let components =
            symrs_core::graph::DirectedGraph::new(&edges).strongly_connected_components()?;
        let membership = components.labels;
        let mut depths = vec![None; edges.len()];
        let mut classes: Vec<_> = components
            .groups
            .into_iter()
            .enumerate()
            .map(|(index, states)| {
                let closed = states
                    .iter()
                    .all(|&state| edges[state].iter().all(|&next| membership[next] == index));
                let period = period(states[0], index, &membership, &edges, &mut depths);
                CommunicatingClass {
                    states,
                    closed,
                    period,
                }
            })
            .collect();
        classes.sort_unstable_by_key(|class| class.states[0]);
        let mut predecessors = vec![Vec::new(); edges.len()];
        for (state, neighbors) in edges.iter().enumerate() {
            for &next in neighbors {
                predecessors[next].push(state);
            }
        }
        Ok(Self {
            classes,
            predecessors,
        })
    }

    pub(super) fn almost_sure_hitting(&self, target: usize) -> Vec<bool> {
        let mut certain = vec![true; self.predecessors.len()];
        let mut queue = VecDeque::new();
        for class in self.classes.iter().filter(|class| class.closed) {
            if class.states.binary_search(&target).is_err() {
                for &state in &class.states {
                    certain[state] = false;
                    queue.push_back(state);
                }
            }
        }
        while let Some(state) = queue.pop_front() {
            for &previous in &self.predecessors[state] {
                if previous != target && certain[previous] {
                    certain[previous] = false;
                    queue.push_back(previous);
                }
            }
        }
        certain
    }
}

fn period(
    root: usize,
    class: usize,
    membership: &[usize],
    edges: &[Vec<usize>],
    depths: &mut [Option<usize>],
) -> Option<usize> {
    let mut gcd = 0;
    let mut queue = VecDeque::from([(root, 0usize)]);
    depths[root] = Some(0);
    while let Some((state, depth)) = queue.pop_front() {
        for &next in &edges[state] {
            if membership[next] != class {
                continue;
            }
            let step = depth + 1;
            match depths[next] {
                Some(known) => gcd = euclidean_gcd(gcd, step.abs_diff(known)),
                None => {
                    depths[next] = Some(step);
                    queue.push_back((next, step));
                }
            }
        }
    }
    (gcd != 0).then_some(gcd)
}

fn euclidean_gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
