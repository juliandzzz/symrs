//! Structural incidence, maximum matching, and causal block decomposition.

use std::collections::VecDeque;
use thiserror::Error;

/// Bounds graph size before materializing edges or running graph algorithms.
#[derive(Clone, Copy, Debug)]
pub struct StructuralLimits {
    vertices: usize,
    edges: usize,
}

impl StructuralLimits {
    pub const fn new(vertices: usize, edges: usize) -> Self {
        Self { vertices, edges }
    }

    pub(super) fn check_vertices(
        self,
        equations: usize,
        variables: usize,
    ) -> Result<(), StructuralError> {
        if equations
            .checked_add(variables)
            .is_none_or(|total| total > self.vertices)
        {
            return Err(StructuralError::VertexLimit(self.vertices));
        }
        Ok(())
    }
}

impl Default for StructuralLimits {
    fn default() -> Self {
        Self::new(1_024, 65_536)
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum StructuralError {
    #[error("incidence graph exceeds {0} vertices")]
    VertexLimit(usize),
    #[error("incidence graph exceeds {0} supplied edges")]
    EdgeLimit(usize),
    #[error("incidence edge ({equation}, {variable}) is outside the graph")]
    InvalidEdge { equation: usize, variable: usize },
}

/// Equation-to-variable incidence with deterministic ascending neighbor order.
#[derive(Clone, Debug)]
pub struct IncidenceGraph {
    rows: Vec<Vec<usize>>,
    variables: usize,
}

/// One maximum matching. Indices refer to the original input graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matching {
    equation_to_variable: Vec<Option<usize>>,
    variable_to_equation: Vec<Option<usize>>,
    cardinality: usize,
}

/// A vertex in one of the two incidence partitions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncidenceVertex {
    Equation(usize),
    Variable(usize),
}

/// Coarse Dulmage–Mendelsohn classes and causal blocks of the well-determined kernel.
#[derive(Clone, Debug)]
pub struct BltDecomposition {
    under: Vec<IncidenceVertex>,
    over: Vec<IncidenceVertex>,
    blocks: Vec<BltBlock>,
}

/// A strongly connected block, including a deterministic feedback-variable tear.
#[derive(Clone, Debug)]
pub struct BltBlock {
    evaluation: Vec<(usize, usize)>,
    residual: Vec<(usize, usize)>,
}

impl IncidenceGraph {
    pub fn new(
        equations: usize,
        variables: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
        limits: StructuralLimits,
    ) -> Result<Self, StructuralError> {
        limits.check_vertices(equations, variables)?;
        let mut rows = vec![vec![]; equations];
        for (i, (equation, variable)) in edges.into_iter().enumerate() {
            if i >= limits.edges {
                return Err(StructuralError::EdgeLimit(limits.edges));
            }
            if equation >= equations || variable >= variables {
                return Err(StructuralError::InvalidEdge { equation, variable });
            }
            rows[equation].push(variable);
        }
        for row in &mut rows {
            row.sort_unstable();
            row.dedup();
        }
        Ok(Self { rows, variables })
    }

    /// Hopcroft–Karp maximum-cardinality matching.
    pub fn maximum_matching(&self) -> Matching {
        let mut matching = Matching {
            equation_to_variable: vec![None; self.rows.len()],
            variable_to_equation: vec![None; self.variables],
            cardinality: 0,
        };
        while let Some((mut levels, depth)) = self.layers(&matching) {
            let mut cursor = vec![0; self.rows.len()];
            for row in 0..self.rows.len() {
                if matching.equation_to_variable[row].is_none()
                    && self.augment(row, &mut matching, &mut levels, &mut cursor, depth)
                {
                    matching.cardinality += 1;
                }
            }
        }
        matching
    }

    /// Partitions the graph, then orders irreducible matched blocks by dependency.
    pub fn decompose(&self) -> BltDecomposition {
        let matching = self.maximum_matching();
        self.decompose_matching(&matching)
    }

    pub(super) fn overdetermined_equations(&self, matching: &Matching) -> Vec<usize> {
        let (forward, _) = self.alternating_arcs(matching);
        reachable(
            &forward,
            matching
                .equation_to_variable
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.is_none().then_some(i)),
        )
        .into_iter()
        .take(self.rows.len())
        .enumerate()
        .filter_map(|(i, reached)| reached.then_some(i))
        .collect()
    }

    pub(super) fn decompose_matching(&self, matching: &Matching) -> BltDecomposition {
        let offset = self.rows.len();
        let (forward, reverse) = self.alternating_arcs(matching);
        let over = reachable(
            &forward,
            matching
                .equation_to_variable
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.is_none().then_some(i)),
        );
        let under = reachable(
            &reverse,
            matching
                .variable_to_equation
                .iter()
                .enumerate()
                .filter_map(|(i, e)| e.is_none().then_some(offset + i)),
        );
        let well: Vec<_> = (0..offset).map(|row| !over[row] && !under[row]).collect();
        let mut causal = vec![vec![]; offset];
        for (equation, row) in self.rows.iter().enumerate().filter(|(i, _)| well[*i]) {
            for &variable in row {
                if let Some(provider) = matching.equation_for(variable)
                    && provider != equation
                    && well[provider]
                {
                    causal[provider].push(equation);
                }
            }
        }
        let components = strongly_connected(&causal, &well);
        BltDecomposition {
            under: dm_class(under, offset),
            over: dm_class(over, offset),
            blocks: components
                .into_iter()
                .rev()
                .map(|component| tear(&component, &causal, matching))
                .collect(),
        }
    }

    fn layers(&self, matching: &Matching) -> Option<(Vec<usize>, usize)> {
        let mut levels = vec![usize::MAX; self.rows.len()];
        let mut queue = VecDeque::new();
        for (row, level) in levels.iter_mut().enumerate() {
            if matching.equation_to_variable[row].is_none() {
                *level = 0;
                queue.push_back(row);
            }
        }
        let mut depth = usize::MAX;
        while let Some(row) = queue.pop_front() {
            let next_level = levels[row] + 1;
            if next_level > depth {
                break;
            }
            for &variable in &self.rows[row] {
                match matching.equation_for(variable) {
                    None => depth = next_level,
                    Some(next) if levels[next] == usize::MAX => {
                        levels[next] = next_level;
                        queue.push_back(next);
                    }
                    Some(_) => {}
                }
            }
        }
        (depth != usize::MAX).then_some((levels, depth))
    }

    fn augment(
        &self,
        root: usize,
        matching: &mut Matching,
        levels: &mut [usize],
        cursor: &mut [usize],
        depth: usize,
    ) -> bool {
        let mut path = vec![(root, None)];
        while let Some(&(row, _)) = path.last() {
            let Some(&variable) = self.rows[row].get(cursor[row]) else {
                levels[row] = usize::MAX;
                path.pop();
                continue;
            };
            cursor[row] += 1;
            match matching.equation_for(variable) {
                None if levels[row] + 1 == depth => {
                    let mut target = Some(variable);
                    for (equation, via) in path.into_iter().rev() {
                        let variable = target.expect("non-root path entries have an incoming edge");
                        matching.equation_to_variable[equation] = Some(variable);
                        matching.variable_to_equation[variable] = Some(equation);
                        target = via;
                    }
                    return true;
                }
                Some(next) if levels[next] == levels[row] + 1 && levels[next] < depth => {
                    path.push((next, Some(variable)));
                }
                _ => {}
            }
        }
        false
    }

    fn alternating_arcs(&self, matching: &Matching) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let offset = self.rows.len();
        let mut forward = vec![vec![]; offset + self.variables];
        let mut reverse = forward.clone();
        for (equation, row) in self.rows.iter().enumerate() {
            for &variable in row {
                let (from, to) = if matching.variable_for(equation) == Some(variable) {
                    (offset + variable, equation)
                } else {
                    (equation, offset + variable)
                };
                forward[from].push(to);
                reverse[to].push(from);
            }
        }
        (forward, reverse)
    }
}

impl Matching {
    pub fn variable_for(&self, equation: usize) -> Option<usize> {
        self.equation_to_variable.get(equation).copied().flatten()
    }

    pub fn equation_for(&self, variable: usize) -> Option<usize> {
        self.variable_to_equation.get(variable).copied().flatten()
    }

    pub fn cardinality(&self) -> usize {
        self.cardinality
    }
}

impl BltDecomposition {
    /// The underdetermined side has free variables.
    pub fn underdetermined(&self) -> &[IncidenceVertex] {
        &self.under
    }

    /// The overdetermined side has excess equations.
    pub fn overdetermined(&self) -> &[IncidenceVertex] {
        &self.over
    }

    pub fn blocks(&self) -> &[BltBlock] {
        &self.blocks
    }
}

impl BltBlock {
    /// Causal `(equation, variable)` assignments after supplying the tear variables.
    pub fn evaluation_order(&self) -> &[(usize, usize)] {
        &self.evaluation
    }

    /// Residual equations and their paired free tear variables `(equation, variable)`.
    pub fn tear_residuals(&self) -> &[(usize, usize)] {
        &self.residual
    }
}

fn reachable(arcs: &[Vec<usize>], seeds: impl IntoIterator<Item = usize>) -> Vec<bool> {
    let mut seen = vec![false; arcs.len()];
    let mut next: Vec<_> = seeds.into_iter().collect();
    for &seed in &next {
        seen[seed] = true;
    }
    while let Some(node) = next.pop() {
        for &neighbor in &arcs[node] {
            if !seen[neighbor] {
                seen[neighbor] = true;
                next.push(neighbor);
            }
        }
    }
    seen
}

fn dm_class(reached: Vec<bool>, offset: usize) -> Vec<IncidenceVertex> {
    reached
        .into_iter()
        .enumerate()
        .filter(|&(_, reached)| reached)
        .map(|(i, _)| {
            if i < offset {
                IncidenceVertex::Equation(i)
            } else {
                IncidenceVertex::Variable(i - offset)
            }
        })
        .collect()
}

fn strongly_connected(arcs: &[Vec<usize>], well: &[bool]) -> Vec<Vec<usize>> {
    let mut components = Vec::new();
    let mut index = vec![usize::MAX; arcs.len()];
    let mut low = vec![0; arcs.len()];
    let mut stacked = vec![false; arcs.len()];
    let mut stack = Vec::new();
    let mut clock = 0;
    for root in 0..arcs.len() {
        if !well[root] || index[root] != usize::MAX {
            continue;
        }
        let mut frames = vec![(root, 0)];
        while let Some((node, slot)) = frames.last_mut() {
            let v = *node;
            if index[v] == usize::MAX {
                index[v] = clock;
                low[v] = clock;
                clock += 1;
                stack.push(v);
                stacked[v] = true;
            }
            if let Some(&w) = arcs[v].get(*slot) {
                *slot += 1;
                if index[w] == usize::MAX {
                    frames.push((w, 0));
                } else if stacked[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] == index[v] {
                let start = stack
                    .iter()
                    .rposition(|&w| w == v)
                    .expect("active SCC root is on the stack");
                let mut component = stack.split_off(start);
                for &w in &component {
                    stacked[w] = false;
                }
                component.sort_unstable();
                components.push(component);
            }
        }
    }
    components
}

fn tear(component: &[usize], arcs: &[Vec<usize>], matching: &Matching) -> BltBlock {
    let pair = |node| {
        (
            node,
            matching
                .variable_for(node)
                .expect("well-determined equation is matched"),
        )
    };
    if let &[node] = component {
        return BltBlock {
            evaluation: vec![pair(node)],
            residual: vec![],
        };
    }
    let mut predecessors = vec![vec![]; arcs.len()];
    let mut pending = vec![false; arcs.len()];
    let mut incoming = vec![0; arcs.len()];
    let mut block = BltBlock {
        evaluation: Vec::new(),
        residual: Vec::new(),
    };
    for &node in component {
        pending[node] = true;
    }
    for &node in component {
        for &target in &arcs[node] {
            if pending[target] {
                incoming[target] += 1;
                predecessors[target].push(node);
            }
        }
    }
    let mut ready: VecDeque<_> = component
        .iter()
        .copied()
        .filter(|&node| incoming[node] == 0)
        .collect();
    while block.evaluation.len() + block.residual.len() < component.len() {
        let node = if let Some(node) = ready.pop_front() {
            block.evaluation.push(pair(node));
            node
        } else {
            let root = component
                .iter()
                .copied()
                .find(|&node| pending[node])
                .expect("block has unfinished nodes");
            let node = cycle_vertex(root, &pending, &predecessors);
            block.residual.push(pair(node));
            node
        };
        pending[node] = false;
        for &target in &arcs[node] {
            if pending[target] {
                incoming[target] -= 1;
                if incoming[target] == 0 {
                    ready.push_back(target);
                }
            }
        }
    }
    block
}

fn cycle_vertex(mut vertex: usize, pending: &[bool], predecessors: &[Vec<usize>]) -> usize {
    let mut seen = vec![false; pending.len()];
    // This is reached only when every remaining vertex has a pending predecessor.
    while !seen[vertex] {
        seen[vertex] = true;
        vertex = predecessors[vertex]
            .iter()
            .copied()
            .find(|&node| pending[node])
            .expect("nonempty predecessor set");
    }
    vertex
}
