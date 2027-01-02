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

    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX)
    }

    #[must_use]
    pub const fn with_vertices(mut self, vertices: usize) -> Self {
        self.vertices = vertices;
        self
    }

    #[must_use]
    pub const fn with_edges(mut self, edges: usize) -> Self {
        self.edges = edges;
        self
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
        let total = equations + variables;
        if std::alloc::Layout::array::<Vec<usize>>(total).is_err() {
            return Err(StructuralError::Capacity);
        }
        Ok(())
    }
}

impl Default for StructuralLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum StructuralError {
    #[error("incidence graph exceeds addressable storage")]
    Capacity,
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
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
        symrs::check_cancelled()?;
        let mut rows = vec![vec![]; equations];
        for (i, (equation, variable)) in edges.into_iter().enumerate() {
            symrs::check_cancelled()?;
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
        let Ok(matching) = self.match_with(|| Ok::<_, std::convert::Infallible>(()));
        matching
    }

    pub(super) fn try_matching(&self) -> Result<Matching, symrs::Cancelled> {
        self.match_with(symrs::check_cancelled)
    }

    fn match_with<E>(&self, poll: impl Fn() -> Result<(), E>) -> Result<Matching, E> {
        poll()?;
        let mut matching = Matching {
            equation_to_variable: vec![None; self.rows.len()],
            variable_to_equation: vec![None; self.variables],
            cardinality: 0,
        };
        while let Some((mut levels, depth)) = self.layers(&matching) {
            let mut cursor = vec![0; self.rows.len()];
            for row in 0..self.rows.len() {
                poll()?;
                if matching.equation_to_variable[row].is_none()
                    && self.augment(row, &mut matching, &mut levels, &mut cursor, depth)
                {
                    matching.cardinality += 1;
                }
            }
        }
        Ok(matching)
    }

    /// Partitions the graph, then orders irreducible matched blocks by dependency.
    pub fn decompose(&self) -> BltDecomposition {
        let matching = self.maximum_matching();
        let Ok(parts) = self.partition(
            &matching,
            |_| false,
            || Ok::<_, std::convert::Infallible>(()),
        );
        parts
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

    /// A matched equation nonlinear in its own pivot cannot be a scalar assignment,
    /// even if it is the only member of its strongly connected component.
    pub(super) fn partition<E>(
        &self,
        matching: &Matching,
        implicit: impl Fn(usize) -> bool,
        poll: impl Fn() -> Result<(), E>,
    ) -> Result<BltDecomposition, E> {
        poll()?;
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
            poll()?;
            for &variable in row {
                if let Some(provider) = matching.equation_for(variable)
                    && provider != equation
                    && well[provider]
                {
                    causal[provider].push(equation);
                }
            }
        }
        let components = symrs::graph::DirectedGraph::new(&causal).components_uninterruptible();
        let mut blocks = Vec::new();
        let mut status = vec![Availability::Supplied; offset];
        for group in components
            .groups
            .into_iter()
            .rev()
            .filter(|group| well[group[0]])
        {
            poll()?;
            blocks.push(tear(
                &group,
                &self.rows,
                matching,
                &implicit,
                &mut status,
                &poll,
            )?);
        }
        Ok(BltDecomposition {
            under: dm_class(under, offset),
            over: dm_class(over, offset),
            blocks,
        })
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Availability {
    Supplied,
    Needed,
    Visiting,
}

fn tear<E>(
    component: &[usize],
    rows: &[Vec<usize>],
    matching: &Matching,
    implicit: impl Fn(usize) -> bool,
    status: &mut [Availability],
    poll: impl Fn() -> Result<(), E>,
) -> Result<BltBlock, E> {
    use Availability::{Needed, Supplied, Visiting};
    let pair = |i| {
        (
            i,
            matching
                .variable_for(i)
                .expect("well-determined equation is matched"),
        )
    };
    let mut block = BltBlock {
        evaluation: Vec::new(),
        residual: Vec::new(),
    };
    for &i in component {
        if implicit(i) {
            block.residual.push(pair(i));
        } else {
            status[i] = Needed;
        }
    }
    // Walk dependencies in postorder. A back edge identifies a genuine
    // feedback variable; tearing a merely blocked consumer would unnecessarily
    // enlarge the nonlinear solve. Each dependency is visited at most once.
    let mut stack = Vec::new();
    for &root in component {
        if status[root] != Needed {
            continue;
        }
        status[root] = Visiting;
        stack.push((root, rows[root].iter()));
        while let Some((i, dependencies)) = stack.last_mut() {
            poll()?;
            if status[*i] == Supplied {
                stack.pop();
                continue;
            }
            let Some(&j) = dependencies.next() else {
                block.evaluation.push(pair(*i));
                status[*i] = Supplied;
                stack.pop();
                continue;
            };
            let Some(next) = matching.equation_for(j).filter(|next| next != i) else {
                continue;
            };
            match status[next] {
                Supplied => {}
                Visiting => {
                    block.residual.push(pair(next));
                    status[next] = Supplied;
                }
                Needed => {
                    status[next] = Visiting;
                    stack.push((next, rows[next].iter()));
                }
            }
        }
    }
    Ok(block)
}
