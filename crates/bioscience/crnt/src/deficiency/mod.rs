//! Linkage structure, conserved quantities, and Feinberg deficiency theorems.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::decide_real_sentence;
use symrs::{Expr, Polynomial, Symbol, SymbolicMatrixLimits};

use super::error::CrntError;
use super::network::ReactionNetwork;

pub use super::stoichiometry::ConservationLaw;

/// Structural data for one connected component of the undirected complex graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinkageClass {
    complexes: Vec<usize>,
    terminal_classes: Vec<Vec<usize>>,
    strongly_connected: bool,
    deficiency: usize,
}

/// Reaction graph invariants and exact conserved linear forms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeficiencyAnalysis {
    rank: usize,
    deficiency: usize,
    linkage_classes: Vec<LinkageClass>,
    conservation_laws: Vec<ConservationLaw>,
}

/// The strongest conclusion from the implemented form of the deficiency theorems.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeficiencyTheorem {
    /// Deficiency zero and weak reversibility: exactly one positive equilibrium
    /// per positive compatibility class, complex balanced and locally asymptotically
    /// stable relative to that class.
    DeficiencyZeroComplexBalanced,
    /// Deficiency zero without weak reversibility: no positive equilibrium.
    DeficiencyZeroNoPositiveSteadyState,
    /// Deficiency-one hypotheses and weak reversibility: exactly one positive
    /// equilibrium per positive class, with no stability conclusion.
    DeficiencyOneUnique,
    /// Deficiency-one hypotheses imply uniqueness and existence in every positive
    /// class if a positive equilibrium exists anywhere for these rates.
    DeficiencyOneConditional,
    /// Neither theorem supplies a conclusion.
    Inconclusive,
}

impl ReactionNetwork {
    /// Computes the network deficiency under the standard symbolic matrix limits.
    pub fn deficiency(&self) -> Result<usize, CrntError> {
        self.deficiency_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the network deficiency with explicit symbolic matrix limits.
    pub fn deficiency_with_limits(&self, limits: SymbolicMatrixLimits) -> Result<usize, CrntError> {
        let rank = self.stoichiometric_space(limits)?.dimension();
        let linkage_count = graph::partition(self.complex_count(), self.complex_edges()).len();
        Ok(deficiency(self.complex_count(), linkage_count, rank))
    }
}

impl DeficiencyAnalysis {
    pub fn new(network: &ReactionNetwork, limits: SymbolicMatrixLimits) -> Result<Self, CrntError> {
        let space = network.stoichiometric_space(limits)?;
        let linkage_classes = graph::partition(network.complex_count(), network.complex_edges())
            .into_iter()
            .map(|component| {
                let rank = network.linkage_rank(&component.complexes, limits)?;
                Ok(LinkageClass {
                    deficiency: component.complexes.len() - 1 - rank,
                    complexes: component.complexes,
                    terminal_classes: component.terminal_classes,
                    strongly_connected: component.strongly_connected,
                })
            })
            .collect::<Result<Vec<_>, CrntError>>()?;
        let rank = space.dimension();
        Ok(Self {
            rank,
            deficiency: deficiency(network.complex_count(), linkage_classes.len(), rank),
            linkage_classes,
            conservation_laws: space
                .conservation_laws(network.species().map(|species| species.symbol())),
        })
    }

    pub fn stoichiometric_rank(&self) -> usize {
        self.rank
    }

    pub fn deficiency(&self) -> usize {
        self.deficiency
    }

    pub fn linkage_classes(&self) -> impl ExactSizeIterator<Item = &LinkageClass> + Clone {
        self.linkage_classes.iter()
    }

    /// Total number of sink strongly connected components over all linkage classes.
    pub fn terminal_class_count(&self) -> usize {
        self.linkage_classes
            .iter()
            .map(|class| class.terminal_classes().len())
            .sum()
    }

    pub fn is_weakly_reversible(&self) -> bool {
        self.linkage_classes
            .iter()
            .all(LinkageClass::is_strongly_connected)
    }

    pub fn conservation_laws(&self) -> &[ConservationLaw] {
        &self.conservation_laws
    }

    /// Decides whether a strictly positive conserved linear form exists. When
    /// it does, compatibility classes intersected with the closed nonnegative
    /// orthant are compact. Strictly positive classes need not be closed.
    pub fn has_positive_conservation_law(&self, limits: CadLimits) -> Result<bool, CrntError> {
        let weights = self.conservation_laws.iter().enumerate().fold(
            BTreeMap::new(),
            |mut weights, (i, law)| {
                for (coordinate, coefficient) in law.terms() {
                    weights
                        .entry(coordinate)
                        .or_insert_with(Vec::new)
                        .push((i, coefficient));
                }
                weights
            },
        );
        if weights.len() != self.rank + self.conservation_laws.len() {
            return Ok(false);
        }
        if weights.values().all(|terms| {
            terms
                .iter()
                .map(|(_, c)| *c)
                .sum::<BigRational>()
                .is_positive()
        }) {
            return Ok(true);
        }
        let coefficients: Vec<_> = (0..self.conservation_laws.len())
            .map(|i| Symbol::new(format!("t{i}")))
            .collect();
        let inequalities = weights
            .values()
            .map(|terms| {
                let linear_form = Expr::add(terms.iter().map(|&(i, weight)| {
                    Expr::mul([
                        Expr::symbol(coefficients[i].name()),
                        Expr::from_normalized_rational(weight.clone()),
                    ])
                }));
                Ok(RealFormula::atom(
                    Polynomial::from_expr(&linear_form)?,
                    RelationOp::Gt,
                ))
            })
            .collect::<Result<Vec<_>, CrntError>>()?;
        let sentence = coefficients
            .into_iter()
            .rev()
            .fold(RealFormula::And(inequalities), |body, variable| {
                RealFormula::Exists(variable, Box::new(body))
            });
        Ok(decide_real_sentence(&sentence, limits)?.is_true())
    }
}

impl LinkageClass {
    /// Indices into the network's ordered list of complexes.
    pub fn complex_indices(&self) -> &[usize] {
        &self.complexes
    }

    /// Each terminal strongly connected component, as ordered complex indices.
    pub fn terminal_classes(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.terminal_classes.iter().map(Vec::as_slice)
    }

    pub fn is_strongly_connected(&self) -> bool {
        self.strongly_connected
    }

    pub fn deficiency(&self) -> usize {
        self.deficiency
    }
}

/// Classifies applicability of Feinberg's deficiency-zero and deficiency-one
/// theorems for strictly positive rate constants. The latter requires each
/// linkage deficiency at most one, their sum equal to the global deficiency,
/// and exactly one terminal strong linkage class per linkage class.
pub fn classify_deficiency_theorems(analysis: &DeficiencyAnalysis) -> DeficiencyTheorem {
    let weakly_reversible = analysis.is_weakly_reversible();
    if analysis.deficiency() == 0 {
        return if weakly_reversible {
            DeficiencyTheorem::DeficiencyZeroComplexBalanced
        } else {
            DeficiencyTheorem::DeficiencyZeroNoPositiveSteadyState
        };
    }
    let linkage_classes = analysis.linkage_classes();
    if linkage_classes
        .clone()
        .all(|class| class.deficiency() <= 1 && class.terminal_classes().len() == 1)
        && linkage_classes.map(LinkageClass::deficiency).sum::<usize>() == analysis.deficiency()
    {
        return if weakly_reversible {
            DeficiencyTheorem::DeficiencyOneUnique
        } else {
            DeficiencyTheorem::DeficiencyOneConditional
        };
    }
    DeficiencyTheorem::Inconclusive
}

fn deficiency(complex_count: usize, linkage_count: usize, rank: usize) -> usize {
    complex_count - linkage_count - rank
}

/// Weak linkage classes and terminal Tarjan components of the complex graph.
pub(super) mod graph {
    pub(crate) struct Component {
        pub(crate) complexes: Vec<usize>,
        pub(crate) terminal_classes: Vec<Vec<usize>>,
        pub(crate) strongly_connected: bool,
    }

    pub(crate) fn partition(
        size: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Vec<Component> {
        let mut forward = vec![Vec::new(); size];
        let mut undirected = vec![Vec::new(); size];
        for (a, b) in edges {
            forward[a].push(b);
            undirected[a].push(b);
            undirected[b].push(a);
        }
        let (strong, count) = Tarjan::new(size).components(&forward);
        let mut terminal = vec![true; count];
        for (a, neighbors) in forward.iter().enumerate() {
            if neighbors.iter().any(|&b| strong[a] != strong[b]) {
                terminal[strong[a]] = false;
            }
        }
        weak_components(&undirected)
            .into_iter()
            .map(|complexes| describe(complexes, &strong, &terminal))
            .collect()
    }

    fn weak_components(undirected: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let mut seen = vec![false; undirected.len()];
        let mut components = Vec::new();
        for root in 0..undirected.len() {
            if seen[root] {
                continue;
            }
            let mut group = Vec::new();
            let mut stack = vec![root];
            seen[root] = true;
            while let Some(vertex) = stack.pop() {
                group.push(vertex);
                for &next in &undirected[vertex] {
                    if !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                }
            }
            group.sort_unstable();
            components.push(group);
        }
        components
    }

    fn describe(complexes: Vec<usize>, strong: &[usize], terminal: &[bool]) -> Component {
        let mut sinks = std::collections::BTreeMap::<_, Vec<_>>::new();
        for &vertex in &complexes {
            if terminal[strong[vertex]] {
                sinks.entry(strong[vertex]).or_default().push(vertex);
            }
        }
        let mut terminal_classes: Vec<_> = sinks.into_values().collect();
        terminal_classes.sort_unstable();
        let strongly_connected =
            terminal_classes.len() == 1 && terminal_classes[0].len() == complexes.len();
        Component {
            complexes,
            terminal_classes,
            strongly_connected,
        }
    }

    struct Tarjan {
        discovered: Vec<Option<usize>>,
        low: Vec<usize>,
        active: Vec<usize>,
        assigned: Vec<Option<usize>>,
        visits: usize,
        count: usize,
    }

    impl Tarjan {
        fn new(size: usize) -> Self {
            Self {
                discovered: vec![None; size],
                low: vec![0; size],
                active: Vec::new(),
                assigned: vec![None; size],
                visits: 0,
                count: 0,
            }
        }

        fn components(mut self, edges: &[Vec<usize>]) -> (Vec<usize>, usize) {
            for root in 0..edges.len() {
                if self.discovered[root].is_some() {
                    continue;
                }
                self.visit(root);
                let mut dfs = vec![(root, 0)];
                while let Some((vertex, mut arc)) = dfs.pop() {
                    if let Some(&next) = edges[vertex].get(arc) {
                        arc += 1;
                        dfs.push((vertex, arc));
                        match self.discovered[next] {
                            None => {
                                self.visit(next);
                                dfs.push((next, 0));
                            }
                            Some(index) if self.assigned[next].is_none() => {
                                self.low[vertex] = self.low[vertex].min(index);
                            }
                            Some(_) => {}
                        }
                    } else {
                        if self.discovered[vertex] == Some(self.low[vertex]) {
                            self.pop_component(vertex);
                        }
                        if let Some(&(parent, _)) = dfs.last() {
                            self.low[parent] = self.low[parent].min(self.low[vertex]);
                        }
                    }
                }
            }
            (
                self.assigned
                    .into_iter()
                    .map(|id| id.expect("Tarjan assigns every vertex"))
                    .collect(),
                self.count,
            )
        }

        fn visit(&mut self, vertex: usize) {
            self.discovered[vertex] = Some(self.visits);
            self.low[vertex] = self.visits;
            self.visits += 1;
            self.active.push(vertex);
        }

        fn pop_component(&mut self, root: usize) {
            loop {
                let vertex = self.active.pop().expect("Tarjan root is active");
                self.assigned[vertex] = Some(self.count);
                if vertex == root {
                    break;
                }
            }
            self.count += 1;
        }
    }
}
