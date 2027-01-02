//! Exact constitution-preserving permutation groups and substitution actions.

use std::{cmp::Reverse, collections::BTreeMap};

use symrs::math::{
    Permutation,
    combinatorics::polya::{CycleIndex, PolyaLimits},
    group_theory::BsgsGroup,
};
use symrs_core::WorkGuard;

use super::{MolGraphError, MolecularGraph, Result, check_order};

/// Limits for enumerating the complete labeled-graph automorphism group.
#[derive(Clone, Copy, Debug)]
pub struct MolecularSymmetryLimits {
    max_atoms: usize,
    max_automorphisms: usize,
    max_search_steps: usize,
}

impl Default for MolecularSymmetryLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl MolecularSymmetryLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_atoms: usize::MAX,
            max_automorphisms: usize::MAX,
            max_search_steps: usize::MAX,
        }
    }

    /// Bounds graph order.
    #[must_use]
    pub const fn with_max_atoms(mut self, limit: usize) -> Self {
        self.max_atoms = limit;
        self
    }

    /// Bounds the enumerated automorphisms.
    #[must_use]
    pub const fn with_max_automorphisms(mut self, limit: usize) -> Self {
        self.max_automorphisms = limit;
        self
    }

    /// Bounds the number of candidate map extensions attempted.
    #[must_use]
    pub const fn with_max_search_steps(mut self, limit: usize) -> Self {
        self.max_search_steps = limit;
        self
    }
}

/// All automorphisms of a specific atom- and bond-labeled molecular graph.
#[derive(Debug)]
pub struct MolecularSymmetry<'a> {
    graph: &'a MolecularGraph,
    group: BsgsGroup,
    order: usize,
}

/// Computes the full automorphism group, or fails without returning a partial group.
pub fn molecular_symmetry(
    graph: &MolecularGraph,
    limits: MolecularSymmetryLimits,
) -> Result<MolecularSymmetry<'_>> {
    check_order(graph.order(), limits.max_atoms)?;
    AutomorphismSearch::new(graph, limits)?.enumerate()
}

impl MolecularSymmetry<'_> {
    /// Returns the permutation group acting on all original atom indices.
    pub fn group(&self) -> &BsgsGroup {
        &self.group
    }

    /// Cycle index for all atoms, including individually fixed atoms.
    pub fn cycle_index(&self, limits: PolyaLimits) -> Result<CycleIndex> {
        Ok(CycleIndex::from_group(&self.group, limits)?)
    }

    /// Cycle index of the setwise stabilizer of the listed substitution sites,
    /// restricted to those sites. Use its coloring or inventory operations to
    /// count substitution patterns with either unrestricted or specified stoichiometry.
    pub fn substitution_cycle_index(
        &self,
        sites: &[usize],
        limits: PolyaLimits,
    ) -> Result<CycleIndex> {
        let mut lookup = vec![None; self.graph.order()];
        for (i, &site) in sites.iter().enumerate() {
            self.graph.check_atom(site)?;
            if lookup[site].replace(i).is_some() {
                return Err(MolGraphError::DuplicateSite(site));
            }
        }
        let action = self.elements()?.into_iter().filter_map(|p| {
            sites
                .iter()
                .map(|&site| lookup[p.images()[site]])
                .collect::<Option<Vec<_>>>()
        });
        let mut generators = Vec::new();
        let mut subgroup = BsgsGroup::new(sites.len(), &generators)?;
        for images in action {
            adjoin(&mut subgroup, &mut generators, images)?;
        }
        Ok(CycleIndex::from_group(&subgroup, limits)?)
    }

    pub(super) const fn graph(&self) -> &MolecularGraph {
        self.graph
    }

    pub(super) fn elements(&self) -> Result<Vec<Permutation>> {
        Ok(self.group.elements(self.order)?)
    }
}

struct AutomorphismSearch<'a> {
    graph: &'a MolecularGraph,
    sources: Vec<usize>,
    classes: Vec<Vec<usize>>,
    color: Vec<usize>,
    images: Vec<usize>,
    used: Vec<bool>,
    group: BsgsGroup,
    generators: Vec<Permutation>,
    automorphisms: WorkGuard,
    steps: WorkGuard,
}

impl<'a> AutomorphismSearch<'a> {
    fn new(graph: &'a MolecularGraph, limits: MolecularSymmetryLimits) -> Result<Self> {
        let n = graph.order();
        let color = refined_colors(graph);
        let mut classes = vec![Vec::new(); color.iter().max().map_or(0, |max| max + 1)];
        for (v, &c) in color.iter().enumerate() {
            classes[c].push(v);
        }
        let mut sources: Vec<_> = (0..n).collect();
        sources.sort_by_key(|&v| (classes[color[v]].len(), Reverse(graph.neighbors(v).len())));
        Ok(Self {
            graph,
            sources,
            classes,
            color,
            images: vec![0; n],
            used: vec![false; n],
            group: BsgsGroup::new(n, &[])?,
            generators: Vec::new(),
            automorphisms: WorkGuard::with_limit(Some(limits.max_automorphisms)),
            steps: WorkGuard::with_limit(Some(limits.max_search_steps)),
        })
    }

    fn enumerate(mut self) -> Result<MolecularSymmetry<'a>> {
        let mut depth = 0;
        let mut next = vec![0; self.sources.len()];
        loop {
            if depth == self.sources.len() {
                self.automorphisms.tick().map_err(|error| {
                    MolGraphError::work(error, MolGraphError::AutomorphismLimit)
                })?;
                adjoin(&mut self.group, &mut self.generators, self.images.clone())?;
            } else {
                let source = self.sources[depth];
                let class = &self.classes[self.color[source]];
                if let Some(&target) = class.get(next[depth]) {
                    next[depth] += 1;
                    self.steps.tick().map_err(|error| {
                        MolGraphError::work(error, MolGraphError::SymmetrySearchLimit)
                    })?;
                    if !self.used[target] && self.compatible(source, target, depth) {
                        self.images[source] = target;
                        self.used[target] = true;
                        depth += 1;
                    }
                    continue;
                }
                next[depth] = 0;
            }
            if depth == 0 {
                return Ok(MolecularSymmetry {
                    graph: self.graph,
                    group: self.group,
                    order: self.automorphisms.used(),
                });
            }
            depth -= 1;
            self.used[self.images[self.sources[depth]]] = false;
        }
    }

    fn compatible(&self, source: usize, target: usize, depth: usize) -> bool {
        self.sources[..depth].iter().all(|&v| {
            self.graph.bond_order(source, v) == self.graph.bond_order(target, self.images[v])
        })
    }
}

fn adjoin(
    group: &mut BsgsGroup,
    generators: &mut Vec<Permutation>,
    images: Vec<usize>,
) -> Result<()> {
    let p = Permutation::new(images).expect("a graph action induces a bijection");
    if !group.contains(&p) {
        generators.push(p);
        *group = BsgsGroup::new(group.degree(), generators)?;
    }
    Ok(())
}

fn refined_colors(graph: &MolecularGraph) -> Vec<usize> {
    let mut color = intern(graph.labels());
    loop {
        let next = intern((0..graph.order()).map(|v| {
            let mut neighborhood: Vec<_> = graph
                .neighbors(v)
                .iter()
                .map(|&(w, bond)| (bond, color[w]))
                .collect();
            neighborhood.sort_unstable();
            (color[v], neighborhood)
        }));
        if next == color {
            return color;
        }
        color = next;
    }
}

fn intern<T: Ord>(keys: impl Iterator<Item = T>) -> Vec<usize> {
    let mut seen = BTreeMap::new();
    keys.map(|key| {
        let fresh = seen.len();
        *seen.entry(key).or_insert(fresh)
    })
    .collect()
}
