//! Exact constitution-preserving permutation groups and substitution actions.

use std::{cmp::Reverse, collections::BTreeMap};

use symrs::math::{
    Permutation,
    combinatorics::polya::{CycleIndex, PolyaLimits},
    group_theory::BsgsGroup,
};

use super::{MolGraphError, MolecularGraph, Result, check_order};

const MAX_ATOMS: usize = 128;
const MAX_AUTOMORPHISMS: usize = 50_000;

/// Limits for enumerating the complete labeled-graph automorphism group.
#[derive(Clone, Copy, Debug)]
pub struct MolecularSymmetryLimits {
    max_atoms: usize,
    max_automorphisms: usize,
    max_search_steps: usize,
}

impl Default for MolecularSymmetryLimits {
    fn default() -> Self {
        Self {
            max_atoms: 64,
            max_automorphisms: 10_000,
            max_search_steps: 1_000_000,
        }
    }
}

impl MolecularSymmetryLimits {
    /// Bounds graph order, with a hard ceiling of 128 atoms.
    #[must_use]
    pub const fn with_max_atoms(mut self, limit: usize) -> Self {
        self.max_atoms = limit;
        self
    }

    /// Bounds the enumerated automorphisms, with a hard ceiling of 50,000.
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
    check_order(graph.order(), limits.max_atoms.min(MAX_ATOMS))?;
    let mut search = AutomorphismSearch::new(graph, limits);
    search.visit(0)?;
    Ok(MolecularSymmetry {
        graph,
        group: search.group,
        order: search.count,
    })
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
    count: usize,
    max_automorphisms: usize,
    steps_left: usize,
    max_search_steps: usize,
}

impl<'a> AutomorphismSearch<'a> {
    fn new(graph: &'a MolecularGraph, limits: MolecularSymmetryLimits) -> Self {
        let n = graph.order();
        let color = refined_colors(graph);
        let mut classes = vec![Vec::new(); color.iter().max().map_or(0, |max| max + 1)];
        for (v, &c) in color.iter().enumerate() {
            classes[c].push(v);
        }
        let mut sources: Vec<_> = (0..n).collect();
        sources.sort_by_key(|&v| (classes[color[v]].len(), Reverse(graph.neighbors(v).len())));
        Self {
            graph,
            sources,
            classes,
            color,
            images: vec![0; n],
            used: vec![false; n],
            group: BsgsGroup::new(n, &[]).expect("empty generators have the specified degree"),
            generators: Vec::new(),
            count: 0,
            max_automorphisms: limits.max_automorphisms.min(MAX_AUTOMORPHISMS),
            steps_left: limits.max_search_steps,
            max_search_steps: limits.max_search_steps,
        }
    }

    fn visit(&mut self, depth: usize) -> Result<()> {
        if depth == self.sources.len() {
            if self.count == self.max_automorphisms {
                return Err(MolGraphError::AutomorphismLimit(self.max_automorphisms));
            }
            self.count += 1;
            return adjoin(&mut self.group, &mut self.generators, self.images.clone());
        }
        let source = self.sources[depth];
        let class = self.color[source];
        for index in 0..self.classes[class].len() {
            self.steps_left = self
                .steps_left
                .checked_sub(1)
                .ok_or(MolGraphError::SymmetrySearchLimit(self.max_search_steps))?;
            let target = self.classes[class][index];
            if self.used[target] || !self.compatible(source, target, depth) {
                continue;
            }
            self.images[source] = target;
            self.used[target] = true;
            self.visit(depth + 1)?;
            self.used[target] = false;
        }
        Ok(())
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
