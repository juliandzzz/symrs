//! Coherent Ritt chains and disjoint differential specialization trees.

use super::fibre::{self, Refinement};
use super::janet::{self, Completion, JanetEquation};
use super::polynomial::monic;
use super::reduction::{Entry, reduce, reducible};
use super::saturation::saturate;
use super::{DiffAlgebraLimits, DifferentialRing, Result, Work};
use crate::{DomainCondition, math::primitives::domain_predicates::ZERO_VALUE};
use std::collections::{BTreeSet, HashSet};
use symrs_algebra::Polynomial;

/// A differential autoreduced Ritt chain, with zero remainders for its input
/// equations and their leader overlaps. Its saturated interpretation requires its
/// initials and separants to be nonzero. On other loci use [`decompose`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicSet {
    ring: DifferentialRing,
    chain: Vec<Entry>,
    janet: Vec<JanetEquation>,
    obstructions: Vec<Polynomial>,
    unit: Option<Polynomial>,
}

impl CharacteristicSet {
    /// Completed disjoint leader cones, including intermediate prolongations.
    pub fn janet_basis(&self) -> &[JanetEquation] {
        &self.janet
    }

    /// Nonzero compatibility remainders encountered before closure.
    pub fn integrability_conditions(&self) -> &[Polynomial] {
        &self.obstructions
    }

    /// The equations in increasing rank order (or `1` for the unit chain).
    pub fn equations(&self) -> impl Iterator<Item = &Polynomial> {
        self.unit
            .iter()
            .chain(self.chain.iter().map(|entry| &entry.polynomial))
    }

    pub const fn is_unit(&self) -> bool {
        self.unit.is_some()
    }

    /// The nontrivial initial and separant inequations, up to rational scaling.
    pub fn non_degeneracy_conditions(&self) -> Vec<Polynomial> {
        let mut seen = HashSet::new();
        self.chain
            .iter()
            .flat_map(|entry| [&entry.initial, &entry.separant])
            .map(|p| monic(p.clone()))
            .filter(|p| {
                self.ring
                    .leader(p)
                    .expect("chain belongs to its differential ring")
                    .is_some()
                    && seen.insert(p.clone())
            })
            .collect()
    }

    /// Exact differential pseudo-reduction by the chain and all its prolongations.
    /// A zero remainder establishes vanishing where the chain’s initial and
    /// separant conditions hold; it does not assert unsaturated ideal membership.
    pub fn reduce(&self, polynomial: &Polynomial, limits: DiffAlgebraLimits) -> Result<Polynomial> {
        let mut work = Work::new(limits);
        self.ring.leader_entry(polynomial, Some(&work))?;
        if self.is_unit() {
            return Ok(Polynomial::zero());
        }
        self.remainder(polynomial, &mut work)
    }

    pub(super) fn remainder(&self, polynomial: &Polynomial, work: &mut Work) -> Result<Polynomial> {
        reduce(&self.ring, polynomial, &self.chain, work)
    }
}

/// A nonempty coherent autoreduced differential component with its open conditions.
/// The component denotes equations and inequations simultaneously in differential
/// field extensions of Q(x), not a claim about a fixed real or analytic domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialComponent {
    chain: CharacteristicSet,
    inequations: Vec<Polynomial>,
    conditions: BTreeSet<DomainCondition>,
    saturated: Vec<Polynomial>,
}

impl DifferentialComponent {
    pub const fn chain(&self) -> &CharacteristicSet {
        &self.chain
    }

    pub fn inequations(&self) -> &[Polynomial] {
        &self.inequations
    }

    /// Integrability equalities and nonzero guards, including Thomas split decisions.
    pub fn conditions(&self) -> &BTreeSet<DomainCondition> {
        &self.conditions
    }

    /// Algebraic lex basis after eliminating the guard inverse, jets before axes.
    pub fn saturated_basis(&self) -> &[Polynomial] {
        &self.saturated
    }

    pub fn janet_basis(&self) -> &[JanetEquation] {
        self.chain.janet_basis()
    }
}

/// Computes an autoreduced differential characteristic chain, including
/// cross-derivative compatibility conditions. This operation does not split
/// singular loci or assert that all initials and separants can be nonzero.
pub fn characteristic_set(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    limits: DiffAlgebraLimits,
) -> Result<CharacteristicSet> {
    let mut work = Work::new(limits);
    characteristic(ring, equations, &mut work)
}

/// Decomposes a system of equations `p = 0` and inequations `q ≠ 0` into
/// disjoint coherent regular systems. Singular cases are recomputed from
/// the input equations, not by specializing a pseudo-reduced chain.
/// The empty result certifies inconsistency over differential fields. A
/// resource error does not certify anything about consistency.
/// The output consists of regular differential systems (not a factorization
/// into prime ideals or a Thomas decomposition).
pub fn decompose(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    inequations: &[Polynomial],
    limits: DiffAlgebraLimits,
) -> Result<Vec<DifferentialComponent>> {
    Ok(split_system(ring, equations, inequations, limits, Mode::Regular)?.components)
}

/// Disjoint simple Janet systems. The root is node 0, and edges point to node indices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ThomasDecomposition {
    nodes: Vec<ThomasNode>,
    components: Vec<DifferentialComponent>,
}

/// A binary specialization, a surviving system, or a contradiction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ThomasNode {
    Split {
        polynomial: Polynomial,
        zero: usize,
        nonzero: usize,
    },
    Component(usize),
    Inconsistent {
        obstructions: Vec<Polynomial>,
    },
}

impl ThomasDecomposition {
    pub fn nodes(&self) -> &[ThomasNode] {
        &self.nodes
    }
    pub fn components(&self) -> &[DifferentialComponent] {
        &self.components
    }
}

/// Differential Thomas decomposition over differential field extensions of Q(x).
/// Each component has disjoint Janet cones and at most one square-free constraint
/// per leader. The explicit path guards are separate from its triangular inequations.
pub fn rifsimp(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    inequations: &[Polynomial],
    limits: DiffAlgebraLimits,
) -> Result<ThomasDecomposition> {
    split_system(ring, equations, inequations, limits, Mode::Thomas)
}

enum Mode {
    Regular,
    Thomas,
}

#[derive(Clone)]
struct Branch {
    node: usize,
    equations: Vec<Polynomial>,
    inequations: Vec<Polynomial>,
    zeros: Vec<Polynomial>,
}

fn split_system(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    inequations: &[Polynomial],
    limits: DiffAlgebraLimits,
    mode: Mode,
) -> Result<ThomasDecomposition> {
    let mut work = Work::new(limits);
    for p in equations.iter().chain(inequations) {
        ring.leader_entry(p, Some(&work))?;
    }
    let root = Branch {
        node: 0,
        equations: equations.to_vec(),
        inequations: inequations.iter().cloned().map(monic).collect(),
        zeros: Vec::new(),
    };
    let mut pending = vec![root];
    let mut tree = ThomasDecomposition {
        nodes: vec![ThomasNode::Inconsistent {
            obstructions: Vec::new(),
        }],
        components: Vec::new(),
    };
    while let Some(mut branch) = pending.pop() {
        work.step()?;
        let chain = characteristic(ring, &branch.equations, &mut work)?;
        if chain.is_unit() {
            tree.nodes[branch.node] = ThomasNode::Inconsistent {
                obstructions: chain.obstructions,
            };
            continue;
        }
        for factor in chain.non_degeneracy_conditions() {
            if !branch.inequations.contains(&factor) {
                tree.split(&mut branch, factor, &mut pending);
            }
        }
        let Some(guards) = reduce_inequations(&chain, &branch.inequations, &mut work)? else {
            continue;
        };
        let equations: Vec<_> = chain.equations().cloned().collect();
        let Some(saturated) = saturate(ring, &equations, &guards, &mut work)? else {
            continue;
        };
        let mut conditions = BTreeSet::new();
        let inequations = match mode {
            Mode::Regular => guards,
            Mode::Thomas => match fibre::refine(ring, &chain.chain, &guards, &mut work)? {
                Refinement::Split(pivot) => {
                    tree.split(&mut branch, pivot, &mut pending);
                    pending.push(branch);
                    continue;
                }
                Refinement::Equation(quotient) => {
                    branch.equations.push(quotient);
                    pending.push(branch);
                    continue;
                }
                Refinement::Simple(simple) => {
                    conditions.extend(branch.zeros.iter().map(zero_condition));
                    conditions.extend(
                        branch
                            .inequations
                            .iter()
                            .map(|p| DomainCondition::NonZero(p.to_expr())),
                    );
                    simple
                }
            },
        };
        conditions.extend(
            inequations
                .iter()
                .map(|p| DomainCondition::NonZero(p.to_expr())),
        );
        conditions.extend(chain.obstructions.iter().map(zero_condition));
        tree.nodes[branch.node] = ThomasNode::Component(tree.components.len());
        tree.components.push(DifferentialComponent {
            chain,
            inequations,
            conditions,
            saturated,
        });
    }
    Ok(tree)
}

fn zero_condition(p: &Polynomial) -> DomainCondition {
    DomainCondition::predicate(ZERO_VALUE, [p.to_expr()])
}

impl ThomasDecomposition {
    // Restart the closed case from *all* source equations. Reusing the open
    // chain here would silently drop equations cancelled against this pivot.
    fn split(&mut self, branch: &mut Branch, polynomial: Polynomial, pending: &mut Vec<Branch>) {
        let zero = self.nodes.len();
        let nonzero = zero + 1;
        self.nodes[branch.node] = ThomasNode::Split {
            polynomial: polynomial.clone(),
            zero,
            nonzero,
        };
        self.nodes.extend([
            ThomasNode::Inconsistent {
                obstructions: Vec::new(),
            },
            ThomasNode::Inconsistent {
                obstructions: Vec::new(),
            },
        ]);
        let mut closed = branch.clone();
        closed.node = zero;
        closed.equations.push(polynomial.clone());
        closed.zeros.push(polynomial.clone());
        pending.push(closed);
        branch.node = nonzero;
        branch.inequations.push(polynomial);
    }
}

fn characteristic(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    work: &mut Work,
) -> Result<CharacteristicSet> {
    let mut obstructions = Vec::new();
    let mut pool = Vec::new();
    for equation in equations {
        if !equation.is_zero() {
            let Some(entry) = Entry::new(ring, monic(equation.clone()), work)? else {
                obstructions.push(equation.clone());
                return Ok(unit_chain(ring, obstructions));
            };
            if !pool.contains(&entry) {
                pool.push(entry);
            }
        }
    }
    loop {
        work.step()?;
        pool.sort_by(|a, b| a.compare(b, ring));
        let chain = basic_set(ring, &pool, work)?;
        let remainder = match completion(ring, &pool, &chain, work)? {
            Completion::Involutive(janet) => {
                return Ok(CharacteristicSet {
                    ring: ring.clone(),
                    chain,
                    janet,
                    obstructions,
                    unit: None,
                });
            }
            Completion::Obstruction(p) => monic(p),
        };
        obstructions.push(remainder.clone());
        let Some(entry) = Entry::new(ring, remainder, work)? else {
            return Ok(unit_chain(ring, obstructions));
        };
        debug_assert!(!pool.contains(&entry));
        pool.push(entry);
    }
}

fn unit_chain(ring: &DifferentialRing, obstructions: Vec<Polynomial>) -> CharacteristicSet {
    CharacteristicSet {
        ring: ring.clone(),
        chain: Vec::new(),
        janet: Vec::new(),
        obstructions,
        unit: Some(Polynomial::one()),
    }
}

fn basic_set(ring: &DifferentialRing, pool: &[Entry], work: &mut Work) -> Result<Vec<Entry>> {
    let mut chain = Vec::new();
    for candidate in pool {
        work.step()?;
        if reducible(ring, &candidate.polynomial, &chain)?.is_none() {
            chain.push(candidate.clone());
        }
    }
    Ok(chain)
}

fn completion(
    ring: &DifferentialRing,
    pool: &[Entry],
    chain: &[Entry],
    work: &mut Work,
) -> Result<Completion> {
    for equation in pool {
        if chain.contains(equation) {
            continue;
        }
        let remainder = reduce(ring, &equation.polynomial, chain, work)?;
        if !remainder.is_zero() {
            return Ok(Completion::Obstruction(remainder));
        }
    }
    janet::complete(ring, chain, work)
}

fn reduce_inequations(
    chain: &CharacteristicSet,
    inequations: &[Polynomial],
    work: &mut Work,
) -> Result<Option<Vec<Polynomial>>> {
    let mut reduced = Vec::new();
    let mut seen = HashSet::new();
    for p in inequations {
        let p = monic(reduce(&chain.ring, p, &chain.chain, work)?);
        if p.is_zero() {
            return Ok(None);
        }
        if chain.ring.leader(&p)?.is_some() && seen.insert(p.clone()) {
            reduced.push(p);
        }
    }
    Ok(Some(reduced))
}
