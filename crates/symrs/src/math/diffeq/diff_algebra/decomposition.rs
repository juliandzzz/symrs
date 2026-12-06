use std::collections::{BTreeMap, BTreeSet, HashSet};

use symrs_algebra::{GroebnerBasis, Monomial, Polynomial};

use crate::Symbol;

use super::polynomial::{compact, monic, monomial};
use super::reduction::{Entry, reduce, reducible};
use super::{DiffAlgebraLimits, DifferentialRing, Result, Work};

/// A differential autoreduced Ritt chain, with zero remainders for its input
/// equations and their leader overlaps. Its saturated interpretation requires its
/// initials and separants to be nonzero. On other loci use [`decompose`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicSet {
    ring: DifferentialRing,
    chain: Vec<Entry>,
    unit: Option<Polynomial>,
}

impl CharacteristicSet {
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
        reduce(&self.ring, polynomial, &self.chain, &mut work)
    }
}

/// A nonempty coherent autoreduced differential component with its open conditions.
/// The component denotes equations and inequations simultaneously in differential
/// field extensions of Q(x), not a claim about a fixed real or analytic domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialComponent {
    chain: CharacteristicSet,
    inequations: Vec<Polynomial>,
}

impl DifferentialComponent {
    pub const fn chain(&self) -> &CharacteristicSet {
        &self.chain
    }

    pub fn inequations(&self) -> &[Polynomial] {
        &self.inequations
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
    let mut work = Work::new(limits);
    let inequations: Vec<_> = inequations.iter().map(|p| monic(p.clone())).collect();
    for p in &inequations {
        ring.leader_entry(p, Some(&work))?;
    }
    let mut components = Vec::new();
    let mut pending = vec![(equations.to_vec(), inequations)];
    while let Some((equations, mut inequations)) = pending.pop() {
        work.step()?;
        let chain = characteristic(ring, &equations, &mut work)?;
        if chain.is_unit() {
            continue;
        }
        for factor in chain.non_degeneracy_conditions() {
            if !inequations.contains(&factor) {
                let mut singular = equations.clone();
                singular.push(factor.clone());
                pending.push((singular, inequations.clone()));
                inequations.push(factor);
            }
        }
        if let Some(inequations) = reduce_inequations(&chain, &inequations, &mut work)?
            && algebraically_consistent(&chain, &inequations, &work)?
        {
            components.push(DifferentialComponent { chain, inequations });
        }
    }
    Ok(components)
}

fn characteristic(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    work: &mut Work,
) -> Result<CharacteristicSet> {
    let mut pool = Vec::new();
    for equation in equations {
        if !equation.is_zero() {
            let Some(entry) = Entry::new(ring, monic(equation.clone()), work)? else {
                return Ok(unit_chain(ring));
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
        let Some(remainder) = first_obstruction(ring, &pool, &chain, work)? else {
            return Ok(CharacteristicSet {
                ring: ring.clone(),
                chain,
                unit: None,
            });
        };
        let Some(entry) = Entry::new(ring, monic(remainder), work)? else {
            return Ok(unit_chain(ring));
        };
        debug_assert!(!pool.contains(&entry));
        pool.push(entry);
    }
}

fn unit_chain(ring: &DifferentialRing) -> CharacteristicSet {
    CharacteristicSet {
        ring: ring.clone(),
        chain: Vec::new(),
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

fn first_obstruction(
    ring: &DifferentialRing,
    pool: &[Entry],
    chain: &[Entry],
    work: &mut Work,
) -> Result<Option<Polynomial>> {
    for equation in pool {
        let remainder = reduce(ring, &equation.polynomial, chain, work)?;
        if !remainder.is_zero() {
            return Ok(Some(remainder));
        }
    }
    for (index, left) in chain.iter().enumerate() {
        for right in &chain[index + 1..] {
            if left.leader.field() != right.leader.field() {
                continue;
            }
            work.step()?;
            let (lshift, rshift): (Vec<_>, Vec<_>) = left
                .leader
                .orders()
                .iter()
                .zip(right.leader.orders())
                .map(|(&l, &r)| (r.saturating_sub(l), l.saturating_sub(r)))
                .unzip();
            let lderiv = ring.prolong(&left.polynomial, &lshift, work)?;
            let rderiv = ring.prolong(&right.polynomial, &rshift, work)?;
            let delta = right.separant.mul(&lderiv)? - left.separant.mul(&rderiv)?;
            let remainder = reduce(ring, &delta, chain, work)?;
            if !remainder.is_zero() {
                return Ok(Some(remainder));
            }
        }
    }
    Ok(None)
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

// Rosenfeld's lemma reduces consistency to the finite algebraic problem once
// the chain is coherent and the inequations are reduced. Eliminate the inverse
// and all jets before the axes to test properness after extending Q[x] to Q(x).
fn algebraically_consistent(
    chain: &CharacteristicSet,
    inequations: &[Polynomial],
    work: &Work,
) -> Result<bool> {
    if chain.chain.is_empty() {
        return Ok(true);
    }
    let symbols: BTreeSet<_> = chain
        .equations()
        .chain(inequations)
        .flat_map(Polynomial::variables)
        .cloned()
        .collect();
    let mut ranked_symbols = symbols
        .into_iter()
        .map(|symbol| Ok((chain.ring.jet(&symbol)?.is_none(), symbol)))
        .collect::<Result<Vec<_>>>()?;
    ranked_symbols.sort_by_key(|(independent, _)| *independent);
    let name = |index| Symbol::new(format!("__diff_algebra_lex_{index:016x}"));
    let last_jet = ranked_symbols
        .iter()
        .take_while(|(independent, _)| !independent)
        .count();
    let names: BTreeMap<_, _> = ranked_symbols
        .into_iter()
        .map(|(_, symbol)| symbol)
        .zip((1..).map(name))
        .collect();
    let mut equations: Vec<_> = chain.equations().map(|p| rename(p, &names)).collect();
    if !inequations.is_empty() {
        let mut guard = monomial(&name(0), 1);
        for neq in inequations {
            guard = guard.mul(&rename(neq, &names))?;
        }
        equations.push(guard - Polynomial::one());
    }
    let basis = GroebnerBasis::compute_with_limits(equations, work.limits.groebner)?;
    let cutoff = name(last_jet);
    Ok(basis
        .find_map_polynomial(|p| {
            let in_base = p
                .variables()
                .iter()
                .enumerate()
                .all(|(i, v)| v > &cutoff || super::polynomial::degree(p, i) == 0);
            in_base.then_some(())
        })
        .is_none())
}

fn rename(polynomial: &Polynomial, names: &BTreeMap<Symbol, Symbol>) -> Polynomial {
    let mut variables: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|s| names[s].clone())
        .enumerate()
        .collect();
    variables.sort_by(|(_, a), (_, b)| a.cmp(b));
    let terms = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            (
                Monomial(variables.iter().map(|(index, _)| powers[*index]).collect()),
                coefficient.clone(),
            )
        })
        .collect();
    compact(Polynomial {
        variables: variables.into_iter().map(|(_, s)| s).collect(),
        terms,
    })
}
