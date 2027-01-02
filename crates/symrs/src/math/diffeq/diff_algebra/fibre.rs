//! Algebraic Thomas refinement on a coherent differential branch.

use super::polynomial::monic;
use super::reduction::{Entry, reduce};
use super::{DifferentialRing, Result, Work};
use crate::Symbol;
use symrs_algebra::Polynomial;
use symrs_algebra::parametric::sparse::{join_variable, pseudo_div_rem, split_variable};

pub(super) enum Refinement {
    Split(Polynomial),
    Equation(Polynomial),
    Simple(Vec<Polynomial>),
}

/// Eliminate inequations with principal leaders and combine those with the
/// same free leader. Every PRS pivot must survive on the entire lower fibre.
pub(super) fn refine(
    ring: &DifferentialRing,
    chain: &[Entry],
    guards: &[Polynomial],
    work: &mut Work,
) -> Result<Refinement> {
    let mut free = Vec::<Entry>::new();
    let mut pending = guards.to_vec();
    while let Some(guard) = pending.pop() {
        work.step()?;
        let Some(entry) = Entry::new(ring, guard, work)? else {
            continue;
        };
        if let Some(eq) = chain.iter().find(|e| e.leader == entry.leader) {
            match remove_common(ring, chain, guards, &eq.polynomial, &entry.polynomial, work)? {
                Fibre::Split(p) => return Ok(Refinement::Split(p)),
                Fibre::Quotient(p) => return Ok(Refinement::Equation(p)),
                Fibre::Coprime => {}
            }
        } else if let Some(i) = free.iter().position(|e| e.leader == entry.leader) {
            // A product can lose its leader modulo a reducible lower chain.
            let product = free.swap_remove(i).polynomial.mul(&entry.polynomial)?;
            pending.push(monic(reduce(ring, &product, chain, work)?));
        } else {
            free.push(entry);
        }
    }
    free.sort_by(|a, b| a.compare(b, ring));
    let mut simple = Vec::new();
    for entry in free {
        let p = entry.polynomial;
        let pivot = monic(entry.initial);
        if ring.leader(&pivot)?.is_some() && !guards.contains(&pivot) {
            return Ok(Refinement::Split(pivot));
        }
        match remove_common(ring, chain, guards, &p, &entry.separant, work)? {
            Fibre::Split(pivot) => return Ok(Refinement::Split(pivot)),
            Fibre::Quotient(q) => simple.push(monic(reduce(ring, &q, chain, work)?)),
            Fibre::Coprime => simple.push(p),
        }
    }
    Ok(Refinement::Simple(simple))
}

enum Fibre {
    Split(Polynomial),
    Quotient(Polynomial),
    Coprime,
}

fn remove_common(
    ring: &DifferentialRing,
    chain: &[Entry],
    guards: &[Polynomial],
    polynomial: &Polynomial,
    forbidden: &Polynomial,
    work: &mut Work,
) -> Result<Fibre> {
    let (index, _) = ring
        .leader_entry(polynomial, Some(work))?
        .expect("positive degree");
    let variable: &Symbol = &polynomial.variables()[index];
    let mut a = split_variable::<u32>(polynomial, variable)?;
    let mut b = split_variable::<u32>(forbidden, variable)?;
    while let Some((&degree, leading)) = b.last_key_value() {
        work.step()?;
        let pivot = monic(reduce(ring, leading, chain, work)?);
        if pivot.is_zero() {
            b.pop_last();
            continue;
        }
        if ring.leader(&pivot)?.is_some() && !guards.contains(&pivot) {
            return Ok(Fibre::Split(pivot));
        }
        if degree == 0 {
            return Ok(Fibre::Coprime);
        }
        let remainder = pseudo_div_rem(a, &b)?.remainder;
        a = b;
        b = remainder;
    }
    let quotient = pseudo_div_rem(split_variable(polynomial, variable)?, &a)?.quotient;
    Ok(Fibre::Quotient(monic(join_variable(quotient, variable)?)))
}
