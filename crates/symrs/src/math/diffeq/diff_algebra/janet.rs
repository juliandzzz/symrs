//! Janet division in the symmetric monoid of partial derivatives.

use symrs_algebra::Polynomial;

use super::polynomial::monic;
use super::reduction::{Entry, reduce};
use super::{DifferentialRing, Jet, Result, Work};

/// A Janet equation and its cone of admissible derivatives.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JanetEquation(pub(super) Entry);

impl JanetEquation {
    pub const fn polynomial(&self) -> &Polynomial {
        &self.0.polynomial
    }
    pub const fn leader(&self) -> &Jet {
        &self.0.leader
    }

    /// Mask in the original order of independent variables.
    pub fn multiplicative(&self) -> &[bool] {
        &self.0.multiplicative
    }

    pub fn non_multiplicative(&self) -> impl Iterator<Item = usize> + '_ {
        blocked(&self.0)
    }

    /// Return the multiplicative differentiation orders realizing `target`,
    /// or `None` outside this cone. Both jets must refer to the same ring.
    pub fn admissible_shift(&self, target: &Jet) -> Option<Vec<usize>> {
        self.0.divides(target)
    }
}

pub(super) enum Completion {
    Involutive(Vec<JanetEquation>),
    Obstruction(Polynomial),
}

/// Complete the leader cones first: missing prolongations are equations, not
/// compatibility conditions. Only overlaps of *covered* cones can lower rank.
pub(super) fn complete(
    ring: &DifferentialRing,
    chain: &[Entry],
    work: &mut Work,
) -> Result<Completion> {
    let mut basis = chain.to_vec();
    loop {
        mark_axes(&mut basis, work)?;
        let mut missing: Option<(Jet, &Entry, usize)> = None;
        for entry in &basis {
            for axis in blocked(entry) {
                work.step()?;
                let target = entry.leader.successor(axis)?;
                if basis.iter().any(|e| e.divides(&target).is_some())
                    || missing
                        .as_ref()
                        .is_some_and(|(best, _, _)| !ring.compare(&target, best).is_lt())
                {
                    continue;
                }
                missing = Some((target, entry, axis));
            }
        }
        let Some((_, entry, axis)) = missing else {
            break;
        };
        let prolongation = derivative(ring, entry, axis, work)?;
        basis.push(Entry::new(ring, prolongation, work)?.expect("derivative has a jet leader"));
    }
    basis.sort_by(|a, b| a.compare(b, ring));
    // Reduce tails in rank order, keeping the leader (and hence all masks) fixed.
    for i in 0..basis.len() {
        let remainder = reduce(ring, &basis[i].polynomial, &basis[..i], work)?;
        // A pseudo-multiplier can vanish identically on a singular locus. Keep
        // its original prolongation until the separant split; zero is not a unit.
        if !remainder.is_zero() && remainder != basis[i].polynomial {
            let Some(mut updated) = Entry::new(ring, monic(remainder.clone()), work)? else {
                return Ok(Completion::Obstruction(remainder));
            };
            if updated.leader != basis[i].leader {
                return Ok(Completion::Obstruction(remainder));
            }
            updated.multiplicative = std::mem::take(&mut basis[i].multiplicative);
            basis[i] = updated;
        }
    }
    for entry in &basis {
        for axis in blocked(entry) {
            let prolongation = derivative(ring, entry, axis, work)?;
            let remainder = reduce(ring, &prolongation, &basis, work)?;
            if !remainder.is_zero() {
                return Ok(Completion::Obstruction(remainder));
            }
        }
    }
    Ok(Completion::Involutive(
        basis.into_iter().map(JanetEquation).collect(),
    ))
}

fn blocked(entry: &Entry) -> impl Iterator<Item = usize> + '_ {
    entry
        .multiplicative
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| (!m).then_some(i))
}

fn derivative(
    ring: &DifferentialRing,
    equation: &Entry,
    axis: usize,
    work: &mut Work,
) -> Result<Polynomial> {
    work.step()?;
    let derivative = ring.derivative_axis(&equation.polynomial, axis)?;
    ring.leader_entry(&derivative, Some(work))?;
    Ok(derivative)
}

// Two monomials compete only on the first axis where their prefixes differ.
fn mark_axes(basis: &mut [Entry], work: &mut Work) -> Result<()> {
    for entry in basis.iter_mut() {
        entry.multiplicative = vec![true; entry.leader.orders().len()];
    }
    for i in 0..basis.len() {
        work.step()?;
        let (left, right) = basis.split_at_mut(i + 1);
        let a = &mut left[i];
        for b in right {
            if a.leader.field() != b.leader.field() {
                continue;
            }
            let orders = a.leader.orders().iter().zip(b.leader.orders());
            if let Some((axis, (x, y))) = orders.enumerate().find(|(_, (x, y))| x != y) {
                if x < y {
                    a.multiplicative[axis] = false;
                } else {
                    b.multiplicative[axis] = false;
                }
            }
        }
    }
    Ok(())
}
