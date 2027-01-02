use symrs::math::real_geometry::calc::cover::Cover;
use symrs::math::real_geometry::formula::{PolyConstraint, RelationOp};
use symrs::{Polynomial, RealAlgebraic, Symbol};

use super::{
    Branch, CellCover, EXACT, InvalidWitness, Kernel, Point, Result, Sample, Step, encode, holds,
};
use crate::nlsat::NlsatLimits;

impl CellCover {
    /// Replay from the root without running SAT search or taking supplied
    /// projection factors on trust. Exactly one connected proof tree is required.
    pub fn verify(&self, variables: &[Symbol]) -> Result<()> {
        symrs_core::check_cancelled()?;
        let atoms = self.constraints(variables)?;
        let root = self
            .steps
            .len()
            .checked_sub(1)
            .ok_or(InvalidWitness("missing cover conclusion"))?;
        let mut used = vec![false; self.steps.len()];
        used[root] = true;
        let mut stack = vec![Frame::new(root, &self.steps[root], None)];
        let mut point = Vec::new();
        let mut kernel = Kernel::default();
        while let Some(frame) = stack.last_mut() {
            symrs_core::check_cancelled()?;
            if let Some(branch) = frame.pending.next() {
                let child = branch.premise;
                if child >= frame.index || used[child] {
                    return Err(InvalidWitness("expected a fresh earlier covering premise"));
                }
                used[child] = true;
                let axis = variables
                    .get(point.len())
                    .ok_or(InvalidWitness("cover beyond last variable"))?;
                point.push((axis.clone(), kernel.decode_sample(&branch.sample, axis)?));
                stack.push(Frame::new(child, &self.steps[child], Some(branch)));
                continue;
            }

            let frame = stack.pop().expect("active replay frame");
            let support = match &self.steps[frame.index] {
                Step::Conflict { atom } => {
                    let atom = atoms
                        .get(*atom)
                        .ok_or(InvalidWitness("unknown conflict atom"))?;
                    if holds(atom, &point)? {
                        return Err(InvalidWitness("conflict atom holds at sample"));
                    }
                    vec![atom.polynomial().clone()]
                }
                Step::Cover { projection, .. } => {
                    let axis = variables
                        .get(point.len())
                        .ok_or(InvalidWitness("cover beyond last variable"))?;
                    if frame.intervals.sample(EXACT)?.is_some() {
                        return Err(InvalidWitness("uncovered real section or sector"));
                    }
                    let lower = kernel.project(&frame.support, axis, &point)?;
                    if encode(&lower, variables)? != *projection {
                        return Err(InvalidWitness("incorrect covering projection"));
                    }
                    lower
                }
            };
            if let Some(edge) = frame.incoming {
                check_signs(&support, &edge.signs, &point)?;
                let (axis, sample) = point.pop().expect("incoming sample");
                let cell = kernel.cell(&support, &axis, &point, &sample)?;
                let parent = stack.last_mut().expect("incoming edge has parent");
                parent.intervals.ban(cell, (), EXACT)?;
                parent.support.extend(support);
            }
        }
        if used.contains(&false) {
            return Err(InvalidWitness("disconnected covering step"));
        }
        Ok(())
    }
}

struct Frame<'a> {
    index: usize,
    incoming: Option<&'a Branch>,
    pending: std::slice::Iter<'a, Branch>,
    intervals: Cover<()>,
    support: Vec<Polynomial>,
}

impl<'a> Frame<'a> {
    fn new(index: usize, step: &'a Step, incoming: Option<&'a Branch>) -> Self {
        let pending = match step {
            Step::Conflict { .. } => [].iter(),
            Step::Cover { cells, .. } => cells.iter(),
        };
        Self {
            index,
            incoming,
            pending,
            intervals: Cover::new(),
            support: Vec::new(),
        }
    }
}

fn check_signs(support: &[Polynomial], signs: &[i32], point: &Point) -> Result<()> {
    if support.len() != signs.len() {
        return Err(InvalidWitness("wrong number of covering signs"));
    }
    for (p, sign) in support.iter().zip(signs) {
        symrs_core::check_cancelled()?;
        let op = match sign {
            -1 => RelationOp::Lt,
            0 => RelationOp::Eq,
            1 => RelationOp::Gt,
            _ => return Err(InvalidWitness("unknown covering sign")),
        };
        if !holds(&PolyConstraint::new(p.clone(), op), point)? {
            return Err(InvalidWitness("incorrect covering sign"));
        }
    }
    Ok(())
}

impl Kernel {
    fn decode_sample(&mut self, sample: &Sample, axis: &Symbol) -> Result<RealAlgebraic> {
        match sample {
            Sample::Rational(q) => {
                super::super::validate_rational(&q.0)?;
                Ok(RealAlgebraic::from_rational_with_limits(
                    q.0.clone(),
                    EXACT,
                )?)
            }
            Sample::Root { polynomial, root } => {
                let p = polynomial.to_polynomial(std::slice::from_ref(axis))?;
                self.fibers
                    .roots(&p, axis, &[], NlsatLimits::unbounded())?
                    .get(*root)
                    .cloned()
                    .ok_or(InvalidWitness("missing real sample root"))
            }
        }
    }
}
