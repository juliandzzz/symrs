//! Capture-free miniscoping and partial Boolean evaluation.

use super::super::algebraic::sign_at;
use super::super::formula::{Matrix, PolyConstraint, Quantifier};
use super::super::limits::{GeometryError, Work};
use super::super::polynomials::degree;
use super::Point;
use crate::{Polynomial, Symbol};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, HashMap, HashSet};

pub(super) enum Plan {
    Constant(bool),
    Atom(PolyConstraint),
    Junction {
        any: bool,
        terms: Vec<Self>,
    },
    Block {
        exists: bool,
        variables: Vec<Symbol>,
        body: Box<Self>,
    },
}

pub(super) enum Partial<'a> {
    Known(bool, Vec<&'a Polynomial>),
    Open(Vec<&'a Polynomial>),
}

impl Plan {
    /// Sink the longest independent suffix into the individual operands.
    /// A shared binder is a barrier: an inner shared existential may depend
    /// on an outer universal even when they never occur in the same atom.
    pub(super) fn compile(
        mut prefix: Vec<Quantifier>,
        matrix: Matrix,
        work: &mut Work,
    ) -> Result<Self, GeometryError> {
        work.step(1)?;
        let any = matches!(matrix, Matrix::Or(_));
        let mut plan = match matrix {
            Matrix::Constant(value) => return Ok(Self::Constant(value)),
            Matrix::Atom(atom) => Self::Atom(atom),
            Matrix::And(terms) | Matrix::Or(terms) => {
                let names: Vec<_> = terms.iter().map(Matrix::free_variables).collect();
                let mut local = vec![Vec::new(); terms.len()];
                while let Some(q) = prefix.last() {
                    work.step(names.len())?;
                    let mut owners = names
                        .iter()
                        .enumerate()
                        .filter(|(_, vars)| vars.contains(q.variable()));
                    let first = owners.next();
                    if owners.next().is_some() {
                        break;
                    }
                    if let Some((i, _)) = first {
                        local[i].push(q.clone());
                    }
                    prefix.pop();
                }
                let terms = terms
                    .into_iter()
                    .zip(local)
                    .map(|(term, mut qs)| {
                        qs.reverse();
                        Self::compile(qs, term, work)
                    })
                    .collect::<Result<_, _>>()?;
                Self::Junction { any, terms }
            }
        };
        while let Some(last) = prefix.last() {
            let exists = matches!(last, Quantifier::Exists(_));
            let mut variables = Vec::new();
            while prefix
                .last()
                .is_some_and(|q| matches!(q, Quantifier::Exists(_)) == exists)
            {
                work.step(1)?;
                variables.push(
                    prefix
                        .pop()
                        .expect("quantifier in block")
                        .variable()
                        .clone(),
                );
            }
            variables.reverse();
            plan = Self::Block {
                exists,
                variables,
                body: Box::new(plan),
            };
        }
        Ok(plan)
    }

    pub(super) fn inspect(
        &self,
        point: &Point,
        work: &mut Work,
    ) -> Result<Partial<'_>, GeometryError> {
        let mut signs = HashMap::new();
        let mut result = self.scan(&mut |p| {
            if let Some(sign) = signs.get(p) {
                return Ok(Some(*sign));
            }
            if p.variables()
                .iter()
                .any(|v| !point.iter().any(|(x, _)| x == v))
            {
                return Ok(None);
            }
            let sign = sign_at(p, point, work)?;
            signs.insert(p, sign);
            Ok(Some(sign))
        })?;
        // Local choices may overlap: (A or B) and B needs only B. Delete
        // redundant literals against the original tree, not the chosen paths.
        if let Partial::Known(_, proof) = &mut result
            && proof.len() > 1
        {
            let mut retained: HashSet<_> = proof.iter().copied().collect();
            for &p in proof.iter().rev() {
                work.step(1)?;
                retained.remove(p);
                let trial =
                    self.scan(&mut |q| Ok(signs.get(q).copied().filter(|_| retained.contains(q))))?;
                if matches!(trial, Partial::Open(_)) {
                    retained.insert(p);
                }
            }
            proof.retain(|p| retained.contains(p));
        }
        Ok(result)
    }

    fn scan<'a>(
        &'a self,
        sign: &mut impl FnMut(&'a Polynomial) -> Result<Option<Ordering>, GeometryError>,
    ) -> Result<Partial<'a>, GeometryError> {
        use Partial::{Known, Open};
        crate::check_cancelled()?;
        let Self::Junction { any, terms } = self else {
            return match self {
                Self::Constant(value) => Ok(Known(*value, vec![])),
                Self::Atom(atom) => {
                    let p = atom.polynomial();
                    Ok(match sign(p)? {
                        Some(s) => Known(atom.holds(s), vec![p]),
                        None => Open(vec![p]),
                    })
                }
                Self::Block { body, .. } => body.scan(sign),
                Self::Junction { .. } => unreachable!(),
            };
        };
        let mut best: Option<Vec<_>> = None;
        let mut needed = Vec::new();
        let mut active = Vec::new();
        for term in terms {
            match term.scan(sign)? {
                Known(value, proof) if value == *any => {
                    if best.as_ref().is_none_or(|old| cost(&proof) < cost(old)) {
                        best = Some(proof);
                    }
                }
                Known(_, proof) => needed.extend(proof),
                Open(pending) => active.extend(pending),
            }
        }
        if let Some(proof) = best {
            return Ok(Known(*any, proof));
        }
        if !active.is_empty() {
            return Ok(Open(active));
        }
        let mut seen = HashSet::new();
        needed.retain(|p| seen.insert(*p));
        Ok(Known(!any, needed))
    }
}

fn cost(reason: &[&Polynomial]) -> (usize, usize) {
    (
        reason.len(),
        reason
            .iter()
            .fold(0usize, |sum, p| sum.saturating_add(p.term_count())),
    )
}

/// Only unresolved operands vote. Prefer immediate sign tests and break
/// ties by degree and sparsity, never moving a variable across a block.
pub(super) fn choose(
    active: &[&Polynomial],
    variables: &[Symbol],
    point: &Point,
    work: &mut Work,
) -> Result<Option<Symbol>, GeometryError> {
    let assigned: BTreeSet<_> = point.iter().map(|(v, _)| v).collect();
    let mut scores = HashMap::<&Symbol, (usize, u32, usize)>::new();
    for &p in active {
        work.step(p.variables().len())?;
        let pending: Vec<_> = p
            .variables()
            .iter()
            .filter(|v| !assigned.contains(v))
            .collect();
        for &v in &pending {
            let score = scores.entry(v).or_default();
            score.0 += usize::from(pending.len() == 1);
            score.1 = score.1.max(degree(p, v));
            score.2 = score.2.saturating_add(p.term_count());
        }
    }
    Ok(variables
        .iter()
        .filter_map(|v| {
            scores
                .get(v)
                .map(|&(ready, degree, size)| ((Reverse(ready), degree, size), v))
        })
        .min_by_key(|(score, _)| *score)
        .map(|(_, v)| v.clone()))
}
