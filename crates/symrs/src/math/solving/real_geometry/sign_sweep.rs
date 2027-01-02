//! Exact one-dimensional sign determination, without a projection or a Cartesian
//! product of all pairs of test polynomials. Work on open projective intervals;
//! their rational split points and their isolated algebraic roots are separate.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use super::formula::{Matrix, RealFormula, RelationOp};
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{dense, support};
use super::sturm_habicht::{coefficients_vary, positive_root_count};
use crate::{Polynomial, RationalFunction};

type Result<T> = std::result::Result<T, GeometryError>;

/// `None` requests joint quantifier elimination for multiple free coordinates.
pub(in crate::math::solving) fn implies(
    domain: &RealFormula,
    tests: &[(RationalFunction, RelationOp)],
    limits: CadLimits,
) -> Result<Option<bool>> {
    let mut work = Work::new(limits);
    let mut variables = domain.free_variables();
    if variables.len() > 1 {
        return Ok(None);
    }
    for (value, _) in tests {
        crate::check_cancelled()?;
        variables.extend(support(value.numerator()));
        variables.extend(support(value.denominator()));
        if variables.len() > 1 {
            return Ok(None);
        }
    }
    domain.validate(&mut work, 0)?;
    let (prefix, matrix) = domain.prenex()?;
    work.validate_variables(variables.len().saturating_add(prefix.len()))?;
    let domain = super::qe::eliminate_prenex(prefix, matrix, &mut work)?;
    let mut indices = HashMap::new();
    let mut intern = |p: &Polynomial| {
        let next = indices.len();
        *indices.entry(p.clone()).or_insert(next)
    };
    let mut domain_len = 0;
    domain.atomic_polynomials(&mut |p| {
        domain_len = domain_len.max(intern(p) + 1);
    });
    let conditions = tests
        .iter()
        .map(|(value, op)| (intern(value.numerator()), intern(value.denominator()), *op))
        .collect();
    let claim = Claim {
        domain,
        indices,
        domain_len,
        conditions,
    };
    let Some(variable) = variables.first() else {
        let mut signs = vec![Ordering::Equal; claim.indices.len()];
        for (p, &index) in &claim.indices {
            if let Some((_, q)) = p.terms().next() {
                signs[index] = sign(q);
            }
        }
        return claim.holds(&signs).map(Some);
    };
    let mut polynomials = vec![UniPolynomial::zero(); claim.indices.len()];
    for (p, &index) in &claim.indices {
        polynomials[index] = dense(p, variable, &work)?;
    }
    claim.sweep(&polynomials, &mut work).map(Some)
}

struct Claim {
    domain: Matrix,
    indices: HashMap<Polynomial, usize>,
    domain_len: usize,
    conditions: Vec<(usize, usize, RelationOp)>,
}

impl Claim {
    fn sweep(&self, polynomials: &[UniPolynomial], work: &mut Work) -> Result<bool> {
        // A linear boundary makes a good origin: common half-line domains can be
        // certified from coefficient signs alone after translating once.
        let origin = polynomials[..self.domain_len]
            .iter()
            .find(|p| p.degree() == Some(1))
            .map_or_else(BigRational::zero, |p| -p.coefficient(0) / p.coefficient(1));
        let right = polynomials
            .iter()
            .map(|p| {
                let mut coefficients = p.coefficients().to_vec();
                if !origin.is_zero() {
                    translate(&mut coefficients, &origin, work)?;
                }
                Ok(coefficients)
            })
            .collect::<Result<Vec<_>>>()?;
        let at_origin = right
            .iter()
            .map(|p| p.first().map_or(Ordering::Equal, sign))
            .collect::<Vec<_>>();
        if !self.holds(&at_origin)? {
            return Ok(false);
        }
        let mut left = right.clone();
        for p in &mut left {
            for q in p.iter_mut().skip(1).step_by(2) {
                *q = -&*q;
            }
        }
        let mut pending = vec![left, right];
        while let Some(mut cell) = pending.pop() {
            crate::check_cancelled()?;
            let mut low: Vec<_> = cell
                .iter()
                .map(|p| {
                    p.iter()
                        .find(|q| !q.is_zero())
                        .map_or(Ordering::Equal, sign)
                })
                .collect();
            let high: Vec<_> = cell
                .iter()
                .map(|p| {
                    p.iter()
                        .rfind(|q| !q.is_zero())
                        .map_or(Ordering::Equal, sign)
                })
                .collect();
            if !self.holds(&low)? || !self.holds(&high)? {
                return Ok(false);
            }
            if !self.may_contain(&self.domain, &cell, &low) {
                continue;
            }
            if isolate(&mut cell, &mut low, work)? {
                if !self.holds(&low)? {
                    return Ok(false);
                }
                continue;
            }
            let midpoint: Vec<_> = cell.iter().map(|p| sign(&p.iter().sum())).collect();
            if !self.holds(&midpoint)? {
                return Ok(false);
            }
            let mut lower = cell.clone();
            for (a, b) in lower.iter_mut().zip(&mut cell) {
                a.reverse();
                upper_half(a, work)?;
                a.reverse();
                upper_half(b, work)?;
            }
            pending.extend([cell, lower]);
        }
        Ok(true)
    }

    // The domain is in negation normal form. Treat an unresolved atom as
    // possibly true so a single excluded conjunct can prune an entire interval.
    fn may_contain(&self, domain: &Matrix, cell: &[Vec<BigRational>], low: &[Ordering]) -> bool {
        match domain {
            Matrix::Constant(value) => *value,
            Matrix::Atom(atom) => {
                let i = self.indices[atom.polynomial()];
                atom.holds(low[i]) || coefficients_vary(&cell[i])
            }
            Matrix::And(terms) => terms.iter().all(|term| self.may_contain(term, cell, low)),
            Matrix::Or(terms) => terms.iter().any(|term| self.may_contain(term, cell, low)),
        }
    }

    fn contains(&self, signs: &[Ordering]) -> Result<bool> {
        self.domain
            .evaluate_atoms(&mut |p| Ok(signs[self.indices[p]]))
    }

    fn holds(&self, signs: &[Ordering]) -> Result<bool> {
        Ok(!self.contains(signs)?
            || self.conditions.iter().all(|&(n, d, op)| match signs[d] {
                Ordering::Equal => false,
                Ordering::Greater => op.holds(signs[n]),
                Ordering::Less => op.holds(signs[n].reverse()),
            }))
    }
}

// On a terminal interval every nonconstant sign has the same unique root.
// The signs on either side are the first and last nonzero coefficients; only
// those polynomials which share this root vanish on its singleton section.
fn isolate(
    cell: &mut [Vec<BigRational>],
    section: &mut [Ordering],
    work: &mut Work,
) -> Result<bool> {
    let mut common = None;
    for (p, at_root) in cell.iter_mut().zip(section) {
        crate::check_cancelled()?;
        if !coefficients_vary(p.iter()) {
            p.retain(|q| !q.is_zero());
            p.truncate(1);
            continue;
        }
        let q = UniPolynomial::from_coefficients(p.iter().cloned());
        match positive_root_count(&q, work)? {
            0 => {
                *p = vec![q.leading_coefficient().expect("nonzero polynomial").clone()];
                continue;
            }
            1 => *at_root = Ordering::Equal,
            _ => return Ok(false),
        }
        if let Some(first) = &common {
            if positive_root_count(&q.gcd(first), work)? == 0 {
                return Ok(false);
            }
        } else {
            common = Some(q);
        }
    }
    Ok(true)
}

fn sign(value: &BigRational) -> Ordering {
    value.cmp(&BigRational::zero())
}

// t ↦ 1+2u and its reciprocal conjugate t ↦ u/(2+u) bisect the compact
// coordinate t/(1+t). Positive denominator powers never affect a sign.
fn upper_half(coefficients: &mut [BigRational], work: &mut Work) -> Result<()> {
    translate(coefficients, &BigRational::one(), work)?;
    for (i, q) in coefficients.iter_mut().enumerate().skip(1) {
        *q *= num_bigint::BigInt::one() << i;
    }
    Ok(())
}

fn translate(p: &mut [BigRational], shift: &BigRational, work: &mut Work) -> Result<()> {
    for start in (1..p.len()).rev() {
        work.step(p.len() - start)?;
        for i in start..p.len() {
            let term = &p[i] * shift;
            p[i - 1] += term;
            let q = &p[i - 1];
            work.validate_bits(q.numer().bits().max(q.denom().bits()))?;
        }
    }
    Ok(())
}
