//! Specialization-safe univariate arithmetic over the lower variables.

use std::collections::BTreeMap;

use num_traits::{One, Signed};
use symrs_core::check_cancelled;

use super::{Conditions, Result, degree, normalize};
use crate::parametric::sparse::{join_variable, pseudo_div_rem, pseudo_remainder, split_variable};
use crate::{CompactPoly, Polynomial, Symbol};

type Sparse = BTreeMap<u32, Polynomial>;
type Fibres = Vec<(Conditions, Polynomial)>;

/// Zero denotes a free fibre. A nonzero constant would have no roots.
pub(super) fn project(
    base: Conditions,
    equations: &[Polynomial],
    guards: &[Polynomial],
    x: &Symbol,
) -> Result<Fibres> {
    let mut result = Vec::new();
    for (lower, p) in common_roots(base, equations, x)? {
        check_cancelled()?;
        if p.is_zero() {
            let bases = free_fibres(lower, guards, x)?;
            result.extend(bases.into_iter().map(|base| (base, Polynomial::zero())));
            continue;
        }
        let Ok(axis) = p.variables().binary_search(x) else {
            continue;
        };
        let mut roots = if degree(&p, x) == 1 {
            vec![(lower, p)]
        } else {
            let derivative = CompactPoly::from_polynomial(&p)
                .0
                .partial_derivative(axis)
                .to_polynomial();
            exclude(vec![(lower, p)], &derivative, x)?
        };
        for guard in guards {
            roots = exclude(roots, guard, x)?;
        }
        result.extend(roots);
    }
    Ok(result)
}

/// Combine equations using gcd(0, p) = p, including when both specialize to zero.
pub(super) fn common_roots(
    base: Conditions,
    equations: &[Polynomial],
    x: &Symbol,
) -> Result<Fibres> {
    let mut roots = vec![(base, Polynomial::zero())];
    for equation in equations {
        let mut next = Vec::new();
        for (lower, p) in roots {
            next.extend(gcd(lower, p, equation, x)?);
        }
        roots = next;
    }
    Ok(roots)
}

/// In a free fibre finitely many proper zero sets cannot exhaust the line.
/// Reject precisely those specializations making an entire guard zero.
fn free_fibres(base: Conditions, guards: &[Polynomial], x: &Symbol) -> Result<Vec<Conditions>> {
    let mut bases = vec![base];
    for guard in guards {
        let coefficients = split_variable::<u32>(guard, x)?;
        if coefficients.values().any(is_scalar) {
            continue;
        }
        let mut next = Vec::new();
        for mut lower in bases {
            for coefficient in coefficients.values().rev() {
                check_cancelled()?;
                let (zero, regular) = lower.split(coefficient);
                next.extend(regular);
                let Some(rest) = zero else { break };
                lower = rest;
            }
        }
        bases = next;
    }
    Ok(bases)
}

/// Divide by gcd(p, q) pointwise. With q = p' this is square-free reduction;
/// with square-free p and q an inequation it removes exactly the forbidden roots.
fn exclude(roots: Fibres, q: &Polynomial, x: &Symbol) -> Result<Fibres> {
    let mut kept = Vec::new();
    for (base, p) in roots {
        let n = degree(&p, x);
        for (lower, common) in gcd(base, p.clone(), q, x)? {
            let d = degree(&common, x);
            if d == n {
                continue;
            }
            let equation = if d == 0 {
                p.clone()
            } else {
                // The remainder vanishes on this base, not necessarily in Q[params].
                let division =
                    pseudo_div_rem(split_variable(&p, x)?, &split_variable(&common, x)?)?;
                let quotient = primitive(division.quotient)?;
                normalize(&join_variable(quotient, x)?)
            };
            kept.push((lower, equation));
        }
    }
    Ok(kept)
}

/// `p` is either identically zero or has a nonvanishing initial on `base`.
/// Only a remainder of strictly lower degree becomes the next divisor.
fn gcd(base: Conditions, p: Polynomial, q: &Polynomial, x: &Symbol) -> Result<Fibres> {
    check_cancelled()?;
    if p.variables().is_empty() && !p.is_zero() {
        return Ok(vec![(base, p)]);
    }
    if p.variables().iter().chain(q.variables()).all(|v| v == x) {
        let a = CompactPoly::from_polynomial(&p).0;
        let b = CompactPoly::from_polynomial(q).0;
        let common = a.gcd_zp64(&b)?.primitive_part().trim_unused_variables();
        return Ok(vec![(base, common.to_polynomial())]);
    }
    let mut result = Vec::new();
    let mut pending = vec![(base, split_variable::<u32>(&p, x)?, split_variable(q, x)?)];
    while let Some((lower, divisor, dividend)) = pending.pop() {
        check_cancelled()?;
        let remainder = if divisor.is_empty() {
            dividend
        } else {
            pseudo_remainder(dividend, &divisor, |_| Ok(()))?
        };
        for (branch, r) in stabilize(lower, remainder)? {
            if r.is_empty() {
                result.push((branch, normalize(&join_variable(divisor.clone(), x)?)));
            } else if divisor.is_empty() || r.contains_key(&0) && r.len() == 1 {
                result.push((branch, normalize(&join_variable(r, x)?)));
            } else {
                pending.push((branch, r, divisor.clone()));
            }
        }
    }
    Ok(result)
}

fn stabilize(mut base: Conditions, mut p: Sparse) -> Result<Vec<(Conditions, Sparse)>> {
    let mut fibres = Vec::new();
    while let Some((_, initial)) = p.last_key_value() {
        check_cancelled()?;
        let (zero, regular) = base.split(initial);
        let Some(lower) = zero else {
            fibres.push((regular.expect("the initial is nonzero"), primitive(p)?));
            return Ok(fibres);
        };
        if let Some(regular) = regular {
            fibres.push((regular, primitive(p.clone())?));
        }
        p.pop_last();
        base = lower;
    }
    fibres.push((base, p));
    Ok(fibres)
}

/// The leading coefficient is already regular, so its factors are units on
/// this stratum. Removing content now curbs growth in the next PRS step.
fn primitive(mut p: Sparse) -> Result<Sparse> {
    if p.len() == 1 {
        *p.values_mut().next().expect("one coefficient") = Polynomial::one();
        return Ok(p);
    }
    if p.values()
        .any(|c| is_scalar(c) && c.terms().any(|(_, v)| v.abs().is_one()))
    {
        return Ok(p);
    }
    let mut coefficients = p.values().map(|c| CompactPoly::from_polynomial(c).0);
    let Some(mut content) = coefficients.next() else {
        return Ok(p);
    };
    for coefficient in coefficients {
        content = content.gcd_zp64(&coefficient)?.trim_unused_variables();
        if content.variables().is_empty()
            && content.leading_coefficient().is_some_and(|c| c.is_one())
        {
            return Ok(p);
        }
    }
    for coefficient in p.values_mut() {
        let quotient = CompactPoly::from_polynomial(coefficient)
            .0
            .div_exact(&content)?;
        *coefficient = quotient
            .expect("integer content divides each coefficient")
            .to_polynomial();
    }
    Ok(p)
}

fn is_scalar(p: &Polynomial) -> bool {
    p.term_count() == 1 && p.terms().all(|(powers, _)| powers.iter().all(|&d| d == 0))
}
