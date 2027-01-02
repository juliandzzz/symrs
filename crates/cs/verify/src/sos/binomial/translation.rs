//! Remove the penultimate homogeneous layer by an exact change of origin.

use std::collections::BTreeMap;

use num_rational::BigRational as Q;
use num_traits::Zero;
use symrs::{Polynomial, Symbol};

use super::super::affine::reduce;
use super::super::basis::{Terms, degree, rational};
use super::super::{Result, check_workspace};
use crate::polynomial::Work;

/// In p(x+c), the degree d-1 part is p_{d-1} + c · grad(p_d).
/// A family of generators may determine c even when an odd-degree product
/// in the target prevents this cancellation in p itself.
pub(super) fn origin(
    target: &Terms,
    generators: &[Terms],
    n: usize,
    work: &mut Work,
) -> Result<Option<Vec<Q>>> {
    if let Some(center) = common_origin(generators, n, work)? {
        return Ok(Some(center));
    }
    common_origin(std::slice::from_ref(target), n, work)
}

fn common_origin(polys: &[Terms], n: usize, work: &mut Work) -> Result<Option<Vec<Q>>> {
    let degrees: Vec<_> = polys.iter().map(degree).collect();
    if !polys
        .iter()
        .zip(&degrees)
        .any(|(p, &d)| d >= 2 && p.keys().any(|e| e.iter().sum::<u32>() == d - 1))
    {
        return Ok(None);
    }
    let mut system = Vec::new();
    for (p, d) in polys.iter().zip(degrees) {
        if d < 2 {
            continue;
        }
        let mut rows = BTreeMap::new();
        for (powers, c) in p {
            work.charge(n)?;
            let total = powers.iter().sum::<u32>();
            if total < d - 1 {
                continue;
            }
            if total == d - 1 {
                check_workspace::<Q>(system.len() + rows.len() + 1, n + 1)?;
                let row = rows
                    .entry(powers.clone())
                    .or_insert_with(|| vec![Q::zero(); n + 1]);
                row[n] = -c;
                continue;
            }
            for (i, &e) in powers.iter().enumerate().filter(|(_, e)| **e != 0) {
                let mut key = powers.clone();
                key[i] -= 1;
                check_workspace::<Q>(system.len() + rows.len() + 1, n + 1)?;
                let row = rows.entry(key).or_insert_with(|| vec![Q::zero(); n + 1]);
                row[i] = c * rational(e);
                work.check_coefficient(&row[i])?;
            }
        }
        system.extend(rows.into_values());
    }
    Ok(reduce(&system, n, work)?.map(|solution| solution.origin))
}

pub(super) fn translate(
    mut terms: Terms,
    center: &[Q],
    size: usize,
    work: &mut Work,
) -> Result<Option<Terms>> {
    let size = size.max(terms.len());
    for (axis, shift) in center.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
        let mut result = Terms::new();
        for (mut powers, mut value) in terms {
            let n = powers[axis];
            for i in 0..=n {
                work.charge(powers.len())?;
                let entry = result.entry(powers.clone()).or_default();
                *entry += &value;
                work.check_coefficient(entry)?;
                if entry.is_zero() {
                    result.remove(&powers);
                }
                // This search needs a sparser origin, not a dense Taylor expansion.
                if result.len() > size {
                    return Ok(None);
                }
                work.check_term_count(result.len())?;
                if i < n {
                    value *= shift;
                    value *= rational(n - i);
                    value /= rational(i + 1);
                    work.check_coefficient(&value)?;
                    powers[axis] -= 1;
                }
            }
        }
        terms = result;
    }
    Ok(Some(terms))
}

pub(super) fn coordinates(
    variables: &[Symbol],
    center: &[Q],
    work: &mut Work,
) -> Result<BTreeMap<Symbol, Polynomial>> {
    let mut inverse = BTreeMap::new();
    for (v, c) in variables.iter().zip(center) {
        if !c.is_zero() {
            let x = work.monomial(std::slice::from_ref(v), &[1])?;
            let constant = work.constant(c.clone())?;
            inverse.insert(v.clone(), work.sub(&x, &constant)?);
        }
    }
    Ok(inverse)
}
