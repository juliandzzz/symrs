//! Diagonally dominant weighted Gram cones on sparse term graphs.
//! A diagonal gives m²; an edge gives (m ± n)². Nonnegative ray weights
//! therefore only need exact linear feasibility, even on a singular face.

mod translation;

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};
use symrs::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};

use super::basis::{
    Terms, add_powers, degree, monomial_count, subtract_powers, supported_diagonals, terms_in,
};
use super::gram::Problem;
use super::sparsity::{Multiplier, SosSparsity};
use super::{Result, SosCertificate, SosError, SosOptions, check_workspace};
use crate::polynomial::Work;

/// Use the same Newton basis as the general solver, but only generate rays
/// on the induced graph of visible diagonals. Missing entries may need the SDP.
pub(super) fn on_newton(
    variables: &[Symbol],
    target: &Terms,
    multiplier: &Multiplier,
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<Vec<SosCertificate>>> {
    if target
        .iter()
        .all(|(p, c)| c.is_positive() && p.iter().all(|e| e.is_multiple_of(2)))
    {
        // The diagonal is already a Gram matrix in the requested block pattern.
        if super::gram_columns(multiplier.basis.len())? > options.max_columns {
            options.scalar_blocks(target, multiplier, work)?;
        }
        let mut rows = Vec::with_capacity(target.len());
        for (powers, c) in target {
            let base: Vec<_> = powers.iter().map(|e| e / 2).collect();
            rows.push((c.clone(), work.monomial(variables, &base)?));
        }
        return Ok(Some(vec![SosCertificate::from_weighted_squares(
            multiplier.basis.len(),
            rows,
        )?]));
    }
    let support = target.keys().cloned().collect();
    solve(
        variables,
        target,
        &support,
        std::slice::from_ref(multiplier),
        options,
        work,
    )
}

/// Search the supported diagonal cage in a sparse coordinate frame. On an
/// LP miss, allow arbitrary PSD matrices within its chordal cliques before
/// returning to the unrestricted problem in the original coordinates.
pub(super) fn search(
    variables: &[Symbol],
    polynomial: &Polynomial,
    guards: &[Polynomial],
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<Vec<SosCertificate>>> {
    let mut target = terms_in(polynomial, variables);
    let size = target.len();
    let mut factors: Vec<_> = guards.iter().map(|g| terms_in(g, variables)).collect();
    let n = variables.len();
    let center = translation::origin(&target, &factors, n, work)?;
    let mut coordinates = BTreeMap::new();
    if let Some(center) = center {
        let Some(shifted) = translation::translate(target, &center, size, work)? else {
            return Ok(None);
        };
        target = shifted;
        for g in &mut factors {
            let Some(shifted) = translation::translate(std::mem::take(g), &center, size, work)?
            else {
                return Ok(None);
            };
            *g = shifted;
        }
        coordinates = translation::coordinates(variables, &center, work)?;
    } else if guards.is_empty()
        && monomial_count(n, degree(&target) / 2).is_some_and(|width| {
            width <= options.max_columns && check_workspace::<Q>(width, width).is_ok()
        })
    {
        // If the ordinary Newton search fits, its monomial basis also serves
        // the general Gram solver. Otherwise try the visible cage first.
        return Ok(None);
    }
    let mut support: BTreeSet<_> = target.keys().cloned().collect();
    complete_diagonals(&mut support, &factors, degree(&target), work)?;
    let one = Terms::from([(vec![0; n], Q::one())]);
    let mut multipliers = Vec::new();
    let mut remaining = options.max_columns;
    for factor in std::iter::once(one).chain(factors) {
        let basis = supported_diagonals(&support, &factor, remaining, work)?;
        remaining -= basis.len();
        multipliers.push(Multiplier { basis, factor });
    }
    let grams = match super::attempt(solve(
        variables,
        &target,
        &support,
        &multipliers,
        options,
        work,
    ))? {
        Some(grams) => grams,
        None => {
            let chordal = options.with_sparsity(SosSparsity::Chordal);
            let problem = Problem::new(variables, target, chordal);
            let Some(grams) = problem
                .solve_weighted(multipliers, work, |solution, _| Ok(solution.into_parts().0))?
            else {
                return Ok(None);
            };
            grams
        }
    };
    if coordinates.is_empty() {
        return Ok(Some(grams));
    }
    let mut lifted = Vec::with_capacity(grams.len());
    for gram in grams {
        let size = gram.basis_size();
        let mut rows = gram.into_weighted_squares();
        for (_, base) in &mut rows {
            *base = work.compose(base, &coordinates)?;
        }
        lifted.push(SosCertificate::from_weighted_squares(size, rows)?);
    }
    Ok(Some(lifted))
}

fn solve(
    variables: &[Symbol],
    target: &Terms,
    support: &BTreeSet<Vec<u32>>,
    multipliers: &[Multiplier],
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<Vec<SosCertificate>>> {
    let rays = term_graph(multipliers, support, options.max_columns, work)?;
    let Some(weights) = weights(&rays, multipliers, target, support, options, work)? else {
        return Ok(None);
    };
    let mut squares = vec![Vec::new(); multipliers.len()];
    for (ray, weight) in rays.into_iter().zip(weights) {
        if weight.is_zero() {
            continue;
        }
        work.check_coefficient(&weight)?;
        let basis = &multipliers[ray.block].basis;
        let mut row = work.monomial(variables, &basis[ray.i])?;
        if let Some((j, sign)) = ray.pair {
            let right = work.monomial(variables, &basis[j])?;
            row = if sign > 0 {
                work.add(&row, &right)?
            } else {
                work.sub(&row, &right)?
            };
        }
        squares[ray.block].push((weight, row));
    }
    let certificates = squares
        .into_iter()
        .zip(multipliers)
        .map(|(rows, m)| Ok(SosCertificate::from_weighted_squares(m.basis.len(), rows)?))
        .collect::<Result<_>>()?;
    Ok(Some(certificates))
}

/// A weighted diagonal can lose a term against another generator (including
/// the free SOS). Close single missing products among shifts witnessed in the
/// input. The restored rows have zero RHS: they must really cancel.
fn complete_diagonals(
    support: &mut BTreeSet<Vec<u32>>,
    factors: &[Terms],
    bound: u32,
    work: &mut Work,
) -> Result<()> {
    let mut pending = Vec::new();
    for g in factors {
        let Some(room) = bound.checked_sub(degree(g)) else {
            continue;
        };
        if g.len() < 2 {
            continue;
        }
        let mut shifts = BTreeSet::new();
        for p in support.iter() {
            work.charge(g.len().saturating_mul(p.len()))?;
            for e in g.keys() {
                if let Some(delta) = subtract_powers(p, e)
                    && delta.iter().all(|a| a.is_multiple_of(2))
                    && delta.iter().sum::<u32>() <= room
                {
                    shifts.insert(delta);
                    let count = pending.len() + shifts.len();
                    check_workspace::<u32>(count, p.len())?;
                    check_workspace::<(Vec<u32>, &Terms)>(count, 1)?;
                }
            }
        }
        pending.extend(shifts.into_iter().map(|delta| (delta, g)));
    }
    loop {
        let before = support.len();
        for (delta, g) in &pending {
            work.charge(g.len())?;
            let mut missing = g
                .keys()
                .map(|e| add_powers(e, delta))
                .filter(|p| !support.contains(p));
            if let Some(power) = missing.next()
                && missing.next().is_none()
            {
                support.insert(power);
                work.check_term_count(support.len())?;
            }
        }
        if before == support.len() {
            return Ok(());
        }
    }
}

struct Ray {
    block: usize,
    i: usize,
    pair: Option<(usize, i32)>,
}

fn term_graph(
    multipliers: &[Multiplier],
    support: &BTreeSet<Vec<u32>>,
    limit: usize,
    work: &mut Work,
) -> Result<Vec<Ray>> {
    let mut rays = Vec::new();
    for (block, Multiplier { basis, factor }) in multipliers.iter().enumerate() {
        let visible = |a: &[u32], b: &[u32]| {
            let sum = add_powers(a, b);
            factor
                .keys()
                .all(|e| support.contains(&add_powers(e, &sum)))
        };
        let mut active = Vec::new();
        for (i, p) in basis.iter().enumerate() {
            work.charge(factor.len())?;
            if !visible(p, p) {
                continue;
            }
            let mut add = |pair| {
                if rays.len() == limit {
                    return Err(SosError::ColumnLimit(limit));
                }
                check_workspace::<Ray>(rays.len() + 1, 1)?;
                rays.push(Ray { block, i, pair });
                Ok(())
            };
            add(None)?;
            work.charge(active.len().saturating_mul(factor.len()))?;
            for &(j, q) in &active {
                if visible(p, q) {
                    add(Some((j, 1)))?;
                    add(Some((j, -1)))?;
                }
            }
            active.push((i, p.as_slice()));
        }
    }
    Ok(rays)
}

fn weights(
    rays: &[Ray],
    multipliers: &[Multiplier],
    target: &Terms,
    support: &BTreeSet<Vec<u32>>,
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<Vec<Q>>> {
    if rays.is_empty() {
        return Ok(None);
    }
    let rows = support.len();
    let width = rays.len();
    check_workspace::<Q>(rows, width.saturating_add(rows))?;
    work.charge(rows.saturating_mul(width))?;
    let index: BTreeMap<_, _> = support.iter().enumerate().map(|(i, p)| (p, i)).collect();
    let mut matrix = vec![vec![Q::zero(); width]; rows];
    for (col, ray) in rays.iter().enumerate() {
        let m = &multipliers[ray.block];
        let mut add = |p: &[u32], q: &[u32], scale: i32| -> Result<()> {
            let sum = add_powers(p, q);
            work.charge(m.factor.len())?;
            for (e, c) in &m.factor {
                let row = index[&add_powers(e, &sum)];
                matrix[row][col] += c * Q::from_integer(scale.into());
                work.check_coefficient(&matrix[row][col])?;
            }
            Ok(())
        };
        let p = &m.basis[ray.i];
        add(p, p, 1)?;
        if let Some((j, sign)) = ray.pair {
            let q = &m.basis[j];
            add(q, q, 1)?;
            add(p, q, sign * 2)?;
        }
    }
    let rhs = support
        .iter()
        .map(|p| target.get(p).cloned().unwrap_or_default())
        .collect();
    let lp = StandardFormLinearProgram::new(matrix, rhs, vec![Q::zero(); width])
        .map_err(GeometryError::from)?;
    let limits =
        LinearProgramLimits::unbounded().with_max_pivots(options.polynomial_limits().max_steps());
    match lp.solve_with_limits(limits) {
        Ok(LinearProgramOutcome::Optimal(solution)) => Ok(Some(solution.primal)),
        Ok(LinearProgramOutcome::Infeasible(_)) | Err(LinearProgramError::ResourceLimit { .. }) => {
            Ok(None)
        }
        Ok(LinearProgramOutcome::Unbounded(_)) => unreachable!("zero objective is bounded"),
        Err(LinearProgramError::Cancelled(e)) => Err(e.into()),
        Err(e) => Err(GeometryError::from(e).into()),
    }
}
