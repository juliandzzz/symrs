//! Exact rational models of affine cubes, including open faces and excluded planes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::{GeometryError, formula::RelationOp};
use symrs::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};
use symrs::{Polynomial, Symbol, check_cancelled};

type Point = HashMap<Symbol, BigRational>;

pub(super) fn model<'a>(
    atoms: impl Iterator<Item = (&'a Polynomial, RelationOp)>,
) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, GeometryError> {
    let mut columns = BTreeMap::new();
    let mut rows = Vec::new();
    let mut excluded = Vec::new();
    for (p, op) in atoms {
        check_cancelled()?;
        for name in p.variables() {
            let next = columns.len();
            columns.entry(name).or_insert(next);
        }
        if op == RelationOp::Ne {
            excluded.push(p);
        } else {
            rows.push((p, op));
        }
    }
    let Some(mut point) = feasible_point(&columns, &rows)? else {
        return Ok(None);
    };
    // A convex set is covered by finitely many hyperplanes only if one
    // contains it. For each violated exclusion find an independent witness
    // and move toward it without losing any earlier exclusions.
    for (index, &p) in excluded.iter().enumerate() {
        check_cancelled()?;
        if !p.evaluate_rational(&point)?.is_zero() {
            continue;
        }
        let mut witness = None;
        for op in [RelationOp::Gt, RelationOp::Lt] {
            rows.push((p, op));
            witness = feasible_point(&columns, &rows)?;
            rows.pop();
            if witness.is_some() {
                break;
            }
        }
        let Some(other) = witness else {
            return Ok(None);
        };
        blend(&mut point, &other, &excluded[..index])?;
    }
    let mut sample = Vec::with_capacity(point.len());
    for name in columns.into_keys() {
        check_cancelled()?;
        let value = point.remove(name).expect("one coordinate per column");
        sample.push((name.clone(), RealAlgebraic::from_rational(value)?));
    }
    Ok(Some(sample))
}

fn blend(point: &mut Point, other: &Point, previous: &[&Polynomial]) -> Result<(), GeometryError> {
    // Each previous test forbids at most one weight in (k*point + other)/(k+1).
    let mut forbidden = BTreeSet::new();
    for p in previous {
        check_cancelled()?;
        forbidden.insert(-p.evaluate_rational(other)? / p.evaluate_rational(point)?);
    }
    let mut weight = BigRational::one();
    while forbidden.contains(&weight) {
        check_cancelled()?;
        weight += BigRational::one();
    }
    let denominator = &weight + BigRational::one();
    for (name, value) in point {
        check_cancelled()?;
        *value = (&weight * &*value + &other[name]) / &denominator;
    }
    Ok(())
}

fn feasible_point(
    columns: &BTreeMap<&Symbol, usize>,
    rows: &[(&Polynomial, RelationOp)],
) -> Result<Option<Point>, GeometryError> {
    // Write x_j = (u_j - s)/(1+t) with nonnegative u, s, t. A common
    // scale clears all strict margins at once, without an epsilon bound.
    let shift = columns.len();
    let scale = shift + 1;
    let mut slack = scale + 1;
    let width = slack + rows.iter().filter(|(_, op)| *op != RelationOp::Eq).count();
    let limits = LinearProgramLimits::unbounded();
    limits.check_dimensions(width, rows.len())?;
    let mut matrix = Vec::with_capacity(rows.len());
    let mut rhs = Vec::with_capacity(rows.len());
    for &(p, op) in rows {
        check_cancelled()?;
        let mut row = vec![BigRational::zero(); width];
        for (powers, coefficient) in p {
            if let Some(axis) = powers.iter().position(|&power| power == 1) {
                row[columns[&p.variables()[axis]]] = coefficient.clone();
                row[shift] -= coefficient;
            } else {
                row[scale] = coefficient.clone();
            }
        }
        let mut bound = -&row[scale];
        if op != RelationOp::Eq {
            row[slack] = if matches!(op, RelationOp::Le | RelationOp::Lt) {
                BigRational::one()
            } else {
                -BigRational::one()
            };
            if matches!(op, RelationOp::Lt | RelationOp::Gt) {
                bound -= &row[slack];
            }
            slack += 1;
        }
        matrix.push(row);
        rhs.push(bound);
    }
    let lp = StandardFormLinearProgram::new(matrix, rhs, vec![BigRational::zero(); width])?;
    let primal = match lp.solve_with_limits(limits) {
        Ok(LinearProgramOutcome::Optimal(certificate)) => certificate.primal,
        Ok(LinearProgramOutcome::Infeasible(_)) => return Ok(None),
        Ok(LinearProgramOutcome::Unbounded(_)) => {
            return Err(GeometryError::Invariant("unbounded zero objective"));
        }
        Err(LinearProgramError::Cancelled(reason)) => return Err(reason.into()),
        Err(error) => return Err(error.into()),
    };
    let denominator = &primal[scale] + BigRational::one();
    let point = columns
        .iter()
        .map(|(&symbol, &column)| {
            (
                symbol.clone(),
                (&primal[column] - &primal[shift]) / &denominator,
            )
        })
        .collect();
    Ok(Some(point))
}
