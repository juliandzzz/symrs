//! Ramification from projection fiber lengths and local normalization branches.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::curves::closed_points::closed_points;
use crate::rational::univariate::UniPolynomial;

use super::integrality;
use super::model::{Terms, chart, partial, shear, to_polynomial, variables};
use super::resolution::Germ;
use super::{
    BranchRamification, ClosedPlanePoint, CurveError, GenusLimits, ProjectionFiberPoint,
    RiemannHurwitzReport,
};

pub(super) fn ramification(
    terms: &Terms<3>,
    degree: u32,
    limits: GenusLimits,
) -> Result<RiemannHurwitzReport, CurveError> {
    if degree == 1 {
        let center = terms
            .keys()
            .next()
            .expect("nonzero linear equation")
            .map(|power| BigRational::from_integer(power.into()));
        return Ok(RiemannHurwitzReport {
            center,
            degree,
            finite_ramification: 0,
            infinite_ramification: 0,
            polar_points: Vec::new(),
            genus: 0,
        });
    }
    integrality::certify(&chart(terms, [0, 1]), degree, limits.matrix)?;
    let slope = off_curve_slope(terms, degree)?;
    let centered = shear(terms, degree, &slope);
    let (finite_ramification, mut polar_points) =
        ramification_in_chart(&chart(&centered, [0, 1]), false, &slope, limits)?;
    let (infinite_ramification, infinite_points) =
        ramification_in_chart(&chart(&centered, [2, 1]), true, &slope, limits)?;
    polar_points.extend(infinite_points);
    let twice_genus = finite_ramification
        .checked_add(infinite_ramification)
        .ok_or(CurveError::LimitExceeded("ramification degree"))?
        .checked_sub(2 * (degree as usize - 1))
        .filter(|value| value.is_multiple_of(2))
        .ok_or(CurveError::Arithmetic("invalid Riemann–Hurwitz genus"))?;
    Ok(RiemannHurwitzReport {
        center: [slope, BigRational::one(), BigRational::zero()],
        degree,
        finite_ramification,
        infinite_ramification,
        polar_points,
        genus: twice_genus / 2,
    })
}

fn off_curve_slope(terms: &Terms<3>, degree: u32) -> Result<BigRational, CurveError> {
    let mut coefficients = crate::curves::dense_coefficients(degree, BigRational::zero())?;
    for (&[x, _, z], coefficient) in terms {
        if z == 0 {
            coefficients[x as usize] = coefficient.clone();
        }
    }
    let line: UniPolynomial = coefficients.into_iter().collect();
    for i in 0..=degree {
        symrs_core::check_cancelled()?;
        let slope = BigRational::from_integer(BigInt::from(i));
        if !line.evaluate(&slope).is_zero() {
            return Ok(slope);
        }
    }
    Err(CurveError::Arithmetic("no off-curve projection slope"))
}

fn ramification_in_chart(
    terms: &Terms<2>,
    at_infinity: bool,
    slope: &BigRational,
    limits: GenusLimits,
) -> Result<(usize, Vec<ProjectionFiberPoint>), CurveError> {
    let vars = variables();
    let mut generators = vec![
        to_polynomial(terms, &vars),
        to_polynomial(&partial(terms, 1), &vars),
    ];
    if at_infinity {
        generators.push(UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&vars[0]));
    }
    let mut total = 0usize;
    let mut polar_points = Vec::new();
    for point in closed_points(&generators, &vars, limits.closed_points)? {
        let germ = Germ::at(terms, point.modulus(), point.coordinates(), limits)?;
        let length = germ.coordinate_intersection(0)?;
        let branches = fiber_indices(germ, limits)?;
        let branch_length = branches.iter().try_fold(0usize, |length, branch| {
            checked_add(length, checked_mul(branch.index, branch.branches)?)
        })?;
        if branch_length != length {
            return Err(CurveError::Arithmetic(
                "branch indices do not sum to the fiber length",
            ));
        }
        let contribution = branches.iter().try_fold(0usize, |sum, branch| {
            checked_add(sum, checked_mul(branch.index - 1, branch.branches)?)
        })?;
        total = checked_add(total, checked_mul(contribution, point.degree())?)?;
        let [base, y] = point.coordinates().clone();
        let shift = y.scale(slope);
        let coordinates = if at_infinity {
            [shift.add(&UniPolynomial::one()), y, base]
        } else {
            [shift.add(&base), y, UniPolynomial::one()]
        };
        polar_points.push(ProjectionFiberPoint {
            point: ClosedPlanePoint {
                modulus: point.modulus().clone(),
                coordinates,
                relative: None,
            },
            indices: branches,
        });
    }
    Ok((total, polar_points))
}

fn fiber_indices(germ: Germ, limits: GenusLimits) -> Result<Vec<BranchRamification>, CurveError> {
    // The original fiber equation pulls back to a monomial times a unit.
    let mut stack = vec![(germ, [1usize, 0usize], 1usize)];
    let mut indices = BTreeMap::new();
    let mut blowups = 0usize;
    while let Some((germ, powers, degree)) = stack.pop() {
        symrs_core::check_cancelled()?;
        let m = germ.multiplicity();
        if m == 1 {
            let mut index = 0usize;
            for (axis, exponent) in powers.into_iter().enumerate().filter(|(_, e)| *e != 0) {
                index = checked_add(
                    index,
                    checked_mul(exponent, germ.coordinate_intersection(axis)?)?,
                )?;
            }
            let branches = indices.entry(index).or_default();
            *branches = checked_add(*branches, degree)?;
            continue;
        }
        if blowups == limits.max_blowups {
            return Err(CurveError::LimitExceeded("local projection blowups"));
        }
        blowups += 1;
        let exceptional = checked_add(powers[0], powers[1])?;
        for child in germ.blowup_all(m, limits)? {
            // A nonzero slope is a unit; only a zero slope retains its old divisor.
            let slope = child.vanishing_slope_axis.map_or(0, |axis| powers[axis]);
            stack.push((
                child.germ,
                [exceptional, slope],
                checked_mul(degree, child.relative_degree)?,
            ));
        }
    }
    Ok(indices
        .into_iter()
        .map(|(index, branches)| BranchRamification { index, branches })
        .collect())
}

fn checked_add(a: usize, b: usize) -> Result<usize, CurveError> {
    a.checked_add(b)
        .ok_or(CurveError::LimitExceeded("ramification degree"))
}

fn checked_mul(a: usize, b: usize) -> Result<usize, CurveError> {
    a.checked_mul(b)
        .ok_or(CurveError::LimitExceeded("ramification degree"))
}
