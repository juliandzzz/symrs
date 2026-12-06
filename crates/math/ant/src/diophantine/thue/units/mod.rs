use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::ball::{ComplexBall, RealBall};

use crate::number_field::{NumberField, NumberFieldElement, units::unit_group_with_limits};
use crate::{AntError, Result};

use super::{
    ThueLimits,
    embeddings::{coefficient_box, evaluate, lift, log_abs},
};

pub(super) const MAX_EXCEPTIONAL_EXPONENT: u32 = 1024;

pub(super) struct UnitSystem {
    units: Vec<NumberFieldElement>,
    inverse_norm: BigRational,
    fundamental: bool,
}

impl UnitSystem {
    pub(super) fn find(
        field: &NumberField,
        roots: &[ComplexBall],
        limits: ThueLimits,
    ) -> Result<Self> {
        let rank = crate::number_field::units::unit_rank(field);
        let (units, fundamental) = if field.signature() == (1, 1) {
            (
                unit_group_with_limits(field, limits.unit_group_limits)?
                    .fundamental_units()
                    .to_vec(),
                true,
            )
        } else {
            (
                independent_units(field, roots, rank, limits.max_unit_candidates)?,
                false,
            )
        };
        let inverse_norm = inverse_norm(roots, &units)?;
        Ok(Self {
            units,
            inverse_norm,
            fundamental,
        })
    }

    pub(super) fn embeddings(&self, roots: &[ComplexBall]) -> Vec<Vec<ComplexBall>> {
        self.units
            .iter()
            .map(|unit| roots.iter().map(|root| evaluate(unit, root)).collect())
            .collect()
    }

    pub(super) fn exponent_bound(&self, logarithm_difference: BigInt) -> BigInt {
        (&self.inverse_norm * logarithm_difference)
            .ceil()
            .to_integer()
    }

    /// The only candidate near the affine origin is checked in the exact field.
    pub(super) fn exceptional_denominator(
        &self,
        representative: &NumberFieldElement,
        exponents: &[BigInt],
    ) -> Result<BigInt> {
        let mut beta = representative.clone();
        for (unit, exponent) in self.units.iter().zip(exponents) {
            let mut k =
                u32::try_from(exponent.abs()).expect("lattice candidate exponent is bounded");
            let mut power = if exponent.is_negative() {
                unit.inverse()?
            } else {
                unit.clone()
            };
            while k != 0 {
                if k & 1 == 1 {
                    beta = beta.mul(&power)?;
                }
                k >>= 1;
                if k != 0 {
                    power = power.mul(&power)?;
                }
            }
        }
        let [x, y, rest @ ..] = beta.coefficients() else {
            unreachable!("a Thue field has degree at least three")
        };
        if x.is_integer() && y.is_integer() && rest.iter().all(num_traits::Zero::is_zero) {
            return Ok(y.to_integer().abs());
        }
        Ok(BigInt::from(0))
    }

    pub(super) fn representatives(
        &self,
        field: &NumberField,
        roots: &[ComplexBall],
        norm: &BigInt,
        budget: usize,
    ) -> Result<Vec<NumberFieldElement>> {
        // Higher roots of unity cause no gaps: they are automatically in the
        // balanced box. The cubic rank-one torsion ±1 cancels from each Siegel ratio.
        if self.fundamental && norm.is_one() {
            return Ok(vec![field.one()]);
        }
        let degree = u32::try_from(field.degree()).expect("bounded field degree");
        let mut scale = norm.nth_root(degree);
        if scale.pow(degree) < *norm {
            scale += 1_u32;
        }
        let scale = BigRational::from_integer(scale);
        let radii: Vec<_> = roots
            .iter()
            .map(|root| balanced_radius(root, &self.units, &scale))
            .collect::<Result<_>>()?;
        let widths = coefficient_box(roots, &radii, field.index())?;
        let mut representatives = Vec::new();
        visit_box(&widths, budget, |coords| {
            if coords
                .iter()
                .find(|&&x| x != 0)
                .is_some_and(|x| x.is_negative())
            {
                return Ok(());
            }
            let gamma = field.element(
                coords
                    .iter()
                    .map(|x| BigRational::new((*x).into(), field.index().clone()))
                    .collect(),
            )?;
            if field.integral_coordinates(&gamma).is_ok()
                && gamma.norm().abs() == BigRational::from_integer(norm.clone())
                && roots
                    .iter()
                    .zip(&radii)
                    .all(|(root, radius)| evaluate(&gamma, root).abs().lower() <= *radius)
            {
                representatives.push(gamma);
            }
            Ok(())
        })?;
        Ok(representatives)
    }
}

fn independent_units(
    field: &NumberField,
    roots: &[ComplexBall],
    rank: usize,
    mut remaining: usize,
) -> Result<Vec<NumberFieldElement>> {
    let mut units = Vec::new();
    let mut logs = Vec::new();
    let mut radius = 1_i64;
    loop {
        let mut coordinates = vec![0_i64; field.degree()];
        let exhausted = walk_box(
            &vec![radius; field.degree()],
            &mut coordinates,
            0,
            &mut |coords| {
                if !coords.iter().any(|x| x.abs() == radius)
                    || coords
                        .iter()
                        .find(|&&x| x != 0)
                        .is_some_and(|x| x.is_negative())
                {
                    return Ok(false);
                }
                remaining = remaining
                    .checked_sub(1)
                    .ok_or(AntError::ResourceLimit("Thue independent unit candidates"))?;
                let candidate = field.integral_element(
                    &coords.iter().copied().map(BigInt::from).collect::<Vec<_>>(),
                )?;
                if !candidate.norm().abs().is_one() {
                    return Ok(false);
                }
                logs.push(log_column(roots, &candidate)?);
                if echelon(&mut transpose(&logs), logs.len()) {
                    units.push(candidate);
                } else {
                    logs.pop();
                }
                Ok(units.len() == rank)
            },
        )?;
        if exhausted {
            return Ok(units);
        }
        radius += 1;
    }
}

fn inverse_norm(roots: &[ComplexBall], units: &[NumberFieldElement]) -> Result<BigRational> {
    let columns: Vec<_> = units
        .iter()
        .map(|unit| log_column(roots, unit))
        .collect::<Result<_>>()?;
    let mut rows = transpose(&columns);
    let rank = rows.len();
    for (i, row) in rows.iter_mut().enumerate() {
        row.extend((0..rank).map(|j| {
            if i == j {
                RealBall::one(roots[0].precision())
            } else {
                RealBall::zero(roots[0].precision())
            }
        }));
    }
    if !echelon(&mut rows, rank) {
        return Err(AntError::ResourceLimit("Thue unit logarithm rank"));
    }
    Ok(rows
        .iter()
        .map(|row| row[rank..].iter().map(|x| x.abs().upper()).sum())
        .max()
        .expect("positive unit rank"))
}

fn log_column(roots: &[ComplexBall], element: &NumberFieldElement) -> Result<Vec<RealBall>> {
    let (real, complex_pairs) = element.field().signature();
    let places = roots[..real].iter().chain(roots[real..].iter().step_by(2));
    places
        .take(real + complex_pairs - 1)
        .map(|root| log_abs(&evaluate(element, root)))
        .collect()
}

fn transpose(columns: &[Vec<RealBall>]) -> Vec<Vec<RealBall>> {
    (0..columns[0].len())
        .map(|i| columns.iter().map(|column| column[i].clone()).collect())
        .collect()
}

fn echelon(rows: &mut [Vec<RealBall>], columns: usize) -> bool {
    for j in 0..columns {
        let Some(pivot) = (j..rows.len())
            .filter(|&i| !rows[i][j].contains_zero())
            .max_by_key(|&i| rows[i][j].abs().lower())
        else {
            return false;
        };
        rows.swap(j, pivot);
        let divisor = rows[j][j].clone();
        for value in &mut rows[j][j..] {
            *value = value.div(&divisor).expect("nonzero pivot enclosure");
        }
        let source = rows[j][j..].to_vec();
        for (_, row) in rows.iter_mut().enumerate().filter(|(i, _)| *i != j) {
            let factor = row[j].clone();
            for (dst, src) in row[j..].iter_mut().zip(&source) {
                *dst = dst.sub(&factor.mul(src));
            }
        }
    }
    true
}

fn balanced_radius(
    root: &ComplexBall,
    units: &[NumberFieldElement],
    scale: &BigRational,
) -> Result<BigRational> {
    // Rounding unit-log coordinates to the nearest integers makes each log
    // embedding differ from log(|m|)/d by no more than half the sum of absolute unit logs.
    let mut squared = BigRational::one();
    for unit in units {
        let value = evaluate(unit, root).abs();
        let lo = value.lower();
        if !lo.is_positive() {
            return Err(AntError::ResourceLimit("Thue unit logarithm precision"));
        }
        squared *= value.upper().max(lo.recip());
    }
    Ok(lift(RealBall::from_rational(&squared, root.precision()).sqrt())?.upper() * scale)
}

fn visit_box(
    widths: &[BigInt],
    budget: usize,
    mut visit: impl FnMut(&[i64]) -> Result<()>,
) -> Result<()> {
    let count: BigInt = widths.iter().map(|x| x * 2_u32 + 1_u32).product();
    if count > BigInt::from(budget) {
        return Err(AntError::ResourceLimit("Thue balanced norm candidates"));
    }
    let axis: Vec<_> = widths
        .iter()
        .map(|x| {
            x.to_i64()
                .ok_or(AntError::ResourceLimit("Thue norm candidate coordinates"))
        })
        .collect::<Result<_>>()?;
    walk_box(&axis, &mut vec![0; axis.len()], 0, &mut |coordinates| {
        visit(coordinates)?;
        Ok(false)
    })?;
    Ok(())
}

fn walk_box(
    axis: &[i64],
    current: &mut [i64],
    dimension: usize,
    visit: &mut impl FnMut(&[i64]) -> Result<bool>,
) -> Result<bool> {
    let Some(&size) = axis.get(dimension) else {
        return visit(current);
    };
    for j in 0..=size {
        current[dimension] = j;
        if walk_box(axis, current, dimension + 1, visit)? {
            return Ok(true);
        }
        if j != 0 {
            current[dimension] = -j;
            if walk_box(axis, current, dimension + 1, visit)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
