use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::ball::{ComplexBall, RealBall, linear};

use crate::number_field::{NumberField, NumberFieldElement, units::unit_group_with_limits};
use crate::{AntError, Result};

use super::ThueLimits;
use crate::number_field::embeddings::{Embeddings, evaluate};

pub(super) const MAX_EXCEPTIONAL_EXPONENT: u32 = 1024;

pub(super) struct UnitSystem {
    units: Vec<NumberFieldElement>,
    dual_logs: Vec<Vec<RealBall>>,
    fundamental: bool,
}

impl UnitSystem {
    pub(super) fn find(
        field: &NumberField,
        embeddings: &Embeddings,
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
                independent_units(field, embeddings, rank, limits.max_unit_candidates)?,
                false,
            )
        };
        let dual_logs = dual_logs(embeddings, &units)?;
        Ok(Self {
            units,
            dual_logs,
            fundamental,
        })
    }

    pub(super) fn images(&self, embeddings: &Embeddings) -> Result<Vec<Vec<ComplexBall>>> {
        self.units
            .iter()
            .map(|unit| embeddings.images(unit))
            .collect()
    }

    pub(super) fn exponent_bound(&self, logarithm_difference: BigInt) -> BigInt {
        let inverse_norm = self
            .dual_logs
            .iter()
            .map(|row| row.iter().map(|v| v.abs().upper()).sum::<BigRational>())
            .max()
            .expect("positive unit rank");
        (inverse_norm * logarithm_difference).ceil().to_integer()
    }

    // A rounded associate lies in the closed log parallelepiped. The outer
    // coordinate box alone may contain many translates of the same coset.
    fn balanced(
        &self,
        embeddings: &Embeddings,
        gamma: &NumberFieldElement,
        mean: &RealBall,
    ) -> Result<bool> {
        let mut logs = embeddings.logs(gamma)?;
        logs.truncate(self.units.len());
        for entry in &mut logs {
            *entry = entry.sub(mean);
        }
        let coordinates = linear::matvec(&self.dual_logs, &logs, embeddings.precision())?;
        Ok(coordinates
            .iter()
            .all(|x| x.abs().mul_int(2).lower() <= BigRational::one()))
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
        embeddings: &Embeddings,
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
        let roots = embeddings.roots()?;
        let radii: Vec<_> = roots
            .iter()
            .map(|root| balanced_radius(root, &self.units, &scale))
            .collect::<Result<_>>()?;
        let widths = embeddings.integral_box(field, &radii)?;
        let mean = RealBall::from_integer(norm.clone(), embeddings.precision())
            .ln()?
            .div_int(degree)?;
        let mut representatives = Vec::new();
        visit_box(&widths, budget, |coords| {
            if coords
                .iter()
                .find(|&&x| x != 0)
                .is_some_and(|x| x.is_negative())
            {
                return Ok(());
            }
            let gamma = field
                .integral_element(&coords.iter().copied().map(BigInt::from).collect::<Vec<_>>())?;
            if gamma.norm()?.abs() == BigRational::from_integer(norm.clone())
                && embeddings
                    .images(&gamma)?
                    .iter()
                    .zip(&radii)
                    .all(|(image, radius)| image.abs().lower() <= *radius)
                && self.balanced(embeddings, &gamma, &mean)?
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
    embeddings: &Embeddings,
    rank: usize,
    mut remaining: usize,
) -> Result<Vec<NumberFieldElement>> {
    let mut units = Vec::new();
    let mut basis = linear::RowBasis::new(rank);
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
                if !candidate.norm()?.abs().is_one() {
                    return Ok(false);
                }
                if basis.try_insert(&embeddings.logs(&candidate)?[..rank])? {
                    units.push(candidate);
                }
                Ok(units.len() == rank)
            },
        )?;
        if exhausted {
            return Ok(units);
        }
        radius = radius
            .checked_add(1)
            .ok_or(AntError::ResourceLimit("Thue unit box"))?;
    }
}

fn dual_logs(embeddings: &Embeddings, units: &[NumberFieldElement]) -> Result<Vec<Vec<RealBall>>> {
    let rank = units.len();
    let mut columns = vec![Vec::with_capacity(rank); rank];
    for unit in units {
        for (row, value) in columns.iter_mut().zip(embeddings.logs(unit)?) {
            row.push(value);
        }
    }
    linear::inverse(&columns, embeddings.precision())?
        .ok_or(AntError::ResourceLimit("Thue unit logarithm rank"))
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
        let value = evaluate(unit, root)?.abs();
        let lo = value.lower();
        if !lo.is_positive() {
            return Err(AntError::ResourceLimit("Thue unit logarithm precision"));
        }
        squared *= value.upper().max(lo.recip());
    }
    Ok(RealBall::from_rational(&squared, root.precision())
        .sqrt()?
        .upper()
        * scale)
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
        symrs_core::check_cancelled()?;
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
