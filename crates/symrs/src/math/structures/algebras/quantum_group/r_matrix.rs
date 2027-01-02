use std::collections::BTreeMap;

use symrs_algebra::RationalFunction;

use super::{
    HighestWeightModule, QuantumGroupError,
    coefficients::{Coefficient, linear},
    highest_weight::{Generator, PairVector},
    serre::number,
};
use crate::math::SymbolicExprMatrix;

/// Unflipped universal R on V_left tensor V_right, using q^(H tensor H/2)
/// times the root-vector series in F tensor E for the chosen coproduct.
pub fn universal_r(
    left: &HighestWeightModule,
    other: &HighestWeightModule,
) -> Result<SymbolicExprMatrix, QuantumGroupError> {
    let action = RAction::new(left, other)?;
    let size =
        left.dimension()
            .checked_mul(other.dimension())
            .ok_or(QuantumGroupError::Invalid(
                "tensor module dimension overflow",
            ))?;
    let mut terms = Vec::new();
    for i in 0..left.dimension() {
        for j in 0..other.dimension() {
            for ((a, b), x) in action.column((i, j))? {
                terms.push((
                    a * other.dimension() + b,
                    i * other.dimension() + j,
                    x.to_expr()?,
                ));
            }
        }
    }
    Ok(SymbolicExprMatrix::from_triplets(size, size, terms)?)
}

pub fn verify_yang_baxter(
    left: &HighestWeightModule,
    second: &HighestWeightModule,
    third: &HighestWeightModule,
) -> Result<bool, QuantumGroupError> {
    let r12 = RAction::new(left, second)?;
    let r13 = RAction::new(left, third)?;
    let r23 = RAction::new(second, third)?;
    for a in 0..left.dimension() {
        for b in 0..second.dimension() {
            for c in 0..third.dimension() {
                let input = BTreeMap::from([((a, b, c), RationalFunction::one())]);
                let left = apply_leg(
                    &r12,
                    [0, 1],
                    &apply_leg(&r13, [0, 2], &apply_leg(&r23, [1, 2], &input)?)?,
                )?;
                let right = apply_leg(
                    &r23,
                    [1, 2],
                    &apply_leg(&r13, [0, 2], &apply_leg(&r12, [0, 1], &input)?)?,
                )?;
                if left != right {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

struct RAction<'a> {
    left: &'a HighestWeightModule,
    right: &'a HighestWeightModule,
    series: Vec<RationalFunction>,
}

impl<'a> RAction<'a> {
    fn new(
        left: &'a HighestWeightModule,
        right: &'a HighestWeightModule,
    ) -> Result<Self, QuantumGroupError> {
        left.require_same_parameter(right)?;
        let q = left.q();
        let difference = q.sub(&q.signed_power(-1)?)?;
        let mut series = vec![RationalFunction::one()];
        for n in 1..=left.highest_weight().min(right.highest_weight()) {
            let step = difference
                .mul(&q.signed_power(i64::from(n) - 1)?)?
                .div(&number(i64::from(n), q)?)?;
            series.push(series[n as usize - 1].mul(&step)?);
        }
        Ok(Self {
            left,
            right,
            series,
        })
    }

    fn column(&self, (mut i, mut j): (usize, usize)) -> Result<PairVector, QuantumGroupError> {
        let mut image = BTreeMap::new();
        let mut action = RationalFunction::one();
        for coefficient in &self.series {
            let exponent = self
                .left
                .weight(i)
                .checked_mul(self.right.weight(j))
                .ok_or(QuantumGroupError::Invalid(
                    "R-matrix weight product overflow",
                ))?;
            let diagonal = self.left.parameter().signed_power(exponent)?;
            let value = coefficient.mul(&action)?.mul(&diagonal)?;
            if !value.is_zero() {
                image.insert((i, j), value);
            }
            let (Some((a, x)), Some((b, y))) = (
                self.left.action(Generator::F, i)?,
                self.right.action(Generator::E, j)?,
            ) else {
                break;
            };
            action = action.mul(&x)?.mul(&y)?;
            (i, j) = (a, b);
        }
        Ok(image)
    }
}

fn apply_leg(
    r: &RAction<'_>,
    [i, j]: [usize; 2],
    vector: &BTreeMap<(usize, usize, usize), RationalFunction>,
) -> Result<BTreeMap<(usize, usize, usize), RationalFunction>, QuantumGroupError> {
    linear(vector, |(a, b, c)| {
        let input = [a, b, c];
        Ok(r.column((input[i], input[j]))?
            .into_iter()
            .map(|((x, y), coeff)| {
                let mut output = input;
                output[i] = x;
                output[j] = y;
                ((output[0], output[1], output[2]), coeff)
            })
            .collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn universal_r_intertwines_opposite_coproduct_and_satisfies_yang_baxter() {
        let t = Expr::symbol("t");
        let v = HighestWeightModule::new(1, &t).unwrap();
        let w = HighestWeightModule::new(2, &t).unwrap();
        assert_eq!(universal_r(&v, &w).unwrap().shape(), (6, 6));
        let action = RAction::new(&v, &w).unwrap();
        for g in [Generator::E, Generator::F, Generator::K] {
            for a in 0..v.dimension() {
                for b in 0..w.dimension() {
                    let left = linear(&v.tensor_action(&w, g, a, b).unwrap(), |(i, j)| {
                        action.column((i, j))
                    })
                    .unwrap();
                    let right = linear(&action.column((a, b)).unwrap(), |(i, j)| {
                        Ok(w.tensor_action(&v, g, j, i)?
                            .into_iter()
                            .map(|((y, x), z)| ((x, y), z))
                            .collect())
                    })
                    .unwrap();
                    assert_eq!(left, right);
                }
            }
        }
        assert!(verify_yang_baxter(&v, &w, &v).unwrap());
    }
}
