use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{
    HighestWeightModule, QuantumGroupError,
    coefficients::{Coefficient, linear},
    highest_weight::{Generator, PairVector},
    serre::number,
};

/// Exact embeddings of the irreducible summands in V_n tensor V_m.
/// Channel r has highest weight n+m-2r; column i is its i-th divided-power vector.
#[derive(Clone, Debug)]
pub struct ClebschGordan {
    left: HighestWeightModule,
    right: HighestWeightModule,
    channels: Vec<Vec<PairVector>>,
}

impl ClebschGordan {
    pub fn new(
        left: HighestWeightModule,
        right: HighestWeightModule,
    ) -> Result<Self, QuantumGroupError> {
        left.require_same_parameter(&right)?;
        let n = left.highest_weight();
        let m = right.highest_weight();
        let top = n
            .checked_add(m)
            .ok_or(QuantumGroupError::Invalid("tensor highest weight overflow"))?;
        let q = left.q();
        let mut channels = Vec::new();
        for r in 0..=n.min(m) {
            let mut highest = BTreeMap::new();
            let mut coefficient = RationalFunction::one();
            for i in 0..=r {
                highest.insert((i as usize, (r - i) as usize), coefficient.clone());
                if i < r {
                    let numerator = q
                        .signed_power(i64::from(n) - 2 * i64::from(i))?
                        .mul(&number(i64::from(m - r + i + 1), q)?)?;
                    coefficient = coefficient
                        .neg()
                        .mul(&numerator)?
                        .div(&number(i64::from(n - i), q)?)?;
                }
            }
            let mut vectors = vec![highest];
            for i in 1..=top - 2 * r {
                let denom = number(i64::from(i), q)?;
                let next = linear(vectors.last().expect("highest vector"), |(a, b)| {
                    left.tensor_action(&right, Generator::F, a, b)?
                        .into_iter()
                        .map(|(key, value)| Ok((key, value.div(&denom)?)))
                        .collect()
                })?;
                vectors.push(next);
            }
            channels.push(vectors);
        }
        Ok(Self {
            left,
            right,
            channels,
        })
    }

    pub fn coefficients(
        &self,
        channel: usize,
        column: usize,
    ) -> Option<&BTreeMap<(usize, usize), RationalFunction>> {
        self.channels.get(channel)?.get(column)
    }

    /// Coefficients in orthonormal bases for the positive real q contravariant form.
    pub fn orthonormal_coefficients(
        &self,
        channel: usize,
        column: usize,
    ) -> Result<BTreeMap<(usize, usize), Expr>, QuantumGroupError> {
        let vector = self
            .coefficients(channel, column)
            .ok_or(QuantumGroupError::Invalid("invalid Clebsch-Gordan index"))?;
        let metric = [self.left.norms()?, self.right.norms()?];
        let norm = inner(vector, vector, &metric)?;
        vector
            .iter()
            .map(|(&(a, b), x)| {
                let magnitude = metric[0][a].mul(&metric[1][b])?.div(&norm)?.to_expr()?;
                let ratio = Expr::pow_rational(magnitude, BigRational::new(1.into(), 2.into()))
                    .expect("positive q form has positive squared norm");
                Ok(((a, b), Expr::mul([x.to_expr()?, ratio])))
            })
            .collect()
    }

    pub fn verify_orthogonality(&self) -> Result<bool, QuantumGroupError> {
        let metric = [self.left.norms()?, self.right.norms()?];
        let columns: Vec<_> = self.channels.iter().flatten().collect();
        for (i, &column) in columns.iter().enumerate() {
            if inner(column, column, &metric)?.is_zero() {
                return Ok(false);
            }
            for &previous in &columns[..i] {
                if !inner(column, previous, &metric)?.is_zero() {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub fn verify_intertwining(&self) -> Result<bool, QuantumGroupError> {
        for channel in &self.channels {
            let weight = u32::try_from(channel.len() - 1).expect("highest weight fits u32");
            let submodule =
                HighestWeightModule::from_parameter(weight, self.left.parameter().clone())?;
            for (i, column) in channel.iter().enumerate() {
                for generator in [Generator::E, Generator::F, Generator::K] {
                    let image = linear(column, |(a, b)| {
                        self.left.tensor_action(&self.right, generator, a, b)
                    })?;
                    let expected = match submodule.action(generator, i)? {
                        Some((j, weight)) => channel[j]
                            .iter()
                            .map(|(&key, value)| Ok((key, value.mul(&weight)?)))
                            .collect::<Result<_, QuantumGroupError>>()?,
                        None => BTreeMap::new(),
                    };
                    if image != expected {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

fn inner(
    left: &PairVector,
    right: &PairVector,
    metric: &[Vec<RationalFunction>; 2],
) -> Result<RationalFunction, QuantumGroupError> {
    left.iter()
        .try_fold(RationalFunction::zero(), |acc, (&(a, b), x)| {
            let Some(y) = right.get(&(a, b)) else {
                return Ok(acc);
            };
            Ok(acc.add(&x.mul(y)?.mul(&metric[0][a])?.mul(&metric[1][b])?)?)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_weight_modules_decompose_with_orthogonal_intertwiners() {
        let t = Expr::symbol("t");
        let v = HighestWeightModule::new(2, &t).unwrap();
        let w = HighestWeightModule::new(3, &t).unwrap();
        let coefficients = ClebschGordan::new(v, w).unwrap();
        assert_eq!(
            coefficients
                .channels
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            [6, 4, 2]
        );
        assert!(coefficients.verify_intertwining().unwrap());
        assert!(coefficients.verify_orthogonality().unwrap());
        assert_eq!(
            coefficients
                .orthonormal_coefficients(0, 0)
                .unwrap()
                .get(&(0, 0)),
            Some(&Expr::integer(1))
        );
    }
}
