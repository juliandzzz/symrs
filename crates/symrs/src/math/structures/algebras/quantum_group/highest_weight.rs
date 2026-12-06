use std::collections::BTreeMap;

use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{QuantumGroupError, coefficients::Coefficient, serre::number};
use crate::math::SymbolicExprMatrix;

/// The irreducible type-1 module of highest weight n (spin n/2).
/// The parameter is t=q^(1/2), so the universal R-matrix is rational in t.
#[derive(Clone, Debug)]
pub struct HighestWeightModule {
    highest_weight: u32,
    parameter: RationalFunction,
    q: RationalFunction,
}

impl HighestWeightModule {
    pub fn new(highest_weight: u32, q_half: &Expr) -> Result<Self, QuantumGroupError> {
        let parameter = RationalFunction::from_expr_algebraic(q_half)?;
        Self::from_parameter(highest_weight, parameter)
    }

    pub fn dimension(&self) -> usize {
        self.highest_weight as usize + 1
    }

    /// Matrices of (E,F,K), in the divided-power basis F^i v_0/[i]!.
    pub fn generators(&self) -> Result<[SymbolicExprMatrix; 3], QuantumGroupError> {
        Ok([
            self.generator_matrix(Generator::E)?,
            self.generator_matrix(Generator::F)?,
            self.generator_matrix(Generator::K)?,
        ])
    }

    pub(super) fn from_parameter(
        highest_weight: u32,
        parameter: RationalFunction,
    ) -> Result<Self, QuantumGroupError> {
        if parameter.is_zero() {
            return Err(QuantumGroupError::Invalid("q^(1/2) must be nonzero"));
        }
        let q = parameter.pow(2)?;
        Ok(Self {
            highest_weight,
            parameter,
            q,
        })
    }

    pub(super) fn highest_weight(&self) -> u32 {
        self.highest_weight
    }
    pub(super) fn parameter(&self) -> &RationalFunction {
        &self.parameter
    }
    pub(super) fn q(&self) -> &RationalFunction {
        &self.q
    }

    pub(super) fn require_same_parameter(&self, other: &Self) -> Result<(), QuantumGroupError> {
        if self.parameter != other.parameter {
            return Err(QuantumGroupError::Invalid(
                "tensor factors have different q^(1/2)",
            ));
        }
        Ok(())
    }

    pub(super) fn weight(&self, i: usize) -> i64 {
        i64::from(self.highest_weight) - 2 * i as i64
    }

    pub(super) fn action(
        &self,
        g: Generator,
        i: usize,
    ) -> Result<Option<(usize, RationalFunction)>, QuantumGroupError> {
        match g {
            Generator::E if i > 0 => Ok(Some((
                i - 1,
                number(i64::from(self.highest_weight) - i as i64 + 1, &self.q)?,
            ))),
            Generator::F if i + 1 < self.dimension() => {
                Ok(Some((i + 1, number(i as i64 + 1, &self.q)?)))
            }
            Generator::K => Ok(Some((i, self.q.signed_power(self.weight(i))?))),
            _ => Ok(None),
        }
    }

    pub(super) fn tensor_action(
        &self,
        other: &Self,
        g: Generator,
        a: usize,
        b: usize,
    ) -> Result<PairVector, QuantumGroupError> {
        let mut sum = BTreeMap::new();
        match g {
            Generator::E => {
                if let Some((i, x)) = self.action(g, a)? {
                    sum.insert((i, b), x);
                }
                if let Some((j, x)) = other.action(g, b)? {
                    sum.insert((a, j), x.mul(&self.q.signed_power(self.weight(a))?)?);
                }
            }
            Generator::F => {
                if let Some((i, x)) = self.action(g, a)? {
                    sum.insert((i, b), x.mul(&self.q.signed_power(-other.weight(b))?)?);
                }
                if let Some((j, x)) = other.action(g, b)? {
                    sum.insert((a, j), x);
                }
            }
            Generator::K => {
                sum.insert(
                    (a, b),
                    self.q.signed_power(self.weight(a) + other.weight(b))?,
                );
            }
        }
        Ok(sum)
    }

    /// Norms for the diagonal contravariant form E*=KF, K*=K over real q > 0.
    pub(super) fn norms(&self) -> Result<Vec<RationalFunction>, QuantumGroupError> {
        let mut norms = vec![RationalFunction::one()];
        for i in 1..self.dimension() {
            let numerator = number(i64::from(self.highest_weight) - i as i64 + 1, &self.q)?;
            let denominator =
                number(i as i64, &self.q)?.mul(&self.q.signed_power(self.weight(i))?)?;
            norms.push(norms[i - 1].mul(&numerator)?.div(&denominator)?);
        }
        Ok(norms)
    }

    fn generator_matrix(&self, g: Generator) -> Result<SymbolicExprMatrix, QuantumGroupError> {
        let mut terms = Vec::new();
        for i in 0..self.dimension() {
            if let Some((j, x)) = self.action(g, i)? {
                terms.push((j, i, x.to_expr()?));
            }
        }
        Ok(SymbolicExprMatrix::from_triplets(
            self.dimension(),
            self.dimension(),
            terms,
        )?)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Generator {
    E,
    F,
    K,
}

pub(super) type PairVector = BTreeMap<(usize, usize), RationalFunction>;
