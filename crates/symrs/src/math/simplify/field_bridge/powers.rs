//! Split off integral factors of real powers on the original guarded domain.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

use super::{AtomTable, BridgeError};
use crate::{Expr, ExprView, check_cancelled};

pub(super) struct SplitPowers<'a> {
    atoms: &'a mut AtomTable,
    memo: HashMap<usize, Expr>,
}

impl<'a> SplitPowers<'a> {
    pub(super) fn new(atoms: &'a mut AtomTable) -> Self {
        Self {
            atoms,
            memo: HashMap::new(),
        }
    }

    pub(super) fn encode(&mut self, value: &Expr) -> Result<Expr, BridgeError> {
        check_cancelled()?;
        let id = value.value_node_id();
        if let Some(encoded) = self.memo.get(&id) {
            return Ok(encoded.clone());
        }
        let encoded = match value.view() {
            ExprView::Rational(_) => value.clone(),
            ExprView::Symbol(_) => self.atoms.encode_symbol(value),
            ExprView::Function { .. } => self.atoms.intern(value),
            ExprView::Add(terms) => Expr::add(self.encode_all(terms)?),
            ExprView::Mul(factors) => Expr::mul(self.encode_all(factors)?),
            ExprView::Pow { base, exponent } => self.integer_power(base, exponent)?,
            ExprView::RationalPow { base, exponent } => self.rational_power(base, exponent)?,
        };
        self.memo.insert(id, encoded.clone());
        Ok(encoded)
    }

    fn integer_power(&mut self, base: &Expr, exponent: &BigInt) -> Result<Expr, BridgeError> {
        check_cancelled()?;
        if exponent.is_zero() {
            return Ok(Expr::integer(1));
        }
        // Integer powers distribute over products and over already-defined real radicals.
        // For a reciprocal, the original guards imply every factor is nonzero.
        match base.view() {
            ExprView::Mul(factors) => Ok(Expr::mul(
                factors
                    .iter()
                    .map(|factor| self.integer_power(factor, exponent))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            ExprView::Pow {
                base,
                exponent: inner,
            } => self.integer_power(base, &(inner * exponent)),
            ExprView::RationalPow {
                base,
                exponent: inner,
            } => self.rational_power(base, &(inner * exponent)),
            _ => Ok(Expr::pow(self.encode(base)?, exponent.clone())?),
        }
    }

    fn rational_power(&mut self, base: &Expr, exponent: &BigRational) -> Result<Expr, BridgeError> {
        if exponent.is_integer() {
            return self.integer_power(base, &exponent.to_integer());
        }
        let integral = exponent.floor().to_integer();
        let fractional = Expr::pow_rational(
            base.clone(),
            exponent - BigRational::from_integer(integral.clone()),
        )?;
        let fraction = if fractional.as_rational().is_some() {
            fractional
        } else {
            self.atoms.intern(&fractional.without_conditions())
        };
        Ok(Expr::mul([self.integer_power(base, &integral)?, fraction]))
    }

    fn encode_all(&mut self, values: &[Expr]) -> Result<Vec<Expr>, BridgeError> {
        values.iter().map(|value| self.encode(value)).collect()
    }
}
