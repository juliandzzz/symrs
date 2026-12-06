use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::{
    HighPrecisionComplex, HighPrecisionError, MAX_NUMERIC_POWER_EXPONENT, MAX_NUMERIC_RATIONAL_BITS,
};
use crate::{Expr, ExprView, Symbol};

use super::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    PRODUCT_LOG_HEADS,
};

#[derive(Clone)]
pub(super) struct ExactComplex {
    pub(super) real: BigRational,
    pub(super) imaginary: BigRational,
}

impl ExactComplex {
    fn zero() -> Self {
        Self {
            real: BigRational::zero(),
            imaginary: BigRational::zero(),
        }
    }

    fn one() -> Self {
        Self {
            real: BigRational::one(),
            imaginary: BigRational::zero(),
        }
    }

    fn from_numeric(value: &HighPrecisionComplex) -> Self {
        Self {
            real: value.real().to_rational(),
            imaginary: value.imaginary().to_rational(),
        }
    }

    pub(super) fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    fn checked_add(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let value = Self {
            real: &self.real + &other.real,
            imaginary: &self.imaginary + &other.imaginary,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_mul(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let value = Self {
            real: &self.real * &other.real - &self.imaginary * &other.imaginary,
            imaginary: &self.real * &other.imaginary + &self.imaginary * &other.real,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_div(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let denominator = &other.real * &other.real + &other.imaginary * &other.imaginary;
        if denominator.is_zero() {
            return Err(HighPrecisionError::DivisionByZero.into());
        }
        let value = Self {
            real: (&self.real * &other.real + &self.imaginary * &other.imaginary) / &denominator,
            imaginary: (&self.imaginary * &other.real - &self.real * &other.imaginary)
                / denominator,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_pow(&self, exponent: &BigInt) -> Result<Self, NumericEvaluationError> {
        if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            });
        }
        if exponent.is_zero() {
            return Ok(Self::one());
        }
        let mut count = exponent
            .abs()
            .to_u32()
            .ok_or(NumericEvaluationError::ResourceLimit {
                resource: "exact guard exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            })?;
        let mut base = if exponent.is_negative() {
            Self::one().checked_div(self)?
        } else {
            self.clone()
        };
        let mut result = Self::one();
        while count != 0 {
            if count & 1 == 1 {
                result = result.checked_mul(&base)?;
            }
            count >>= 1;
            if count != 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Ok(result)
    }

    fn check_size(&self) -> Result<(), NumericEvaluationError> {
        if self.real.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.real.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.imaginary.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.imaginary.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
        {
            return Err(HighPrecisionError::RationalTooLarge.into());
        }
        Ok(())
    }
}

pub(super) struct ExactEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    nodes: usize,
    memo: HashMap<Expr, Option<ExactComplex>>,
}

impl<'a> ExactEvaluator<'a> {
    pub(super) fn new(bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>) -> Self {
        Self {
            bindings,
            nodes: 0,
            memo: HashMap::new(),
        }
    }

    pub(super) fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        self.evaluate_inner(expression, 0)
    }

    fn evaluate_inner(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.nodes += 1;
        if self.nodes > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let result = match expression.view() {
            ExprView::Rational(value) => Some(ExactComplex {
                real: value.clone(),
                imaginary: BigRational::zero(),
            }),
            ExprView::Symbol(symbol) => Some(ExactComplex::from_numeric(
                self.bindings.get(symbol).ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?,
            )),
            ExprView::Add(terms) => {
                let mut sum = ExactComplex::zero();
                for term in terms {
                    let Some(value) = self.evaluate_inner(term, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    sum = sum.checked_add(&value)?;
                }
                Some(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = ExactComplex::one();
                for factor in factors {
                    let Some(value) = self.evaluate_inner(factor, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    product = product.checked_mul(&value)?;
                }
                Some(product)
            }
            ExprView::Pow { base, exponent } => {
                let Some(value) = self.evaluate_inner(base, depth + 1)? else {
                    self.memo.insert(expression.clone(), None);
                    return Ok(None);
                };
                Some(value.checked_pow(exponent)?)
            }
            ExprView::RationalPow { .. } => None,
            ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => {
                Some(ExactComplex {
                    real: BigRational::zero(),
                    imaginary: BigRational::one(),
                })
            }
            ExprView::Function { function, args }
                if PRODUCT_LOG_HEADS.contains(&function.name()) =>
            {
                let arg = match args {
                    [x] => Some(x),
                    [n, x] => self
                        .evaluate_inner(n, depth + 1)?
                        .filter(ExactComplex::is_zero)
                        .map(|_| x),
                    _ => None,
                };
                match arg {
                    Some(x) => self
                        .evaluate_inner(x, depth + 1)?
                        .filter(ExactComplex::is_zero),
                    None => None,
                }
            }
            ExprView::Function { .. } => None,
        };
        if let Some(value) = &result {
            value.check_size()?;
        }
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }
}
