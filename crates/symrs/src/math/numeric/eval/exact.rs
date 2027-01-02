use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_traits::Signed;
use symrs_algebra::{GaussianRational, GaussianRationalError};

use crate::math::{
    HighPrecisionComplex, HighPrecisionError, MAX_NUMERIC_POWER_EXPONENT, MAX_NUMERIC_RATIONAL_BITS,
};
use crate::{Expr, ExprView, Symbol};

use super::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    PRODUCT_LOG_HEADS,
};

impl From<GaussianRationalError> for NumericEvaluationError {
    fn from(error: GaussianRationalError) -> Self {
        match error {
            GaussianRationalError::Cancelled(error) => Self::Cancelled(error),
            GaussianRationalError::BitBudgetExceeded { .. } => {
                HighPrecisionError::RationalTooLarge.into()
            }
            GaussianRationalError::DivisionByZero
            | GaussianRationalError::InvalidRationalComponent => {
                HighPrecisionError::DivisionByZero.into()
            }
            GaussianRationalError::UnsupportedExpression => {
                Self::UndeterminedDomainPredicate("exact guard".to_owned())
            }
        }
    }
}

pub(super) struct ExactEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    nodes: usize,
    memo: HashMap<Expr, Option<GaussianRational>>,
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
    ) -> Result<Option<GaussianRational>, NumericEvaluationError> {
        self.evaluate_inner(expression, 0)
    }

    fn evaluate_inner(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<GaussianRational>, NumericEvaluationError> {
        crate::check_cancelled()?;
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
            ExprView::Rational(value) => Some(GaussianRational::from_rational(value.clone())?),
            ExprView::Symbol(symbol) => {
                let value = self.bindings.get(symbol).ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?;
                Some(GaussianRational::new(
                    value.real().to_rational(),
                    value.imaginary().to_rational(),
                )?)
            }
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                let add = matches!(expression.view(), ExprView::Add(_));
                let mut acc = if add {
                    GaussianRational::zero()
                } else {
                    GaussianRational::one()
                };
                for term in terms {
                    let Some(value) = self.evaluate_inner(term, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    acc = if add { acc + value } else { acc * value };
                    acc.check_bits(MAX_NUMERIC_RATIONAL_BITS)?;
                }
                Some(acc)
            }
            ExprView::Pow { base, exponent } => {
                let Some(value) = self.evaluate_inner(base, depth + 1)? else {
                    self.memo.insert(expression.clone(), None);
                    return Ok(None);
                };
                if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
                    return Err(NumericEvaluationError::ResourceLimit {
                        resource: "exact guard exponent",
                        limit: MAX_NUMERIC_POWER_EXPONENT as usize,
                    });
                }
                Some(value.checked_pow(exponent, Some(MAX_NUMERIC_RATIONAL_BITS))?)
            }
            ExprView::RationalPow { .. } => None,
            ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => {
                Some(GaussianRational::imaginary_unit())
            }
            ExprView::Function { function, args }
                if PRODUCT_LOG_HEADS.contains(&function.name()) =>
            {
                let arg = match args {
                    [x] => Some(x),
                    [n, x] => self
                        .evaluate_inner(n, depth + 1)?
                        .filter(GaussianRational::is_zero)
                        .map(|_| x),
                    _ => None,
                };
                match arg {
                    Some(x) => self
                        .evaluate_inner(x, depth + 1)?
                        .filter(GaussianRational::is_zero),
                    None => None,
                }
            }
            ExprView::Function { .. } => None,
        };
        if let Some(value) = &result {
            value.check_bits(MAX_NUMERIC_RATIONAL_BITS)?;
        }
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }
}
