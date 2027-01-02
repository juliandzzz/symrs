#![allow(clippy::mutable_key_type)] // Expr caches a derived hash without affecting equality.

use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, SeriesError, TaylorSeries,
    taylor_series,
};
use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

use super::super::series::canonical_domain_conditions;
use super::data::{INFINITY, LaurentData, add_laurent, multiply_laurent, normalized_data, to_i32};
use super::powers::{PowerBranch, even_denominator, power_laurent, rational_power_series};
use super::{LaurentError, LaurentSeries};

pub(super) struct LaurentEvaluator<'a> {
    variable: &'a Symbol,
    recurrence_order: usize,
    coordinate: Option<(i64, bool)>,
    memo: HashMap<Expr, LaurentData>,
    pub(super) function_domain_conditions: BTreeSet<DomainCondition>,
}

impl<'a> LaurentEvaluator<'a> {
    pub(super) fn new(variable: &'a Symbol, recurrence_order: usize) -> Self {
        Self {
            variable,
            recurrence_order,
            memo: HashMap::new(),
            function_domain_conditions: BTreeSet::new(),
            coordinate: None,
        }
    }
    pub(super) fn ramified(mut self, scale: usize, left: bool) -> Self {
        self.coordinate = Some((scale as i64, left));
        self
    }

    pub(super) fn evaluate_series(
        mut self,
        expression: &Expr,
        order: usize,
        source_domain_conditions: Vec<DomainCondition>,
    ) -> Result<LaurentSeries, LaurentError> {
        let expansion = self.evaluate(expression)?;
        let mut pending = source_domain_conditions.clone();
        pending.extend(self.function_domain_conditions.iter().cloned());
        self.verify_domain_conditions(&mut pending)?;

        self.finish(expansion, order, source_domain_conditions)
    }

    fn finish(
        self,
        expansion: LaurentData,
        order: usize,
        source_domain_conditions: Vec<DomainCondition>,
    ) -> Result<LaurentSeries, LaurentError> {
        let lowest_exponent = if expansion.lower_bound == INFINITY {
            0
        } else {
            to_i32(expansion.lower_bound.min(0))?
        };
        let coefficients = expansion.retained(order)?;
        let function_domain_conditions = self
            .function_domain_conditions
            .into_iter()
            .collect::<Vec<_>>();
        let domain_conditions = canonical_domain_conditions(
            source_domain_conditions
                .iter()
                .chain(function_domain_conditions.iter())
                .cloned(),
        );
        Ok(LaurentSeries {
            variable: self.variable.clone(),
            order,
            lowest_exponent,
            coefficients,
            source_domain_conditions,
            function_domain_conditions,
            domain_conditions,
        })
    }
    pub(super) fn evaluate(&mut self, expr: &Expr) -> Result<LaurentData, LaurentError> {
        crate::check_cancelled()?;
        if let Some(value) = self.memo.get(expr) {
            return Ok(value.clone());
        }
        let result = match expr.view() {
            ExprView::Rational(value) => LaurentData::rational(value.clone()),
            ExprView::Symbol(symbol) if symbol == self.variable => {
                let (degree, left) = self.coordinate.unwrap_or((1, false));
                LaurentData::coordinate(degree, left)
            }
            ExprView::Symbol(symbol) => {
                return Err(LaurentError::UnsupportedSymbol {
                    symbol: symbol.name().to_owned(),
                });
            }
            ExprView::Add(terms) => {
                let mut result = LaurentData::zero();
                for term in terms {
                    result = add_laurent(&result, &self.evaluate(term)?)?;
                }
                result
            }
            ExprView::Mul(factors) => {
                let mut result = LaurentData::one();
                for factor in factors {
                    result = multiply_laurent(&result, &self.evaluate(factor)?)?;
                }
                result
            }
            ExprView::Pow { base, exponent } => {
                power_laurent(&self.evaluate(base)?, exponent, self.recurrence_order)?
            }
            ExprView::RationalPow { base, exponent } => {
                let branch = if self.coordinate.is_some() {
                    PowerBranch::Rational
                } else {
                    PowerBranch::Laurent
                };
                rational_power_series(
                    &self.evaluate(base)?,
                    exponent,
                    self.recurrence_order,
                    branch,
                )?
            }
            ExprView::Function { function, args } => self.evaluate_function(function, args)?,
        };
        let result =
            if result.coefficients.is_empty() && !result.exact() && super::zero_identity(expr) {
                LaurentData::zero()
            } else {
                result
            };
        self.memo.insert(expr.clone(), result.clone());
        Ok(result)
    }

    fn evaluate_function(
        &mut self,
        function: &FunctionSymbol,
        args: &[Expr],
    ) -> Result<LaurentData, LaurentError> {
        let name = function.name();
        if self.coordinate.is_some() {
            match (name, args) {
                ("sqrt" | "Sqrt", [base]) => {
                    self.function_domain_conditions
                        .insert(DomainCondition::predicate(
                            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                            [base.clone()],
                        ));
                    let exponent = BigRational::new(1.into(), 2.into());
                    return rational_power_series(
                        &self.evaluate(base)?,
                        &exponent,
                        self.recurrence_order,
                        PowerBranch::Rational,
                    );
                }
                ("real_power", [base, exponent]) if let Some(value) = exponent.as_rational() => {
                    self.function_domain_conditions
                        .insert(DomainCondition::predicate(
                            REAL_POWER_DOMAIN_PREDICATE,
                            [base.clone(), exponent.clone()],
                        ));
                    return rational_power_series(
                        &self.evaluate(base)?,
                        value,
                        self.recurrence_order,
                        PowerBranch::Positive,
                    );
                }
                _ => {}
            }
        }
        if !matches!(name, "exp" | "log" | "sin" | "cos") {
            return Err(LaurentError::UnsupportedFunction {
                function: name.to_owned(),
            });
        }
        if args.len() != 1 {
            return Err(LaurentError::Taylor(
                SeriesError::UnsupportedFunctionArity {
                    function: name.to_owned(),
                    expected: 1,
                    actual: args.len(),
                },
            ));
        }
        let argument = &args[0];
        let data = self.evaluate(argument)?;
        if data.known_through < 0 && data.coefficients.is_empty() {
            return Err(LaurentError::InsufficientExpansionOrder {
                requested: 0,
                maximum: to_i32(data.known_through)?,
            });
        }
        if let Some((degree, _)) = data.coefficients.first()
            && *degree < 0
        {
            let valuation = to_i32(*degree)?;
            if name == "log" {
                return Err(LaurentError::UnsupportedLogarithmicSingularity {
                    valuation: Some(valuation),
                });
            }
            return Err(LaurentError::UnsupportedEssentialSingularity {
                function: name.to_owned(),
                valuation,
            });
        }
        if name == "log" && data.coefficient(0).is_zero() {
            return Err(LaurentError::UnsupportedLogarithmicSingularity {
                valuation: data.valuation().and_then(|(v, _)| i32::try_from(v).ok()),
            });
        }
        let order = if data.exact() {
            self.recurrence_order
        } else {
            usize::try_from(data.known_through.max(0).min(self.recurrence_order as i64))
                .expect("bounded order")
        };
        let polynomial = expansion_to_polynomial(&data, self.variable, order);
        let function_expr = Expr::apply(name, [polynomial]);
        let series = taylor_series(&function_expr, self.variable, order)?;
        if name == "log" {
            self.function_domain_conditions
                .insert(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [argument.clone()],
                ));
        }
        Ok(function_data(name, &data, &series))
    }

    fn guard_value(
        &mut self,
        expr: &Expr,
        condition: &DomainCondition,
    ) -> Result<LaurentData, LaurentError> {
        let data = self.evaluate(expr).map_err(|error| match error {
            LaurentError::Cancelled(_)
            | LaurentError::Taylor(SeriesError::Cancelled(_))
            | LaurentError::LeadingTermUndetermined { .. }
            | LaurentError::InsufficientExpansionOrder { .. } => error,
            _ => uncertified(condition),
        })?;
        if data.coefficients.is_empty() && !data.exact() {
            return Err(data.undetermined_leading_term());
        }
        Ok(data)
    }

    pub(super) fn verify_domain_conditions(
        &mut self,
        pending: &mut Vec<DomainCondition>,
    ) -> Result<(), LaurentError> {
        let mut checked = BTreeSet::new();
        loop {
            while let Some(condition) = pending.pop() {
                crate::check_cancelled()?;
                if !checked.insert(condition.clone()) {
                    continue;
                }
                match &condition {
                    DomainCondition::NonZero(expr) => {
                        let data = self.guard_value(expr, &condition)?;
                        if data.valuation().is_none() {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(expr.domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
                    {
                        let data = self.guard_value(&args[0], &condition)?;
                        let positive = data
                            .valuation()
                            .is_some_and(|(v, c)| v % 2 == 0 && c.is_positive());
                        if !positive {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                            && args.len() == 1 =>
                    {
                        let sign = self.evaluate(&args[0])?.two_sided_sign()?;
                        if !matches!(sign, Some(Ordering::Equal | Ordering::Greater)) {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                            && args.len() == 2
                            && args[1].as_rational().is_some() =>
                    {
                        let exponent = args[1].as_rational().expect("matched rational exponent");
                        let valid = match self.evaluate(&args[0])?.two_sided_sign()? {
                            Some(Ordering::Equal) => exponent.is_positive(),
                            Some(Ordering::Greater) => true,
                            Some(Ordering::Less) | None => !even_denominator(exponent),
                        };
                        if !valid {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                        pending.extend(args[1].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, .. } => {
                        return Err(LaurentError::UnsupportedDomainPredicate {
                            name: name.to_string(),
                        });
                    }
                }
                pending.extend(self.function_domain_conditions.iter().cloned());
            }
            let new = self
                .function_domain_conditions
                .iter()
                .filter(|c| !checked.contains(*c))
                .cloned()
                .collect::<Vec<_>>();
            if new.is_empty() {
                return Ok(());
            }
            pending.extend(new);
        }
    }
}

fn function_data(name: &str, argument: &LaurentData, series: &TaylorSeries) -> LaurentData {
    let coefficients = series
        .coefficients()
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .map(|(degree, coefficient)| (degree as i64, coefficient.clone()))
        .collect::<Vec<_>>();
    let exact = argument.exact_constant();
    let lower = if exact {
        coefficients.first().map_or(INFINITY, |(degree, _)| *degree)
    } else {
        match name {
            "sin" => argument.lower_bound.max(1),
            "log" => 1,
            _ => 0,
        }
    };
    normalized_data(
        lower,
        if exact {
            INFINITY
        } else {
            series.order() as i64
        },
        coefficients,
    )
}

fn expansion_to_polynomial(data: &LaurentData, variable: &Symbol, order: usize) -> Expr {
    let x = Expr::symbol(variable.name());
    let terms = data
        .coefficients
        .iter()
        .filter(|(degree, _)| *degree >= 0 && *degree <= order as i64)
        .map(|(degree, c)| {
            let degree = *degree;
            let coeff = Expr::from_normalized_rational(c.clone());
            if degree == 0 {
                coeff
            } else {
                let power = Expr::pow(x.clone(), BigInt::from(degree)).expect("positive power");
                Expr::mul([coeff, power])
            }
        });
    Expr::add(terms)
}

fn uncertified(condition: &DomainCondition) -> LaurentError {
    LaurentError::UncertifiedDomainCondition {
        condition: format!("{condition:?}"),
    }
}
