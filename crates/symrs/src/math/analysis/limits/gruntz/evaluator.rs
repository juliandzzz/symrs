//! Exact jet expansion and source-domain checks for one approach side.

use std::cmp::Ordering::{self, Equal, Greater};

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::MAX_TAYLOR_SERIES_POWER_EXPONENT;
use crate::{Expr, ExprView, Symbol};

use super::coefficient::{
    Coefficients, coefficient_power, constant_exp, constant_log, power_in_domain,
};
use super::jet::Jet;
use super::scale::Scale;
use super::{Failure, Result};

const MAX_EXPANSION_DEPTH: usize = 64;

pub(super) struct Evaluator<'a> {
    variable: &'a Symbol,
    local_sign: i8,
    order: usize,
    used_singular_scale: bool,
    work: usize,
    has_parameters: bool,
    coefficients: &'a Coefficients,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(
        variable: &'a Symbol,
        local_sign: i8,
        work: usize,
        has_parameters: bool,
        coefficients: &'a Coefficients,
    ) -> Self {
        Self {
            variable,
            local_sign,
            order: 0,
            used_singular_scale: false,
            work,
            has_parameters,
            coefficients,
        }
    }

    pub(super) fn refine(&mut self, max_order: usize) -> bool {
        if self.order >= max_order {
            return false;
        }
        self.order = (2 * self.order).max(1).min(max_order);
        true
    }

    pub(super) fn expansion_metadata(&self) -> (usize, bool) {
        (self.order, self.used_singular_scale || self.has_parameters)
    }

    pub(super) fn expand_for_limit(&mut self, expression: &Expr) -> Result<(Jet, bool)> {
        match self.expand_node(expression, 0) {
            Ok(jet) => Ok((jet, false)),
            Err(Failure::Unsupported) if self.has_parameters => {
                if let ExprView::Function {
                    function,
                    args: [argument],
                } = expression.view()
                    && function.name() == "exp"
                {
                    Ok((self.expand_node(argument, 0)?, true))
                } else {
                    Err(Failure::Unsupported)
                }
            }
            Err(failure) => Err(failure),
        }
    }

    pub(super) fn sign(&self, jet: &Jet) -> Result<Ordering> {
        match jet.leading()? {
            Some((_, coefficient)) => match self.coefficients.sign(coefficient)? {
                Equal => Err(Failure::Unknown),
                sign => Ok(sign),
            },
            None => Ok(Equal),
        }
    }

    fn spend(&mut self, cost: usize) -> Result<()> {
        self.work = self.work.checked_sub(cost).ok_or(Failure::ResourceLimit)?;
        Ok(())
    }

    pub(super) fn expand(&mut self, expression: &Expr) -> Result<Jet> {
        self.expand_node(expression, 0)
    }

    fn expand_node(&mut self, expression: &Expr, depth: usize) -> Result<Jet> {
        if depth == MAX_EXPANSION_DEPTH {
            return Err(Failure::ResourceLimit);
        }
        self.spend(1)?;
        let next = depth + 1;
        match expression.view() {
            ExprView::Rational(coefficient) => Ok(Jet::constant(Expr::from_normalized_rational(
                coefficient.clone(),
            ))),
            ExprView::Symbol(symbol) if symbol == self.variable => Ok(Jet::term(
                Scale::power(-Q::one()),
                Expr::integer(self.local_sign),
            )),
            ExprView::Symbol(symbol) => Ok(Jet::constant(Expr::symbol(symbol.name()))),
            ExprView::Add(terms) => {
                let mut sum = Jet::default();
                for term in terms {
                    let term = self.expand_node(term, next)?;
                    self.add(&mut sum, term)?;
                }
                Ok(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = Jet::constant(Expr::integer(1));
                for factor in factors {
                    let factor = self.expand_node(factor, next)?;
                    product = self.multiply(&product, &factor)?;
                }
                Ok(product)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.expand_node(base, next)?;
                self.power(base, &Q::from_integer(exponent.clone()))
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.expand_node(base, next)?;
                self.power(base, exponent)
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("exp", [argument]) => {
                    let argument = self.expand_node(argument, next)?;
                    self.exp(argument)
                }
                ("log", [argument]) => {
                    let argument = self.expand_node(argument, next)?;
                    self.log(argument)
                }
                ("sin", [argument]) if self.has_parameters => {
                    let argument = self.expand_node(argument, next)?;
                    if argument
                        .extent()
                        .is_some_and(|extent| extent >= &Scale::default())
                    {
                        return Err(Failure::Unsupported);
                    }
                    self.taylor(&argument, Taylor::Sin)
                }
                ("real_power", [base, exponent]) => {
                    let base = self.expand_node(base, next)?;
                    let log = self.log(base)?;
                    let exponent = self.expand_node(exponent, next)?;
                    let argument = self.multiply(&log, &exponent)?;
                    self.exp(argument)
                }
                _ => Err(Failure::Unsupported),
            },
        }
    }

    pub(super) fn add(&mut self, sum: &mut Jet, other: Jet) -> Result<()> {
        if let Some(remainder) = other.remainder {
            sum.truncate(remainder);
        }
        for (scale, coefficient) in other.terms {
            self.spend(coefficient.node_count())?;
            sum.insert(scale, coefficient);
        }
        Ok(())
    }

    pub(super) fn multiply(&mut self, left: &Jet, right: &Jet) -> Result<Jet> {
        let mut product = Jet::default();
        let (Some(left_extent), Some(right_extent)) = (left.extent(), right.extent()) else {
            return Ok(product);
        };
        if let Some(remainder) = &left.remainder {
            product.truncate(remainder.product(right_extent));
        }
        if let Some(remainder) = &right.remainder {
            product.truncate(remainder.product(left_extent));
        }
        for (left_scale, left_coefficient) in &left.terms {
            for (right_scale, right_coefficient) in &right.terms {
                self.spend(
                    left_coefficient.node_count()
                        + right_coefficient.node_count()
                        + left_scale.exponential.0.len()
                        + right_scale.exponential.0.len(),
                )?;
                product.insert(
                    left_scale.product(right_scale),
                    Expr::mul([left_coefficient.clone(), right_coefficient.clone()]),
                );
            }
        }
        Ok(product)
    }

    pub(super) fn relative_tail(
        &mut self,
        tail: &Jet,
        scale: &Scale,
        coefficient: &Expr,
    ) -> Result<Jet> {
        let inverse = -Q::one();
        self.multiply(
            tail,
            &Jet::term(
                scale.raised(&inverse),
                coefficient_power(coefficient, &inverse),
            ),
        )
    }

    fn power(&mut self, mut base: Jet, exponent: &Q) -> Result<Jet> {
        if exponent.numer().abs() > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
            return Err(Failure::ResourceLimit);
        }
        if self.has_parameters && exponent.is_integer() && exponent.is_positive() {
            let power = exponent
                .numer()
                .to_u32()
                .expect("bounded positive exponent");
            return self.integer_power(base, power);
        }
        let leading = base.leading()?;
        if leading.is_none() {
            return if exponent.is_positive() {
                Ok(base)
            } else {
                Err(Failure::OutsideDomain)
            };
        };
        if exponent.is_integer() {
            let (_, coefficient) = leading.expect("nonzero base has a leading term");
            if !self.coefficients.nonzero(coefficient)? {
                return Err(Failure::Unknown);
            }
        } else if !power_in_domain(self.sign(&base)?, exponent) {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = base
            .terms
            .pop_last()
            .expect("nonzero base has a leading term");
        let relative = self.relative_tail(&base, &scale, &coefficient)?;
        let factor = Jet::term(
            scale.raised(exponent),
            coefficient_power(&coefficient, exponent),
        );
        let series = self.taylor(&relative, Taylor::Binomial(exponent))?;
        self.multiply(&factor, &series)
    }

    fn integer_power(&mut self, mut base: Jet, mut exponent: u32) -> Result<Jet> {
        let mut result = Jet::constant(Expr::integer(1));
        while exponent != 0 {
            if exponent % 2 == 1 {
                result = self.multiply(&result, &base)?;
            }
            exponent /= 2;
            if exponent != 0 {
                base = self.multiply(&base, &base)?;
            }
        }
        Ok(result)
    }

    fn exp(&mut self, mut argument: Jet) -> Result<Jet> {
        let one = Scale::default();
        if argument
            .remainder
            .as_ref()
            .is_some_and(|bound| bound >= &one)
        {
            return Err(Failure::NeedMoreTerms);
        }
        let significant = argument.terms.split_off(&one);
        let mut scale = Scale::default();
        let mut coefficient = Expr::integer(1);
        for (growth, value) in significant {
            if growth == one {
                coefficient = constant_exp(value);
            } else if growth.exponential.0.is_empty()
                && growth.power.is_positive()
                && growth.logarithm.is_zero()
            {
                let coefficient = value.as_rational().ok_or(Failure::Unsupported)?.clone();
                scale.exponential.insert(growth.power, coefficient);
            } else if growth == Scale::logarithm() {
                scale.power = value.as_rational().ok_or(Failure::Unsupported)?.clone();
            } else {
                return Err(Failure::Unsupported);
            }
        }
        self.used_singular_scale |= scale != one;
        let series = self.taylor(&argument, Taylor::Exp)?;
        self.multiply(&Jet::term(scale, coefficient), &series)
    }

    fn log(&mut self, mut argument: Jet) -> Result<Jet> {
        if self.sign(&argument)? != Greater {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = argument
            .terms
            .pop_last()
            .expect("positive argument has a leading term");
        self.used_singular_scale |= scale != Scale::default();
        if !scale.logarithm.is_zero() {
            return Err(Failure::Unsupported);
        }
        let relative = self.relative_tail(&argument, &scale, &coefficient)?;
        let mut series = self.taylor(&relative, Taylor::Log1p)?;
        for (degree, coefficient) in scale.exponential.0 {
            series.insert(
                Scale::power(degree),
                Expr::from_normalized_rational(coefficient),
            );
        }
        series.insert(
            Scale::logarithm(),
            Expr::from_normalized_rational(scale.power),
        );
        series.insert(Scale::default(), constant_log(coefficient));
        Ok(series)
    }

    fn taylor(&mut self, correction: &Jet, function: Taylor<'_>) -> Result<Jet> {
        let mut coefficient = Q::one();
        let unit = || Jet::constant(Expr::integer(1));
        let mut series = if matches!(function, Taylor::Log1p | Taylor::Sin) {
            Jet::default()
        } else {
            unit()
        };
        let Some(extent) = correction.extent() else {
            return Ok(series);
        };
        assert!(
            extent < &Scale::default(),
            "analytic correction must vanish"
        );
        let mut power = unit();
        for k in 1..=self.order + 1 {
            let n = Q::from_integer(k.into());
            coefficient = match function {
                Taylor::Exp | Taylor::Sin => coefficient / &n,
                Taylor::Log1p => {
                    Q::from_integer(if k % 2 == 0 { (-1).into() } else { 1.into() }) / &n
                }
                Taylor::Binomial(exponent) => coefficient * (exponent + (Q::one() - &n)) / &n,
            };
            if coefficient.is_zero() {
                break;
            }
            if k > self.order {
                // It is cheaper to prune before multiplying by another correction.
                series.truncate(extent.raised(&n));
                break;
            }
            power = self.multiply(&power, correction)?;
            let term = self.multiply(
                &power,
                &Jet::constant(Expr::from_normalized_rational(coefficient.clone())),
            )?;
            if !matches!(function, Taylor::Sin) || k % 2 == 1 {
                let sign = if matches!(function, Taylor::Sin) && k % 4 == 3 {
                    -1
                } else {
                    1
                };
                let term = if sign < 0 {
                    self.multiply(&term, &Jet::constant(Expr::integer(sign)))?
                } else {
                    term
                };
                self.add(&mut series, term)?;
            }
        }
        Ok(series)
    }
}

enum Taylor<'a> {
    Exp,
    Sin,
    Log1p,
    Binomial(&'a Q),
}
