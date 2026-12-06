//! Bounded real scalar expression evaluation.

mod product_log;

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::expr::REAL_RATIONAL_POWER_DOMAIN_PREDICATE;
use symrs_core::{
    ARCCOT_FUNCTION_NAME, ARCCOTH_FUNCTION_NAME, ARCTAN_FUNCTION_NAME, ARCTANH_FUNCTION_NAME,
    ExactConstant, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
};

const REAL_POSITIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_positive";
const REAL_NONNEGATIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_nonnegative";
const REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE: &str = "symrs::math::real_closed_unit_interval";

use super::{Error, RealBall, Result};
use crate::high_precision::BinaryPrecision;
use crate::{DomainCondition, Expr, ExprView, Symbol};

/// Resource limits for [`evaluate_expr`]. Visits include guard
/// expressions and repeated occurrences in a shared expression DAG.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BallEvalLimits {
    max_visits: usize,
    max_depth: usize,
    max_exponent: u32,
    max_value_bits: u64,
}

impl Default for BallEvalLimits {
    fn default() -> Self {
        Self {
            max_visits: 16_384,
            max_depth: 128,
            max_exponent: 1024,
            max_value_bits: 16_384,
        }
    }
}

impl BallEvalLimits {
    #[must_use]
    pub const fn with_max_visits(mut self, max_visits: usize) -> Self {
        self.max_visits = max_visits;
        self
    }

    /// The recursive evaluator never descends past 256 edges.
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = if max_depth > 256 { 256 } else { max_depth };
        self
    }

    #[must_use]
    pub const fn with_max_exponent(mut self, max_exponent: u32) -> Self {
        self.max_exponent = max_exponent;
        self
    }

    #[must_use]
    pub const fn with_max_value_bits(mut self, max_value_bits: u64) -> Self {
        self.max_value_bits = max_value_bits;
        self
    }
}

/// Encloses a closed, exact real expression with default resource limits.
pub fn enclose_expr(expression: &Expr, precision: BinaryPrecision) -> Result<RealBall> {
    evaluate_expr(
        expression,
        precision,
        &BTreeMap::new(),
        BallEvalLimits::default(),
    )
}

/// Encloses every value on the product of the supplied symbol intervals.
/// Supports rational literals, sums, products, integer and constant rational
/// powers, the exact constants π and e, and the named elementary real functions.
/// Nonzero, sign, real rational-power, and unit-interval guards are certified
/// on the entire input; other predicates fail closed.
pub fn evaluate_expr(
    expression: &Expr,
    precision: BinaryPrecision,
    bindings: &BTreeMap<Symbol, RealBall>,
    limits: BallEvalLimits,
) -> Result<RealBall> {
    Evaluator {
        precision,
        bindings,
        limits,
        remaining: limits.max_visits,
    }
    .evaluate(expression, 0)
}

struct Evaluator<'a> {
    precision: BinaryPrecision,
    bindings: &'a BTreeMap<Symbol, RealBall>,
    limits: BallEvalLimits,
    remaining: usize,
}

impl Evaluator<'_> {
    fn evaluate(&mut self, expression: &Expr, depth: usize) -> Result<RealBall> {
        if depth > self.limits.max_depth {
            return Err(Error::Limit("expression depth"));
        }
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(Error::Limit("expression visits"))?;
        let child_depth = depth + 1;
        for guard in expression.domain_conditions() {
            self.guard(guard, child_depth)?;
        }
        let value = match expression.view() {
            ExprView::Rational(r) => RealBall::from_rational(r, self.precision),
            ExprView::Symbol(symbol) => self
                .bindings
                .get(symbol)
                .cloned()
                .ok_or_else(|| Error::UnboundSymbol(symbol.clone()))?,
            ExprView::Add(terms) => self.fold(
                terms,
                child_depth,
                RealBall::zero(self.precision),
                RealBall::add,
            )?,
            ExprView::Mul(factors) => self.fold(
                factors,
                child_depth,
                RealBall::one(self.precision),
                RealBall::mul,
            )?,
            ExprView::Pow { base, exponent } => {
                let exponent = exponent.to_i32().ok_or(Error::Limit("power exponent"))?;
                let base = self.evaluate(base, child_depth)?;
                self.integer_power(&base, exponent)?
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.evaluate(base, child_depth)?;
                self.rational_power(&base, exponent)?
            }
            ExprView::Function { function, args } => {
                self.function(function.name(), args, child_depth)?
            }
        };
        self.check_size(&value)?;
        Ok(value)
    }

    fn guard(&mut self, guard: &DomainCondition, depth: usize) -> Result<()> {
        match guard {
            DomainCondition::NonZero(argument) => {
                if self.evaluate(argument, depth)?.contains_zero() {
                    return Err(Error::Domain(
                        "could not establish a nonzero expression guard",
                    ));
                }
                Ok(())
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (REAL_POSITIVE_DOMAIN_PREDICATE, [argument]) => {
                    if !self.evaluate(argument, depth)?.is_strictly_positive() {
                        return Err(Error::Domain(
                            "could not establish a strictly positive expression guard",
                        ));
                    }
                    Ok(())
                }
                (REAL_NONNEGATIVE_DOMAIN_PREDICATE, [argument]) => {
                    if self.evaluate(argument, depth)?.lower().is_negative() {
                        return Err(Error::Domain(
                            "could not establish a nonnegative expression guard",
                        ));
                    }
                    Ok(())
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let Some(exponent) = exponent.as_rational() else {
                        return Err(Error::UnsupportedExpression(name.to_string()));
                    };
                    let value = self.evaluate(base, depth)?;
                    let even_denominator = !exponent.denom().bit(0);
                    if (!exponent.is_positive() && value.contains_zero())
                        || (even_denominator && value.lower().is_negative())
                    {
                        return Err(Error::Domain(
                            "could not establish a real rational power expression guard",
                        ));
                    }
                    Ok(())
                }
                (REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]) => {
                    let value = self.evaluate(argument, depth)?;
                    if value.lower() < BigRational::from_integer((-1).into())
                        || value.upper() > BigRational::one()
                    {
                        return Err(Error::Domain(
                            "could not establish a closed unit interval expression guard",
                        ));
                    }
                    Ok(())
                }
                (REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]) => {
                    self.evaluate(argument, depth)?.require_open_unit_interval()
                }
                (REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]) => self
                    .evaluate(argument, depth)?
                    .require_outside_closed_unit_interval(),
                _ => Err(Error::UnsupportedExpression(name.to_string())),
            },
        }
    }

    fn fold(
        &mut self,
        children: &[Expr],
        depth: usize,
        mut accumulated: RealBall,
        op: fn(&RealBall, &RealBall) -> RealBall,
    ) -> Result<RealBall> {
        for child in children {
            accumulated = op(&accumulated, &self.evaluate(child, depth)?);
            self.check_size(&accumulated)?;
        }
        Ok(accumulated)
    }

    fn integer_power(&self, base: &RealBall, exponent: i32) -> Result<RealBall> {
        let power = exponent.unsigned_abs();
        if power > self.limits.max_exponent {
            return Err(Error::Limit("power exponent"));
        }
        let magnitude = if exponent < 0 {
            if base.contains_zero() {
                return Err(Error::Domain(
                    "negative power of an interval containing zero",
                ));
            }
            base.abs().lower().recip()
        } else {
            base.abs().upper()
        };
        if magnitude > BigRational::one() {
            let bits = magnitude
                .numer()
                .bits()
                .saturating_sub(magnitude.denom().bits())
                + 2;
            if bits.saturating_mul(u64::from(power)) > self.limits.max_value_bits {
                return Err(Error::Limit("power magnitude"));
            }
        }
        base.pow_i32(exponent)
    }

    fn rational_power(&self, base: &RealBall, exponent: &BigRational) -> Result<RealBall> {
        let limit = self.limits.max_exponent;
        let numerator = exponent
            .numer()
            .to_i32()
            .filter(|n| n.unsigned_abs() <= limit)
            .ok_or(Error::Limit("power exponent"))?;
        let denominator = exponent
            .denom()
            .to_u32()
            .filter(|d| *d <= limit)
            .ok_or(Error::Limit("power exponent"))?;
        if denominator == 2 {
            return self.integer_power(&base.sqrt()?, numerator);
        }
        if (numerator < 0 && base.contains_zero())
            || (denominator.is_multiple_of(2) && base.lower().is_negative())
        {
            return Err(Error::Domain("real rational power"));
        }
        let lo = Self::power_endpoint(base.lower(), exponent, numerator, base.precision())?;
        let hi = Self::power_endpoint(base.upper(), exponent, numerator, base.precision())?;
        let hull = lo.hull(&hi);
        Ok(if base.contains_zero() {
            hull.hull(&RealBall::zero(base.precision()))
        } else {
            hull
        })
    }

    fn power_endpoint(
        endpoint: BigRational,
        exponent: &BigRational,
        numerator: i32,
        precision: BinaryPrecision,
    ) -> Result<RealBall> {
        if endpoint.is_zero() {
            return Ok(RealBall::zero(precision));
        }
        let magnitude = RealBall::from_rational(&endpoint.abs(), precision);
        let power = magnitude
            .ln()?
            .mul(&RealBall::from_rational(exponent, precision))
            .exp()?;
        Ok(if endpoint.is_negative() && numerator % 2 != 0 {
            power.neg()
        } else {
            power
        })
    }

    fn function(&mut self, name: &str, args: &[Expr], depth: usize) -> Result<RealBall> {
        if args.is_empty() {
            match ExactConstant::from_name(name) {
                Some(ExactConstant::Pi) => return RealBall::pi(self.precision),
                Some(ExactConstant::EulerNumber) => return RealBall::e(self.precision),
                _ => {}
            }
        }
        if let ("ProductLog" | "productlog" | "product_log", [branch, argument]) = (name, args) {
            if !branch.as_rational().is_some_and(Zero::is_zero) {
                return Err(Error::UnsupportedExpression(format!(
                    "{name} branch other than zero"
                )));
            }
            self.evaluate(branch, depth)?;
            return product_log::enclose(&self.evaluate(argument, depth)?);
        }
        let [argument] = args else {
            return Err(Error::UnsupportedExpression(format!(
                "{name}/{}",
                args.len()
            )));
        };
        let value = self.evaluate(argument, depth)?;
        match name {
            "abs" => Ok(value.abs()),
            "sqrt" => value.sqrt(),
            "exp" => value.exp(),
            "log" | "ln" => value.ln(),
            "log_abs" => value.abs().ln(),
            "sin" => value.sin(),
            "cos" => value.cos(),
            "tan" => value.tan(),
            "cot" => value.cot(),
            "sec" => value.sec(),
            "csc" => value.csc(),
            ARCTAN_FUNCTION_NAME | "atan" => value.atan(),
            "ArcSin" | "arcsin" | "asin" => value.asin(),
            "ArcCos" | "arccos" | "acos" => value.acos(),
            ARCCOT_FUNCTION_NAME | "arccot" | "acot" => value.acot(),
            "ArcSec" | "arcsec" | "asec" => value.asec(),
            "ArcCsc" | "arccsc" | "acsc" => value.acsc(),
            "sinh" => value.sinh(),
            "cosh" => value.cosh(),
            "tanh" => value.tanh(),
            "coth" => value.coth(),
            "sech" => value.sech(),
            "csch" => value.csch(),
            "ArcSinh" | "arcsinh" | "asinh" => value.asinh(),
            "ArcCosh" | "arccosh" | "acosh" => value.acosh(),
            ARCTANH_FUNCTION_NAME | "arctanh" | "atanh" => value.atanh(),
            ARCCOTH_FUNCTION_NAME | "arccoth" | "acoth" => value.acoth(),
            "ArcSech" | "arcsech" | "asech" => value.asech(),
            "ProductLog" | "productlog" | "product_log" | "LambertW" | "lambertw" | "lambert_w" => {
                product_log::enclose(&value)
            }
            _ => Err(Error::UnsupportedExpression(name.to_owned())),
        }
    }

    fn check_size(&self, value: &RealBall) -> Result<()> {
        let limit = self.limits.max_value_bits;
        if [value.midpoint(), value.radius()]
            .into_iter()
            .any(|r| r.numer().bits() > limit || r.denom().bits() > limit)
        {
            return Err(Error::Limit("expression value bits"));
        }
        Ok(())
    }
}
