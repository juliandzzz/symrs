//! Bounded real and complex scalar expression evaluation.

#[cfg(test)]
mod complex_tests;
mod polynomial;
mod product_log;
mod special;

pub use polynomial::evaluate_polynomial;
pub use special::BallSpecial;

use std::collections::BTreeMap;

use num_bigint::BigInt;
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

use super::{ComplexBall, Error, RealBall, RealBallSpecialFunctions, Result};
use crate::high_precision::BinaryPrecision;
use crate::{DomainCondition, Expr, ExprView, Symbol};

/// Resource limits for real and complex expressions and polynomials. Visits include guard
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
            max_visits: 1_048_576,
            max_depth: 16_384,
            max_exponent: crate::high_precision::MAX_NUMERIC_POWER_EXPONENT,
            max_value_bits: 1_048_576,
        }
    }
}

impl BallEvalLimits {
    /// Removes evaluator budgets. Individual ball operations still enforce
    /// their own precision and representability constraints.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_visits: usize::MAX,
            max_depth: usize::MAX,
            max_exponent: u32::MAX,
            max_value_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_visits(mut self, max_visits: usize) -> Self {
        self.max_visits = max_visits;
        self
    }

    /// Sets the maximum number of edges from the root, including guard operands.
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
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
/// powers, π and e, elementary functions, zeta, gamma and log gamma,
/// integer-order polylogarithms, elliptic integrals, Bessel J, error functions and pFq.
/// Real odd roots permit negative bases; noninteger `principal_power` does not.
/// Nonzero, sign, gamma, real rational-power, and unit-interval guards are certified
/// on the entire input; other predicates fail closed.
pub fn evaluate_expr(
    expression: &Expr,
    precision: BinaryPrecision,
    bindings: &BTreeMap<Symbol, RealBall>,
    limits: BallEvalLimits,
) -> Result<RealBall> {
    Evaluator {
        precision,
        bindings: Bindings::Real(bindings),
        limits,
        remaining: limits.max_visits,
    }
    .evaluate(expression)?
    .into_real()
}

/// Encloses a closed expression on the complex plane with default budgets.
pub fn evaluate_complex_expr(expression: &Expr, precision: BinaryPrecision) -> Result<ComplexBall> {
    evaluate_complex_expr_with_limits(
        expression,
        precision,
        &BTreeMap::new(),
        BallEvalLimits::default(),
    )
}

/// Encloses an expression on a product of complex rectangles. Real guards still
/// require a real enclosure. Explicit principal powers use the upper lip of the
/// negative real axis; exact rational powers retain real odd-root semantics.
pub fn evaluate_complex_expr_with_limits(
    expression: &Expr,
    precision: BinaryPrecision,
    bindings: &BTreeMap<Symbol, ComplexBall>,
    limits: BallEvalLimits,
) -> Result<ComplexBall> {
    Evaluator {
        precision,
        bindings: Bindings::Complex(bindings),
        limits,
        remaining: limits.max_visits,
    }
    .evaluate(expression)
}

enum Bindings<'a> {
    Real(&'a BTreeMap<Symbol, RealBall>),
    Complex(&'a BTreeMap<Symbol, ComplexBall>),
}

struct Evaluator<'a> {
    precision: BinaryPrecision,
    bindings: Bindings<'a>,
    limits: BallEvalLimits,
    remaining: usize,
}

// Keep one continuation per active edge. A large caller-supplied depth must
// not consume the native thread stack, even for nested guards and powers.
enum Step<'a> {
    Enter(&'a Expr),
    Guards(&'a Expr, &'a [DomainCondition]),
    Value,
}

enum Frame<'a> {
    Guard(&'a Expr, &'a [DomainCondition], Guard<'a>),
    Fold(&'a [Expr], fn(&ComplexBall, &ComplexBall) -> ComplexBall),
    Power(&'a BigInt),
    RationalPower(&'a BigRational),
    Function(&'a str, &'a [Expr], usize),
}

impl Evaluator<'_> {
    fn evaluate(&mut self, root: &Expr) -> Result<ComplexBall> {
        let mut frames = Vec::new();
        // Only active folds and partially evaluated calls retain values. In particular
        // deeply nested unary calls need neither large frames nor per-node allocations.
        let mut values = Vec::new();
        let mut step = Step::Enter(root);
        loop {
            symrs_core::check_cancelled()?;
            step = match step {
                Step::Enter(expression) => {
                    if frames.len() > self.limits.max_depth {
                        return Err(Error::Limit("expression depth"));
                    }
                    self.remaining = self
                        .remaining
                        .checked_sub(1)
                        .ok_or(Error::Limit("expression visits"))?;
                    Step::Guards(expression, expression.domain_conditions())
                }
                Step::Guards(expression, [guard, rest @ ..]) => {
                    let (predicate, argument) = Guard::parse(guard)?;
                    frames.push(Frame::Guard(expression, rest, predicate));
                    Step::Enter(argument)
                }
                Step::Guards(expression, []) => {
                    self.start_value(expression, &mut frames, &mut values)?
                }
                Step::Value => {
                    let value = values.pop().expect("completed expression");
                    self.check_size(&value)?;
                    match frames.pop() {
                        None => return Ok(value),
                        Some(Frame::Guard(expression, rest, guard)) => {
                            guard.check(&value)?;
                            if let Guard::LowerParameters([next, tail @ ..]) = guard {
                                frames.push(Frame::Guard(
                                    expression,
                                    rest,
                                    Guard::LowerParameters(tail),
                                ));
                                Step::Enter(next)
                            } else if let Guard::EllipticRealDomain(modulus) = guard {
                                frames.push(Frame::Guard(expression, rest, Guard::OpenUnit));
                                Step::Enter(modulus)
                            } else {
                                Step::Guards(expression, rest)
                            }
                        }
                        Some(Frame::Fold(rest, op)) => {
                            let accumulated = values.last_mut().expect("fold accumulator");
                            *accumulated = op(accumulated, &value);
                            if let Some((next, tail)) = rest.split_first() {
                                self.check_size(accumulated)?;
                                frames.push(Frame::Fold(tail, op));
                                Step::Enter(next)
                            } else {
                                Step::Value
                            }
                        }
                        Some(Frame::Power(n)) => {
                            values.push(self.power(&value, n)?);
                            Step::Value
                        }
                        Some(Frame::RationalPower(q)) => {
                            values.push(self.fractional_power(&value, q, false)?);
                            Step::Value
                        }
                        Some(Frame::Function(name, rest, start)) => {
                            values.push(value);
                            if let Some((next, tail)) = rest.split_first() {
                                frames.push(Frame::Function(name, tail, start));
                                Step::Enter(next)
                            } else {
                                let result = self.function(name, &values[start..])?;
                                values.truncate(start);
                                values.push(result);
                                Step::Value
                            }
                        }
                    }
                }
            };
        }
    }

    fn start_value<'a>(
        &self,
        expression: &'a Expr,
        frames: &mut Vec<Frame<'a>>,
        values: &mut Vec<ComplexBall>,
    ) -> Result<Step<'a>> {
        let mut done = |value| {
            values.push(value);
            Ok(Step::Value)
        };
        let (frame, child) = match expression.view() {
            ExprView::Rational(r) => {
                return done(RealBall::from_rational(r, self.precision).into());
            }
            ExprView::Symbol(symbol) => {
                let value = match self.bindings {
                    Bindings::Real(map) => map.get(symbol).cloned().map(ComplexBall::from_real),
                    Bindings::Complex(map) => map.get(symbol).cloned(),
                };
                return done(value.ok_or_else(|| Error::UnboundSymbol(symbol.clone()))?);
            }
            ExprView::Add([first, rest @ ..]) => {
                values.push(ComplexBall::zero(self.precision));
                (Frame::Fold(rest, ComplexBall::add), first)
            }
            ExprView::Mul([first, rest @ ..]) => {
                values.push(ComplexBall::one(self.precision));
                (Frame::Fold(rest, ComplexBall::mul), first)
            }
            ExprView::Add([]) => return done(ComplexBall::zero(self.precision)),
            ExprView::Mul([]) => return done(ComplexBall::one(self.precision)),
            ExprView::Pow { base, exponent } => (Frame::Power(exponent), base),
            ExprView::RationalPow { base, exponent } => (Frame::RationalPower(exponent), base),
            ExprView::Function { function, args: [] } => {
                let value = match ExactConstant::from_name(function.name()) {
                    Some(ExactConstant::Pi) => ComplexBall::pi(self.precision)?,
                    Some(ExactConstant::EulerNumber) => ComplexBall::e(self.precision)?,
                    Some(ExactConstant::ImaginaryUnit) if self.complex() => ComplexBall::new(
                        RealBall::zero(self.precision),
                        RealBall::one(self.precision),
                    ),
                    _ => {
                        return Err(Error::UnsupportedExpression(format!(
                            "{}/0",
                            function.name()
                        )));
                    }
                };
                return done(value);
            }
            ExprView::Function {
                function,
                args: [phi, modulus],
            } if function.name() == "EllipticF" && special::is_half_pi(phi) => (
                Frame::Function("EllipticCompleteKModulus", &[], values.len()),
                modulus,
            ),
            ExprView::Function {
                function,
                args: [phi, modulus],
            } if function.name() == "EllipticE" && special::is_half_pi(phi) => (
                Frame::Function("EllipticCompleteEModulus", &[], values.len()),
                modulus,
            ),
            ExprView::Function {
                function,
                args: [first, rest @ ..],
            } => (Frame::Function(function.name(), rest, values.len()), first),
        };
        frames.push(frame);
        Ok(Step::Enter(child))
    }

    fn complex(&self) -> bool {
        matches!(self.bindings, Bindings::Complex(_))
    }

    fn check_size(&self, value: &ComplexBall) -> Result<()> {
        self.limits.check_size(value.real())?;
        if self.complex() {
            self.limits.check_size(value.imaginary())
        } else if !value.is_real() {
            Err(Error::Domain("nonreal expression"))
        } else {
            Ok(())
        }
    }

    fn power(&self, base: &ComplexBall, exponent: &BigInt) -> Result<ComplexBall> {
        if base.is_real() {
            return self.integer_power(base.real(), exponent).map(Into::into);
        }
        let n = self.limits.exponent_magnitude(exponent)?;
        if n == 0 && base.contains_zero() {
            return Err(Error::Domain("zero to the zeroth power"));
        }
        if exponent.is_negative() {
            base.recip()?.checked_pow_u32(n)
        } else {
            base.checked_pow_u32(n)
        }
    }

    fn fractional_power(
        &self,
        base: &ComplexBall,
        q: &BigRational,
        principal: bool,
    ) -> Result<ComplexBall> {
        if q.is_integer() {
            return self.power(base, q.numer());
        }
        if base.is_real() && (!principal || !base.real().lower().is_negative()) {
            return self.rational_power(base.real(), q).map(Into::into);
        }
        if !self.complex() {
            return Err(Error::Domain("nonreal principal power"));
        }
        self.limits.exponent_magnitude(q.numer())?;
        if self.limits.exponent_magnitude(q.denom())? == 2 {
            return self.power(&base.sqrt(), q.numer());
        }
        let exponent = RealBall::from_rational(q, base.precision());
        base.ln()?.mul(&exponent.into()).exp()
    }

    fn integer_power(&self, base: &RealBall, exponent: &BigInt) -> Result<RealBall> {
        let power = self.limits.exponent_magnitude(exponent)?;
        if power == 0 && base.contains_zero() {
            return Err(Error::Domain("zero to the zeroth power"));
        }
        base.check_power_size()?;
        let magnitude = if exponent.is_negative() {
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
                .checked_add(2)
                .and_then(|bits| bits.checked_mul(u64::from(power)))
                .ok_or(Error::Limit("power magnitude"))?;
            if bits > self.limits.max_value_bits {
                return Err(Error::Limit("power magnitude"));
            }
        }
        let power = usize::try_from(power).map_err(|_| Error::Limit("power exponent"))?;
        if exponent.is_negative() {
            base.recip()?.checked_pow_usize(power)
        } else {
            base.checked_pow_usize(power)
        }
    }

    fn rational_power(&self, base: &RealBall, exponent: &BigRational) -> Result<RealBall> {
        if exponent.is_integer() {
            return self.integer_power(base, exponent.numer());
        }
        let denominator = self.limits.exponent_magnitude(exponent.denom())?;
        self.limits.exponent_magnitude(exponent.numer())?;
        if denominator == 2 {
            return self.integer_power(&base.sqrt()?, exponent.numer());
        }
        if (exponent.is_negative() && base.contains_zero())
            || (denominator.is_multiple_of(2) && base.lower().is_negative())
        {
            return Err(Error::Domain("real rational power"));
        }
        let lo = Self::power_endpoint(base.lower(), exponent, base.precision())?;
        if base.radius().is_zero() {
            return Ok(lo);
        }
        let hi = Self::power_endpoint(base.upper(), exponent, base.precision())?;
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
        Ok(if endpoint.is_negative() && exponent.numer().bit(0) {
            power.neg()
        } else {
            power
        })
    }

    fn function(&self, name: &str, args: &[ComplexBall]) -> Result<ComplexBall> {
        if let Some(head) = BallSpecial::resolve(name, args.len()) {
            return if self.complex() {
                head.evaluate(args)
            } else {
                head.evaluate_real(args)
            };
        }
        if let ("principal_power" | "real_power", [base, exponent]) = (name, args) {
            let principal = name == "principal_power";
            if !principal && (!base.is_real() || !exponent.is_real()) {
                return Err(Error::Domain("nonreal real_power"));
            }
            if exponent.is_exact() && exponent.is_real() {
                return self.fractional_power(base, exponent.real().midpoint(), principal);
            }
            if !principal || !self.complex() {
                return Err(Error::UnsupportedExpression(
                    "nonconstant real exponent".into(),
                ));
            }
            if exponent.abs().upper() > BigRational::from_integer(self.limits.max_exponent.into()) {
                return Err(Error::Limit("power exponent"));
            }
            return base.ln()?.mul(exponent).exp();
        }
        let [z] = args else {
            return Err(Error::UnsupportedExpression(format!(
                "{name}/{}",
                args.len()
            )));
        };
        if z.is_real()
            && !(self.complex()
                && z.real().lower().is_negative()
                && matches!(name, "log" | "Log" | "ln" | "Ln" | "sqrt" | "Sqrt"))
        {
            return Self::real_function(name, z.real()).map(Into::into);
        }
        match name {
            "abs" | "Abs" => Ok(z.abs().into()),
            "sqrt" | "Sqrt" => Ok(z.sqrt()),
            "exp" | "Exp" => z.exp(),
            "log" | "Log" | "ln" | "Ln" => z.ln(),
            "log_abs" => z.abs().ln().map(Into::into),
            "sin" => z.sin(),
            "cos" => z.cos(),
            "tan" => z.tan(),
            "cot" => z.cot(),
            "sec" => z.sec(),
            "csc" => z.csc(),
            ARCTAN_FUNCTION_NAME | "atan" => z.atan(),
            "sinh" => z.sinh(),
            "cosh" => z.cosh(),
            "tanh" => z.tanh(),
            "coth" => z.coth(),
            "sech" => z.sech(),
            "csch" => z.csch(),
            _ => Err(Error::UnsupportedExpression(name.to_owned())),
        }
    }

    fn real_function(name: &str, value: &RealBall) -> Result<RealBall> {
        match name {
            "abs" | "Abs" => Ok(value.abs()),
            "sqrt" | "Sqrt" => value.sqrt(),
            "exp" | "Exp" => value.exp(),
            "log" | "Log" | "ln" | "Ln" => value.ln(),
            "log_abs" => value.abs().ln(),
            "lgamma" => value.ln_gamma(),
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
            "ArcCsch" | "arccsch" | "acsch" => value.acsch(),
            _ => Err(Error::UnsupportedExpression(name.to_owned())),
        }
    }
}

impl BallEvalLimits {
    fn exponent_magnitude(self, n: &BigInt) -> Result<u32> {
        n.magnitude()
            .to_u32()
            .filter(|&value| value <= self.max_exponent)
            .ok_or(Error::Limit("power exponent"))
    }

    fn check_size(self, value: &RealBall) -> Result<()> {
        self.check_rational(value.midpoint())?;
        self.check_rational(value.radius())
    }

    fn check_rational(self, value: &BigRational) -> Result<()> {
        if value.numer().bits().max(value.denom().bits()) > self.max_value_bits {
            return Err(Error::Limit("expression value bits"));
        }
        Ok(())
    }
}

enum Guard<'a> {
    NonZero,
    Real,
    ProductLog,
    Positive,
    Nonnegative,
    RationalPower(&'a BigRational),
    ClosedUnit,
    Gamma,
    LowerParameters(&'a [Expr]),
    EllipticRealDomain(&'a Expr),
    OpenUnit,
    OpenUnitDisk,
    OutsideClosedUnit,
}

impl<'a> Guard<'a> {
    fn parse(guard: &'a DomainCondition) -> Result<(Self, &'a Expr)> {
        match guard {
            DomainCondition::NonZero(argument) => Ok((Self::NonZero, argument)),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                ("symrs::math::real_erf_domain" | "symrs::math::real_value", [arg]) => {
                    Ok((Self::Real, arg))
                }
                ("symrs::math::hypergeometric_lower_parameters_regular", [first, rest @ ..]) => {
                    Ok((Self::LowerParameters(rest), first))
                }
                ("symrs::math::elliptic_integral_real_domain", [phi, k]) => {
                    Ok((Self::EllipticRealDomain(k), phi))
                }
                ("symrs::math::real_product_log_domain", [arg]) => Ok((Self::ProductLog, arg)),
                (REAL_POSITIVE_DOMAIN_PREDICATE, [arg]) => Ok((Self::Positive, arg)),
                (REAL_NONNEGATIVE_DOMAIN_PREDICATE, [arg]) => Ok((Self::Nonnegative, arg)),
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let exponent = exponent
                        .as_rational()
                        .ok_or_else(|| Error::UnsupportedExpression(name.to_string()))?;
                    Ok((Self::RationalPower(exponent), base))
                }
                (REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [arg]) => Ok((Self::ClosedUnit, arg)),
                ("symrs::math::real_gamma_domain", [arg]) => Ok((Self::Gamma, arg)),
                ("symrs::math::real_polylog_order_one_convergence_domain", [arg]) => {
                    Ok((Self::OpenUnit, arg))
                }
                (REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [arg]) => Ok((Self::OpenUnit, arg)),
                ("symrs::math::polylog_power_series_convergence_domain", [arg]) => {
                    Ok((Self::OpenUnitDisk, arg))
                }
                (REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [arg]) => {
                    Ok((Self::OutsideClosedUnit, arg))
                }
                _ => Err(Error::UnsupportedExpression(name.to_string())),
            },
        }
    }

    fn check(&self, value: &ComplexBall) -> Result<()> {
        if matches!(self, Self::NonZero) {
            return if value.contains_zero() {
                Err(Error::Domain(
                    "could not establish a nonzero expression guard",
                ))
            } else {
                Ok(())
            };
        }
        if matches!(self, Self::OpenUnitDisk) {
            return if value.norm_squared().upper() < BigRational::one() {
                Ok(())
            } else {
                Err(Error::Domain(
                    "could not establish |z| < 1 for the polylogarithm series",
                ))
            };
        }
        if !value.is_real() {
            return Err(Error::Domain("real guard on nonreal argument"));
        }
        let value = value.real();
        match self {
            Self::ProductLog => value.product_log(0).map(|_| ()),
            Self::Positive if !value.is_strictly_positive() => Err(Error::Domain(
                "could not establish a strictly positive expression guard",
            )),
            Self::Nonnegative if value.lower().is_negative() => Err(Error::Domain(
                "could not establish a nonnegative expression guard",
            )),
            Self::RationalPower(q)
                if (!q.is_positive() && value.contains_zero())
                    || (!q.denom().bit(0) && value.lower().is_negative()) =>
            {
                Err(Error::Domain(
                    "could not establish a real rational power expression guard",
                ))
            }
            Self::ClosedUnit
                if value.lower() < BigRational::from_integer((-1).into())
                    || value.upper() > BigRational::one() =>
            {
                Err(Error::Domain(
                    "could not establish a closed unit interval expression guard",
                ))
            }
            Self::Gamma | Self::LowerParameters(_)
                if !value.is_strictly_positive() && value.lower().ceil() <= value.upper() =>
            {
                Err(Error::Domain("gamma pole"))
            }
            Self::OpenUnit => value.require_open_unit_interval(),
            Self::OutsideClosedUnit => value.require_outside_closed_unit_interval(),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_and_real_roots_differ_on_negative_bases() {
        let precision = BinaryPrecision::new(80).unwrap();
        let x = Expr::symbol("x");
        let principal = |q| Expr::apply("principal_power", [x.clone(), q]);
        let evaluate = |expr: &Expr, n: i32| {
            let value = RealBall::from_rational(&BigRational::from_integer(n.into()), precision);
            let bindings = BTreeMap::from([(Symbol::new("x"), value)]);
            evaluate_expr(expr, precision, &bindings, BallEvalLimits::default())
        };
        let third = BigRational::new(1.into(), 3.into());
        let real = Expr::pow_rational(x.clone(), third.clone()).unwrap();
        let root = principal(Expr::from_normalized_rational(third));
        assert!(
            evaluate(&real, -8)
                .unwrap()
                .contains(&BigRational::from_integer((-2).into()))
        );
        assert!(matches!(evaluate(&root, -8), Err(Error::Domain(_))));
        assert!(
            evaluate(&root, 8)
                .unwrap()
                .contains(&BigRational::from_integer(2.into()))
        );
        assert_eq!(evaluate(&root, 0), Ok(RealBall::zero(precision)));
        assert!(matches!(
            evaluate(&principal(Expr::rational(-1, 3).unwrap()), 0),
            Err(Error::Domain(_))
        ));
        assert!(
            evaluate(&principal(Expr::integer(-3)), -2)
                .unwrap()
                .contains(&BigRational::new((-1).into(), 8.into()))
        );
    }

    #[test]
    fn principal_powers_check_exponent_guards_and_budgets() {
        let precision = BinaryPrecision::new(80).unwrap();
        let half = Expr::rational(1, 2).unwrap();
        let root = |q| Expr::apply("principal_power", [Expr::integer(2), q]);
        let guarded = half.with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
        assert!(matches!(
            enclose_expr(&root(guarded), precision),
            Err(Error::Domain(_))
        ));
        let expression = root(half);
        for limits in [
            BallEvalLimits::unbounded().with_max_exponent(1),
            BallEvalLimits::unbounded().with_max_visits(2),
            BallEvalLimits::unbounded().with_max_depth(0),
        ] {
            assert!(matches!(
                evaluate_expr(&expression, precision, &BTreeMap::new(), limits),
                Err(Error::Limit(_))
            ));
        }
    }

    #[test]
    fn large_exponents_respect_explicit_limits_and_checked_magnitude() {
        let precision = BinaryPrecision::new(80).unwrap();
        let expression = Expr::pow(Expr::symbol("x"), u32::MAX).unwrap();
        let evaluate = |base: BigRational, limits| {
            let value = RealBall::from_rational(&base, precision);
            let bindings = BTreeMap::from([(Symbol::new("x"), value)]);
            evaluate_expr(&expression, precision, &bindings, limits)
        };
        let half = BigRational::new(1.into(), 2.into());
        let open = BallEvalLimits::unbounded();
        assert_eq!(
            evaluate(half.clone(), open.with_max_exponent(u32::MAX - 1)),
            Err(Error::Limit("power exponent"))
        );
        let result = evaluate(half, open).unwrap();
        assert!(result.contains_zero());
        assert!(result.upper() < BigRational::one());
        assert_eq!(
            evaluate(BigRational::from_integer(2.into()), open),
            Err(Error::Limit("power magnitude"))
        );
    }
}
