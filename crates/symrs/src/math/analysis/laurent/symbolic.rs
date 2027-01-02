//! Conditional formal series at an arbitrary finite symbolic center.

use std::{collections::HashMap, convert::Infallible, rc::Rc};

use num_integer::Integer;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::series::{
    FormalExprField, IndeterminateZero, SeriesError as KernelError, TruncatedPowerSeries, quotient,
};
use thiserror::Error;

use super::super::series::canonical_domain_conditions;
use super::germ::{Analytic, Germ, Term};
use crate::math::elementary_simplification::exact_trig_value;
use crate::math::{REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol};

/// A sparse expansion in `h = x - center`, through the inclusive absolute
/// order. Coefficients are formal under the returned domain conditions;
/// specializing a parameter at which a leading coefficient vanishes may
/// require a new expansion. No radius of convergence is asserted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolicSeries {
    variable: Symbol,
    center: Expr,
    order: usize,
    terms: Vec<Term>,
    conditions: Vec<DomainCondition>,
}

/// An obstruction to constructing a local formal expansion.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SymbolicSeriesError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error("the expansion center depends on the expansion variable")]
    DependentCenter,
    #[error("no local series rule for {0}")]
    UnsupportedFunction(String),
    #[error("expected an ordinary Taylor series, found a pole")]
    Pole,
    #[error("a ramified germ requires a Puiseux expansion")]
    Ramified,
    #[error("{0} is not analytic at the argument center")]
    SingularFunction(String),
    #[error("the local power has no real branch to the right of the center")]
    NoRealBranch,
    #[error("cannot invert an identically zero germ")]
    ZeroDenominator,
    #[error("need the next term at or above degree {0}")]
    UnknownLeadingTerm(Q),
    #[error("series order or coefficient storage exceeds addressable size")]
    Overflow,
    #[error(transparent)]
    Arithmetic(#[from] KernelError<Infallible>),
    #[error(transparent)]
    Reversion(#[from] KernelError<IndeterminateZero>),
}

/// Expands a regular expression in integer powers of `variable - center`.
/// Source restrictions are retained, even for removable singularities.
pub fn symbolic_taylor_series(
    expression: &Expr,
    variable: &Symbol,
    center: &Expr,
    order: usize,
) -> Result<SymbolicSeries, SymbolicSeriesError> {
    expand(expression, variable, center, order, Branch::Taylor)
}

/// Expands a meromorphic expression in integer powers, including its entire
/// principal part. Unlike the rational Laurent API, guards are returned as
/// hypotheses, not certified on a punctured interval.
pub fn symbolic_laurent_series(
    expression: &Expr,
    variable: &Symbol,
    center: &Expr,
    order: usize,
) -> Result<SymbolicSeries, SymbolicSeriesError> {
    expand(expression, variable, center, order, Branch::Laurent)
}

/// Expands a real branch for positive `variable - center`, retaining every
/// rational exponent through `order`. Includes nested roots and fractional poles.
pub fn puiseux_series_at(
    expression: &Expr,
    variable: &Symbol,
    center: &Expr,
    order: usize,
) -> Result<SymbolicSeries, SymbolicSeriesError> {
    expand(expression, variable, center, order, Branch::Right)
}

impl SymbolicSeries {
    pub fn center(&self) -> &Expr {
        &self.center
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// Nonzero terms in strictly increasing order of the rational exponent.
    pub fn terms(&self) -> &[(Q, Expr)] {
        &self.terms
    }

    /// Source restrictions and assumptions made on the expansion parameters.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    pub fn coefficient(&self, degree: i64) -> Option<Expr> {
        self.coefficient_at(&Q::from_integer(degree.into()))
    }

    /// Zero for absent terms in the known window, `None` above the order.
    pub fn coefficient_at(&self, degree: &Q) -> Option<Expr> {
        if degree > &Q::from_integer(self.order.into()) {
            return None;
        }
        Some(
            match self.terms.binary_search_by(|(power, _)| power.cmp(degree)) {
                Ok(i) => self.terms[i].1.clone(),
                Err(_) => Expr::integer(0),
            },
        )
    }

    pub fn to_expr(&self) -> Expr {
        let h = Expr::from(&self.variable) - &self.center;
        let terms = self.terms.iter().map(|(degree, value)| {
            let power = Expr::pow_rational(h.clone(), degree.clone())
                .expect("the displacement contains the independent variable");
            value * power
        });
        Expr::add(terms).with_conditions(self.conditions.iter().cloned())
    }

    /// Coefficients of the compositional inverse `x = center + ...` in
    /// `f(x) - f(center)`. Requires an ordinary jet with a unit linear term.
    /// Returned coefficients include any new guard on that term.
    pub fn inverse_coefficients(&self) -> Result<Vec<Expr>, SymbolicSeriesError> {
        crate::check_cancelled()?;
        let mut tail = Vec::new();
        tail.try_reserve_exact(self.order)
            .map_err(|_| SymbolicSeriesError::Overflow)?;
        tail.resize(self.order, Expr::integer(0));
        for (degree, coefficient) in &self.terms {
            crate::check_cancelled()?;
            if degree.is_negative() {
                return Err(SymbolicSeriesError::Pole);
            }
            if !degree.is_integer() {
                return Err(SymbolicSeriesError::Ramified);
            }
            if !degree.is_zero() {
                let index = degree
                    .numer()
                    .to_usize()
                    .ok_or(SymbolicSeriesError::Overflow)?;
                tail[index - 1] = coefficient.clone();
            }
        }
        // z = t phi(z), where phi(z) = z/(f(a+z) - f(a)). Lagrange
        // composition needs no symbolic zero tests on nonconstant terms.
        let phi = quotient(&[Expr::integer(1)], &tail, self.order, &FormalExprField)?;
        tail.fill(Expr::integer(0));
        tail.push(Expr::integer(0));
        tail[0] = self.center.clone();
        tail[1] = Expr::integer(1);
        Ok(TruncatedPowerSeries::new(tail)
            .lagrange_compose(&TruncatedPowerSeries::new(phi), &FormalExprField)?
            .into_coefficients())
    }

    pub(super) fn lift_sheet(
        &self,
        constant: &Expr,
        phase: &Expr,
    ) -> Result<Self, SymbolicSeriesError> {
        let mut terms = Vec::new();
        if !constant.is_zero() {
            terms.push((Q::zero(), constant.clone()));
        }
        for (degree, value) in &self.terms {
            crate::check_cancelled()?;
            terms.push((degree.clone(), value * phase));
        }
        let conditions = self
            .conditions
            .iter()
            .chain(constant.domain_conditions())
            .chain(phase.domain_conditions())
            .cloned()
            .collect();
        Ok(Self::new(
            &self.variable,
            &self.center,
            self.order,
            terms,
            conditions,
        ))
    }

    pub(super) fn new(
        variable: &Symbol,
        center: &Expr,
        order: usize,
        terms: Vec<Term>,
        conditions: Vec<DomainCondition>,
    ) -> Self {
        Self {
            variable: variable.clone(),
            center: center.clone(),
            order,
            terms,
            conditions: canonical_domain_conditions(conditions),
        }
    }
}

#[derive(Clone, Copy)]
enum Branch {
    Taylor,
    Laurent,
    Right,
}

fn expand(
    expression: &Expr,
    variable: &Symbol,
    center: &Expr,
    order: usize,
    branch: Branch,
) -> Result<SymbolicSeries, SymbolicSeriesError> {
    crate::check_cancelled()?;
    if center.contains_symbol(variable) {
        return Err(SymbolicSeriesError::DependentCenter);
    }
    let target = Q::from_integer(order.into());
    let mut width = target.clone();
    let source = expression.without_conditions();
    loop {
        crate::check_cancelled()?;
        let mut evaluator = Evaluator {
            variable,
            center: center.without_conditions(),
            width: &width,
            branch,
            memo: HashMap::new(),
            conditions: expression
                .domain_conditions()
                .iter()
                .chain(center.domain_conditions())
                .cloned()
                .collect(),
        };
        let germ = match evaluator.evaluate(&source) {
            Ok(germ) => germ,
            Err(SymbolicSeriesError::UnknownLeadingTerm(next)) => {
                width = evaluator.refine(next);
                continue;
            }
            Err(error) => return Err(error),
        };
        if let Some(bound) = &germ.remainder
            && bound <= &target
        {
            width = evaluator.refine(&width + &target - bound);
            continue;
        }
        drop(evaluator.memo);
        let mut germ = Rc::unwrap_or_clone(germ);
        if matches!(branch, Branch::Taylor)
            && germ
                .terms
                .first()
                .is_some_and(|(degree, _)| degree.is_negative())
        {
            return Err(SymbolicSeriesError::Pole);
        }
        germ.terms
            .truncate(germ.terms.partition_point(|(degree, _)| degree <= &target));
        return Ok(SymbolicSeries::new(
            variable,
            center,
            order,
            germ.terms,
            evaluator.conditions,
        ));
    }
}

struct Evaluator<'a> {
    variable: &'a Symbol,
    center: Expr,
    width: &'a Q,
    branch: Branch,
    memo: HashMap<Expr, Rc<Germ>>,
    conditions: Vec<DomainCondition>,
}

impl Evaluator<'_> {
    // In a ramified germ the next meaningful increment can be much smaller
    // than one. Jumping straight to one could generate billions of terms.
    fn refine(&self, minimum: Q) -> Q {
        if self.width.is_zero() {
            let next = self
                .memo
                .values()
                .filter_map(|g| g.remainder.as_ref())
                .filter(|r| r.is_positive())
                .min();
            return next.cloned().unwrap_or_else(Q::one).max(minimum);
        }
        (self.width + self.width).max(minimum)
    }

    fn evaluate(&mut self, expr: &Expr) -> Result<Rc<Germ>, SymbolicSeriesError> {
        crate::check_cancelled()?;
        if let Some(value) = self.memo.get(expr) {
            return Ok(Rc::clone(value));
        }
        let value = match expr.view() {
            ExprView::Symbol(symbol) if symbol == self.variable => {
                Germ::coordinate(self.center.clone())
            }
            ExprView::Rational(_) | ExprView::Symbol(_) => Germ::constant(expr.clone()),
            ExprView::Add(terms) => {
                let mut sum = Germ::default();
                for term in terms {
                    sum = sum.add(self.evaluate(term)?.as_ref())?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = Germ::constant(Expr::integer(1));
                for factor in factors {
                    product = product.multiply(self.evaluate(factor)?.as_ref(), self.width)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                let value = self.evaluate(base)?;
                self.power(&value, &Q::from_integer(exponent.clone()))?
            }
            ExprView::RationalPow { base, exponent } => {
                let value = self.evaluate(base)?;
                self.power(&value, exponent)?
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sqrt" | "Sqrt", [base]) => {
                    self.conditions.push(DomainCondition::predicate(
                        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                        [base.clone()],
                    ));
                    let value = self.evaluate(base)?;
                    self.power(&value, &Q::new(1.into(), 2.into()))?
                }
                ("real_power", [base, power]) if let Some(exponent) = power.as_rational() => {
                    self.conditions.push(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [base.clone()],
                    ));
                    let value = self.evaluate(base)?;
                    self.power(&value, exponent)?
                }
                (name @ ("sin" | "cos" | "exp" | "log" | "tan" | "cot" | "sec" | "csc"), [arg]) => {
                    let value = self.evaluate(arg)?;
                    self.function(name, arg, &value)?
                }
                _ if !expr.contains_symbol(self.variable) => Germ::constant(expr.clone()),
                (name, _) => return Err(SymbolicSeriesError::UnsupportedFunction(name.to_owned())),
            },
        };
        let value =
            if value.terms.is_empty() && value.remainder.is_some() && super::zero_identity(expr) {
                Germ::default()
            } else {
                value
            };
        let value = Rc::new(value);
        self.memo.insert(expr.clone(), Rc::clone(&value));
        Ok(value)
    }

    fn power(&mut self, base: &Germ, exponent: &Q) -> Result<Germ, SymbolicSeriesError> {
        if exponent.is_positive()
            && exponent.is_integer()
            && let Some(n) = exponent.numer().to_usize()
        {
            return Ok(base.pow(n, self.width)?);
        }
        let Some((valuation, lead)) = base.terms.first() else {
            if let Some(next) = &base.remainder {
                return Err(SymbolicSeriesError::UnknownLeadingTerm(next.clone()));
            }
            return if exponent.is_positive() {
                Ok(Germ::default())
            } else {
                Err(SymbolicSeriesError::ZeroDenominator)
            };
        };
        let shift = valuation * exponent;
        let even_root = exponent.denom().is_even();
        if !shift.is_integer() || (even_root && shift.numer().is_odd()) {
            match self.branch {
                Branch::Taylor | Branch::Laurent => return Err(SymbolicSeriesError::Ramified),
                Branch::Right => self.conditions.push(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [Expr::from(self.variable) - &self.center],
                )),
            }
        }
        if even_root && lead.as_rational().is_some_and(Signed::is_negative) {
            return Err(SymbolicSeriesError::NoRealBranch);
        }
        let initial = if lead.as_rational().is_some_and(One::is_one) {
            Expr::integer(1)
        } else {
            self.coefficient(Expr::pow_rational(lead.clone(), exponent.clone())?)
        };
        if base.terms.len() == 1 && base.remainder.is_none() {
            return Ok(Germ::constant(initial).shifted(&shift)?);
        }
        let inverse = self.coefficient(Expr::pow(lead.clone(), -1)?);
        let tail = base.relative_tail(valuation, &inverse)?;
        let power = Analytic::Power(exponent.clone()).compose(
            &tail,
            [initial, Expr::integer(0)],
            self.width,
        )?;
        Ok(power.shifted(&shift)?)
    }

    fn function(
        &mut self,
        name: &str,
        arg: &Expr,
        value: &Germ,
    ) -> Result<Germ, SymbolicSeriesError> {
        if let Some(bound) = &value.remainder
            && !bound.is_positive()
        {
            return Err(SymbolicSeriesError::UnknownLeadingTerm(bound.clone()));
        }
        if value
            .terms
            .first()
            .is_some_and(|(degree, _)| degree.is_negative())
        {
            return Err(SymbolicSeriesError::SingularFunction(name.to_owned()));
        }
        let constant = value
            .terms
            .first()
            .filter(|(degree, _)| degree.is_zero())
            .map_or_else(|| Expr::integer(0), |(_, c)| c.clone());
        match name {
            "exp" => {
                let initial = if constant.is_zero() {
                    Expr::integer(1)
                } else {
                    Expr::apply("exp", [constant])
                };
                Ok(Analytic::Exp.compose(value, [initial, Expr::integer(0)], self.width)?)
            }
            "log" => {
                if constant.as_rational().is_some_and(|q| !q.is_positive()) {
                    return Err(SymbolicSeriesError::SingularFunction(name.to_owned()));
                }
                for base in [arg, &constant] {
                    if base.as_rational().is_none() {
                        self.conditions.push(DomainCondition::predicate(
                            REAL_POSITIVE_DOMAIN_PREDICATE,
                            [base.clone()],
                        ));
                    }
                }
                let inverse = self.coefficient(Expr::pow(constant.clone(), -1)?);
                let tail = value.relative_tail(&Q::zero(), &inverse)?;
                let initial = if constant.as_rational().is_some_and(One::is_one) {
                    Expr::integer(0)
                } else {
                    Expr::apply("log", [constant])
                };
                Ok(Analytic::Log.compose(&tail, [initial, Expr::integer(0)], self.width)?)
            }
            _ => self.trig(name, arg, value, &constant),
        }
    }

    fn trig(
        &mut self,
        name: &str,
        arg: &Expr,
        value: &Germ,
        constant: &Expr,
    ) -> Result<Germ, SymbolicSeriesError> {
        let sine = trig_value("sin", constant);
        let cosine = trig_value("cos", constant);
        let series = |cos: bool| {
            let pair = if cos {
                [cosine.clone(), -&sine]
            } else {
                [sine.clone(), cosine.clone()]
            };
            Analytic::Circular.compose(value, pair, self.width)
        };
        if matches!(name, "sin" | "cos") {
            return Ok(series(name == "cos")?);
        }
        let cos_denominator = matches!(name, "tan" | "sec");
        let denominator = if cos_denominator { "cos" } else { "sin" };
        self.conditions.push(DomainCondition::NonZero(Expr::apply(
            denominator,
            [arg.clone()],
        )));
        let inverse = self.power(&series(cos_denominator)?, &-Q::one())?;
        if matches!(name, "cot" | "tan") {
            return Ok(inverse.multiply(&series(!cos_denominator)?, self.width)?);
        }
        Ok(inverse)
    }

    fn coefficient(&mut self, value: Expr) -> Expr {
        self.conditions.extend_from_slice(value.domain_conditions());
        value.without_conditions()
    }
}

pub(super) fn trig_value(name: &str, angle: &Expr) -> Expr {
    if angle.is_zero() {
        return Expr::integer(u8::from(name == "cos"));
    }
    exact_trig_value(name, angle).unwrap_or_else(|| Expr::apply(name, [angle.clone()]))
}
