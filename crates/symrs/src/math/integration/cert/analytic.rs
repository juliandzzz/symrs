//! From a formal identity to a continuous real primitive. The input must be
//! continuous throughout the interval. A formal chart may instead fail at
//! isolated points: matching its one-sided values then extends the derivative
//! there by the mean value theorem.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::{self, BallEvalLimits, ComplexBall, RealBall};
use symrs_core::{Cancelled, check_cancelled, traversal::substitute_applications};
use thiserror::Error;

use crate::math::primitives::rational_power::RealPowerRequirement;
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    RealAlgebraicResource, principal_real_arctan2, real_roots_with_multiplicities_with_limits,
};
use crate::{
    DomainCondition, ExactConstant, Expr, ExprError, ExprView, Polynomial, RationalFunction, Symbol,
};

use super::FormalPrimitive;

/// Failure to certify a real continuation; not a claim of divergence.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AnalyticError {
    /// A closed interval needs strictly increasing endpoints.
    #[error("expected strictly increasing real bounds")]
    InvalidInterval,
    /// A value was requested outside the certified interval.
    #[error("point outside certified interval")]
    OutsideInterval,
    /// The differential identity could not be replayed.
    #[error("formal derivative certificate did not verify")]
    InvalidCertificate,
    /// The source, a guard, or an unhandled branch may be singular.
    #[error("could not certify a continuous real branch")]
    UncertifiedDomain,
    /// Exact root isolation or comparison failed.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    /// A cut enclosure could not be constructed.
    #[error(transparent)]
    Enclosure(#[from] ball::Error),
    /// Expression reconstruction failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The calling scope interrupted the proof.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

use AnalyticError::UncertifiedDomain;

/// Closed real interval on which the primitive has been checked.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RealInterval {
    lower: BigRational,
    upper: BigRational,
}

impl RealInterval {
    /// Inclusive lower endpoint.
    pub fn lower(&self) -> &BigRational {
        &self.lower
    }

    /// Inclusive upper endpoint.
    pub fn upper(&self) -> &BigRational {
        &self.upper
    }
}

/// One chart transition. Touches and endpoint replacements have zero offset.
#[derive(Clone, Debug)]
pub struct BranchJump {
    point: RealAlgebraic,
    chart: Expr,
    limit: Expr,
    correction: Expr,
}

impl BranchJump {
    /// Isolated real point where the principal chart needs replacement.
    pub fn point(&self) -> &RealAlgebraic {
        &self.point
    }

    /// Weighted left limit minus right limit, added strictly after the cut.
    pub fn correction(&self) -> &Expr {
        &self.correction
    }
}

/// A checked real primitive. The uncorrected expression belongs to the formal
/// certificate; use [`Self::evaluate`] for values, including at a cut itself.
#[derive(Clone, Debug)]
pub struct AnalyticPrimitive {
    formal: FormalPrimitive,
    domain: RealInterval,
    formula: Expr,
    jumps: Vec<BranchJump>,
}

impl AnalyticPrimitive {
    /// Check the source on the closed interval and continue the local formula.
    ///
    /// # Errors
    /// Refuses unordered bounds, unresolved guards, poles and unsupported cuts.
    pub fn on_real_interval(
        formal: &FormalPrimitive,
        lower: BigRational,
        upper: BigRational,
    ) -> Result<Self, AnalyticError> {
        Self::on_real_interval_with_limits(formal, lower, upper, RealAlgebraicLimits::unbounded())
    }

    /// As [`Self::on_real_interval`], with caller-selected isolation limits.
    ///
    /// # Errors
    /// Also returns the exact algebraic resource error on exhaustion.
    pub fn on_real_interval_with_limits(
        formal: &FormalPrimitive,
        lower: BigRational,
        upper: BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, AnalyticError> {
        if lower >= upper {
            return Err(AnalyticError::InvalidInterval);
        }
        check_cancelled()?;
        if !formal.verify() {
            return Err(AnalyticError::InvalidCertificate);
        }
        let domain = RealInterval { lower, upper };
        let path = RealPath {
            domain: &domain,
            variable: formal.variable(),
            limits,
        };
        path.continuous(formal.integrand())?;
        for guard in formal.integrand().domain_conditions() {
            path.guard(guard, &[])?;
        }

        let mut jumps = Vec::new();
        let expression = formal.expression().without_conditions();
        // RationalIntegral verifies real logarithms and positive-radius atan
        // charts, including the implicit conjugate pairs of an LRT trace.
        let formula = if formal.is_real_rational_chart() {
            expression
        } else {
            let terms = match expression.view() {
                ExprView::Add(terms) => terms,
                _ => std::slice::from_ref(&expression),
            };
            Expr::add(
                terms
                    .iter()
                    .map(|term| path.continue_term(term, &mut jumps))
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .without_conditions()
        };
        for guard in formal.validity_conditions() {
            path.guard(guard, &jumps)?;
        }
        Ok(Self {
            formal: formal.clone(),
            domain,
            formula,
            jumps,
        })
    }

    /// Formal differential identity, without the analytic continuation.
    pub fn formal(&self) -> &FormalPrimitive {
        &self.formal
    }

    /// Interval on which this continuation is valid.
    pub fn domain(&self) -> &RealInterval {
        &self.domain
    }

    /// Corrections grouped by additive term, in increasing order within a term.
    pub fn branch_jumps(&self) -> &[BranchJump] {
        &self.jumps
    }

    /// Return the exact continued value, fixing the additive constant at the left endpoint.
    ///
    /// # Errors
    /// Refuses points outside the checked interval or a failed exact comparison.
    pub fn evaluate(&self, point: &BigRational) -> Result<Expr, AnalyticError> {
        if point < self.domain.lower() || point > self.domain.upper() {
            return Err(AnalyticError::OutsideInterval);
        }
        check_cancelled()?;
        let mut replacements = HashMap::from([(
            Expr::symbol(self.formal.variable().name()),
            Expr::from_normalized_rational(point.clone()),
        )]);
        let mut terms = Vec::new();
        for jump in &self.jumps {
            check_cancelled()?;
            match jump
                .point
                .compare_rational_with_limits(point, RealAlgebraicLimits::unbounded())?
            {
                Ordering::Less => terms.push(jump.correction.clone()),
                Ordering::Equal => {
                    replacements.insert(jump.chart.clone(), jump.limit.clone());
                }
                Ordering::Greater => {}
            }
        }
        terms.push(substitute_applications(
            &self.formula,
            &replacements,
            |_, _| None,
            endpoint_function,
        )?);
        Ok(Expr::add(terms))
    }

    /// Evaluate the integral of the certified source, including every correction.
    ///
    /// # Errors
    /// Propagates interrupted or failed exact endpoint evaluation.
    pub fn definite_integral(&self) -> Result<Expr, AnalyticError> {
        Ok(self.evaluate(self.domain.upper())? - self.evaluate(self.domain.lower())?)
    }
}

fn endpoint_function(name: &str, args: Vec<Expr>) -> Result<Expr, ExprError> {
    Ok(match (name, args.as_slice()) {
        ("ArcTan", [y]) if y.as_rational().is_some() => {
            principal_real_arctan2(Expr::integer(1), y.clone())
        }
        ("ArcTan", [x, y]) => principal_real_arctan2(x.clone(), y.clone()),
        ("log" | "log_abs", [x]) if x.as_rational().is_some_and(|q| q.abs().is_one()) => {
            Expr::integer(0)
        }
        _ => Expr::apply(name, args),
    })
}

struct RealPath<'a> {
    domain: &'a RealInterval,
    variable: &'a Symbol,
    limits: RealAlgebraicLimits,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sign {
    NonZero,
    Positive,
    Nonnegative,
}

impl RealPath<'_> {
    fn continuous(&self, value: &Expr) -> Result<(), AnalyticError> {
        for node in value.without_conditions().subexprs() {
            check_cancelled()?;
            match node.view() {
                ExprView::Rational(_) | ExprView::Add(_) | ExprView::Mul(_) => {}
                ExprView::Symbol(symbol) if symbol == self.variable => {}
                ExprView::Pow { base, exponent } => {
                    if exponent.is_negative() {
                        self.require(base, Sign::NonZero)?;
                    }
                }
                ExprView::RationalPow { base, exponent } => self.power(base, exponent)?,
                ExprView::Function { function, args } => match (function.name(), args) {
                    ("Pi" | "E", []) | ("exp" | "cos" | "sin" | "ArcTan", [_]) => {}
                    ("log", [x]) => self.require(x, Sign::Positive)?,
                    ("log_abs", [x]) => self.require(x, Sign::NonZero)?,
                    ("sqrt", [x]) => self.require(x, Sign::Nonnegative)?,
                    _ => return Err(UncertifiedDomain),
                },
                _ => return Err(UncertifiedDomain),
            }
        }
        Ok(())
    }

    fn power(&self, base: &Expr, exponent: &BigRational) -> Result<(), AnalyticError> {
        match RealPowerRequirement::from_exponent(exponent) {
            RealPowerRequirement::Real => Ok(()),
            RealPowerRequirement::NonZero => self.require(base, Sign::NonZero),
            RealPowerRequirement::NonNegative => self.require(base, Sign::Nonnegative),
            RealPowerRequirement::Positive => self.require(base, Sign::Positive),
        }
    }

    fn guard(&self, guard: &DomainCondition, cuts: &[BranchJump]) -> Result<(), AnalyticError> {
        check_cancelled()?;
        match guard {
            DomainCondition::NonZero(x) => {
                // Only chart holes already proved removable may be dropped.
                // Source guards are always checked with an empty cut set.
                if !cuts.is_empty()
                    && let Some(f) = self.rational(x)
                {
                    for p in [f.numerator(), f.denominator()] {
                        for (root, _) in self.roots(p)? {
                            let mut found = false;
                            for cut in cuts {
                                if root.equals_with_limits(&cut.point, self.limits)? {
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                return Err(UncertifiedDomain);
                            }
                        }
                    }
                    return Ok(());
                }
                self.require(x, Sign::NonZero)
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                ("real", [x]) if x.as_symbol() == Some(self.variable) => Ok(()),
                (REAL_POSITIVE_DOMAIN_PREDICATE, [x]) => self.require(x, Sign::Positive),
                (
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [x],
                ) => self.require(x, Sign::Nonnegative),
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [x, exponent]) => {
                    self.continuous(x)?;
                    self.power(x, exponent.as_rational().ok_or(UncertifiedDomain)?)
                }
                (REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, [x, y]) => {
                    let chart = Expr::apply("ArcTan", [x.clone(), y.clone()]).without_conditions();
                    if cuts.iter().any(|cut| cut.chart == chart) {
                        return Ok(());
                    }
                    self.require(x, Sign::Positive)
                        .or_else(|_| self.require(y, Sign::NonZero))
                }
                _ => Err(UncertifiedDomain),
            },
        }
    }

    fn rational(&self, expr: &Expr) -> Option<RationalFunction> {
        if expr.free_symbols_iter().any(|s| s != self.variable) {
            return None;
        }
        RationalFunction::from_expr_algebraic(expr).ok()
    }

    fn roots(&self, p: &Polynomial) -> Result<Vec<(RealAlgebraic, u32)>, AnalyticError> {
        if p.is_zero() {
            return Err(UncertifiedDomain);
        }
        let mut inside = Vec::new();
        for (root, multiplicity) in real_roots_with_multiplicities_with_limits(p, self.limits)? {
            check_cancelled()?;
            if !root
                .compare_rational_with_limits(self.domain.lower(), self.limits)?
                .is_lt()
                && !root
                    .compare_rational_with_limits(self.domain.upper(), self.limits)?
                    .is_gt()
            {
                inside.push((root, multiplicity));
            }
        }
        Ok(inside)
    }

    fn require(&self, expr: &Expr, sign: Sign) -> Result<(), AnalyticError> {
        let precision = BinaryPrecision::new(64).map_err(|_| UncertifiedDomain)?;
        let interval = RealBall::from_bounds(
            self.domain.lower.clone(),
            self.domain.upper.clone(),
            precision,
        )?;
        let bindings = BTreeMap::from([(self.variable.clone(), interval)]);
        if let Ok(value) =
            ball::evaluate_expr(expr, precision, &bindings, BallEvalLimits::unbounded())
            && match sign {
                Sign::NonZero => !value.contains_zero(),
                Sign::Positive => value.is_strictly_positive(),
                Sign::Nonnegative => !value.lower().is_negative(),
            }
        {
            return Ok(());
        }
        check_cancelled()?;
        let f = self.rational(expr).ok_or(UncertifiedDomain)?;
        if !self.roots(f.denominator())?.is_empty() {
            return Err(UncertifiedDomain);
        }
        if f.is_zero() && sign == Sign::Nonnegative {
            return Ok(());
        }
        let mut sample = self.domain.lower();
        let roots = self.roots(f.numerator())?;
        for (root, multiplicity) in &roots {
            if sign != Sign::Nonnegative {
                return Err(UncertifiedDomain);
            }
            if root
                .compare_rational_with_limits(self.domain.lower(), self.limits)?
                .is_eq()
            {
                sample = root.isolating_interval().upper();
            } else if multiplicity % 2 == 1
                && root
                    .compare_rational_with_limits(self.domain.upper(), self.limits)?
                    .is_lt()
            {
                return Err(UncertifiedDomain);
            }
        }
        // The isolating bracket can extend outside the requested interval.
        // Sample only the numerator there; the denominator has fixed sign on the interval.
        if sign == Sign::NonZero
            || self.positive(f.numerator(), sample)?
                == self.positive(f.denominator(), self.domain.lower())?
        {
            Ok(())
        } else {
            Err(UncertifiedDomain)
        }
    }

    fn positive(&self, p: &Polynomial, point: &BigRational) -> Result<bool, AnalyticError> {
        RationalFunction::from_polynomial(p.clone())
            .evaluate(&HashMap::from([(self.variable.clone(), point.clone())]))
            .map(|value| value.is_positive())
            .map_err(|_| UncertifiedDomain)
    }

    fn continue_term(
        &self,
        term: &Expr,
        jumps: &mut Vec<BranchJump>,
    ) -> Result<Expr, AnalyticError> {
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let Some((index, args)) =
            factors
                .iter()
                .enumerate()
                .find_map(|(i, node)| match node.view() {
                    ExprView::Function { function, args } if function.name() == "ArcTan" => {
                        Some((i, args))
                    }
                    _ => None,
                })
        else {
            self.continuous(term)?;
            return Ok(term.clone());
        };
        let coefficient = Expr::mul(
            factors
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != index)
                .map(|(_, f)| f.clone()),
        );
        if coefficient.contains_symbol(self.variable) {
            self.continuous(term)?;
            return Ok(term.clone());
        }
        self.continuous(&coefficient)?;
        let (chart, crossing, transverse) = match args {
            [arg] if let Some(f) = self.rational(arg) => {
                let reduced = f
                    .to_expr()
                    .map_err(|_| UncertifiedDomain)?
                    .without_conditions();
                (
                    Expr::arctan(reduced),
                    f.denominator().clone(),
                    f.numerator().clone(),
                )
            }
            [x, y] => {
                self.continuous(x)?;
                self.continuous(y)?;
                self.require(
                    &Expr::add([Expr::pow(x.clone(), 2)?, Expr::pow(y.clone(), 2)?]),
                    Sign::Positive,
                )?;
                let polynomial = |e| {
                    self.rational(e)
                        .and_then(|f| f.to_polynomial().ok())
                        .ok_or(UncertifiedDomain)
                };
                (factors[index].clone(), polynomial(y)?, polynomial(x)?)
            }
            _ => {
                self.continuous(term)?;
                return Ok(term.clone());
            }
        };
        for (mut point, multiplicity) in self.roots(&crossing)? {
            // Unary atan(p/q) changes chart at q=0. Arg(x+iy) = Im log(x+iy)
            // instead changes at y=0 only if x is strictly negative.
            let positive = self.axis_sign(&transverse, &mut point)?;
            let phase = args.len() == 2;
            if phase && positive {
                continue;
            }
            let crosses_up = self.positive(&crossing, point.isolating_interval().upper())?;
            let right_positive = if phase {
                crosses_up
            } else {
                crosses_up == positive
            };
            let at_lower = point
                .compare_rational_with_limits(self.domain.lower(), self.limits)?
                .is_eq();
            let at_upper = point
                .compare_rational_with_limits(self.domain.upper(), self.limits)?
                .is_eq();
            let right = Expr::mul([
                Expr::rational(
                    if right_positive { 1 } else { -1 },
                    if phase { 1 } else { 2 },
                )?,
                Expr::exact_constant(ExactConstant::Pi),
            ]);
            let limit = if at_lower || multiplicity % 2 == 0 {
                right.clone()
            } else {
                -right.clone()
            };
            let correction = if at_lower || at_upper {
                Expr::integer(0)
            } else {
                Expr::mul([coefficient.clone(), limit.clone() - right])
            };
            jumps.push(BranchJump {
                point,
                chart: chart.clone(),
                limit,
                correction,
            });
        }
        Ok(Expr::mul([coefficient, chart]))
    }

    // The two coordinates cannot vanish together: unary fractions are reduced,
    // and for a logarithmic phase we proved x² + y² > 0. Enclose the argument
    // of i*p at the isolated root until its half-plane is unambiguous.
    fn axis_sign(
        &self,
        transverse: &Polynomial,
        root: &mut RealAlgebraic,
    ) -> Result<bool, AnalyticError> {
        let mut precision = BinaryPrecision::new(64).map_err(|_| UncertifiedDomain)?;
        for step in 0..=self.limits.max_refinements {
            check_cancelled()?;
            let bracket = root.isolating_interval();
            let interval =
                RealBall::from_bounds(bracket.lower().clone(), bracket.upper().clone(), precision)?;
            let value = ball::evaluate_polynomial(
                transverse,
                precision,
                &BTreeMap::from([(self.variable.clone(), interval)]),
                BallEvalLimits::unbounded(),
            )?;
            let axis = ComplexBall::new(RealBall::zero(precision), value);
            if !axis.contains_zero() {
                let argument = axis.ln()?;
                if argument.imaginary().is_strictly_positive() {
                    return Ok(true);
                }
                if argument.imaginary().is_strictly_negative() {
                    return Ok(false);
                }
            }
            if step == self.limits.max_refinements {
                break;
            }
            root.refine_with_limits(self.limits)?;
            if step + 1 == precision.bits() as usize {
                precision =
                    BinaryPrecision::new(precision.bits().checked_mul(2).ok_or(UncertifiedDomain)?)
                        .map_err(|_| UncertifiedDomain)?;
            }
        }
        Err(RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Refinements,
            limit: self.limits.max_refinements as u64,
        }
        .into())
    }
}
