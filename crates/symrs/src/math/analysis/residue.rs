//! Exact Laurent coefficients of locally meromorphic expressions.

#![allow(clippy::mutable_key_type)] // Expr has an equality-independent hash cache.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::GaussianRationalError;
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::{
    FormalExprField, SeriesError as KernelError, TruncatedLaurentSeries, TruncatedPowerSeries,
    convolve, pow_by, product_coefficient, quotient,
};
use thiserror::Error;

use super::laurent::{LaurentError, MAX_LAURENT_EXPONENT_MAGNITUDE, laurent_series};
use super::series::{MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError};
use crate::math::GaussianRational;
use crate::math::primitives::complex_branch::{
    COMPLEX_LOG_BRANCH_PREDICATE, ComplexBranchError, principal_log,
};
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::special::gamma::{GammaError, REAL_GAMMA_DOMAIN_PREDICATE, gamma};
use crate::{DomainCondition, ExactConstant, Expr, ExprError, ExprView, Symbol, substitute};

const MAX_INPUT_NODES: usize = 512;
const MAX_COEFFICIENT_NODES: usize = 1024;
const MAX_RATIONAL_BITS: u64 = 65_536;

/// Failure to certify an exact residue in the supported local grammar.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ResidueError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The center is outside the supported exact class or depends on the expansion variable.
    #[error(
        "unsupported residue center; expected a Gaussian rational, a rational multiple of Pi, or an independent unguarded symbol"
    )]
    UnsupportedPoint,
    /// A named function, symbolic parameter or noninteger power is not supported.
    #[error("unsupported residue expression: {0}")]
    UnsupportedExpression(String),
    /// The chosen branch or meromorphic germ cannot be established.
    #[error("cannot certify a meromorphic germ: {0}")]
    UncertifiedGerm(&'static str),
    /// An inherited partial-function restriction cannot be discharged locally.
    #[error("cannot certify the source domain near the residue center: {0:?}")]
    UncertifiedDomain(DomainCondition),
    /// The supported expression size, pole order or coefficient budget was exceeded.
    #[error("residue computation exceeded its bounded expansion budget")]
    ExpansionLimit,
    /// The exact rational Laurent engine could not certify a result.
    #[error(transparent)]
    Laurent(#[from] LaurentError),
    /// Construction or translation of a partial expression failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Computes the coefficient of `(var - point)^(-1)` in the local Laurent series.
///
/// Supports exact rational arithmetic and integer powers, with `exp`, `sin`,
/// `cos`, `tan`, `cot`, `sec`, `csc`, principal `log` off its cut, and `gamma`
/// (including its finite poles). Centers are unguarded Gaussian rationals,
/// rational multiples of `Pi`, or independent symbolic parameters. The
/// exponential of an exact simple pole plus a constant is also supported.
/// Source restrictions must hold locally; supported real guards refer to a real
/// punctured interval and its analytic continuation. Symbolic jets grow on
/// demand when the pole order requires additional coefficients.
///
/// # Errors
/// Returns an error for unsupported expressions or centers, essential or
/// branch singularities, uncertified restrictions, or exhausted work bounds.
pub fn residue(expr: &Expr, var: &Symbol, point: &Expr) -> Result<Expr, ResidueError> {
    crate::check_cancelled()?;
    check_budget(expr, MAX_INPUT_NODES)?;
    check_budget(point, MAX_INPUT_NODES)?;
    if !point.domain_conditions().is_empty() {
        return Err(ResidueError::UnsupportedPoint);
    }
    let point = if let Some(value) = gaussian(point)? {
        value.to_expr()
    } else if pi_multiple(point).is_some()
        || matches!(point.as_symbol(), Some(parameter) if parameter != var)
    {
        point.clone()
    } else {
        return Err(ResidueError::UnsupportedPoint);
    };
    if let Some(result) = rational_residue(expr, var, &point)? {
        return Ok(result);
    }
    let search_width = expr.node_count().max(32);
    let mut width = 2;
    loop {
        crate::check_cancelled()?;
        let mut engine = LocalExpansion {
            var,
            point: &point,
            width,
            memo: HashMap::new(),
        };
        match engine.residue(expr) {
            Err(ResidueError::ExpansionLimit) => {
                // An inexact window below the residue needs at least -lower coefficients.
                // If no pole is visible, the search for a leading term must stay finite.
                let needed = engine
                    .memo
                    .values()
                    .filter(|jet| !jet.exact && jet.lower < 0)
                    .map(|jet| jet.lower.unsigned_abs() as usize)
                    .max()
                    .unwrap_or(0);
                let next = if needed > width {
                    needed
                } else if width < search_width {
                    width.saturating_mul(2)
                } else {
                    return Err(ResidueError::ExpansionLimit);
                };
                if next > isize::MAX as usize / size_of::<Expr>() {
                    return Err(ResidueError::ExpansionLimit);
                }
                width = next;
            }
            result => return result,
        }
    }
}

/// Computes the residue of `expr d(var)` at infinity, i.e. the residue at
/// zero after the change of variable `var = 1/t` with Jacobian `-1/t^2`.
///
/// # Errors
/// Returns an error if inversion or the resulting local expansion is outside
/// the supported class. In particular `exp(var)` is unsupported at infinity.
pub fn residue_at_infinity(expr: &Expr, var: &Symbol) -> Result<Expr, ResidueError> {
    crate::check_cancelled()?;
    check_budget(expr, MAX_INPUT_NODES)?;
    let z = Expr::symbol(var.name());
    let inversion = HashMap::from([(z.clone(), Expr::pow(z.clone(), -1)?)]);
    let inverted = Expr::mul([substitute(expr, &inversion)?, Expr::pow(z, -2)?]);
    coefficient(Expr::mul([
        Expr::integer(-1),
        residue(&inverted, var, &Expr::integer(0))?,
    ]))
}

fn check_budget(expr: &Expr, max_nodes: usize) -> Result<(), ResidueError> {
    let (mut nodes, mut bits, mut bounded) = (0, 0u64, true);
    expr.visit_unique(|node| {
        nodes += 1;
        match node.view() {
            ExprView::Rational(q) => bits = bits.saturating_add(rational_bits(q)),
            ExprView::Pow { exponent, .. } => {
                bounded &= exponent.to_i64().is_some_and(|n| {
                    n.unsigned_abs() <= u64::from(MAX_TAYLOR_SERIES_POWER_EXPONENT)
                });
            }
            _ => {}
        }
    });
    if bounded && nodes <= max_nodes && bits <= MAX_RATIONAL_BITS {
        Ok(())
    } else {
        Err(ResidueError::ExpansionLimit)
    }
}

fn rational_residue(expr: &Expr, var: &Symbol, point: &Expr) -> Result<Option<Expr>, ResidueError> {
    let Some(center) = point.as_rational() else {
        return Ok(None);
    };
    let mut in_grammar = true;
    expr.visit_unique(|node| {
        in_grammar &= match node.view() {
            ExprView::Function { function, args } => {
                matches!(function.name(), "exp" | "sin" | "cos" | "log") && args.len() == 1
            }
            ExprView::Symbol(symbol) => symbol == var,
            ExprView::RationalPow { .. } => false,
            _ => true,
        };
    });
    if !in_grammar {
        return Ok(None);
    }
    let shifted = if center.is_zero() {
        expr.clone()
    } else {
        let z = Expr::symbol(var.name());
        substitute(
            expr,
            &HashMap::from([(z.clone(), Expr::add([z, point.clone()]))]),
        )?
    };
    match laurent_series(&shifted, var, 0) {
        Ok(series) => Ok(Some(Expr::from_normalized_rational(
            series.coefficient(-1).unwrap_or_else(BigRational::zero),
        ))),
        Err(
            LaurentError::Taylor(SeriesError::UnsupportedConstantTerm { .. })
            | LaurentError::UncertifiedDomainCondition { .. }
            | LaurentError::UnsupportedDomainPredicate { .. },
        ) => Ok(None),
        Err(LaurentError::UnsupportedEssentialSingularity { .. }) if matches!(expr.view(), ExprView::Function { function, args: [_] } if function.name() == "exp") => {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

struct LocalExpansion<'a> {
    var: &'a Symbol,
    point: &'a Expr,
    width: usize,
    memo: HashMap<&'a Expr, Jet>,
}

impl<'a> LocalExpansion<'a> {
    fn residue(&mut self, expr: &'a Expr) -> Result<Expr, ResidueError> {
        let answer = match expr.view() {
            ExprView::Function {
                function,
                args: [argument],
            } if matches!(function.name(), "exp" | "Exp") => {
                let phase = self.jet(argument)?;
                if phase.exact && phase.lower == -1 && phase.end() <= 1 {
                    let coefficient_at_pole = phase.at(-1).expect("exact jet");
                    let center = phase.at(0).expect("exact jet");
                    coefficient(Expr::mul([coefficient_at_pole, exponential_value(center)]))?
                } else {
                    self.jet(expr)?.at(-1).ok_or(ResidueError::ExpansionLimit)?
                }
            }
            _ => self.jet(expr)?.at(-1).ok_or(ResidueError::ExpansionLimit)?,
        };
        for condition in expr.domain_conditions() {
            crate::check_cancelled()?;
            self.certify_condition(condition)?;
        }
        Ok(answer)
    }

    fn jet(&mut self, expr: &'a Expr) -> Result<Jet, ResidueError> {
        crate::check_cancelled()?;
        if let Some(jet) = self.memo.get(expr) {
            return Ok(jet.clone());
        }
        let width = self.width;
        let result = match expr.view() {
            ExprView::Rational(value) => {
                Jet::constant(Expr::from_normalized_rational(value.clone()))
            }
            ExprView::Symbol(symbol) if symbol == self.var => {
                Jet::new(0, vec![self.point.clone(), Expr::integer(1)], true)
            }
            ExprView::Symbol(symbol) => Jet::constant(Expr::symbol(symbol.name())),
            ExprView::RationalPow { .. } => {
                return Err(ResidueError::UnsupportedExpression(
                    "noninteger power".to_owned(),
                ));
            }
            ExprView::Add(terms) => {
                let mut sum = Jet::constant(Expr::integer(0));
                for term in terms {
                    sum = sum.add(&self.jet(term)?, width)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = Jet::constant(Expr::integer(1));
                for factor in factors {
                    product = product.multiply(&self.jet(factor)?, width)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => self.jet(base)?.power(
                exponent.to_i32().expect("input exponent was bounded"),
                width,
            )?,
            ExprView::Function { function, args } => match (function.name(), args) {
                (name, []) if ExactConstant::from_name(name).is_some() => {
                    Jet::constant(Expr::apply(name, []))
                }
                (name, [arg]) => {
                    let argument = self.jet(arg)?;
                    self.function(name, argument)?
                }
                (name, _) => return Err(ResidueError::UnsupportedExpression(name.to_owned())),
            },
        };
        self.memo.insert(expr, result.clone());
        Ok(result)
    }

    fn function(&self, name: &str, argument: Jet) -> Result<Jet, ResidueError> {
        let (center, delta) = argument.regular_parts()?;
        let width = self.width;
        let count = delta.composition_terms(width);
        match name {
            "exp" | "Exp" => {
                let value = exponential_value(center);
                let coefficients =
                    factorials(count).map(|n| Expr::mul([value.clone(), reciprocal_integer(n)]));
                delta.compose(coefficients, width)
            }
            "sin" | "Sin" | "cos" | "Cos" | "tan" | "Tan" | "cot" | "Cot" | "sec" | "Sec"
            | "csc" | "Csc" => {
                let (sine, cosine) = trig_values(&center)?;
                let trig = |values: [&Expr; 4]| {
                    delta.compose(
                        factorials(count).enumerate().map(|(i, n)| {
                            Expr::mul([
                                Expr::integer(if i % 4 < 2 { 1 } else { -1 }),
                                values[i % 4].clone(),
                                reciprocal_integer(n),
                            ])
                        }),
                        width,
                    )
                };
                let sin = || trig([&sine, &cosine, &sine, &cosine]);
                let minus_sine = Expr::mul([Expr::integer(-1), sine.clone()]);
                let cos = || trig([&cosine, &minus_sine, &cosine, &minus_sine]);
                match name {
                    "sin" | "Sin" => sin(),
                    "cos" | "Cos" => cos(),
                    "tan" | "Tan" => sin()?.multiply(&cos()?.reciprocal(width)?, width),
                    "cot" | "Cot" => cos()?.multiply(&sin()?.reciprocal(width)?, width),
                    "sec" | "Sec" => cos()?.reciprocal(width),
                    _ => sin()?.reciprocal(width),
                }
            }
            "log" | "Log" => {
                if !off_log_cut(&center)? {
                    return Err(ResidueError::UncertifiedGerm(
                        "logarithm center is on or not known to be off the principal cut",
                    ));
                }
                let value = principal_log(center.clone()).map_err(|error| match error {
                    ComplexBranchError::Cancelled(error) => ResidueError::Cancelled(error),
                    _ => {
                        ResidueError::UncertifiedGerm("could not evaluate the principal logarithm")
                    }
                })?;
                let scaled = delta.multiply(&Jet::constant(inverse(&center)?), width)?;
                let coefficients = std::iter::once(value).chain((1..count).map(|n| {
                    Expr::from_normalized_rational(BigRational::new(
                        BigInt::from(if n % 2 == 0 { -1 } else { 1 }),
                        BigInt::from(n),
                    ))
                }));
                scaled.compose(coefficients, width)
            }
            "gamma" | "Gamma" => self.gamma(center, delta),
            _ => Err(ResidueError::UnsupportedExpression(name.to_owned())),
        }
    }

    fn gamma(&self, mut center: Expr, delta: Jet) -> Result<Jet, ResidueError> {
        if gaussian(&center)?.is_none() && !positive_real(&center) {
            return Err(ResidueError::UncertifiedGerm(
                "Gamma center is not known to be regular or an exact pole",
            ));
        }
        let width = self.width;
        let mut pole_factor = None;
        if let Some(n) = gamma_pole(&center) {
            let n = n.to_u32().ok_or(ResidueError::ExpansionLimit)?;
            // Γ(-n+h) = Γ(1+h) / [h(h-1)...(h-n)].
            let mut factor = delta.clone();
            for k in 1..=n {
                crate::check_cancelled()?;
                let k = Jet::constant(Expr::integer(-i64::from(k)));
                factor = factor.multiply(&delta.add(&k, width)?, width)?;
            }
            pole_factor = Some(factor.reciprocal(width)?);
            center = Expr::integer(1);
        }
        let count = delta.composition_terms(width);
        let value = if center.as_rational().is_some_and(Signed::is_positive) {
            match gamma(&center) {
                Ok(value) => value,
                Err(GammaError::Cancelled(error)) => return Err(error.into()),
                Err(_) => Expr::apply("gamma", [center.clone()]),
            }
        } else {
            Expr::apply("gamma", [center.clone()])
        };
        // Γ' = ψΓ; logarithmic derivatives at the regular center determine the jet.
        let mut psi = Vec::new();
        for (k, n) in factorials(count - 1).enumerate() {
            crate::check_cancelled()?;
            let value = if k == 0 {
                Expr::apply("digamma", [center.clone()])
            } else {
                Expr::apply("PolyGamma", [Expr::integer(k), center.clone()])
            };
            psi.push(Expr::mul([value, reciprocal_integer(n)]));
        }
        let mut coefficients = vec![value];
        for n in 1..count {
            crate::check_cancelled()?;
            let next = product_coefficient(&psi, &coefficients, n - 1, &CanonicalRing)
                .map_err(series_error)?;
            coefficients.push(coefficient(Expr::mul([
                next,
                reciprocal_integer(BigInt::from(n)),
            ]))?);
        }
        let regular = delta.compose(coefficients, width)?;
        match pole_factor {
            Some(factor) => regular.multiply(&factor, width),
            None => Ok(regular),
        }
    }

    fn certify_condition(&mut self, condition: &'a DomainCondition) -> Result<(), ResidueError> {
        let proven = match condition {
            DomainCondition::NonZero(expr) => self.jet(expr)?.certifies_nonzero()?,
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (COMPLEX_LOG_BRANCH_PREDICATE, [arg]) => {
                    off_log_cut(&self.jet(arg)?.regular_parts()?.0)?
                }
                (REAL_POSITIVE_DOMAIN_PREDICATE, [arg]) if self.real_on_axis(arg) => {
                    self.jet(arg)?.certifies_axis_positivity()?
                }
                (REAL_GAMMA_DOMAIN_PREDICATE, [arg]) if self.real_on_axis(arg) => {
                    let (center, delta) = self.jet(arg)?.regular_parts()?;
                    if gamma_pole(&center).is_some() {
                        delta.certifies_nonzero()?
                    } else {
                        center.as_rational().is_some() || positive_real(&center)
                    }
                }
                _ => false,
            },
        };
        if proven {
            Ok(())
        } else {
            Err(ResidueError::UncertifiedDomain(condition.clone()))
        }
    }

    fn real_on_axis(&self, expr: &Expr) -> bool {
        match expr.view() {
            ExprView::Rational(_) => true,
            ExprView::Symbol(symbol) => {
                symbol == self.var
                    && (self.point.as_rational().is_some() || pi_multiple(self.point).is_some())
            }
            ExprView::Function { function, args: [] } => matches!(function.name(), "Pi" | "E"),
            _ => expr.children().iter().all(|arg| self.real_on_axis(arg)),
        }
    }
}

// The dense window starts at a lower bound on valuation, with zero coefficients
// below it. An inexact window makes no claim beyond its last coefficient.
#[derive(Clone)]
struct Jet {
    lower: i64,
    coefficients: Vec<Expr>,
    exact: bool,
}

impl Jet {
    fn new(lower: i64, mut coefficients: Vec<Expr>, exact: bool) -> Self {
        let zeros = coefficients.iter().take_while(|c| is_zero(c)).count();
        coefficients.drain(..zeros);
        if exact {
            while coefficients.last().is_some_and(is_zero) {
                coefficients.pop();
            }
        }
        Self {
            lower: if exact && coefficients.is_empty() {
                0
            } else {
                lower + zeros as i64
            },
            coefficients,
            exact,
        }
    }

    fn constant(value: Expr) -> Self {
        Self::new(0, vec![value], true)
    }

    fn at(&self, degree: i64) -> Option<Expr> {
        if degree < self.lower {
            return Some(Expr::integer(0));
        }
        self.coefficients
            .get((degree - self.lower) as usize)
            .cloned()
            .or_else(|| self.exact.then(|| Expr::integer(0)))
    }

    fn is_zero(&self) -> bool {
        self.exact && self.coefficients.is_empty()
    }

    fn certifies_nonzero(&self) -> Result<bool, ResidueError> {
        for coefficient in &self.coefficients {
            if nonzero(coefficient)? {
                return Ok(true);
            }
        }
        if self.exact {
            Ok(false)
        } else {
            Err(ResidueError::ExpansionLimit)
        }
    }

    fn certifies_axis_positivity(&self) -> Result<bool, ResidueError> {
        if self.coefficients.is_empty() && !self.exact {
            return Err(ResidueError::ExpansionLimit);
        }
        Ok(self.lower % 2 == 0 && self.coefficients.first().is_some_and(positive_real))
    }

    fn end(&self) -> i64 {
        self.lower + self.coefficients.len() as i64
    }

    fn add(&self, rhs: &Self, width: usize) -> Result<Self, ResidueError> {
        if self.is_zero() {
            return Ok(rhs.clone());
        }
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        let start = self.lower.min(rhs.lower);
        let end = match (self.exact, rhs.exact) {
            (true, true) => self.end().max(rhs.end()),
            (true, false) => rhs.end(),
            (false, true) => self.end(),
            (false, false) => self.end().min(rhs.end()),
        };
        let stop = end.min(
            start
                .checked_add(width as i64)
                .ok_or(ResidueError::ExpansionLimit)?,
        );
        let sum = self
            .window(stop)?
            .add(&rhs.window(stop)?, &CanonicalRing)
            .map_err(series_error)?;
        Self::from_coefficients(
            start,
            sum.into_coefficients(),
            self.exact && rhs.exact && stop == end,
        )
    }

    fn window(&self, end: i64) -> Result<TruncatedLaurentSeries<Expr>, ResidueError> {
        let length = usize::try_from(end.max(self.lower) - self.lower)
            .map_err(|_| ResidueError::ExpansionLimit)?;
        let mut values = self.coefficients[..length.min(self.coefficients.len())].to_vec();
        values.resize(length, Expr::integer(0));
        TruncatedLaurentSeries::new(self.lower, values).map_err(series_error)
    }

    fn from_coefficients(
        lower: i64,
        mut values: Vec<Expr>,
        exact: bool,
    ) -> Result<Self, ResidueError> {
        for value in &mut values {
            crate::check_cancelled()?;
            *value = coefficient(value.clone())?;
        }
        Ok(Self::new(lower, values, exact))
    }

    fn multiply(&self, rhs: &Self, width: usize) -> Result<Self, ResidueError> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::constant(Expr::integer(0)));
        }
        let lower = bounded_degree(
            self.lower
                .checked_add(rhs.lower)
                .ok_or(ResidueError::ExpansionLimit)?,
        )?;
        let left_len = self.coefficients.len();
        let right_len = rhs.coefficients.len();
        let length = match (self.exact, rhs.exact) {
            (true, true) => left_len + right_len - 1,
            (true, false) => right_len,
            (false, true) => left_len,
            (false, false) => left_len.min(right_len),
        };
        let coefficients = convolve(
            &self.coefficients,
            &rhs.coefficients,
            length.min(width),
            &CanonicalRing,
        )
        .map_err(series_error)?;
        Self::from_coefficients(
            lower,
            coefficients,
            self.exact && rhs.exact && length <= width,
        )
    }

    fn reciprocal(&self, width: usize) -> Result<Self, ResidueError> {
        let lead = self.coefficients.first().ok_or(if self.exact {
            ResidueError::UncertifiedGerm("identically zero denominator")
        } else {
            ResidueError::ExpansionLimit
        })?;
        if !nonzero(lead)? {
            return Err(ResidueError::UncertifiedGerm(
                "leading coefficient is not provably nonzero",
            ));
        }
        let exact = self.exact && self.coefficients.len() == 1;
        let length = if exact {
            1
        } else if self.exact {
            width
        } else {
            self.coefficients.len()
        };
        let values = quotient(
            &[Expr::integer(1)],
            &self.coefficients,
            length,
            &FormalExprField,
        )
        .map_err(series_error)?;
        Self::from_coefficients(-self.lower, values, exact)
    }

    fn power(&self, exponent: i32, width: usize) -> Result<Self, ResidueError> {
        let base = if exponent < 0 {
            self.reciprocal(width)?
        } else {
            self.clone()
        };
        // Each intermediate product must satisfy the Gaussian coefficient budget.
        pow_by(
            Self::constant(Expr::integer(1)),
            base,
            exponent.unsigned_abs() as usize,
            |left, right| left.multiply(right, width),
        )
    }

    fn regular_parts(self) -> Result<(Expr, Self), ResidueError> {
        if self.coefficients.is_empty() && !self.exact && self.lower <= 0 {
            return Err(ResidueError::ExpansionLimit);
        }
        if self.lower < 0 {
            return Err(ResidueError::UncertifiedGerm(
                "function argument is not regular",
            ));
        }
        let center = self.at(0).ok_or(ResidueError::ExpansionLimit)?;
        let delta = if self.lower == 0 && !self.coefficients.is_empty() {
            Self::new(
                1,
                self.coefficients.into_iter().skip(1).collect(),
                self.exact,
            )
        } else {
            self
        };
        Ok((center, delta))
    }

    fn composition_terms(&self, width: usize) -> usize {
        if self.is_zero() {
            1
        } else {
            1 + (width - 1) / self.lower as usize
        }
    }

    fn compose(
        &self,
        coefficients: impl IntoIterator<Item = Expr>,
        width: usize,
    ) -> Result<Self, ResidueError> {
        let mut outer = Vec::new();
        for value in coefficients {
            crate::check_cancelled()?;
            outer.push(value);
        }
        if self.is_zero() {
            return Ok(Self::constant(outer.remove(0)));
        }
        // The outer expansion includes ceil(width / valuation) terms, so its
        // unknown tail cannot affect this absolute window.
        let precision = if self.exact {
            width
        } else {
            width.min(self.end() as usize)
        };
        let mut delta = vec![Expr::integer(0); precision];
        for (out, value) in delta
            .iter_mut()
            .skip(self.lower as usize)
            .zip(&self.coefficients)
        {
            crate::check_cancelled()?;
            *out = value.clone();
        }
        outer.resize(precision, Expr::integer(0));
        let series = TruncatedPowerSeries::new(outer)
            .compose(&TruncatedPowerSeries::new(delta), &CanonicalRing)
            .map_err(series_error)?;
        Self::from_coefficients(0, series.into_coefficients(), false)
    }
}

fn series_error<E>(error: KernelError<E>) -> ResidueError {
    match error {
        KernelError::Cancelled(cause) => ResidueError::Cancelled(cause),
        KernelError::NonUnit | KernelError::Scalar(_) => {
            ResidueError::UncertifiedGerm("leading coefficient is not provably nonzero")
        }
        _ => ResidueError::ExpansionLimit,
    }
}

fn exponential_value(center: Expr) -> Expr {
    if is_zero(&center) {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [center])
    }
}

fn bounded_degree(degree: i64) -> Result<i64, ResidueError> {
    if degree.abs() <= MAX_LAURENT_EXPONENT_MAGNITUDE {
        Ok(degree)
    } else {
        Err(ResidueError::ExpansionLimit)
    }
}

fn coefficient(expr: Expr) -> Result<Expr, ResidueError> {
    check_budget(&expr, MAX_COEFFICIENT_NODES)?;
    Ok(gaussian(&expr)?.map_or(expr, |value| value.to_expr()))
}

fn inverse(expr: &Expr) -> Result<Expr, ResidueError> {
    if !nonzero(expr)? {
        return Err(ResidueError::UncertifiedGerm(
            "leading coefficient is not provably nonzero",
        ));
    }
    coefficient(Expr::pow(expr.clone(), -1)?)
}

fn nonzero(expr: &Expr) -> Result<bool, ResidueError> {
    if let Some(value) = gaussian(expr)? {
        return Ok(!value.is_zero());
    }
    Ok(match expr.view() {
        ExprView::Mul(factors) => {
            for factor in factors {
                if !nonzero(factor)? {
                    return Ok(false);
                }
            }
            true
        }
        ExprView::Pow { base, .. } => nonzero(base)?,
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi" | "E", []) | ("exp" | "gamma" | "sin" | "cos", [_]) => true,
            ("log", [arg]) => off_log_cut(arg)? && !arg.as_rational().is_some_and(One::is_one),
            _ => false,
        },
        _ => false,
    })
}

fn is_zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}

fn positive_real(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Signed::is_positive)
        || pi_multiple(expr).is_some_and(|q| q.is_positive())
        || matches!(expr.view(), ExprView::Function { function, args: [] } if function.name() == "E")
}

fn off_log_cut(expr: &Expr) -> Result<bool, ResidueError> {
    Ok(positive_real(expr) || gaussian(expr)?.is_some_and(|value| !value.is_real()))
}

fn gamma_pole(expr: &Expr) -> Option<BigInt> {
    let x = expr.as_rational()?;
    (x.is_integer() && !x.is_positive()).then(|| -x.to_integer())
}

fn trig_values(center: &Expr) -> Result<(Expr, Expr), ResidueError> {
    if let Some(q) = pi_multiple(center) {
        let turns = q * BigInt::from(2);
        if turns.is_integer() {
            let turn = ((turns.to_integer() % 4i32) + 4i32) % 4i32;
            let values = [(0, 1), (1, 0), (0, -1), (-1, 0)];
            let (s, c) = values[turn.to_usize().expect("turn is between zero and three")];
            return Ok((Expr::integer(s), Expr::integer(c)));
        }
    } else if !is_zero(center) && gaussian(center)?.is_none() {
        return Err(ResidueError::UncertifiedGerm(
            "unsupported trigonometric center",
        ));
    }
    if is_zero(center) {
        return Ok((Expr::integer(0), Expr::integer(1)));
    }
    // Nonzero Gaussian rationals cannot be real nonzero integer or half-integer multiples of Pi.
    Ok((
        Expr::apply("sin", [center.clone()]),
        Expr::apply("cos", [center.clone()]),
    ))
}

fn pi_multiple(expr: &Expr) -> Option<BigRational> {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    if expr == &pi {
        return Some(BigRational::one());
    }
    if let ExprView::Mul([factor, constant]) = expr.view()
        && constant == &pi
    {
        return factor.as_rational().cloned();
    }
    None
}

fn factorials(count: usize) -> impl Iterator<Item = BigInt> {
    (0..count).scan(BigInt::one(), |factorial, i| {
        *factorial *= i.max(1);
        Some(factorial.clone())
    })
}

fn reciprocal_integer(denominator: BigInt) -> Expr {
    Expr::from_normalized_rational(BigRational::new(BigInt::one(), denominator))
}

fn gaussian(expr: &Expr) -> Result<Option<GaussianRational>, ResidueError> {
    match GaussianRational::from_expr_with_total_bit_budget(expr, MAX_RATIONAL_BITS) {
        Ok(value) => Ok(Some(value)),
        Err(GaussianRationalError::Cancelled(error)) => Err(error.into()),
        Err(GaussianRationalError::BitBudgetExceeded { .. }) => Err(ResidueError::ExpansionLimit),
        Err(_) => Ok(None),
    }
}

fn rational_bits(value: &BigRational) -> u64 {
    value.numer().bits() + value.denom().bits()
}

#[test]
fn symbolic_residue_extends_the_window_for_high_poles() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let numerator = Expr::apply("exp", [Expr::integer(1) + &x]);
    let source = numerator * Expr::pow(x, -34).unwrap();
    let expected = Expr::apply("exp", [Expr::integer(1)])
        * reciprocal_integer((1..=33).map(BigInt::from).product());
    assert_eq!(
        residue(&source, &variable, &Expr::integer(0)).unwrap(),
        expected
    );
}

#[cfg(test)]
#[test]
fn exact_zero_remains_regular_after_negative_degree_cancellation() {
    let a = Jet::new(-3, vec![Expr::integer(-1)], true);
    let b = Jet::new(-3, vec![Expr::integer(1)], true);
    let (constant, tail) = a.add(&b, 2).unwrap().regular_parts().unwrap();
    assert!(is_zero(&constant) && tail.is_zero());
}

#[test]
fn residue_of_exact_exponential_simple_pole_extracts_one_coefficient() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let pole = Expr::pow(x.clone(), -1).unwrap();
    assert_eq!(
        residue(
            &Expr::apply("exp", [pole.clone()]),
            &variable,
            &Expr::integer(0)
        )
        .unwrap(),
        Expr::integer(1)
    );
    let shifted = Expr::integer(2) + &Expr::integer(3) * &pole;
    assert_eq!(
        residue(&Expr::apply("exp", [shifted]), &variable, &Expr::integer(0)).unwrap(),
        Expr::integer(3) * Expr::apply("exp", [Expr::integer(2)])
    );
    assert!(
        residue(
            &Expr::apply("exp", [pole + x]),
            &variable,
            &Expr::integer(0)
        )
        .is_err()
    );
}

#[test]
fn residue_of_a_movable_simple_pole_is_exact() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let variable = Symbol::new("x");
    let source = Expr::pow(&x - &a, -1).unwrap();
    assert_eq!(residue(&source, &variable, &a).unwrap(), Expr::integer(1));
    assert_eq!(
        residue(&source, &variable, &x),
        Err(ResidueError::UnsupportedPoint)
    );
}
