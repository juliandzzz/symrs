//! Exact digital-filter recurrences and bilinear transforms.

use std::collections::HashMap;

use num_rational::BigRational;

use num_traits::Signed;
use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs_algebra::{
    ParametricPolynomial, ParametricPolynomialError, Polynomial, RationalFunction,
    RationalFunctionError,
};
use symrs_core::{
    DomainCondition, ExactConstant, Expr, ExprError, FunctionSymbol, Symbol, substitute,
};
use thiserror::Error;

use super::inverse::{CausalRational, MAX_COEFFICIENT_BITS, MAX_DEGREE, Pole, RationalZError};
use super::{negate, sine_cosine};

const MAX_SYMBOLIC_JURY_ORDER: usize = 8;

/// A causal linear, time-invariant filter defined by `A(z⁻¹)y = B(z⁻¹)x`.
/// Coefficients may be exact rational functions of parameters other than `z`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DigitalFilter {
    variable: Symbol,
    feedforward: Vec<RationalFunction>,
    feedback: Vec<RationalFunction>,
    coefficient_domain: Vec<DomainCondition>,
}

#[derive(Debug, Error)]
pub enum DigitalFilterError {
    #[error("the zero-delay output coefficient must be nonzero")]
    MissingLeadingFeedback,
    #[error("coefficient depends on the transfer variable {0}")]
    VariableDependentCoefficient(String),
    #[error("bilinear substitution target {0} collides with a coefficient parameter")]
    TargetVariableCollision(String),
    #[error(
        "sample period must be positive, within the coefficient bit bound, and independent of the transfer variables"
    )]
    InvalidSamplePeriod,
    #[error("symbolic Jury order {0} exceeds {MAX_SYMBOLIC_JURY_ORDER}")]
    SymbolicJuryLimit(usize),
    #[error("Boolean Jury stability requires rational coefficient specialization")]
    SymbolicJuryDecision,
    #[error(transparent)]
    RationalZ(#[from] RationalZError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    ParametricPolynomial(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl DigitalFilter {
    /// Constructs the declared recurrence from increasing delay coefficients.
    /// The feedback slice includes the nonzero current-output coefficient `a₀`.
    /// An empty feedforward slice specifies zero input gain.
    pub fn from_coefficients(
        variable: Symbol,
        feedforward: &[Expr],
        feedback: &[Expr],
    ) -> Result<Self, DigitalFilterError> {
        check_degree(feedforward.len().max(feedback.len()).saturating_sub(1))?;
        let mut coefficient_domain = Vec::new();
        let mut parse = |values: &[Expr]| -> Result<Vec<_>, DigitalFilterError> {
            let mut coefficients = Vec::with_capacity(values.len());
            for expr in values {
                if expr.contains_symbol(&variable) {
                    return Err(DigitalFilterError::VariableDependentCoefficient(
                        variable.name().to_owned(),
                    ));
                }
                let coefficient = RationalFunction::from_expr_algebraic(expr)?;
                coefficient_domain.extend_from_slice(expr.domain_conditions());
                coefficients.push(coefficient);
            }
            Ok(coefficients)
        };
        let feedforward = parse(feedforward)?;
        let feedback = parse(feedback)?;
        Self::from_delay_polynomials(variable, feedforward, feedback, coefficient_domain)
    }

    /// Constructs a recurrence for the reduced, proper transfer in `z`.
    pub fn from_transfer(
        transfer: &RationalFunction,
        variable: Symbol,
    ) -> Result<Self, DigitalFilterError> {
        let numerator = parametric(transfer.numerator(), &variable)?;
        let denominator = parametric(transfer.denominator(), &variable)?;
        let order = denominator
            .degree()
            .expect("rational denominators are nonzero");
        if numerator.degree() > Some(order) {
            return Err(RationalZError::NonCausal.into());
        }
        let coefficients =
            |poly: &ParametricPolynomial| (0..=order).rev().map(|k| poly.coefficient(k)).collect();
        Self::from_delay_polynomials(
            variable,
            coefficients(&numerator),
            coefficients(&denominator),
            Vec::new(),
        )
    }

    /// The indeterminate of the transfer function.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// The stored recurrence coefficients (feedforward, feedback), in increasing delay order.
    pub fn coefficients(&self) -> (&[RationalFunction], &[RationalFunction]) {
        (&self.feedforward, &self.feedback)
    }

    /// Returns the reduced algebraic transfer. Coefficient domain restrictions
    /// are exposed separately because rational functions discard removable holes.
    pub fn transfer(&self) -> Result<RationalFunction, DigitalFilterError> {
        let order = self.feedforward.len().max(self.feedback.len()) - 1;
        let z = RationalFunction::variable(self.variable.clone());
        let numerator = horner(&self.feedforward, &z)?
            .mul(&z.pow((order + 1 - self.feedforward.len()) as u32)?)?;
        let denominator =
            horner(&self.feedback, &z)?.mul(&z.pow((order + 1 - self.feedback.len()) as u32)?)?;
        Ok(numerator.div(&denominator)?)
    }

    /// Returns the parameter conditions under which the declared recurrence is defined.
    pub fn coefficient_domain(&self) -> &[DomainCondition] {
        &self.coefficient_domain
    }

    /// Returns the right-hand side of `output[n] = ...` for the declared recurrence.
    pub fn recurrence(
        &self,
        index: &Expr,
        input: &FunctionSymbol,
        output: &FunctionSymbol,
    ) -> Result<Expr, DigitalFilterError> {
        let samples = |name: &FunctionSymbol, coefficients: &[RationalFunction], start: usize| {
            coefficients
                .iter()
                .enumerate()
                .skip(start)
                .filter(|(_, c)| !c.is_zero())
                .map(|(lag, c)| {
                    let time = Expr::add([index.clone(), Expr::integer(-(lag as i64))]);
                    Ok(Expr::mul([c.to_expr()?, Expr::apply(name.name(), [time])]))
                })
                .collect::<Result<Vec<_>, RationalFunctionError>>()
        };
        let input = Expr::add(samples(input, &self.feedforward, 0)?);
        let feedback = Expr::add(samples(output, &self.feedback, 1)?);
        let inverse_leading = Expr::pow(self.feedback[0].to_expr()?, -1)?;
        let result = Expr::mul([Expr::add([input, negate(feedback)]), inverse_leading]);
        Ok(result.with_conditions(self.coefficient_domain.iter().cloned()))
    }

    /// Evaluates the reduced transfer at `z = cos(ω) + i sin(ω)`.
    /// The real angular frequency `ω` is in radians per sample.
    pub fn frequency_response(&self, omega: &Expr) -> Result<Expr, DigitalFilterError> {
        let transfer = self.transfer()?;
        let (sin, cos) = sine_cosine(omega);
        let unit = Expr::add([
            cos,
            Expr::mul([Expr::exact_constant(ExactConstant::ImaginaryUnit), sin]),
        ]);
        let z = Expr::symbol(self.variable.name());
        let evaluate = |poly: &Polynomial| -> Result<Expr, ExprError> {
            let value = substitute(&poly.to_expr(), &HashMap::from([(z.clone(), unit.clone())]))?;
            Ok(symrs::simplify_full(&value, None))
        };
        let response = Expr::mul([
            evaluate(transfer.numerator())?,
            Expr::pow(evaluate(transfer.denominator())?, -1)?,
        ]);
        Ok(response.with_conditions(self.coefficient_domain.iter().cloned()))
    }

    /// Finite poles of the reduced transfer after rational specialization.
    pub fn poles(&self) -> Result<Vec<Pole>, DigitalFilterError> {
        Ok(CausalRational::new(&self.transfer()?, &self.variable)?.poles()?)
    }

    /// Finite zeros of the reduced transfer after rational specialization.
    pub fn zeros(&self) -> Result<Vec<Pole>, DigitalFilterError> {
        Ok(CausalRational::new(&self.transfer()?, &self.variable)?.zeros()?)
    }

    /// Exact zero-state impulse samples after rational specialization.
    pub fn impulse_series(&self, count: usize) -> Result<Vec<BigRational>, DigitalFilterError> {
        Ok(CausalRational::new(&self.transfer()?, &self.variable)?.impulse_series(count)?)
    }

    /// Strict Jury test of the declared feedback modes for rational coefficients.
    /// A canceled unstable mode in the recurrence still fails this test.
    pub fn is_strictly_stable(&self) -> Result<bool, DigitalFilterError> {
        if self.feedback.iter().any(|c| c.as_rational().is_none()) {
            return Err(DigitalFilterError::SymbolicJuryDecision);
        }
        Ok(self.jury_margins()?.iter().all(|margin| {
            margin
                .as_rational()
                .expect("rational Jury margins stay rational")
                .is_positive()
        }))
    }

    /// For real coefficient specializations in the coefficient domain, the
    /// declared recurrence is strictly Jury-stable iff every returned margin
    /// is positive. No sign is assumed for symbolic margins.
    pub fn jury_margins(&self) -> Result<Vec<Expr>, DigitalFilterError> {
        let order = self.feedback.len() - 1;
        if order > MAX_SYMBOLIC_JURY_ORDER
            && self.feedback.iter().any(|a| a.as_rational().is_none())
        {
            return Err(DigitalFilterError::SymbolicJuryLimit(order));
        }
        let mut row = self
            .feedback
            .iter()
            .map(RationalFunction::to_expr)
            .collect::<Result<Vec<_>, _>>()?;
        let mut margins = Vec::with_capacity(order);
        while let [first, .., last] = row.as_slice() {
            let inner = row
                .iter()
                .zip(row.iter().rev())
                .take(row.len() - 1)
                .map(|(a, b)| {
                    Expr::add([
                        Expr::mul([first.clone(), a.clone()]),
                        negate(Expr::mul([last.clone(), b.clone()])),
                    ])
                });
            let mut inner = inner.collect::<Vec<_>>();
            let margin = inner[0].clone();
            margins.push(margin.clone());
            if let Some(q) = margin.as_rational() {
                if !q.is_positive() {
                    break;
                }
                let scale = Expr::from_normalized_rational(q.recip());
                for a in &mut inner {
                    *a = Expr::mul([scale.clone(), a.clone()]);
                }
            }
            row = inner;
        }
        Ok(margins)
    }

    /// Tustin discretization: substitute `s = (2/T)(z−1)/(z+1)`.
    /// The sample period may be a positive rational or a parameter carrying the
    /// generic `real_positive` domain guard; its conditions are retained on the filter.
    /// The analog expression is parsed algebraically; its own source conditions are not retained.
    pub fn from_analog(
        analog: &RationalFunction,
        s: &Symbol,
        z: Symbol,
        period: &Expr,
    ) -> Result<Self, DigitalFilterError> {
        validate_tustin_source(analog, s, &z)?;
        validate_sample_period(period, &[s, &z])?;
        let k = rate(period)?;
        let z_value = RationalFunction::variable(z.clone());
        let one = RationalFunction::one();
        let substitution = k.mul(&z_value.sub(&one)?)?.div(&z_value.add(&one)?)?;
        let discrete = analog.substitute(&HashMap::from([(s.clone(), substitution)]))?;
        let mut filter = Self::from_transfer(&discrete, z)?;
        filter
            .coefficient_domain
            .extend(period.domain_conditions().iter().cloned());
        filter.coefficient_domain.sort_unstable();
        filter.coefficient_domain.dedup();
        Ok(filter)
    }

    /// Inverse Tustin mapping of the algebraic transfer: `z = (2/T+s)/(2/T−s)`.
    /// The returned algebraic transfer carries no expression conditions; the filter's
    /// coefficient domain and the supplied sample-period guard are its domain contract.
    pub fn to_analog(
        &self,
        s: Symbol,
        period: &Expr,
    ) -> Result<RationalFunction, DigitalFilterError> {
        let transfer = self.transfer()?;
        validate_tustin_source(&transfer, &self.variable, &s)?;
        validate_sample_period(period, &[&self.variable, &s])?;
        let k = rate(period)?;
        let s_value = RationalFunction::variable(s);
        let substitution = k.add(&s_value)?.div(&k.sub(&s_value)?)?;
        Ok(transfer.substitute(&HashMap::from([(self.variable.clone(), substitution)]))?)
    }

    fn from_delay_polynomials(
        variable: Symbol,
        mut feedforward: Vec<RationalFunction>,
        mut feedback: Vec<RationalFunction>,
        mut coefficient_domain: Vec<DomainCondition>,
    ) -> Result<Self, DigitalFilterError> {
        let leading = feedback
            .first()
            .filter(|c| !c.is_zero())
            .ok_or(DigitalFilterError::MissingLeadingFeedback)?;
        for c in feedforward.iter().chain(&feedback) {
            check_coefficient_bits(c.numerator())?;
            check_coefficient_bits(c.denominator())?;
            coefficient_domain.extend_from_slice(c.to_expr()?.domain_conditions());
        }
        if leading.as_rational().is_none() {
            coefficient_domain.push(DomainCondition::NonZero(leading.numerator().to_expr()));
        }
        coefficient_domain.sort_unstable();
        coefficient_domain.dedup();
        trim(&mut feedforward);
        trim(&mut feedback);
        Ok(Self {
            variable,
            feedforward,
            feedback,
            coefficient_domain,
        })
    }
}

fn check_degree(degree: usize) -> Result<(), RationalZError> {
    if degree > MAX_DEGREE {
        return Err(RationalZError::DegreeLimit(degree));
    }
    Ok(())
}

fn check_coefficient_bits(polynomial: &Polynomial) -> Result<(), RationalZError> {
    if polynomial
        .terms()
        .any(|(_, q)| q.numer().bits().max(q.denom().bits()) > MAX_COEFFICIENT_BITS)
    {
        return Err(RationalZError::CoefficientLimit);
    }
    Ok(())
}

fn check_sparse_degree(polynomial: &Polynomial, variable: &Symbol) -> Result<(), RationalZError> {
    if let Some(position) = polynomial.variables().iter().position(|v| v == variable) {
        let degree = polynomial
            .terms()
            .map(|(exponents, _)| exponents[position] as usize)
            .max()
            .expect("a canonical polynomial lists only variables it uses");
        check_degree(degree)?;
    }
    check_coefficient_bits(polynomial)
}

fn parametric(
    poly: &Polynomial,
    variable: &Symbol,
) -> Result<ParametricPolynomial, DigitalFilterError> {
    check_sparse_degree(poly, variable)?;
    Ok(ParametricPolynomial::from_expr(&poly.to_expr(), variable)?)
}

fn trim(coefficients: &mut Vec<RationalFunction>) {
    let count = coefficients
        .iter()
        .rposition(|c| !c.is_zero())
        .map_or(0, |last| last + 1);
    coefficients.truncate(count);
}

fn horner(
    coefficients: &[RationalFunction],
    variable: &RationalFunction,
) -> Result<RationalFunction, RationalFunctionError> {
    coefficients
        .iter()
        .try_fold(RationalFunction::zero(), |poly, c| {
            poly.mul(variable)?.add(c)
        })
}

fn rate(period: &Expr) -> Result<RationalFunction, DigitalFilterError> {
    let period = RationalFunction::from_expr_algebraic(period)?;
    let reciprocal = period.reciprocal()?;
    Ok(reciprocal.add(&reciprocal)?)
}

/// Accepts a positive rational or a parameter carrying the generic positive-real guard.
fn validate_sample_period(
    period: &Expr,
    transfer_variables: &[&Symbol],
) -> Result<(), DigitalFilterError> {
    if transfer_variables
        .iter()
        .any(|variable| period.contains_symbol(variable))
    {
        return Err(DigitalFilterError::InvalidSamplePeriod);
    }
    if let Some(value) = period.as_rational() {
        return if value.is_positive()
            && value.numer().bits().max(value.denom().bits()) <= MAX_COEFFICIENT_BITS
        {
            Ok(())
        } else {
            Err(DigitalFilterError::InvalidSamplePeriod)
        };
    }
    let bare = period.without_conditions();
    let proven_positive = period.domain_conditions().iter().any(|condition| {
        matches!(condition, DomainCondition::Predicate { name, args }
            if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE
                && args.len() == 1
                && args[0] == bare)
    });
    if proven_positive {
        Ok(())
    } else {
        Err(DigitalFilterError::InvalidSamplePeriod)
    }
}

fn validate_tustin_source(
    transfer: &RationalFunction,
    source: &Symbol,
    target: &Symbol,
) -> Result<(), DigitalFilterError> {
    for poly in [transfer.numerator(), transfer.denominator()] {
        if source != target && poly.variables().contains(target) {
            return Err(DigitalFilterError::TargetVariableCollision(
                target.name().to_owned(),
            ));
        }
        check_sparse_degree(poly, source)?;
    }
    Ok(())
}
