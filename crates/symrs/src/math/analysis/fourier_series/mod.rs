//! Exact Fourier projections and their periodic synthesis.

mod projection;

use std::{cmp::Ordering, num::NonZeroU64, slice};

use crate::math::numeric_predicates::is_real_expression;
use crate::math::{Piecewise, Predicate, PredicateDecision, is_exact_negative, is_exact_positive};
use crate::{ExactConstant, Expr, ExprExt, ExprView, Symbol, cos, pi, sin};

pub use projection::{FourierError, MAX_FOURIER_DEGREE};
use projection::{Piece, affine_rate, coefficient, half, integer_phases, normalize, reciprocal};

/// Fourier projections of a real function on one period `[lower, upper]`.
/// The basis is `cos(nωx), sin(nωx)`, where `ω = 2π / (upper - lower)`.
/// Exact integration supports polynomial amplitudes and affine sine/cosine
/// terms; zero-frequency integrals can also use the rational-endpoint backend.
/// Free parameters in the source are interpreted as real.
#[derive(Debug)]
pub struct FourierSeries<'a> {
    variable: &'a Symbol,
    period: Expr,
    frequency: Expr,
    pieces: Vec<Piece<'a>>,
}

/// Exact evaluation of the infinite Parseval sum for a real Fourier series.
/// The constants satisfy `mean_square = constant_term + harmonic_sum`,
/// where `harmonic_sum` is the sum of [`Self::harmonic_term`] over positive modes.
#[derive(Debug)]
pub struct ParsevalIdentity<'s, 'a> {
    pub mean_square: Expr,
    pub constant_term: Expr,
    pub harmonic_sum: Expr,
    series: &'s FourierSeries<'a>,
}

impl ParsevalIdentity<'_, '_> {
    /// Returns `(a_n²+b_n²)/2`, the positive-mode summand.
    ///
    /// # Errors
    /// Returns an error if either coefficient cannot be computed exactly.
    pub fn harmonic_term(&self, n: NonZeroU64) -> Result<Expr, FourierError> {
        let (a, b) = self.series.real_coefficients(n.get())?;
        Ok(half() * (a.pow_i64(2)? + b.pow_i64(2)?))
    }
}

impl<'a> FourierSeries<'a> {
    /// Uses an ordinary expression on the full period.
    ///
    /// # Errors
    /// Rejects an invalid interval or a branch with known non-real values or
    /// variable-dependent guards.
    pub fn new(
        value: &'a Expr,
        variable: &'a Symbol,
        lower: Expr,
        upper: Expr,
    ) -> Result<Self, FourierError> {
        let mut series = Self::interval(variable, &lower, &upper)?;
        series
            .pieces
            .push(Piece::new(value, variable, [lower, upper])?);
        Ok(series)
    }

    /// Uses the first matching branch of an ordered [`Piecewise`] on each open
    /// subinterval. Values at isolated points do not affect the integrals.
    ///
    /// # Errors
    /// Rejects invalid intervals, unsupported predicates, uncovered open
    /// subintervals, or invalid active branches.
    pub fn from_piecewise(
        value: &'a Piecewise,
        variable: &'a Symbol,
        lower: Expr,
        upper: Expr,
    ) -> Result<Self, FourierError> {
        let mut series = Self::interval(variable, &lower, &upper)?;
        let mut cuts = vec![lower, upper];
        let mut branches = Vec::new();
        for branch in value.branches() {
            let (argument, matches) = condition(&branch.condition);
            insert_cuts(&argument, variable, &mut cuts)?;
            branches.push((argument, matches, &branch.value));
        }
        for pair in cuts.windows(2) {
            let midpoint = (&pair[0] + &pair[1]) * half();
            let mut selected = None;
            for (argument, matches, branch) in &branches {
                let evaluated = argument.subs([(variable, &midpoint)])?;
                if matches.contains(&order(&evaluated, &Expr::integer(0))?) {
                    selected = Some(*branch);
                    break;
                }
            }
            let branch = selected
                .or(value.default())
                .ok_or(FourierError::UncoveredInterval)?;
            series.pieces.push(Piece::new(
                branch,
                variable,
                [pair[0].clone(), pair[1].clone()],
            )?);
        }
        Ok(series)
    }

    /// Returns `(a_n, b_n)` with `a_0` twice the mean and `b_0 = 0`.
    ///
    /// # Errors
    /// Returns an error if exact integration or simplification cannot complete.
    pub fn real_coefficients(&self, n: u64) -> Result<(Expr, Expr), FourierError> {
        if n == 0 {
            return Ok((
                normalize(&(2 * self.mean_integral(Clone::clone)?))?,
                0.into(),
            ));
        }
        self.project(self.phase(n))
    }

    /// Returns `(a_n, b_n)` for a formal positive integer `mode`. The
    /// returned expressions are valid only on that discrete domain.
    ///
    /// # Errors
    /// The mode must be fresh in the variable, endpoints, and polynomial
    /// branches. Exact integration or simplification may also fail.
    pub fn symbolic_real_coefficients(&self, mode: &Symbol) -> Result<(Expr, Expr), FourierError> {
        if self.variable == mode
            || !self
                .pieces
                .iter()
                .all(|piece| piece.allows_symbolic_mode(self.variable, mode))
        {
            return Err(FourierError::InvalidSymbolicMode);
        }
        let (a, b) = self.project(self.phase(mode))?;
        Ok((integer_phases(&a, mode)?, integer_phases(&b, mode)?))
    }

    /// Returns the coefficient of `exp(i nωx)`, for any signed index.
    ///
    /// # Errors
    /// Returns an error if exact integration or simplification cannot complete.
    pub fn complex_coefficient(&self, n: i64) -> Result<Expr, FourierError> {
        let (a, b) = self.real_coefficients(n.unsigned_abs())?;
        Ok(half() * (a - n.signum() * Expr::exact_constant(ExactConstant::ImaginaryUnit) * b))
    }

    /// Returns `c_n` for a formal positive integer mode of a polynomial source.
    /// Use conjugation for `c_{-n}` when the source is real.
    ///
    /// # Errors
    /// Subject to the same exactness and freshness requirements as
    /// [`Self::symbolic_real_coefficients`].
    pub fn symbolic_complex_coefficient(&self, mode: &Symbol) -> Result<Expr, FourierError> {
        let (a, b) = self.symbolic_real_coefficients(mode)?;
        Ok(half() * (a - Expr::exact_constant(ExactConstant::ImaginaryUnit) * b))
    }

    /// Returns the Dirichlet partial sum with modes `0` through `degree`.
    ///
    /// # Errors
    /// Returns an error if the degree exceeds [`MAX_FOURIER_DEGREE`] or a
    /// coefficient cannot be computed exactly.
    pub fn partial_sum(&self, degree: u64) -> Result<Expr, FourierError> {
        self.synthesize(degree, |n| self.real_coefficients(n))
    }

    /// Returns the mean of the Dirichlet partial sums of orders `0..=degree`.
    ///
    /// # Errors
    /// Returns an error if the degree exceeds [`MAX_FOURIER_DEGREE`] or a
    /// coefficient cannot be computed exactly.
    pub fn fejer_sum(&self, degree: u64) -> Result<Expr, FourierError> {
        self.synthesize(degree, |n| {
            let (a, b) = self.real_coefficients(n)?;
            let weight = (Expr::integer(degree - n) + 1).div(&(Expr::integer(degree) + 1))?;
            Ok((&weight * a, weight * b))
        })
    }

    /// Evaluates Parseval's identity without truncating the coefficient sum.
    ///
    /// # Errors
    /// Returns an error if the mean or mean square cannot be integrated exactly.
    pub fn parseval_identity(&self) -> Result<ParsevalIdentity<'_, 'a>, FourierError> {
        let mean_square = self.mean_integral(|value| value * value)?;
        let constant_term = self.mean_integral(Clone::clone)?.pow_i64(2)?;
        let harmonic_sum = (&mean_square - &constant_term).expand()?.simplify()?;
        Ok(ParsevalIdentity {
            mean_square,
            constant_term,
            harmonic_sum,
            series: self,
        })
    }

    /// Returns the exact normalized periodic convolution of the two order-
    /// `degree` Dirichlet projections (`1/T` times the convolution integral).
    ///
    /// # Errors
    /// Requires matching variables and periods, a bounded degree, and exact coefficients.
    pub fn periodic_convolution(&self, other: &Self, degree: u64) -> Result<Expr, FourierError> {
        if self.variable != other.variable
            || !(&self.period - &other.period)
                .expand()?
                .simplify()?
                .is_zero()
        {
            return Err(FourierError::IncompatibleSeries);
        }
        self.synthesize(degree, |n| {
            let (a, b) = self.real_coefficients(n)?;
            let (c, d) = other.real_coefficients(n)?;
            Ok((half() * (&a * &c - &b * &d), half() * (a * d + b * c)))
        })
    }

    fn interval(variable: &'a Symbol, lower: &Expr, upper: &Expr) -> Result<Self, FourierError> {
        let period = normalize(&(upper - lower))?;
        if [lower, upper]
            .iter()
            .any(|e| e.contains_symbol(variable) || !is_real_expression(e))
            || is_exact_positive(&period) != PredicateDecision::True
        {
            return Err(FourierError::InvalidInterval);
        }
        let frequency = normalize(&(2 * pi() * reciprocal(&period)?))?;
        Ok(Self {
            variable,
            period,
            frequency,
            pieces: Vec::new(),
        })
    }

    fn phase(&self, n: impl Into<Expr>) -> Expr {
        n.into() * &self.frequency * Expr::from(self.variable)
    }

    fn project(&self, phase: Expr) -> Result<(Expr, Expr), FourierError> {
        Ok((
            self.mean_integral(|value| 2 * value * cos(&phase))?,
            self.mean_integral(|value| 2 * value * sin(&phase))?,
        ))
    }

    fn synthesize(
        &self,
        degree: u64,
        coefficient: impl Fn(u64) -> Result<(Expr, Expr), FourierError>,
    ) -> Result<Expr, FourierError> {
        if degree > MAX_FOURIER_DEGREE {
            return Err(FourierError::DegreeLimit(degree));
        }
        let mut terms = vec![half() * coefficient(0)?.0];
        for n in 1..=degree {
            let (a, b) = coefficient(n)?;
            let phase = self.phase(n);
            terms.push(a * cos(&phase) + b * sin(phase));
        }
        Ok(Expr::add(terms))
    }

    fn mean_integral(&self, integrand: impl Fn(&Expr) -> Expr) -> Result<Expr, FourierError> {
        let mut total = Expr::integer(0);
        for piece in &self.pieces {
            total += piece.integrate(self.variable, &integrand)?;
        }
        normalize(&(total * reciprocal(&self.period)?))
    }
}

fn insert_cuts(
    argument: &Expr,
    variable: &Symbol,
    cuts: &mut Vec<Expr>,
) -> Result<(), FourierError> {
    if !argument.domain_conditions().is_empty() || !is_real_expression(argument) {
        return Err(FourierError::UnsupportedCondition);
    }
    let factors = match argument.view() {
        ExprView::Mul(factors) => factors,
        _ => slice::from_ref(argument),
    };
    for factor in factors {
        let slope = affine_rate(factor, variable).ok_or(FourierError::UnsupportedCondition)?;
        if slope.is_zero() {
            continue;
        }
        let intercept =
            coefficient(factor, variable, 0).ok_or(FourierError::UnsupportedCondition)?;
        let cut = normalize(&(-intercept * reciprocal(&slope)?))?;
        for (i, endpoint) in cuts.iter().enumerate() {
            match order(&cut, endpoint)? {
                Ordering::Less => {
                    if i != 0 {
                        cuts.insert(i, cut);
                    }
                    break;
                }
                Ordering::Equal => break,
                Ordering::Greater => {}
            }
        }
    }
    Ok(())
}

fn condition(predicate: &Predicate) -> (Expr, &'static [Ordering]) {
    use Ordering::{Equal, Greater, Less};
    match predicate {
        Predicate::Equal { left, right } => (left - right, &[Equal]),
        Predicate::NotEqual { left, right } => (left - right, &[Less, Greater]),
        Predicate::Positive(expr) => (expr.clone(), &[Greater]),
        Predicate::NonNegative(expr) => (expr.clone(), &[Greater, Equal]),
        Predicate::Negative(expr) => (expr.clone(), &[Less]),
        Predicate::NonPositive(expr) => (expr.clone(), &[Less, Equal]),
    }
}

fn order(left: &Expr, right: &Expr) -> Result<Ordering, FourierError> {
    let difference = normalize(&(left - right))?;
    if difference.is_zero() {
        Ok(Ordering::Equal)
    } else if is_exact_positive(&difference) == PredicateDecision::True {
        Ok(Ordering::Greater)
    } else if is_exact_negative(&difference) == PredicateDecision::True {
        Ok(Ordering::Less)
    } else {
        Err(FourierError::UnsupportedCondition)
    }
}

#[cfg(test)]
mod tests;
