//! Hirota derivatives and exact exponential tau functions for KdV and good Boussinesq.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::{DifferentiationError, Expr, Symbol, differentiate};

/// An exact exponential term `amplitude * exp(k*x + omega*t)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExponentialTerm {
    amplitude: BigRational,
    phase: [BigRational; 2],
}

/// Scalar bilinear equations for a real tau function `tau`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SolitonEquation {
    /// `(D_t D_x + D_x^4)(tau · tau) = 0`, corresponding to `u_t + 6u u_x + u_xxx = 0`.
    Kdv,
    /// `(D_t^2 - D_x^2 + D_x^4)(tau · tau) = 0`, corresponding to
    /// `u_tt - u_xx + u_xxxx + 3(u^2)_xx = 0`.
    Boussinesq,
}

/// Invalid exact inputs or parameters that do not yield a regular soliton of the requested order.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SolitonError {
    #[error("an exact rational parameter has a zero denominator")]
    ZeroDenominator,
    #[error("a soliton wave number must be nonzero")]
    ZeroWaveNumber,
    #[error("a soliton amplitude must be positive")]
    NonPositiveAmplitude,
    #[error("a wave vector does not satisfy the equation's dispersion relation")]
    OffDispersion,
    #[error("the sum wave vector is resonant; the coupling denominator vanishes")]
    SumResonance,
    #[error("the difference wave vector is resonant; the interaction term vanishes")]
    DifferenceResonance,
    #[error("negative coupling does not give a positive tau function on the real plane")]
    NegativeCoupling,
}

/// Applies `D_t^m D_x^n(f · g)` by expanding `(∂_t - ∂_t')^m(∂_x - ∂_x')^n`
/// on `f(t,x) g(t',x')`, then identifying primed and unprimed coordinates.
///
/// Uses exact integer binomial weights. The caller supplies independent symbols
/// `t` and `x`; derivatives and domain conditions follow [`differentiate`].
///
/// # Errors
/// Propagates an error from a required formal derivative of either input.
pub fn hirota_d(
    f: &Expr,
    g: &Expr,
    t: &Symbol,
    x: &Symbol,
    m: usize,
    n: usize,
) -> Result<Expr, DifferentiationError> {
    let left = derivative_grid(f, t, x, m, n)?;
    let right = derivative_grid(g, t, x, m, n)?;
    let t_weights = signed_binomial_row(m);
    let x_weights = signed_binomial_row(n);
    let mut terms = Vec::new();
    for (j, t_weight) in t_weights.iter().enumerate() {
        for (i, x_weight) in x_weights.iter().enumerate() {
            terms.push(Expr::mul([
                Expr::integer(t_weight * x_weight),
                left[m - j][n - i].clone(),
                right[j][i].clone(),
            ]));
        }
    }
    Ok(Expr::add(terms))
}

impl ExponentialTerm {
    /// Constructs a term from its coefficient and the slopes of `x` and `t`.
    /// Negative and zero coefficients are valid for general exponential sums.
    ///
    /// # Errors
    /// Rejects a raw rational with a zero denominator.
    pub fn new(
        amplitude: BigRational,
        k: BigRational,
        omega: BigRational,
    ) -> Result<Self, SolitonError> {
        Ok(Self {
            amplitude: normalize(amplitude)?,
            phase: [normalize(k)?, normalize(omega)?],
        })
    }

    /// The coefficient of the exponential.
    pub fn amplitude(&self) -> &BigRational {
        &self.amplitude
    }

    /// The phase slopes `[k, omega]`, for space and time respectively.
    pub fn phase(&self) -> &[BigRational; 2] {
        &self.phase
    }

    /// Materializes the term as a symbolic expression in independent symbols `x` and `t`.
    #[must_use]
    pub fn to_expr(&self, x: &Symbol, t: &Symbol) -> Expr {
        let coefficient = Expr::from_normalized_rational(self.amplitude.clone());
        if self.phase.iter().all(Zero::is_zero) {
            return coefficient;
        }
        let [k, omega] = &self.phase;
        let phase = Expr::add([
            Expr::mul([
                Expr::from_normalized_rational(k.clone()),
                Expr::symbol(x.name()),
            ]),
            Expr::mul([
                Expr::from_normalized_rational(omega.clone()),
                Expr::symbol(t.name()),
            ]),
        ]);
        Expr::mul([coefficient, Expr::apply("exp", [phase])])
    }
}

impl SolitonEquation {
    /// Constructs `tau = 1 + c exp(k*x + omega*t)`. For either equation, the
    /// physical field is `u = 2 ∂_x^2 log(tau)`.
    ///
    /// # Errors
    /// Rejects a non-positive coefficient, zero wave number, or off-dispersion phase.
    pub fn one_soliton(self, wave: &ExponentialTerm) -> Result<[ExponentialTerm; 2], SolitonError> {
        self.validate_wave(wave)?;
        Ok([unit_term(), wave.clone()])
    }

    /// Constructs `tau = 1 + E1 + E2 + A E1 E2`, where `Ei` include their amplitudes.
    /// For the bilinear symbol `P` and input wave vectors `p1,p2`, the coupling
    /// is `A = -P(p1 - p2) / P(p1 + p2)`. Accepted tau functions are positive
    /// everywhere on the real plane, so `u = 2 ∂_x^2 log(tau)` is nonsingular.
    ///
    /// # Errors
    /// Rejects invalid individual waves, resonant sums or differences, and
    /// negative coupling (which would not give a globally positive tau function).
    pub fn two_soliton(
        self,
        first: &ExponentialTerm,
        second: &ExponentialTerm,
    ) -> Result<[ExponentialTerm; 4], SolitonError> {
        self.validate_wave(first)?;
        self.validate_wave(second)?;
        let phase = phase_sum(first, second);
        let sum = self.symbol(&phase);
        if sum.is_zero() {
            return Err(SolitonError::SumResonance);
        }
        let difference = self.symbol(&phase_difference(first, second));
        if difference.is_zero() {
            return Err(SolitonError::DifferenceResonance);
        }
        let coupling = -difference / sum;
        if coupling.is_negative() {
            return Err(SolitonError::NegativeCoupling);
        }
        let interaction = ExponentialTerm {
            amplitude: coupling * &first.amplitude * &second.amplitude,
            phase,
        };
        Ok([unit_term(), first.clone(), second.clone(), interaction])
    }

    /// Computes the exact bilinear residual of a candidate exponential tau sum.
    ///
    /// For each phase sum `p + q`, collects the coefficients `c_p c_q P(p - q)`
    /// over all ordered pairs, omitting zero coefficients. The returned terms
    /// are ordered lexicographically by `(k, omega)`. The empty result certifies
    /// the bilinear identity by independence of exponentials with distinct slopes.
    /// It does not certify that the supplied tau is nonvanishing.
    #[must_use]
    pub fn bilinear_residual(self, tau: &[ExponentialTerm]) -> Vec<ExponentialTerm> {
        let mut coefficients = BTreeMap::<_, BigRational>::new();
        for (i, left) in tau.iter().enumerate() {
            for right in &tau[i + 1..] {
                let contribution = &left.amplitude
                    * &right.amplitude
                    * self.symbol(&phase_difference(left, right));
                // P is even under p -> -p and P(0) = 0 for both equations.
                *coefficients.entry(phase_sum(left, right)).or_default() +=
                    &contribution + &contribution;
            }
        }
        coefficients
            .into_iter()
            .filter(|(_, amplitude)| !amplitude.is_zero())
            .map(|(phase, amplitude)| ExponentialTerm { amplitude, phase })
            .collect()
    }

    fn validate_wave(self, wave: &ExponentialTerm) -> Result<(), SolitonError> {
        if !wave.amplitude.is_positive() {
            return Err(SolitonError::NonPositiveAmplitude);
        }
        if wave.phase[0].is_zero() {
            return Err(SolitonError::ZeroWaveNumber);
        }
        if !self.symbol(&wave.phase).is_zero() {
            return Err(SolitonError::OffDispersion);
        }
        Ok(())
    }

    fn symbol(self, [k, omega]: &[BigRational; 2]) -> BigRational {
        match self {
            Self::Kdv => k * omega + k.pow(4),
            Self::Boussinesq => omega.pow(2) - k.pow(2) + k.pow(4),
        }
    }
}

fn derivative_grid(
    f: &Expr,
    t: &Symbol,
    x: &Symbol,
    m: usize,
    n: usize,
) -> Result<Vec<Vec<Expr>>, DifferentiationError> {
    derivatives(f.clone(), t, m)?
        .into_iter()
        .map(|partial| derivatives(partial, x, n))
        .collect()
}

fn derivatives(
    f: Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Vec<Expr>, DifferentiationError> {
    let mut chain = vec![f];
    for i in 0..order {
        chain.push(differentiate(&chain[i], variable)?);
    }
    Ok(chain)
}

fn signed_binomial_row(order: usize) -> Vec<BigInt> {
    let mut row = vec![BigInt::one()];
    for i in 0..order {
        row.push(-&row[i] * (order - i) / (i + 1));
    }
    row
}

fn normalize(value: BigRational) -> Result<BigRational, SolitonError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(SolitonError::ZeroDenominator);
    }
    Ok(BigRational::new(numerator, denominator))
}

fn unit_term() -> ExponentialTerm {
    ExponentialTerm {
        amplitude: BigRational::one(),
        phase: [BigRational::zero(), BigRational::zero()],
    }
}

fn phase_sum(left: &ExponentialTerm, right: &ExponentialTerm) -> [BigRational; 2] {
    std::array::from_fn(|i| &left.phase[i] + &right.phase[i])
}

fn phase_difference(left: &ExponentialTerm, right: &ExponentialTerm) -> [BigRational; 2] {
    std::array::from_fn(|i| &left.phase[i] - &right.phase[i])
}

#[cfg(test)]
mod tests;
