//! Passive cable kernels with unit point-source normalization.

use symrs::{Expr, abs, exp, pi};

use crate::ScalarDomain::{Nonnegative, Positive, Real};

use super::{PhysicalDomainError, half_power, ratio, restrict, square};

/// Homogeneous cable operator `∂t - diffusivity ∂xx + decay`.
#[derive(Clone, Debug)]
pub struct PassiveCable {
    diffusivity: Expr,
    decay: Expr,
}

/// The same boundary condition is imposed at both ends of a finite cable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CableBoundary {
    /// Zero potential (homogeneous Dirichlet).
    Clamped,
    /// Zero spatial derivative (homogeneous Neumann).
    Sealed,
}

impl PassiveCable {
    /// Constructs the cable with positive diffusivity and nonnegative decay.
    ///
    /// # Errors
    /// Rejects exact coefficients outside these domains.
    pub fn new(diffusivity: &Expr, decay: &Expr) -> Result<Self, PhysicalDomainError> {
        Ok(Self {
            diffusivity: restrict(diffusivity, "diffusivity", Positive)?,
            decay: restrict(decay, "decay", Nonnegative)?,
        })
    }

    /// Causal whole-line impulse Green function, evaluated at `time > 0`.
    /// The displacement is signed. For `time < 0` the causal kernel is zero;
    /// its trace as `time` approaches zero from above is a unit delta.
    ///
    /// # Errors
    /// Rejects nonreal displacement or time outside the positive-time domain.
    pub fn whole_line_impulse(
        &self,
        displacement: &Expr,
        time: &Expr,
    ) -> Result<Expr, PhysicalDomainError> {
        let displacement = restrict(displacement, "displacement", Real)?;
        let time = restrict(time, "time", Positive)?;
        let variance_factor = Expr::integer(4) * &self.diffusivity * &time;
        let exponent =
            -(&self.decay * time) - ratio(square(&displacement), variance_factor.clone())?;
        Ok(exp(exponent) * half_power(pi() * variance_factor, -1)?)
    }

    /// Whole-line Laplace Green function of `s + decay - diffusivity ∂xx`.
    /// The real argument `s` satisfies `s + decay > 0`.
    ///
    /// # Errors
    /// Rejects nonreal displacement or Laplace shifts outside the positive domain.
    pub fn whole_line_resolvent(
        &self,
        displacement: &Expr,
        laplace: &Expr,
    ) -> Result<Expr, PhysicalDomainError> {
        let displacement = restrict(displacement, "displacement", Real)?;
        let q = self.shifted_wavenumber(laplace)?;
        Ok(ratio(
            exp(-(&q * abs(&displacement))),
            Expr::integer(2) * &self.diffusivity * q,
        )?)
    }

    /// Finite-interval Laplace Green function, with a unit point source.
    /// Pass the lesser and greater of observation and source positions,
    /// `0 <= left <= right <= length`. The real argument satisfies `s + decay > 0`.
    ///
    /// # Errors
    /// Rejects unordered positions, nonpositive length or nonpositive Laplace shift.
    pub fn interval_resolvent(
        &self,
        boundary: CableBoundary,
        length: &Expr,
        left: &Expr,
        right: &Expr,
        laplace: &Expr,
    ) -> Result<Expr, PhysicalDomainError> {
        let q = self.shifted_wavenumber(laplace)?;
        let head = match boundary {
            CableBoundary::Clamped => "sinh",
            CableBoundary::Sealed => "cosh",
        };
        let length = restrict(length, "length", Positive)?;
        let left = restrict(left, "left position", Nonnegative)?;
        let right = restrict(right, "right position", Real)?;
        let separation = restrict(&(&right - &left), "right minus left position", Nonnegative)?;
        let right_end_distance =
            restrict(&(&length - &right), "right endpoint distance", Nonnegative)?;
        let numerator =
            Expr::apply(head, [&q * left]) * Expr::apply(head, [&q * right_end_distance]);
        let denominator = &self.diffusivity * &q * Expr::apply("sinh", [&q * length]);
        Ok(ratio(numerator, denominator)?
            .with_conditions(separation.domain_conditions().iter().cloned()))
    }

    fn shifted_wavenumber(&self, laplace: &Expr) -> Result<Expr, PhysicalDomainError> {
        let laplace = restrict(laplace, "Laplace argument", Real)?;
        let shift = restrict(&(laplace + &self.decay), "Laplace shift", Positive)?;
        Ok(half_power(ratio(shift, self.diffusivity.clone())?, 1)?)
    }
}
