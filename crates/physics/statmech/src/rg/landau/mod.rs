//! Scalar homogeneous Landau free energy, binodals and spinodals.
//! The field is conjugate to the order parameter: `df = -s dT - φ dh` at equilibrium.

use num_rational::BigRational as Q;
use num_traits::{Signed, Zero};
use thiserror::Error;

/// Coefficients of `f(x) = r x²/2 + u x⁴/4 + w x⁶/6 − h x`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LandauPotential {
    r: Q,
    u: Q,
    w: Q,
    h: Q,
}

/// Zero-field transition between `φ = 0` and `φ = ±√y`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ZeroFieldTransition {
    potential: LandauPotential,
    squared_jump: Q,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeanFieldPoint {
    /// `r = h = 0`, `u > 0`.
    Critical,
    /// `r = u = h = 0`, `w > 0`.
    Tricritical,
}

/// Thermal powers for a path transverse in `r` at fixed leading stabilizing coupling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ThermalExponents {
    pub alpha: Q,
    pub beta: Q,
    pub gamma: Q,
    pub delta: Q,
}

/// Signed quantities on crossing from phase `a` to `b`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoexistenceHeat {
    pub entropy_jump: Q,
    pub latent_heat: Q,
    pub field_slope: Q,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum LandauError {
    #[error("potential must have a positive leading even coefficient")]
    UnstablePotential,
    #[error("zero-field first-order transition requires u < 0 and w > 0")]
    NoFirstOrderTransition,
    #[error(
        "wing parameters require w > 0 and distinct order parameters of the same sign (one may vanish)"
    )]
    InvalidWing,
    #[error("order parameters must be distinct degenerate global minima")]
    NotCoexisting,
    #[error("absolute temperature must be nonnegative")]
    NegativeTemperature,
}

impl ZeroFieldTransition {
    pub fn potential(&self) -> &LandauPotential {
        &self.potential
    }

    pub fn squared_jump(&self) -> &Q {
        &self.squared_jump
    }

    /// Heat `T (s_disordered − s_ordered)` with `[dr/dT, du/dT, dw/dT]` at fixed field.
    /// Requires no square root, even when the coexisting order parameter is irrational.
    pub fn melting_heat(&self, temperature: &Q, slopes: [&Q; 3]) -> Result<Q, LandauError> {
        if temperature.is_negative() {
            return Err(LandauError::NegativeTemperature);
        }
        Ok(temperature * even_part(&self.squared_jump, slopes))
    }
}

impl MeanFieldPoint {
    pub fn exponents(self) -> ThermalExponents {
        // At criticality h ∝ x^δ; on the broken branch x^(δ−1) ∝ −r.
        let delta = match self {
            Self::Critical => 3,
            Self::Tricritical => 5,
        };
        let beta = frac(1, delta - 1);
        ThermalExponents {
            alpha: frac(1, 1) - &beta * frac(2, 1),
            beta,
            gamma: frac(1, 1),
            delta: frac(delta, 1),
        }
    }
}

impl LandauPotential {
    pub fn new(r: Q, u: Q, w: Q, h: Q) -> Result<Self, LandauError> {
        if [&w, &u, &r]
            .into_iter()
            .find(|c| !c.is_zero())
            .is_none_or(|c| !c.is_positive())
        {
            return Err(LandauError::UnstablePotential);
        }
        Ok(Self { r, u, w, h })
    }

    pub fn free_energy(&self, x: &Q) -> Q {
        even_part(&(x * x), [&self.r, &self.u, &self.w]) - &self.h * x
    }

    /// Stationarity is equivalent to `equation_of_state(x) == h`.
    pub fn equation_of_state(&self, x: &Q) -> Q {
        let y = x * x;
        x * (&self.r + &y * (&self.u + &y * &self.w))
    }

    pub fn curvature(&self, x: &Q) -> Q {
        let y = x * x;
        &self.r + &y * (frac(3, 1) * &self.u + &y * frac(5, 1) * &self.w)
    }

    /// Return the coexistence potential and the jump in x² from the disordered phase.
    pub fn zero_field_coexistence(u: Q, w: Q) -> Result<ZeroFieldTransition, LandauError> {
        if !u.is_negative() || !w.is_positive() {
            return Err(LandauError::NoFirstOrderTransition);
        }
        let jump = -frac(3, 4) * &u / &w;
        let r = -frac(1, 4) * &u * &jump;
        Ok(ZeroFieldTransition {
            potential: Self {
                r,
                u,
                w,
                h: Q::zero(),
            },
            squared_jump: jump,
        })
    }

    /// Exact non-symmetric binodal, including its zero-field triple-point boundary.
    /// `f(x) − f(a) = (w/6)(x−a)²(x−b)²[(x+a+b)²+ab]` certifies global coexistence.
    pub fn wing_coexistence(w: Q, a: &Q, b: &Q) -> Result<Self, LandauError> {
        let t = a * b;
        if !w.is_positive() || t.is_negative() || a == b {
            return Err(LandauError::InvalidWing);
        }
        let s = a + b;
        let s2 = &s * &s;
        let u = frac(2, 3) * &w * (frac(3, 1) * &t - frac(2, 1) * &s2);
        let r = frac(1, 3) * &w * (&s2 * (&s2 - &t) + frac(3, 1) * &t * &t);
        let h = frac(1, 3) * &w * &s * s2 * t;
        Ok(Self { r, u, w, h })
    }

    /// Parametric marginal-stability locus `f′(x) = f″(x) = 0`; includes its cusp endpoints.
    pub fn spinodal(u: Q, w: Q, x: &Q) -> Result<Self, LandauError> {
        let y = x * x;
        let r = -&y * (frac(3, 1) * &u + frac(5, 1) * &w * &y);
        let h = -x * &y * (frac(2, 1) * &u + frac(4, 1) * &w * &y);
        Self::new(r, u, w, h)
    }

    /// `(r, h)` controls of this potential, e.g. after a binodal or spinodal construction.
    pub fn controls(&self) -> (&Q, &Q) {
        (&self.r, &self.h)
    }

    /// Along the binodal `dh/dT = −Δs/Δx` and `L = T Δs`. Supply `[dr/dT, du/dT, dw/dT]`.
    /// Entropies are partial derivatives at fixed field; no derivative of a minimizer enters.
    pub fn coexistence_heat(
        &self,
        a: &Q,
        b: &Q,
        temperature: &Q,
        slopes: [&Q; 3],
    ) -> Result<CoexistenceHeat, LandauError> {
        if temperature.is_negative() {
            return Err(LandauError::NegativeTemperature);
        }
        if !self.are_coexisting(a, b) {
            return Err(LandauError::NotCoexisting);
        }
        let entropy_jump = even_part(&(a * a), slopes) - even_part(&(b * b), slopes);
        Ok(CoexistenceHeat {
            latent_heat: temperature * &entropy_jump,
            field_slope: -&entropy_jump / (b - a),
            entropy_jump,
        })
    }

    fn are_coexisting(&self, a: &Q, b: &Q) -> bool {
        if a == b
            || self.equation_of_state(a) != self.h
            || self.equation_of_state(b) != self.h
            || self.free_energy(a) != self.free_energy(b)
        {
            return false;
        }
        // Divide f−f(a) by both double roots. Its quadratic cofactor must be nonnegative on R.
        self.w.is_zero()
            || frac(3, 1) * &self.u + frac(4, 1) * &self.w * (a * a + a * b + b * b) >= Q::zero()
    }
}

fn even_part(y: &Q, [r, u, w]: [&Q; 3]) -> Q {
    y * (frac(1, 2) * r + y * (frac(1, 4) * u + y * frac(1, 6) * w))
}

fn frac(n: i64, d: i64) -> Q {
    Q::new(n.into(), d.into())
}

#[cfg(test)]
mod tests;
