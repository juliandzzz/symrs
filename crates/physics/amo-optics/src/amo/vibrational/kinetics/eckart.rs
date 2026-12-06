use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, Symbol};

use super::super::domain::{nonnegative, pi, positive, require_positive_rational, sqrt};
use super::super::{Result, VibrationalError};

/// Exact asymmetric Eckart barrier with both asymptotes below the maximum.
///
/// The potential is `V = A z + B z(1-z)`, `z = (1 + exp(-x/L))⁻¹`,
/// `A = V_f - V_r`, `B = (√V_f + √V_r)²`. Energies are measured from
/// the reactant asymptote. `kinetic_scale` means `ℏ²/(2 μ L²)`.
#[derive(Clone, Debug)]
pub struct EckartBarrier {
    forward: BigRational,
    asymptote: BigRational,
    scale: BigRational,
    barrier_factor: Expr,
}

/// Unevaluated exact Eckart thermal correction `∫[lower_bound, ∞) integrand dE`.
/// The integral includes the multiplier `β exp(β V_f)` in its integrand.
#[derive(Clone, Debug)]
pub struct EckartThermalIntegral {
    pub energy: Symbol,
    pub lower_bound: BigRational,
    pub integrand: Expr,
}

impl EckartBarrier {
    /// Uses positive rational energies for exact selection of the open-channel
    /// and trigonometric/hyperbolic branches, without numerical tolerances.
    pub fn new(
        forward: BigRational,
        reverse: BigRational,
        kinetic_scale: BigRational,
    ) -> Result<Self> {
        require_positive_rational(&forward, "positive forward Eckart barrier required")?;
        require_positive_rational(&reverse, "positive reverse Eckart barrier required")?;
        require_positive_rational(&kinetic_scale, "positive Eckart kinetic scale required")?;
        let canonical = |r: BigRational| BigRational::new(r.numer().clone(), r.denom().clone());
        let (forward, reverse, scale) = (
            canonical(forward),
            canonical(reverse),
            canonical(kinetic_scale),
        );
        let product = &forward * &reverse;
        let one_quarter = BigRational::new(1.into(), 4.into());
        let offset = &scale * &one_quarter - &forward - &reverse;
        let order = if offset.is_positive() {
            (product.clone() * num_bigint::BigInt::from(4)).cmp(&(&offset * &offset))
        } else {
            Ordering::Greater
        };
        let excess = (sqrt(Expr::from_normalized_rational(product))? * 2
            - Expr::from_normalized_rational(offset))
        .div(&Expr::from_normalized_rational(scale.clone()))?;
        let barrier_factor = match order {
            Ordering::Equal => Expr::integer(1),
            Ordering::Greater => Expr::apply("cosh", [2 * pi() * sqrt(excess)?]),
            Ordering::Less => Expr::apply("cos", [2 * pi() * sqrt(-excess)?]),
        };
        let asymptote = &forward - reverse;
        Ok(Self {
            forward,
            asymptote,
            scale,
            barrier_factor,
        })
    }

    /// Transmission probability at a rational incident energy. Closed channels
    /// (including their threshold) have zero transmitted flux.
    pub fn transmission(&self, energy: &BigRational) -> Result<Expr> {
        if !energy.denom().is_positive() || energy.is_negative() {
            return Err(VibrationalError::InvalidInput(
                "nonnegative incident Eckart energy required",
            ));
        }
        if energy <= &self.threshold() {
            return Ok(Expr::integer(0));
        }
        self.transmission_open(&Expr::from_rational(energy.clone())?)
    }

    /// Symbolic open-channel formula. Its exact domain is `E ≥ max(0, A)`;
    /// use [`Self::transmission`] to select the closed branch at rational energies.
    pub fn transmission_open(&self, energy: &Expr) -> Result<Expr> {
        let scale = Expr::from_normalized_rational(self.scale.clone());
        let a =
            sqrt(nonnegative(energy, "incident channel energy must be nonnegative")?.div(&scale)?)?;
        let shifted = energy - Expr::from_normalized_rational(self.asymptote.clone());
        let b = sqrt(
            nonnegative(&shifted, "product channel energy must be nonnegative")?.div(&scale)?,
        )?;
        let two_pi = 2 * pi();
        let plus = Expr::apply("cosh", [&two_pi * (&a + &b)]);
        let minus = Expr::apply("cosh", [&two_pi * (&a - &b)]);
        Ok((&plus - minus).div(&(plus + &self.barrier_factor))?)
    }

    /// Returns the exact thermal integral representation, without attempting quadrature.
    /// The caller chooses its bound integration variable, distinct from temperature parameters.
    pub fn thermal_integral(
        &self,
        thermal_energy: &Expr,
        energy: Symbol,
    ) -> Result<EckartThermalIntegral> {
        if thermal_energy.contains_symbol(&energy) {
            return Err(VibrationalError::InvalidInput(
                "fresh Eckart integration variable required",
            ));
        }
        let kt = positive(thermal_energy, "positive k_B T required")?;
        let e = Expr::symbol(energy.name());
        let top = Expr::from_normalized_rational(self.forward.clone());
        let weight = Expr::apply("exp", [(top - &e).div(&kt)?]).div(&kt)?;
        let integrand = weight * self.transmission_open(&e)?;
        Ok(EckartThermalIntegral {
            energy,
            lower_bound: self.threshold(),
            integrand,
        })
    }

    fn threshold(&self) -> BigRational {
        self.asymptote.clone().max(BigRational::zero())
    }
}
