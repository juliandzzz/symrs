use num_bigint::BigInt;
use symrs_core::{Expr, Symbol};

use crate::symbolic::{diff, integer, is_zero, normalize, ratio};

use super::{EvolutionJet, IntegrableError};

/// A scalar differential operator in left-normal form `Σ aₖ Dₓᵏ`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DifferentialOperator {
    coefficients: Vec<Expr>,
}

/// KdV Lax operators for `uₜ + 6u uₓ + uₓₓₓ = 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KdvLaxPair {
    field: EvolutionJet,
    spectral: DifferentialOperator,
    evolution: DifferentialOperator,
}

/// Boussinesq Lax operators for `L = Dₓ³ + u Dₓ + w`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoussinesqLaxPair {
    u: EvolutionJet,
    w: EvolutionJet,
    spectral: DifferentialOperator,
    evolution: DifferentialOperator,
}

impl DifferentialOperator {
    /// Constructs the operator from coefficients in ascending derivative order.
    pub fn new(coefficients: impl Into<Vec<Expr>>) -> Self {
        let mut coefficients = coefficients.into();
        while coefficients.last().is_some_and(|coefficient| {
            coefficient.is_zero() && coefficient.domain_conditions().is_empty()
        }) {
            coefficients.pop();
        }
        Self { coefficients }
    }

    pub fn coefficients(&self) -> &[Expr] {
        &self.coefficients
    }

    /// Tests whether every coefficient is certified zero on its domain.
    ///
    /// # Errors
    /// Propagates failures when normalizing any coefficient examined.
    pub fn is_zero(&self) -> Result<bool, IntegrableError> {
        for coefficient in &self.coefficients {
            if !is_zero(coefficient)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Ordered composition `self ∘ right` using the exact Leibniz rule.
    ///
    /// `dx` is the spatial derivation of the coefficient algebra.
    pub fn compose(
        &self,
        right: &Self,
        dx: impl Fn(&Expr) -> Result<Expr, IntegrableError>,
    ) -> Result<Self, IntegrableError> {
        if self.coefficients.is_empty() || right.coefficients.is_empty() {
            return Ok(Self::new(Vec::new()));
        }
        let (left_order, right_order) = (self.coefficients.len() - 1, right.coefficients.len() - 1);
        let mut result = vec![integer(0); left_order + right_order + 1];
        for (n, right_coefficient) in right.coefficients.iter().enumerate() {
            let mut derivative = right_coefficient.clone();
            for k in 0..=left_order {
                for (m, left_coefficient) in self.coefficients.iter().enumerate().skip(k) {
                    let slot = &mut result[m + n - k];
                    *slot = &*slot + Expr::integer(binomial(m, k)) * left_coefficient * &derivative;
                }
                if k < left_order {
                    derivative = dx(&derivative)?;
                }
            }
        }
        for coefficient in &mut result {
            *coefficient = normalize(coefficient)?;
        }
        Ok(Self::new(result))
    }

    /// Commutator `[self, right]` in the same coefficient algebra.
    pub fn commutator(
        &self,
        right: &Self,
        dx: impl Fn(&Expr) -> Result<Expr, IntegrableError>,
    ) -> Result<Self, IntegrableError> {
        self.compose(right, &dx)?
            .subtract(&right.compose(self, &dx)?)
    }

    /// Builds `Lₜ − [A,L]` with ordinary coordinate derivatives of coefficients.
    pub fn lax_residual(
        &self,
        evolution: &Self,
        x: &Symbol,
        t: &Symbol,
    ) -> Result<Self, IntegrableError> {
        self.lax_residual_with(evolution, |e| Ok(diff(e, x)?), |e| Ok(diff(e, t)?))
    }

    /// Builds `Lₜ − [A,L]` for caller-supplied spatial and time derivations.
    pub fn lax_residual_with(
        &self,
        evolution: &Self,
        dx: impl Fn(&Expr) -> Result<Expr, IntegrableError>,
        dt: impl Fn(&Expr) -> Result<Expr, IntegrableError>,
    ) -> Result<Self, IntegrableError> {
        let time_derivative = self
            .coefficients
            .iter()
            .map(dt)
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(time_derivative).subtract(&evolution.commutator(self, dx)?)
    }

    fn subtract(&self, right: &Self) -> Result<Self, IntegrableError> {
        let zero = integer(0);
        let coefficients = (0..self.coefficients.len().max(right.coefficients.len()))
            .map(|index| {
                normalize(
                    &(self.coefficients.get(index).unwrap_or(&zero)
                        - right.coefficients.get(index).unwrap_or(&zero)),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::new(coefficients))
    }
}

impl KdvLaxPair {
    pub fn operators(&self) -> (&DifferentialOperator, &DifferentialOperator) {
        (&self.spectral, &self.evolution)
    }

    /// Computes `Lₜ − [A,L]` with the supplied formal time derivative of `u`.
    pub fn residual(&self, u_t: &Expr) -> Result<DifferentialOperator, IntegrableError> {
        self.spectral.lax_residual_with(
            &self.evolution,
            |e| self.field.dx(e),
            |e| self.field.dt(e, u_t),
        )
    }
}

impl BoussinesqLaxPair {
    pub fn operators(&self) -> (&DifferentialOperator, &DifferentialOperator) {
        (&self.spectral, &self.evolution)
    }

    /// Computes `Lₜ − [A,L]` with two independent jet families.
    pub fn residual(
        &self,
        u_t: &Expr,
        w_t: &Expr,
    ) -> Result<DifferentialOperator, IntegrableError> {
        let dx = |e: &Expr| Ok(self.u.dx(e)? + self.w.dx(e)?);
        self.spectral.lax_residual_with(&self.evolution, dx, |e| {
            Ok(self.u.dt_with(e, u_t, dx)? + self.w.dt_with(e, w_t, dx)?)
        })
    }
}

/// Constructs `L = Dₓ² + u`, `A = −4Dₓ³ − 6u Dₓ − 3uₓ`.
pub fn kdv_lax_pair(u: &EvolutionJet) -> KdvLaxPair {
    KdvLaxPair {
        field: u.clone(),
        spectral: DifferentialOperator::new(vec![u.at(0), integer(0), integer(1)]),
        evolution: DifferentialOperator::new(vec![
            -3 * u.at(1),
            -6 * u.at(0),
            integer(0),
            integer(-4),
        ]),
    }
}

/// Constructs `L = Dₓ³ + u Dₓ + w`, `A = Dₓ² + 2u/3`.
///
/// Compatibility gives `uₜ = 2wₓ − uₓₓ` and `wₜ = wₓₓ − (2/3)(uₓₓₓ + uuₓ)`.
pub fn boussinesq_lax_pair(
    u: &EvolutionJet,
    w: &EvolutionJet,
) -> Result<BoussinesqLaxPair, IntegrableError> {
    if u == w {
        return Err(IntegrableError::CoincidentJetFamilies);
    }
    Ok(BoussinesqLaxPair {
        u: u.clone(),
        w: w.clone(),
        spectral: DifferentialOperator::new(vec![w.at(0), u.at(0), integer(0), integer(1)]),
        evolution: DifferentialOperator::new(vec![ratio(2, 3) * u.at(0), integer(0), integer(1)]),
    })
}

pub fn kdv_residual(u: &EvolutionJet, u_t: &Expr) -> Expr {
    u_t + 6 * u.at(0) * u.at(1) + u.at(3)
}

pub fn mkdv_residual(v: &EvolutionJet, v_t: &Expr) -> Expr {
    v_t - 6 * v.at(0) * v.at(0) * v.at(1) + v.at(3)
}

/// The Miura map `u = −v² − vₓ` for the defocusing mKdV sign convention.
pub fn miura_transform(v: &EvolutionJet) -> Expr {
    -v.at(0) * v.at(0) - v.at(1)
}

/// Builds the off-shell identity `KdV[u] + (Dₓ + 2v)mKdV[v]` after the Miura substitution.
pub fn miura_defect(v: &EvolutionJet, v_t: &Expr) -> Result<Expr, IntegrableError> {
    let u = miura_transform(v);
    let ux = v.dx(&u)?;
    let uxxx = v.dx(&v.dx(&ux)?)?;
    let mkdv = mkdv_residual(v, v_t);
    Ok(normalize(
        &(v.dt(&u, v_t)? + 6 * u * ux + uxxx + v.dx(&mkdv)? + 2 * v.at(0) * mkdv),
    )?)
}

fn binomial(n: usize, k: usize) -> BigInt {
    let k = k.min(n - k);
    (0..k).fold(BigInt::from(1), |value, i| value * (n - i) / (i + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_composition_obeys_leibniz() -> Result<(), IntegrableError> {
        let u = EvolutionJet::new("u");
        let derivative = DifferentialOperator::new(vec![integer(0), integer(0), integer(1)]);
        let product = DifferentialOperator::new(vec![u.at(0)]);
        let actual = derivative.commutator(&product, |e| u.dx(e))?;
        assert_eq!(actual.coefficients(), &[u.at(2), 2 * u.at(1)]);
        Ok(())
    }

    #[test]
    fn kdv_lax_residual_recovers_exact_pde() -> Result<(), IntegrableError> {
        let u = EvolutionJet::new("u");
        let u_t = Expr::symbol("u_t");
        let pair = kdv_lax_pair(&u);
        assert_eq!(
            pair.residual(&u_t)?.coefficients(),
            &[kdv_residual(&u, &u_t)]
        );
        assert!(pair.residual(&-kdv_residual(&u, &integer(0)))?.is_zero()?);
        assert!(!pair.residual(&integer(0))?.is_zero()?);
        Ok(())
    }

    #[test]
    fn boussinesq_lax_residual_recovers_both_evolution_equations() -> Result<(), IntegrableError> {
        let u = EvolutionJet::new("u");
        let w = EvolutionJet::new("w");
        let u_t = 2 * w.at(1) - u.at(2);
        let w_t = w.at(2) - ratio(2, 3) * (u.at(3) + u.at(0) * u.at(1));
        let pair = boussinesq_lax_pair(&u, &w)?;
        assert!(pair.residual(&u_t, &w_t)?.is_zero()?);
        let perturbed = pair.residual(&u_t, &(w_t + 1))?;
        assert_eq!(perturbed.coefficients(), &[integer(1)]);
        Ok(())
    }

    #[test]
    fn miura_is_an_off_shell_identity() -> Result<(), IntegrableError> {
        let v = EvolutionJet::new("v");
        let v_t = Expr::symbol("a") * v.at(4) + v.at(0) * v.at(1);
        assert!(!mkdv_residual(&v, &v_t).is_zero());
        assert!(miura_defect(&v, &v_t)?.is_zero());
        Ok(())
    }

    #[test]
    fn joint_prolongation_differentiates_other_fields_in_rhs() -> Result<(), IntegrableError> {
        let u = EvolutionJet::new("u");
        let v = EvolutionJet::new("v");
        let dx = |e: &Expr| Ok(u.dx(e)? + v.dx(e)?);
        let rhs = u.at(0) * v.at(1);
        let actual = u.dt_with(&u.at(1), &rhs, dx)?;
        assert_eq!(actual, u.at(1) * v.at(1) + u.at(0) * v.at(2));
        assert!(matches!(
            boussinesq_lax_pair(&u, &u),
            Err(IntegrableError::CoincidentJetFamilies)
        ));
        Ok(())
    }
}
