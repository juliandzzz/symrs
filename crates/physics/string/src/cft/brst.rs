//! Bosonic-string and Ramond–Neveu–Schwarz BRST currents.

pub mod cohomology;

use num_rational::BigRational;
use symrs_core::{Expr, rat};

use super::algebras::{
    beta_gamma_stress, install_bc, install_beta_gamma, install_super_virasoro, install_virasoro,
};
use super::contour::ContourCharge;
use super::{CftError, Field, Generator, OpeAlgebra};

/// A Virasoro matter sector with the fermionic reparametrization ghosts.
#[derive(Clone, Debug)]
pub struct BosonicBrst {
    pub matter_stress: Generator,
    pub b: Generator,
    pub c: Generator,
    pub charge: ContourCharge,
}

/// An N=1 super-Virasoro sector with reparametrization ghosts and superghosts.
#[derive(Clone, Debug)]
pub struct RnsBrst {
    pub matter_stress: Generator,
    pub matter_supercurrent: Generator,
    pub b: Generator,
    pub c: Generator,
    pub beta: Generator,
    pub gamma: Generator,
    pub charge: ContourCharge,
}

impl BosonicBrst {
    /// Installs independent matter and ghost generators under `T_m`, `b`, `c`.
    ///
    /// # Errors
    /// A registration error leaves the algebra unchanged.
    pub fn install(algebra: &mut OpeAlgebra, matter_c: Expr) -> Result<Self, CftError> {
        let mut staged = algebra.clone();
        let matter_stress = install_virasoro(&mut staged, "T_m", matter_c)?;
        let (b, c) = install_bc(&mut staged, "b", "c", BigRational::from_integer(2.into()))?;
        let charge = bosonic_charge(&staged, &matter_stress.field(), &b, &c);
        *algebra = staged;
        Ok(Self {
            matter_stress,
            b,
            c,
            charge,
        })
    }
}

impl RnsBrst {
    /// Installs independent matter and ghosts under `T_m`, `G_m`, `b`,
    /// `c`, `beta`, and `gamma`.
    ///
    /// # Errors
    /// A registration error leaves the algebra unchanged.
    pub fn install(algebra: &mut OpeAlgebra, matter_c: Expr) -> Result<Self, CftError> {
        let mut staged = algebra.clone();
        let (matter_stress, matter_supercurrent) =
            install_super_virasoro(&mut staged, "T_m", "G_m", matter_c)?;
        let (b, c) = install_bc(&mut staged, "b", "c", BigRational::from_integer(2.into()))?;
        let (beta, gamma) = install_beta_gamma(
            &mut staged,
            "beta",
            "gamma",
            BigRational::new(3.into(), 2.into()),
        )?;
        let charge = rns_charge(
            &staged,
            &matter_stress.field(),
            &matter_supercurrent.field(),
            &b,
            &c,
            &beta,
            &gamma,
        );
        *algebra = staged;
        Ok(Self {
            matter_stress,
            matter_supercurrent,
            b,
            c,
            beta,
            gamma,
            charge,
        })
    }
}

/// Constructs the contour charge with current
/// `:c T_m: + :b c ∂c: + (3/2)∂²c`.
///
/// The matter sector must be regular with the fermionic `(b,c)` system of
/// weights `(2,-1)` and simple pole `b(z)c(w) ~ 1/(z-w)`.
pub fn bosonic_charge(
    algebra: &OpeAlgebra,
    matter_stress: &Field,
    b: &Generator,
    c: &Generator,
) -> ContourCharge {
    let improvement = algebra
        .derivative(&c.field(), 2)
        .scale(rat(3, 2).expect("fixed denominator"));
    ContourCharge::new(reparametrization_current(algebra, matter_stress, b, c).plus(&improvement))
}

/// Constructs the RNS contour charge with current
/// `:c(T_m + T_βγ): + :b c ∂c: + :γ G_m: - :b γ²:`.
///
/// The matter fields obey the OPEs of [`install_super_virasoro`] and are
/// regular with both ghost systems, in particular `G_m(z)G_m(w)` has
/// simple pole `2 T_m`. The ghosts have weights `(2,-1)` and `(3/2,-1/2)` as
/// installed by [`install_bc`] and [`install_beta_gamma`], respectively.
/// This representative omits total-derivative improvements.
pub fn rns_charge(
    algebra: &OpeAlgebra,
    matter_stress: &Field,
    matter_supercurrent: &Field,
    b: &Generator,
    c: &Generator,
    beta: &Generator,
    gamma: &Generator,
) -> ContourCharge {
    let gamma_field = gamma.field();
    let stress = matter_stress.plus(&beta_gamma_stress(algebra, beta, gamma));
    let supercurrent_term = algebra.normal(&gamma_field, matter_supercurrent);
    let gamma_squared = algebra.normal(&gamma_field, &gamma_field);
    let quadratic_ghost = algebra.normal(&b.field(), &gamma_squared);
    ContourCharge::new(
        reparametrization_current(algebra, &stress, b, c)
            .plus(&supercurrent_term)
            .minus(&quadratic_ghost),
    )
}

fn reparametrization_current(
    algebra: &OpeAlgebra,
    stress: &Field,
    b: &Generator,
    c: &Generator,
) -> Field {
    let c_field = c.field();
    let c_derivative = algebra.derivative(&c_field, 1);
    let ghost_pair = algebra.normal(&c_field, &c_derivative);
    algebra
        .normal(&c_field, stress)
        .plus(&algebra.normal(&b.field(), &ghost_pair))
}

#[cfg(test)]
mod tests;
