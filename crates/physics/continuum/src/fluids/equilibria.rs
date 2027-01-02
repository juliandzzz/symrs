//! Axisymmetric static ideal MHD equilibria in poloidal-flux coordinates.

use num_rational::BigRational;
use symrs_core::{DomainCondition, Expr};

use crate::symbolic::{diff, normalize};

use super::{FluidError, Geometry, Vector, nonzero, positive};

/// Parameters of a two-coefficient Solov'ev equilibrium with an elliptic axis.
#[derive(Clone, Copy, Debug)]
pub struct SolovevParameters<'a> {
    /// Major radius `R₀ > 0` of the magnetic axis.
    pub axis_radius: &'a Expr,
    /// Axis height `Z₀`.
    pub axis_height: &'a Expr,
    /// Positive coefficient `a` of `(R² − R₀²)²`.
    pub radial_flux_coefficient: &'a Expr,
    /// Positive coefficient `c` of `(Z − Z₀)²`.
    pub vertical_flux_coefficient: &'a Expr,
    /// Positive pressure `p₀` at the magnetic axis.
    pub axis_pressure: &'a Expr,
    /// Signed nonzero `F₀ = R₀ Bφ` at the magnetic axis.
    pub axis_toroidal_function: &'a Expr,
    /// Constant positive magnetic permeability `μ₀`.
    pub permeability: &'a Expr,
}

/// Static Solov'ev fields and on-axis observables.
#[derive(Clone, Debug)]
pub struct SolovevEquilibrium {
    /// Poloidal flux per unit azimuthal angle, zero at the axis.
    pub poloidal_flux: Expr,
    /// Pressure `p(ψ) = p₀ + p′ ψ`.
    pub pressure: Expr,
    /// Toroidal function `F(ψ) = R Bφ`, on the branch with axis value `F₀`.
    pub toroidal_function: Expr,
    /// Physical magnetic field `(−∂Zψ/R, F/R, ∂Rψ/R)`.
    pub magnetic_field: Vector,
    /// Constant `dp/dψ` used by the Grad–Shafranov equation.
    pub pressure_prime: Expr,
    /// Constant `F dF/dψ` used by the Grad–Shafranov equation.
    pub toroidal_times_prime: Expr,
    /// Signed on-axis safety factor, the limiting `Δφ/(2π)` for one positively
    /// oriented poloidal turn in `(R − R₀, Z − Z₀)`. A flux minimum gives
    /// `q₀ = F₀/(R₀ sqrt(det Hess ψ))`, so the sign is that of `F₀`.
    pub safety_factor_axis: Expr,
    /// Local on-axis beta (not averaged or normalized beta):
    /// `β₀ = p₀ / (Bφ,axis²/(2 μ₀)) = 2 μ₀ p₀ R₀²/F₀²`.
    pub beta_axis: Expr,
}

/// Static axisymmetric Grad–Shafranov residual
/// `∂RRψ − ∂Rψ/R + ∂ZZψ + μ₀ R² p′(ψ) + F(ψ)F′(ψ)`.
///
/// Use `B = (∇ψ × eφ + F eφ)/R`. The two profile derivatives must be
/// evaluated at the supplied flux. No flow or azimuthal dependence is modeled.
///
/// # Errors
/// Rejects a non-axisymmetric chart, time dependence, known nonpositive or
/// nonconstant permeability, or unsupported symbolic operations.
pub fn grad_shafranov_residual(
    geometry: &Geometry,
    psi: &Expr,
    pressure_prime: &Expr,
    toroidal_times_prime: &Expr,
    permeability: &Expr,
) -> Result<Expr, FluidError> {
    let [r, z] = geometry.rz()?;
    geometry.constant(permeability, "magnetic permeability")?;
    positive(permeability, "magnetic permeability")?;
    geometry.stationary(psi, "poloidal flux")?;
    geometry.stationary(pressure_prime, "pressure profile derivative")?;
    geometry.stationary(toroidal_times_prime, "toroidal profile derivative")?;
    let r_expr = Expr::symbol(r.name());
    let dr = diff(psi, r)?;
    let elliptic = diff(&dr, r)? - dr.div(&r_expr)? + diff(&diff(psi, z)?, z)?;
    Ok(normalize(
        &(elliptic + permeability * (&r_expr * &r_expr) * pressure_prime + toroidal_times_prime),
    )?)
}

/// Construct `ψ = a(R² − R₀²)² + c(Z − Z₀)²`, with `p′ = −8a/μ₀` and
/// `F F′ = −2c`. The axis Hessian is `diag(8a R₀², 2c)`.
///
/// Interpreted locally near the magnetic axis where `R > 0`, `p > 0`, and
/// `F₀² − 4c ψ > 0`; this is not a free-boundary plasma solution.
///
/// # Errors
/// Rejects a non-axisymmetric chart, coordinate-dependent parameters, known
/// nonphysical or degenerate axis parameters, and unsupported symbolic operations.
pub fn solovev(
    geometry: &Geometry,
    parameters: SolovevParameters<'_>,
) -> Result<SolovevEquilibrium, FluidError> {
    let [r, z] = geometry.rz()?;
    let SolovevParameters {
        axis_radius: r0,
        axis_height: z0,
        radial_flux_coefficient: a,
        vertical_flux_coefficient: c,
        axis_pressure: p0,
        axis_toroidal_function: f0,
        permeability,
    } = parameters;
    validate_parameters(geometry, parameters)?;
    let r_expr = Expr::symbol(r.name());
    let z_expr = Expr::symbol(z.name());
    let r0_squared = r0 * r0;
    let f0_squared = f0 * f0;
    let psi =
        a * ((&r_expr * &r_expr) - &r0_squared).pow_i64(2)? + c * (&z_expr - z0).pow_i64(2)?;
    let pressure_prime = (-8 * a).div(permeability)?;
    let pressure = p0 + &pressure_prime * &psi;
    let square_branch = 1 - (4 * c * &psi).div(&f0_squared)?;
    let toroidal_function = f0 * positive_root(&square_branch)?;
    let magnetic_field = [
        (-diff(&psi, z)?).div(&r_expr)?,
        toroidal_function.div(&r_expr)?,
        diff(&psi, r)?.div(&r_expr)?,
    ];
    let sqrt_det_hessian = positive_root(&(16 * a * c * &r0_squared))?;
    let safety_factor_axis = f0.div(&(r0 * sqrt_det_hessian))?;
    let beta_axis = (2 * permeability * p0 * r0_squared).div(&f0_squared)?;
    Ok(SolovevEquilibrium {
        poloidal_flux: psi,
        pressure,
        toroidal_function,
        magnetic_field,
        pressure_prime,
        toroidal_times_prime: -2 * c,
        safety_factor_axis,
        beta_axis,
    })
}

fn validate_parameters(
    geometry: &Geometry,
    parameters: SolovevParameters<'_>,
) -> Result<(), FluidError> {
    let positive_parameters = [
        (parameters.axis_radius, "magnetic axis radius"),
        (
            parameters.radial_flux_coefficient,
            "radial flux coefficient",
        ),
        (
            parameters.vertical_flux_coefficient,
            "vertical flux coefficient",
        ),
        (parameters.axis_pressure, "axis pressure"),
        (parameters.permeability, "magnetic permeability"),
    ];
    for (value, name) in positive_parameters {
        geometry.constant(value, name)?;
        positive(value, name)?;
    }
    geometry.constant(parameters.axis_height, "magnetic axis height")?;
    geometry.constant(parameters.axis_toroidal_function, "axis toroidal function")?;
    nonzero(parameters.axis_toroidal_function, "axis toroidal function")
}

fn positive_root(value: &Expr) -> Result<Expr, FluidError> {
    let root = Expr::pow_rational(value.clone(), BigRational::new(1.into(), 2.into()))?;
    Ok(if value.as_rational().is_some() {
        root
    } else {
        root.with_domain_condition(DomainCondition::NonZero(value.clone()))
    })
}
