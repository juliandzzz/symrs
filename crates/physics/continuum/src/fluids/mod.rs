//! Symbolic Euler, Newtonian fluid and magnetohydrodynamic equations.
//!
//! Fields are smooth, real [`Expr`]s on the supplied chart; all other free
//! symbols are parameters. Cylindrical operations use `R > 0`. Physical sign
//! checks reject violations identifiable by exact normalization to a rational
//! value; undecided signs and constitutive hypotheses are caller obligations.
//! Residuals are left-hand sides of equations set equal to zero.

use num_traits::Signed;
use symrs::math::DifferentiationError;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

use crate::symbolic::{is_zero, normalize};

mod conservation;
mod equilibria;
mod exact;
mod geometry;
mod hydrodynamics;
mod lie;
mod mhd;

pub use conservation::{
    LocalBalance, cross_helicity, cross_helicity_balance, kinetic_helicity,
    kinetic_helicity_balance, magnetic_helicity, magnetic_helicity_balance, vorticity_residual,
};
pub use equilibria::{SolovevEquilibrium, SolovevParameters, grad_shafranov_residual, solovev};
pub use exact::{
    AlfvenParameters, ExactFlow, ExactMhd, alfven_wave, beltrami, plane_couette, plane_poiseuille,
    taylor_green,
};
pub use geometry::{Geometry, Vector};
pub use hydrodynamics::{FluidResiduals, FluidState, PressureLaw, Stress, fluid_residuals};
pub use lie::{LieReduction, LieSymmetry};
pub use mhd::{MagneticTransport, MhdResiduals, ideal_gas_mhd_energy_balance, mhd_residuals};

/// Invalid input or an expression operation unsupported by the symbolic backend.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FluidError {
    /// A coordinate was not an unrestricted atomic symbol.
    #[error("coordinate {0} must be an unrestricted symbol")]
    InvalidCoordinate(&'static str),
    /// One differentiation symbol occupied two coordinate slots.
    #[error("coordinate symbols must be distinct; duplicate {0}")]
    RepeatedCoordinate(String),
    /// A formula is defined on a different chart.
    #[error("this operation requires {0}")]
    WrongGeometry(&'static str),
    /// A parameter known exactly violates a physical sign or nonzero requirement.
    #[error("{parameter} must be {requirement}")]
    InvalidParameter {
        /// Quantity which violated its domain.
        parameter: &'static str,
        /// Domain requirement.
        requirement: &'static str,
    },
    /// A quantity required to be constant depends on a coordinate.
    #[error("{0} must be constant in space and time")]
    NonConstantParameter(&'static str),
    /// A profile depends on the coordinate eliminated by the Lie action.
    #[error("invariant profile must be independent of {0}")]
    OrbitDependentProfile(String),
    /// A time-dependent quantity was supplied to a static equilibrium equation.
    #[error("{0} must be independent of time")]
    NonStationaryField(&'static str),
    /// The requested conservation law is defined for the ideal-gas closure.
    #[error("this energy balance requires the ideal-gas pressure closure")]
    RequiredIdealGasClosure,
    /// Arithmetic could not construct a defined real expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// A required derivative could not be constructed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Normalization(#[from] crate::NormalizationError),
}

fn map_vector<E>([x, y, z]: &Vector, f: impl Fn(&Expr) -> Result<Expr, E>) -> Result<Vector, E> {
    Ok([f(x)?, f(y)?, f(z)?])
}

fn positive(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    require_sign(value, parameter, "positive", Signed::is_positive)
}

fn nonnegative(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    require_sign(value, parameter, "nonnegative", |x| !x.is_negative())
}

fn nonzero(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    if is_zero(value)? {
        return Err(FluidError::InvalidParameter {
            parameter,
            requirement: "nonzero",
        });
    }
    Ok(())
}

fn require_sign(
    value: &Expr,
    parameter: &'static str,
    requirement: &'static str,
    accept: impl FnOnce(&num_rational::BigRational) -> bool,
) -> Result<(), FluidError> {
    if let Some(value) = normalize(value)?.as_rational()
        && !accept(value)
    {
        return Err(FluidError::InvalidParameter {
            parameter,
            requirement,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use symrs::{exp, sin};
    use symrs_core::{DomainCondition, Expr, substitute};

    use crate::symbolic::{diff, integer as n, is_zero, ratio};

    use super::geometry::{cross, dot, scale, sub};
    use super::*;

    #[test]
    fn coordinates_reject_non_symbols_guards_and_repetition() {
        let [t, x, y, z] = coordinates();
        assert!(matches!(
            Geometry::cartesian_2d(&t, &(&x + 1), &y),
            Err(FluidError::InvalidCoordinate("x"))
        ));
        assert!(matches!(
            Geometry::axisymmetric(&t, &n(0), &z),
            Err(FluidError::InvalidCoordinate("R"))
        ));
        let guarded = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert!(matches!(
            Geometry::cartesian_2d(&t, &guarded, &y),
            Err(FluidError::InvalidCoordinate("x"))
        ));
        assert!(matches!(
            Geometry::cartesian_3d(&t, &x, &y, &t),
            Err(FluidError::RepeatedCoordinate(_))
        ));
    }

    #[test]
    fn planar_chart_preserves_transverse_components_and_their_domain() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let w = &x * &x + &y * &y;
        let velocity = [n(0), n(0), w];
        let exact_curl = [2 * &y, -2 * &x, n(0)];
        assert_vector_zero(sub(&chart.curl(&velocity).unwrap(), &exact_curl));
        assert_zero(&chart.divergence(&velocity).unwrap());
        let quotient = x.div(&x).unwrap();
        let invariant_derivative = &chart.gradient(&quotient).unwrap()[2];
        assert!(invariant_derivative.is_zero());
        assert!(
            invariant_derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
    }

    #[test]
    fn unspecified_shear_produces_the_formal_vorticity() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let shear = Expr::apply("u", [y.clone()]);
        let derivative = Expr::apply("Derivative", [n(1), Expr::symbol("u"), y]);
        assert_eq!(
            chart.curl(&[shear, n(0), n(0)]).unwrap(),
            [n(0), n(0), -derivative]
        );
    }

    #[test]
    fn cylindrical_swirl_has_centripetal_acceleration_and_vector_stress() {
        let [t, r, _, z] = coordinates();
        let chart = Geometry::axisymmetric(&t, &r, &z).unwrap();
        let velocity = [n(0), 3 * &r, n(0)];
        let p = 9 * &r * &r;
        let rho = n(2);
        let state = FluidState {
            velocity: &velocity,
            density: &rho,
            pressure_law: PressureLaw::Incompressible(&p),
        };
        assert_vector_zero(sub(&chart.curl(&velocity).unwrap(), &[n(0), n(0), n(6)]));
        assert_vector_zero(sub(
            &chart.advect(&velocity, &velocity).unwrap(),
            &[-9 * &r, n(0), n(0)],
        ));
        assert_flow_zero(&fluid_residuals(&chart, state, Stress::Inviscid).unwrap());
        let wrong = FluidState {
            pressure_law: PressureLaw::Incompressible(&(-&p)),
            ..state
        };
        assert!(
            !fluid_residuals(&chart, wrong, Stress::Inviscid)
                .unwrap()
                .momentum[0]
                .is_zero()
        );

        let cubic_swirl = [n(0), r.pow_i64(3).unwrap(), n(0)];
        let stress = Stress::Newtonian {
            shear_viscosity: &(1 + &r * &r),
            bulk_viscosity: &n(0),
        };
        let state = FluidState {
            velocity: &cubic_swirl,
            ..state
        };
        let residual = fluid_residuals(&chart, state, stress).unwrap();
        assert_zero(&(&residual.momentum[1] + 8 * &r + 12 * r.pow_i64(3).unwrap()));
        assert!(!residual.momentum[1].is_zero());
    }

    #[test]
    fn poiseuille_and_couette_satisfy_residuals_and_walls() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let [h, drive, mu, rho, wall] = ["h", "G", "mu", "rho", "wall"].map(Expr::symbol);
        let model = Stress::Newtonian {
            shear_viscosity: &mu,
            bulk_viscosity: &n(0),
        };
        let exact = plane_poiseuille(&chart, &h, &drive, &mu).unwrap();
        assert_flow_zero(&fluid_residuals(&chart, incompressible(&exact, &rho), model).unwrap());
        assert_zero(&at(&exact.velocity[0], &y, &h));
        assert_zero(&at(&exact.velocity[0], &y, &(-&h)));
        let inviscid =
            fluid_residuals(&chart, incompressible(&exact, &rho), Stress::Inviscid).unwrap();
        assert_zero(&(&inviscid.momentum[0] + &drive));
        assert!(!inviscid.momentum[0].is_zero());

        let exact = plane_couette(&chart, &h, &wall).unwrap();
        assert_flow_zero(&fluid_residuals(&chart, incompressible(&exact, &rho), model).unwrap());
        assert_zero(&at(&exact.velocity[0], &y, &n(0)));
        assert_zero(&(at(&exact.velocity[0], &y, &h) - &wall));
        let perturbed = ExactFlow {
            velocity: [&exact.velocity[0] + &y * &y, n(0), n(0)],
            pressure: n(0),
        };
        assert!(
            !fluid_residuals(&chart, incompressible(&perturbed, &rho), model)
                .unwrap()
                .momentum[0]
                .is_zero()
        );
    }

    #[test]
    fn taylor_green_matches_dynamic_viscosity_and_decays() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let [a, k, rho, mu] = ["A", "k", "rho", "mu"].map(Expr::symbol);
        let exact = taylor_green(&chart, &a, &k, &rho, &mu).unwrap();
        let model = Stress::Newtonian {
            shear_viscosity: &mu,
            bulk_viscosity: &n(0),
        };
        assert_flow_zero(&fluid_residuals(&chart, incompressible(&exact, &rho), model).unwrap());
        assert!(
            !fluid_residuals(&chart, incompressible(&exact, &rho), Stress::Inviscid)
                .unwrap()
                .momentum[0]
                .is_zero()
        );
    }

    #[test]
    fn compressible_euler_has_mass_and_explicit_closure_residuals() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let expansion = 1 + &t;
        let rho = n(2).div(&expansion).unwrap();
        let velocity = [x.div(&expansion).unwrap(), n(0), n(0)];
        let pressure = ratio(3, 4) * &rho * &rho;
        let state = FluidState {
            velocity: &velocity,
            density: &rho,
            pressure_law: PressureLaw::Barotropic(&pressure),
        };
        let barotropic = fluid_residuals(&chart, state, Stress::Inviscid).unwrap();
        assert!(barotropic.pressure.is_none());
        assert_flow_zero(&barotropic);
        let ideal_gas = FluidState {
            pressure_law: PressureLaw::IdealGas {
                pressure: &pressure,
                gamma: &n(2),
            },
            ..state
        };
        let gas = fluid_residuals(&chart, ideal_gas, Stress::Inviscid).unwrap();
        assert!(gas.pressure.is_some());
        assert_flow_zero(&gas);
        let wrong = FluidState {
            pressure_law: PressureLaw::IdealGas {
                pressure: &pressure,
                gamma: &n(3),
            },
            ..state
        };
        let wrong = fluid_residuals(&chart, wrong, Stress::Inviscid).unwrap();
        assert!(wrong.pressure.is_some_and(|p| !p.is_zero()));
    }

    #[test]
    fn newtonian_gas_differentiates_variable_coefficients_and_counts_dissipation() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let shear = 1 + &y * &y;
        let velocity = [y.clone(), n(0), n(0)];
        let state = FluidState {
            velocity: &velocity,
            density: &n(2),
            pressure_law: PressureLaw::IdealGas {
                pressure: &n(1),
                gamma: &n(2),
            },
        };
        let stress = Stress::Newtonian {
            shear_viscosity: &shear,
            bulk_viscosity: &n(0),
        };
        let residual = fluid_residuals(&chart, state, stress).unwrap();
        assert_zero(&residual.continuity);
        assert_vector_zero(sub(&residual.momentum, &[-2 * &y, n(0), n(0)]));
        assert_zero(&(residual.pressure.unwrap() + &shear));
        let inviscid = fluid_residuals(&chart, state, Stress::Inviscid).unwrap();
        assert_flow_zero(&inviscid);

        let velocity = [x.clone(), n(0), n(0)];
        let bulk = 1 + &x * &x;
        let stress = Stress::Newtonian {
            shear_viscosity: &n(3),
            bulk_viscosity: &bulk,
        };
        let residual = fluid_residuals(
            &chart,
            FluidState {
                velocity: &velocity,
                ..state
            },
            stress,
        )
        .unwrap();
        assert_zero(&(&residual.continuity - 2));
        assert_zero(&residual.momentum[0]);
        assert_zero(&(residual.pressure.unwrap() + 2 + bulk));
    }

    #[test]
    fn beltrami_certifies_curl_euler_vorticity_and_kinetic_helicity() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let [a, k] = ["a", "k"].map(Expr::symbol);
        let exact = beltrami(&chart, &a, &k).unwrap();
        let rho = n(2);
        let state = incompressible(&exact, &rho);
        assert_flow_zero(&fluid_residuals(&chart, state, Stress::Inviscid).unwrap());
        assert_vector_zero(sub(
            &chart.curl(&exact.velocity).unwrap(),
            &scale(&k, &exact.velocity),
        ));
        assert_vector_zero(vorticity_residual(&chart, state).unwrap());
        assert_zero(&(kinetic_helicity(&chart, &exact.velocity).unwrap() - &k * &a * &a));
        let balance = kinetic_helicity_balance(&chart, &exact.velocity, &n(0)).unwrap();
        let static_state = FluidState {
            velocity: &[n(0), n(0), n(0)],
            ..state
        };
        let equilibrium = mhd_residuals(
            &chart,
            static_state,
            &exact.velocity,
            &n(3),
            MagneticTransport::Ideal,
        )
        .unwrap();
        assert_mhd_zero(&equilibrium);
        assert_zero(&balance.residual(&chart).unwrap());
        let unsteady = scale(&(1 + t), &exact.velocity);
        let balance = kinetic_helicity_balance(&chart, &unsteady, &n(0)).unwrap();
        assert!(!balance.residual(&chart).unwrap().is_zero());
    }

    #[test]
    fn advected_shear_helicity_cancels_nonzero_time_and_flux_terms() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let phase = z - 3 * t;
        let velocity = [phase.clone(), &phase * &phase, n(3)];
        let state = FluidState {
            velocity: &velocity,
            density: &n(2),
            pressure_law: PressureLaw::Incompressible(&n(0)),
        };
        assert_flow_zero(&fluid_residuals(&chart, state, Stress::Inviscid).unwrap());
        let balance = kinetic_helicity_balance(&chart, &velocity, &n(0)).unwrap();
        assert_zero(&(chart.time_derivative(&balance.density).unwrap() - 6 * &phase));
        assert_zero(&(chart.divergence(&balance.flux).unwrap() + 6 * &phase));
        assert_zero(&balance.residual(&chart).unwrap());
    }

    #[test]
    fn vorticity_residual_retains_baroclinic_torque() {
        let [t, x, y, _] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        let rho = 1 + x;
        let state = FluidState {
            velocity: &[n(0), n(0), n(0)],
            density: &rho,
            pressure_law: PressureLaw::IdealGas {
                pressure: &y,
                gamma: &n(2),
            },
        };
        let residual = vorticity_residual(&chart, state).unwrap();
        assert_zero(&(&residual[2] + rho.pow_i64(-2).unwrap()));
        assert!(!residual[2].is_zero());
    }

    #[test]
    fn alfven_wave_and_cross_helicity_are_exact_and_sensitive_to_perturbation() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let [b, guide, rho, mu, k] = ["b", "B0", "rho", "mu0", "k"].map(Expr::symbol);
        let params = AlfvenParameters {
            amplitude: &b,
            guide_field: &guide,
            density: &rho,
            permeability: &mu,
            wavenumber: &k,
        };
        let exact = alfven_wave(&chart, params).unwrap();
        let state = incompressible(&exact.flow, &rho);
        let ideal = mhd_residuals(
            &chart,
            state,
            &exact.magnetic_field,
            &mu,
            MagneticTransport::Ideal,
        )
        .unwrap();
        assert_mhd_zero(&ideal);
        let cross = cross_helicity_balance(state.velocity, &exact.magnetic_field, &n(0));
        assert_zero(&cross.residual(&chart).unwrap());
        assert!(!is_zero(&cross.density).unwrap());
        let resistive = MagneticTransport::Resistive { diffusivity: &n(1) };
        let wrong = mhd_residuals(&chart, state, &exact.magnetic_field, &mu, resistive).unwrap();
        assert!(!wrong.induction[0].is_zero());
    }

    #[test]
    fn resistive_beltrami_decay_heats_ideal_gas_and_conserves_total_energy() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let a = exp(-t);
        let magnetic = [&a * sin(&z), &a * symrs::cos(&z), n(0)];
        let pressure = 1 - ratio(1, 4) * &a * &a;
        let state = FluidState {
            velocity: &[n(0), n(0), n(0)],
            density: &n(7),
            pressure_law: PressureLaw::IdealGas {
                pressure: &pressure,
                gamma: &n(2),
            },
        };
        let resistive = MagneticTransport::Resistive { diffusivity: &n(1) };
        let residual = mhd_residuals(&chart, state, &magnetic, &n(2), resistive).unwrap();
        assert_mhd_zero(&residual);
        let energy =
            ideal_gas_mhd_energy_balance(&chart, state, &magnetic, &n(2), resistive).unwrap();
        assert_zero(&(&energy.density - 1));
        assert_zero(&energy.residual(&chart).unwrap());
        let no_heat = FluidState {
            pressure_law: PressureLaw::IdealGas {
                pressure: &n(1),
                gamma: &n(2),
            },
            ..state
        };
        let energy =
            ideal_gas_mhd_energy_balance(&chart, no_heat, &magnetic, &n(2), resistive).unwrap();
        assert!(!energy.residual(&chart).unwrap().is_zero());
    }

    #[test]
    fn induction_keeps_variable_resistivity_inside_cylindrical_curl() {
        let [t, r, _, z] = coordinates();
        let chart = Geometry::axisymmetric(&t, &r, &z).unwrap();
        let magnetic = [n(0), r.pow_i64(3).unwrap(), n(0)];
        let state = FluidState {
            velocity: &[n(0), n(0), n(0)],
            density: &n(2),
            pressure_law: PressureLaw::Incompressible(&n(0)),
        };
        let resistive = MagneticTransport::Resistive {
            diffusivity: &(1 + &r * &r),
        };
        let res = mhd_residuals(&chart, state, &magnetic, &n(1), resistive).unwrap();
        assert_zero(&res.magnetic_divergence);
        assert_vector_zero(sub(
            &res.induction,
            &[n(0), -8 * &r - 16 * r.pow_i64(3).unwrap(), n(0)],
        ));
        assert!(!res.induction[1].is_zero());
    }

    #[test]
    fn magnetic_helicity_requires_electric_and_gauge_fluxes_with_correct_signs() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_3d(&t, &x, &y, &z).unwrap();
        let a = [&t * &y, &t * &z, &t * &x];
        let phi = &x * &x + &y * &z;
        let b = chart.curl(&a).unwrap();
        let balance = magnetic_helicity_balance(&chart, &a, &phi).unwrap();
        assert_zero(&balance.residual(&chart).unwrap());
        assert!(!is_zero(&balance.source).unwrap());
        let missing_gauge_term = LocalBalance {
            flux: sub(&balance.flux, &scale(&phi, &b)),
            ..balance
        };
        assert!(!missing_gauge_term.residual(&chart).unwrap().is_zero());
    }

    #[test]
    fn solovev_is_a_static_flux_equilibrium_with_non_degenerate_axis() {
        let [t, r, _, z] = coordinates();
        let chart = Geometry::axisymmetric(&t, &r, &z).unwrap();
        let parameters = solovev_values();
        let params = solovev_fixture(&parameters);
        let exact = solovev(&chart, params).unwrap();
        let gs = |p_prime: &Expr| {
            grad_shafranov_residual(
                &chart,
                &exact.poloidal_flux,
                p_prime,
                &exact.toroidal_times_prime,
                params.permeability,
            )
            .unwrap()
        };
        assert_zero(&gs(&exact.pressure_prime));
        assert_zero(&(gs(&n(0)) - ratio(1, 2) * &r * &r));
        assert!(!gs(&n(0)).is_zero());
        let b = &exact.magnetic_field;
        let j = scale(
            &params.permeability.pow_i64(-1).unwrap(),
            &chart.curl(b).unwrap(),
        );
        assert_zero(&chart.divergence(b).unwrap());
        assert_vector_zero(sub(
            &chart.gradient(&exact.pressure).unwrap(),
            &cross(&j, b),
        ));
        let axis = |e: &Expr| at(&at(e, &r, params.axis_radius), &z, params.axis_height);
        let grad = chart.gradient(&exact.poloidal_flux).unwrap();
        let hessian_r = diff(&grad[0], r.as_symbol().unwrap()).unwrap();
        let hessian_z = diff(&grad[2], z.as_symbol().unwrap()).unwrap();
        assert_zero(&axis(&exact.poloidal_flux));
        assert_zero(&axis(&grad[0]));
        assert_zero(&axis(&grad[2]));
        assert_zero(&(axis(&hessian_r) - 2));
        assert_zero(&(axis(&hessian_z) - 2));
        assert_zero(&(axis(&exact.toroidal_function) + 6));
        assert_zero(&(&exact.safety_factor_axis + ratio(3, 2)));
        assert_zero(&(&exact.beta_axis - ratio(10, 3)));
        assert!(!is_zero(&dot(b, b)).unwrap());
    }

    #[test]
    fn known_physical_degeneracies_are_rejected_at_boundaries() {
        let [t, x, y, z] = coordinates();
        let chart = Geometry::cartesian_2d(&t, &x, &y).unwrap();
        assert!(matches!(
            plane_poiseuille(&chart, &n(1), &n(2), &n(0)),
            Err(FluidError::InvalidParameter { .. })
        ));
        assert!(matches!(
            plane_couette(&chart, &x, &n(1)),
            Err(FluidError::NonConstantParameter(_))
        ));
        assert!(matches!(
            beltrami(&chart, &n(1), &n(1)),
            Err(FluidError::WrongGeometry(_))
        ));
        let u = [n(0), n(0), n(0)];
        let state = FluidState {
            velocity: &u,
            density: &n(-1),
            pressure_law: PressureLaw::Incompressible(&n(1)),
        };
        assert!(matches!(
            fluid_residuals(&chart, state, Stress::Inviscid),
            Err(FluidError::InvalidParameter { .. })
        ));
        assert!(matches!(
            ideal_gas_mhd_energy_balance(&chart, state, &u, &n(1), MagneticTransport::Ideal),
            Err(FluidError::RequiredIdealGasClosure)
        ));
        let state = FluidState {
            density: &(&t + 1),
            ..state
        };
        assert!(matches!(
            fluid_residuals(&chart, state, Stress::Inviscid),
            Err(FluidError::NonConstantParameter(_))
        ));
        let state = FluidState {
            density: &n(1),
            pressure_law: PressureLaw::IdealGas {
                pressure: &n(1),
                gamma: &n(1),
            },
            ..state
        };
        assert!(matches!(
            fluid_residuals(&chart, state, Stress::Inviscid),
            Err(FluidError::InvalidParameter { .. })
        ));
        assert!(matches!(
            mhd_residuals(&chart, state, &u, &n(0), MagneticTransport::Ideal),
            Err(FluidError::InvalidParameter { .. })
        ));
        let cylindrical = Geometry::axisymmetric(&t, &x, &z).unwrap();
        assert!(matches!(
            grad_shafranov_residual(&cylindrical, &t, &n(1), &n(0), &n(1)),
            Err(FluidError::NonStationaryField(_))
        ));
        let parameters = solovev_values();
        let valid = solovev_fixture(&parameters);
        for invalid in [
            SolovevParameters {
                axis_radius: &n(0),
                ..valid
            },
            SolovevParameters {
                vertical_flux_coefficient: &n(0),
                ..valid
            },
            SolovevParameters {
                axis_toroidal_function: &n(0),
                ..valid
            },
        ] {
            assert!(matches!(
                solovev(&cylindrical, invalid),
                Err(FluidError::InvalidParameter { .. })
            ));
        }
    }

    fn coordinates() -> [Expr; 4] {
        ["t", "x", "y", "z"].map(Expr::symbol)
    }

    fn solovev_values() -> [Expr; 7] {
        [n(2), n(1), ratio(1, 16), n(1), n(5), n(-6), n(3)]
    }

    fn solovev_fixture([r, z, a, c, p, f, mu]: &[Expr; 7]) -> SolovevParameters<'_> {
        SolovevParameters {
            axis_radius: r,
            axis_height: z,
            radial_flux_coefficient: a,
            vertical_flux_coefficient: c,
            axis_pressure: p,
            axis_toroidal_function: f,
            permeability: mu,
        }
    }

    fn incompressible<'a>(exact: &'a ExactFlow, density: &'a Expr) -> FluidState<'a> {
        FluidState {
            velocity: &exact.velocity,
            density,
            pressure_law: PressureLaw::Incompressible(&exact.pressure),
        }
    }

    fn at(expr: &Expr, coordinate: &Expr, value: &Expr) -> Expr {
        substitute(
            expr,
            &[(coordinate.clone(), value.clone())].into_iter().collect(),
        )
        .unwrap()
    }

    fn assert_zero(expr: &Expr) {
        assert!(is_zero(expr).unwrap(), "nonzero symbolic residual: {expr}");
    }

    fn assert_vector_zero(vector: Vector) {
        for component in vector {
            assert_zero(&component);
        }
    }

    fn assert_flow_zero(residual: &FluidResiduals) {
        assert!(residual.is_zero(), "{residual:?}");
    }

    fn assert_mhd_zero(residual: &MhdResiduals) {
        assert!(residual.is_zero(), "{residual:?}");
    }
}
