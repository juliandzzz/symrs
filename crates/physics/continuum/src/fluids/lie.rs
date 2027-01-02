//! One-parameter point reductions of the incompressible three-dimensional equations.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::{cos, exp, sin};
use symrs_core::traversal::substitute_symbols;
use symrs_core::{DomainCondition, Expr, Symbol, check_cancelled_now};

use crate::NormalizationError;
use crate::symbolic::{integer, normalize, ratio};

use super::geometry::scale;
use super::hydrodynamics::assemble_residuals;
use super::mhd::assemble_mhd_residuals;
use super::{
    ExactFlow, ExactMhd, FluidError, FluidResiduals, FluidState, Geometry, MagneticTransport,
    MhdResiduals, PressureLaw, Stress, Vector, map_vector, nonzero,
};

/// Symmetries with the third Cartesian axis as the boost or rotation axis.
/// The profile uses three **original chart symbols** as independent variables on
/// a transversal. All remaining free symbols other than the eliminated coordinate
/// are parameters. Vectors are expressed in the frame on that transversal.
#[derive(Clone, Copy, Debug)]
pub enum LieSymmetry<'a> {
    /// `(t,x) ↦ (λ² t, λ x)` for `λ > 0`, with weights `−1` on `u,B` and `−2` on `p`.
    /// Profiles in `(x,y,z)` at `t = 1`, lifted with `x / √t` etc. on `t > 0`.
    Scaling,
    /// `z ↦ z + v t`, `u_z ↦ u_z + v`. Profiles in `(t,x,y)` at `z = 0`.
    /// The lifted axial velocity gains `z/t` on `t ≠ 0`; `B` does not.
    Galilean,
    /// Simultaneous axial rotation of space, velocity and magnetic field.
    /// Profiles in `(t,x,z)` at `y = 0, x > 0`, with `x` denoting radius and
    /// vector components ordered `(radial, azimuthal, axial)`.
    Rotation,
    /// Translate by `s` along the axis and rotate by `twist * s` radians.
    /// Profiles in `(t,x,y)` at `z = 0` use the counter-rotated transverse position.
    Helical {
        /// Nonzero, signed angle per unit axial length.
        twist: &'a Expr,
    },
}

/// A symmetry-invariant ansatz together with its equations on the transversal.
/// The ansatz is a solution only if the reduced residuals vanish.
#[derive(Clone, Debug)]
pub struct LieReduction<F, R> {
    /// Three invariants in profile argument order, expressed in the original chart.
    pub invariants: Vector,
    /// Cartesian fields on the original spacetime, including frame and weight factors.
    pub lifted: F,
    /// Equations in the three profile symbols; no field equation is assumed.
    pub reduced: R,
}

impl LieSymmetry<'_> {
    /// Reduce incompressible Euler or constant-viscosity Navier–Stokes. The supplied
    /// velocity and pressure are trial profiles, not required to solve the equations.
    ///
    /// # Errors
    /// Requires a Cartesian 3D chart, constant material parameters, and a profile
    /// independent of the eliminated coordinate. Propagates symbolic failures.
    pub fn reduce_flow(
        self,
        geometry: &Geometry,
        profile: &ExactFlow,
        density: &Expr,
        stress: Stress<'_>,
    ) -> Result<LieReduction<ExactFlow, FluidResiduals>, FluidError> {
        let frame = MovingFrame::new(self, geometry)?;
        geometry.constant(density, "mass density")?;
        if let Stress::Newtonian {
            shear_viscosity,
            bulk_viscosity,
        } = stress
        {
            geometry.constant(shear_viscosity, "dynamic shear viscosity")?;
            geometry.constant(bulk_viscosity, "bulk viscosity")?;
        }
        let lifted = frame.lift_flow(profile)?;
        let (chart, flow) = frame.section(geometry, profile, &lifted);
        let reduced =
            assemble_residuals(chart, incompressible(flow, density), stress, None, |e| {
                frame.restrict(e)
            })?;
        Ok(LieReduction {
            invariants: frame.invariants,
            lifted,
            reduced,
        })
    }

    /// Reduce ideal incompressible MHD with constant density and permeability.
    /// Pressure is mechanical, not total. In particular the induction reduction
    /// uses the full curl, without assuming either divergence vanishes.
    /// For a Galilean boost, the original axial induction equation equals the
    /// reduced one minus `(z/t) div(B)`; vanishing of the *system* is invariant.
    ///
    /// # Errors
    /// As for [`Self::reduce_flow`], including the magnetic profile and permeability.
    pub fn reduce_ideal_mhd(
        self,
        geometry: &Geometry,
        profile: &ExactMhd,
        density: &Expr,
        permeability: &Expr,
    ) -> Result<LieReduction<ExactMhd, MhdResiduals>, FluidError> {
        let frame = MovingFrame::new(self, geometry)?;
        geometry.constant(density, "mass density")?;
        geometry.constant(permeability, "magnetic permeability")?;
        let lifted = ExactMhd {
            flow: frame.lift_flow(&profile.flow)?,
            magnetic_field: frame.lift_vector(&profile.magnetic_field)?,
        };
        let (chart, fields) = frame.section(geometry, profile, &lifted);
        let reduced = assemble_mhd_residuals(
            chart,
            incompressible(&fields.flow, density),
            &fields.magnetic_field,
            permeability,
            MagneticTransport::Ideal,
            |e| frame.restrict(e),
        )?;
        Ok(LieReduction {
            invariants: frame.invariants,
            lifted,
            reduced,
        })
    }

    /// An exact reference family with constant density and dynamic viscosity `μ`
    /// (`μ = 0` gives Euler). In the listed order the families are a straining shear,
    /// an accelerating boost with a diffusing transverse shear, a swirling axial
    /// parabola, and a decaying transverse Beltrami mode.
    ///
    /// # Errors
    /// As for [`Self::reduce_flow`]. The amplitude must be a nonzero constant.
    pub fn invariant_flow(
        self,
        geometry: &Geometry,
        density: &Expr,
        shear_viscosity: &Expr,
        amplitude: &Expr,
    ) -> Result<LieReduction<ExactFlow, FluidResiduals>, FluidError> {
        let profile = self.reference_flow(geometry, density, shear_viscosity, amplitude)?;
        let stress = Stress::Newtonian {
            shear_viscosity,
            bulk_viscosity: &integer(0),
        };
        self.reduce_flow(geometry, &profile, density, stress)
    }

    /// Ideal MHD counterparts of [`Self::invariant_flow`]. The first two families
    /// carry a transverse magnetic shear, the vortex carries an axial current, and
    /// the helix is an Alfvénic state with nonzero guide field and magnetic tension.
    ///
    /// # Errors
    /// As for [`Self::reduce_ideal_mhd`]. The amplitude must be a nonzero constant.
    pub fn invariant_ideal_mhd(
        self,
        geometry: &Geometry,
        density: &Expr,
        permeability: &Expr,
        amplitude: &Expr,
    ) -> Result<LieReduction<ExactMhd, MhdResiduals>, FluidError> {
        let mut flow = self.reference_flow(geometry, density, &integer(0), amplitude)?;
        let [x, y, _] = geometry.xyz()?;
        let magnetic_field = match self {
            Self::Scaling => {
                let shear = amplitude * y;
                flow.pressure -= (&shear * &shear).div(&(2 * permeability))?;
                [shear, integer(0), integer(0)]
            }
            Self::Galilean => {
                let shear = amplitude * geometry.time() * x;
                flow.pressure -= (&shear * &shear).div(&(2 * permeability))?;
                [integer(0), shear, integer(0)]
            }
            Self::Rotation => {
                let swirl = amplitude * x;
                flow.pressure -= (&swirl * &swirl).div(permeability)?;
                [integer(0), swirl, integer(1)]
            }
            Self::Helical { .. } => {
                flow.velocity[2] = integer(1);
                let alfven = Expr::pow_rational(
                    density * permeability,
                    BigRational::new(1.into(), 2.into()),
                )?;
                scale(&alfven, &flow.velocity)
            }
        };
        self.reduce_ideal_mhd(
            geometry,
            &ExactMhd {
                flow,
                magnetic_field,
            },
            density,
            permeability,
        )
    }

    fn reference_flow(
        self,
        geometry: &Geometry,
        density: &Expr,
        shear_viscosity: &Expr,
        amplitude: &Expr,
    ) -> Result<ExactFlow, FluidError> {
        let [x, y, z] = geometry.xyz()?;
        geometry.constant(amplitude, "amplitude")?;
        nonzero(amplitude, "amplitude")?;
        let t = geometry.time();
        let nu = shear_viscosity.div(density)?;
        let (velocity, pressure) = match self {
            Self::Scaling => ([amplitude * &y, y, -&z], -density * &z * z),
            Self::Galilean => {
                let strain = x.div(&t)?;
                let shear = amplitude * (&t * &t * &x * &x + ratio(2, 3) * nu * t.pow_i64(3)?);
                ([-&strain, shear, integer(0)], -density * &strain * strain)
            }
            Self::Rotation => {
                let swirl = amplitude * &x;
                let axial = amplitude * (&x * &x + 4 * nu * t);
                let pressure = ratio(1, 2) * density * &swirl * &swirl;
                ([integer(0), swirl, axial], pressure)
            }
            Self::Helical { twist } => {
                let envelope = amplitude * exp(-nu * twist * twist * t);
                ([envelope, integer(0), integer(0)], integer(0))
            }
        };
        Ok(ExactFlow { velocity, pressure })
    }
}

fn incompressible<'a>(flow: &'a ExactFlow, density: &'a Expr) -> FluidState<'a> {
    FluidState {
        velocity: &flow.velocity,
        density,
        pressure_law: PressureLaw::Incompressible(&flow.pressure),
    }
}

struct MovingFrame {
    invariants: Vector,
    eliminated: Symbol,
    pullback: HashMap<Symbol, Expr>,
    action: Action,
    section: Section,
}

enum Action {
    Scale(Expr),
    Boost(Expr),
    Rotate { cosine: Expr, sine: Expr },
}

enum Section {
    Cartesian(HashMap<Symbol, Expr>),
    Meridian { chart: Geometry, radius: Expr },
}

impl MovingFrame {
    fn new(symmetry: LieSymmetry<'_>, geometry: &Geometry) -> Result<Self, FluidError> {
        check_cancelled_now().map_err(NormalizationError::from)?;
        let [st, sx, sy, sz] = geometry.cartesian_spacetime()?;
        let [t, x, y, z] = [st, sx, sy, sz].map(Expr::from);
        let axial_section = || Section::Cartesian(HashMap::from([(sz.clone(), integer(0))]));
        let (eliminated, invariants, action, section) = match symmetry {
            LieSymmetry::Scaling => {
                let weight =
                    Expr::pow_rational(t.clone(), BigRational::new((-1).into(), 2.into()))?
                        .with_domain_condition(positive_domain(&t));
                (
                    st,
                    scale(&weight, &[x, y, z]),
                    Action::Scale(weight),
                    Section::Cartesian(HashMap::from([(st.clone(), integer(1))])),
                )
            }
            LieSymmetry::Galilean => {
                let boost = z.div(&t)?;
                (sz, [t, x, y], Action::Boost(boost), axial_section())
            }
            LieSymmetry::Rotation => {
                let squared = &x * &x + &y * &y;
                let radius =
                    Expr::pow_rational(squared.clone(), BigRational::new(1.into(), 2.into()))?
                        .with_domain_condition(positive_domain(&squared));
                let section = Section::Meridian {
                    chart: Geometry::axisymmetric(&t, &x, &z)?,
                    radius: x.clone(),
                };
                let action = Action::Rotate {
                    cosine: x.div(&radius)?,
                    sine: y.div(&radius)?,
                };
                (sy, [t, radius, z], action, section)
            }
            LieSymmetry::Helical { twist } => {
                geometry.constant(twist, "helical twist")?;
                nonzero(twist, "helical twist")?;
                let angle = twist * z;
                let (c, s) = (cos(&angle), sin(&angle));
                let invariants = [t, &c * &x + &s * &y, &c * &y - &s * &x];
                (
                    sz,
                    invariants,
                    Action::Rotate { cosine: c, sine: s },
                    axial_section(),
                )
            }
        };
        let pullback = [st, sx, sy, sz]
            .into_iter()
            .filter(|axis| *axis != eliminated)
            .cloned()
            .zip(invariants.iter().cloned())
            .collect();
        Ok(Self {
            invariants,
            eliminated: eliminated.clone(),
            pullback,
            action,
            section,
        })
    }

    fn lift_flow(&self, profile: &ExactFlow) -> Result<ExactFlow, FluidError> {
        let mut velocity = self.lift_vector(&profile.velocity)?;
        let mut pressure = self.compose(&profile.pressure)?;
        match &self.action {
            Action::Scale(weight) => pressure = weight * weight * pressure,
            Action::Boost(boost) => velocity[2] += boost,
            Action::Rotate { .. } => {}
        }
        Ok(ExactFlow { velocity, pressure })
    }

    fn lift_vector(&self, profile: &Vector) -> Result<Vector, FluidError> {
        let vector = map_vector(profile, |e| self.compose(e))?;
        Ok(match &self.action {
            Action::Scale(weight) => scale(weight, &vector),
            Action::Boost(_) => vector,
            Action::Rotate { cosine, sine } => {
                let [a, b, axial] = vector;
                [cosine * &a - sine * &b, sine * a + cosine * b, axial]
            }
        })
    }

    fn compose(&self, profile: &Expr) -> Result<Expr, FluidError> {
        if profile.contains_symbol(&self.eliminated) {
            return Err(FluidError::OrbitDependentProfile(
                self.eliminated.name().to_owned(),
            ));
        }
        Ok(substitute_symbols(
            profile,
            &self.pullback,
            |name, args| Ok(Expr::apply(name, args)),
        )?)
    }

    // The cylindrical chart already differentiates the rotating frame on the meridian,
    // avoiding a branch-dependent simplification of √(x²) after Cartesian differentiation.
    fn section<'a, T>(
        &'a self,
        geometry: &'a Geometry,
        profile: &'a T,
        lifted: &'a T,
    ) -> (&'a Geometry, &'a T) {
        match &self.section {
            Section::Cartesian(_) => (geometry, lifted),
            Section::Meridian { chart, .. } => (chart, profile),
        }
    }

    // Restrict only after all derivatives, including the stress divergence, have acted.
    fn restrict(&self, equation: &Expr) -> Result<Expr, NormalizationError> {
        match &self.section {
            Section::Meridian { radius, .. } => {
                Ok(normalize(equation)?.with_domain_condition(positive_domain(radius)))
            }
            Section::Cartesian(point) => {
                let restricted = substitute_symbols(equation, point, |name, args| {
                    if let [angle] = args.as_slice()
                        && angle.is_zero()
                        && matches!(name, "sin" | "cos")
                    {
                        return Ok(integer(i64::from(name == "cos"))
                            .with_conditions(angle.domain_conditions().iter().cloned()));
                    }
                    Ok(Expr::apply(name, args))
                })?;
                normalize(&restricted)
            }
        }
    }
}

fn positive_domain(value: &Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()])
}

#[cfg(test)]
mod tests {
    use super::super::{fluid_residuals, mhd_residuals};
    use super::*;
    use crate::symbolic::integer as n;

    fn chart() -> Geometry {
        let [t, x, y, z] = ["t", "x", "y", "z"].map(Expr::symbol);
        Geometry::cartesian_3d(&t, &x, &y, &z).unwrap()
    }

    fn verify_family(symmetry: LieSymmetry<'_>) -> Result<(), FluidError> {
        let chart = chart();
        let a = Expr::symbol("a");
        let (rho, mu) = (n(3), n(2));
        for viscosity in [n(0), n(5)] {
            let reduction = symmetry.invariant_flow(&chart, &rho, &viscosity, &a)?;
            assert!(
                reduction.reduced.is_zero(),
                "{symmetry:?} reduced: {:?}",
                reduction.reduced
            );
            let stress = if viscosity.is_zero() {
                Stress::Inviscid
            } else {
                Stress::Newtonian {
                    shear_viscosity: &viscosity,
                    bulk_viscosity: &n(7),
                }
            };
            let full = fluid_residuals(&chart, incompressible(&reduction.lifted, &rho), stress)?;
            assert!(full.is_zero(), "{symmetry:?} full: {full:?}");
        }
        let reduction = symmetry.invariant_ideal_mhd(&chart, &rho, &mu, &a)?;
        assert!(
            reduction.reduced.is_zero(),
            "{symmetry:?} reduced MHD: {:?}",
            reduction.reduced
        );
        let fields = reduction.lifted;
        let state = incompressible(&fields.flow, &rho);
        let full = mhd_residuals(
            &chart,
            state,
            &fields.magnetic_field,
            &mu,
            MagneticTransport::Ideal,
        )?;
        assert!(full.is_zero(), "{symmetry:?} full MHD: {full:?}");
        assert!(!fluid_residuals(&chart, state, Stress::Inviscid)?.is_zero());
        Ok(())
    }

    #[test]
    fn scaling_family_satisfies_cartesian_equations() -> Result<(), FluidError> {
        verify_family(LieSymmetry::Scaling)
    }

    #[test]
    fn galilean_family_satisfies_cartesian_equations() -> Result<(), FluidError> {
        verify_family(LieSymmetry::Galilean)
    }

    #[test]
    fn rotating_family_satisfies_cartesian_equations() -> Result<(), FluidError> {
        verify_family(LieSymmetry::Rotation)
    }

    #[test]
    fn helical_family_satisfies_cartesian_equations() -> Result<(), FluidError> {
        verify_family(LieSymmetry::Helical { twist: &n(-2) })
    }

    fn assert_identity(actual: &Expr, expected: Expr) {
        let difference = normalize(&(actual - &expected)).unwrap();
        assert!(
            difference.is_zero(),
            "{actual} ≠ {expected}; residual: {difference}"
        );
    }

    // Compare the full Cartesian equations, away from the section, with the
    // covariant lift of non-solutions. No divergence constraint is substituted.
    fn check_mhd_covariance(
        symmetry: LieSymmetry<'_>,
        profile: ExactMhd,
    ) -> Result<(), FluidError> {
        let chart = chart();
        let (rho, mu) = (n(3), n(2));
        let [x, y, z] = chart.xyz()?;
        let t = chart.time();
        let reduction = symmetry.reduce_ideal_mhd(&chart, &profile, &rho, &mu)?;
        let fields = reduction.lifted;
        let full = mhd_residuals(
            &chart,
            incompressible(&fields.flow, &rho),
            &fields.magnetic_field,
            &mu,
            MagneticTransport::Ideal,
        )?;
        let reduced = reduction.reduced;
        assert!(!reduced.fluid.continuity.is_zero());
        assert!(!reduced.magnetic_divergence.is_zero());
        assert!(reduced.induction.iter().any(|e| !e.is_zero()));
        let (axes, omitted) = match symmetry {
            LieSymmetry::Scaling => ([&x, &y, &z], &t),
            LieSymmetry::Rotation => ([&t, &x, &z], &y),
            _ => ([&t, &x, &y], &z),
        };
        let values = axes
            .map(Clone::clone)
            .into_iter()
            .zip(reduction.invariants)
            .collect();
        let lift = |e: &Expr| {
            assert!(!e.contains_symbol(omitted.as_symbol().unwrap()), "{e}");
            symrs_core::substitute(e, &values).unwrap()
        };
        let divergence_weight = match symmetry {
            LieSymmetry::Scaling => t.pow_i64(-1)?,
            _ => n(1),
        };
        assert_identity(
            &full.fluid.continuity,
            &divergence_weight * lift(&reduced.fluid.continuity),
        );
        assert_identity(
            &full.magnetic_divergence,
            divergence_weight * lift(&reduced.magnetic_divergence),
        );
        let (c, s, weight) = match symmetry {
            LieSymmetry::Scaling => (
                n(1),
                n(0),
                Expr::pow_rational(t.clone(), BigRational::new((-3).into(), 2.into()))?,
            ),
            LieSymmetry::Rotation => {
                let r =
                    Expr::pow_rational(&x * &x + &y * &y, BigRational::new(1.into(), 2.into()))?;
                (x.div(&r)?, y.div(&r)?, n(1))
            }
            LieSymmetry::Helical { twist } => (cos(twist * &z), sin(twist * &z), n(1)),
            LieSymmetry::Galilean => (n(1), n(0), n(1)),
        };
        let lift_vector = |v: Vector| {
            let [a, b, d] = v.each_ref().map(lift);
            scale(&weight, &[&c * &a - &s * &b, &s * a + &c * b, d])
        };
        let mut induction = lift_vector(reduced.induction);
        if matches!(symmetry, LieSymmetry::Galilean) {
            induction[2] = &induction[2] - z.div(&t)? * &full.magnetic_divergence;
        }
        let momentum = lift_vector(reduced.fluid.momentum);
        for (lhs, rhs) in full
            .fluid
            .momentum
            .iter()
            .chain(&full.induction)
            .zip(momentum.into_iter().chain(induction))
        {
            assert_identity(lhs, rhs);
        }
        Ok(())
    }

    #[test]
    fn off_shell_scaling_has_weight_two_divergences_and_weight_three_forces()
    -> Result<(), FluidError> {
        let [x, y, z] = chart().xyz()?;
        check_mhd_covariance(
            LieSymmetry::Scaling,
            ExactMhd {
                flow: ExactFlow {
                    velocity: [&x + &y * &y, y.clone(), z.clone()],
                    pressure: &x * &y + &z * &z,
                },
                magnetic_field: [&x + &y, &y - &z, &x + &z],
            },
        )
    }

    #[test]
    fn off_shell_boost_mixes_induction_and_magnetic_divergence() -> Result<(), FluidError> {
        let [x, y, _] = chart().xyz()?;
        let t = chart().time();
        check_mhd_covariance(
            LieSymmetry::Galilean,
            ExactMhd {
                flow: ExactFlow {
                    velocity: [x.clone(), &y + &x * &x, x.clone()],
                    pressure: &y * &t,
                },
                magnetic_field: [x, y, t],
            },
        )
    }

    #[test]
    fn off_shell_swirl_keeps_radial_connection_terms() -> Result<(), FluidError> {
        let [r, _, z] = chart().xyz()?;
        let t = chart().time();
        check_mhd_covariance(
            LieSymmetry::Rotation,
            ExactMhd {
                flow: ExactFlow {
                    velocity: [r.clone(), 2 * &r, t + &r * &r + &z],
                    pressure: &r * &r + z,
                },
                magnetic_field: [r.clone(), -&r, &r * &r],
            },
        )
    }

    #[test]
    fn off_shell_screw_rotates_the_transverse_arguments_and_force() -> Result<(), FluidError> {
        let [x, y, _] = chart().xyz()?;
        let t = chart().time();
        check_mhd_covariance(
            LieSymmetry::Helical { twist: &n(2) },
            ExactMhd {
                flow: ExactFlow {
                    velocity: [n(0), n(0), x],
                    pressure: &t * &y,
                },
                magnetic_field: [n(0), n(0), t * y],
            },
        )
    }

    #[test]
    fn helical_viscous_shear_projects_before_expanding_powers() -> Result<(), FluidError> {
        let chart = chart();
        let [x, y, _] = chart.xyz()?;
        let twist = Expr::symbol("k");
        let symmetry = LieSymmetry::Helical { twist: &twist };
        let stress = Stress::Newtonian {
            shear_viscosity: &n(3),
            bulk_viscosity: &n(1),
        };
        let shear = Expr::apply("W", [x.clone()]);
        for w in [shear, x.pow_i64(128)?, x.pow_i64(2048)?] {
            let profile = ExactFlow {
                velocity: [n(0), n(0), w.clone()],
                pressure: n(0),
            };
            let reduced = symmetry
                .reduce_flow(&chart, &profile, &n(2), stress)?
                .reduced;
            let first = &chart.gradient(&w)?[0];
            let second = &chart.gradient(first)?[0];
            let dilation = &twist * &y * first;
            let axial_second = &twist * &twist * (&y * &y * second - &x * first);
            assert_identity(&reduced.continuity, dilation.clone());
            assert_identity(&reduced.momentum[0], -2 * &twist * &y * second);
            assert_identity(&reduced.momentum[1], -2 * &twist * first);
            assert_identity(
                &reduced.momentum[2],
                2 * w * dilation - 3 * second - 5 * axial_second,
            );
        }
        Ok(())
    }

    #[test]
    fn coordinate_domains_and_profile_guards_survive_the_lift() -> Result<(), FluidError> {
        let chart = chart();
        let [x, y, _] = chart.xyz()?;
        let t = chart.time();
        let profile = ExactFlow {
            velocity: [n(0), n(0), n(0)],
            pressure: x.div(&x)?,
        };
        let reduce = |s: LieSymmetry<'_>| s.reduce_flow(&chart, &profile, &n(1), Stress::Inviscid);
        let scaling = reduce(LieSymmetry::Scaling)?;
        assert!(
            scaling
                .lifted
                .pressure
                .domain_conditions()
                .contains(&positive_domain(&t))
        );
        let guards = scaling.reduced.momentum[0].domain_conditions();
        assert!(
            guards.iter().any(
                |g| matches!(g, DomainCondition::NonZero(v) if v.as_symbol() == x.as_symbol())
            ),
            "{guards:?}"
        );
        let boost = reduce(LieSymmetry::Galilean)?;
        assert!(
            boost.lifted.velocity[2]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(t))
        );
        let rotation = reduce(LieSymmetry::Rotation)?;
        assert!(
            rotation
                .reduced
                .continuity
                .domain_conditions()
                .contains(&positive_domain(&x))
        );
        assert!(
            rotation
                .lifted
                .pressure
                .domain_conditions()
                .contains(&positive_domain(&(&x * &x + &y * &y)))
        );
        Ok(())
    }

    #[test]
    fn reject_invalid_charts_dependencies_parameters_and_cancellation() {
        let chart = chart();
        let [x, y, z] = chart.xyz().unwrap();
        let planar = Geometry::cartesian_2d(&chart.time(), &x, &y).unwrap();
        let sym = LieSymmetry::Galilean;
        let profile = ExactFlow {
            velocity: [n(1), n(0), n(0)],
            pressure: n(0),
        };
        let reduce = |s: LieSymmetry<'_>| s.reduce_flow(&chart, &profile, &n(1), Stress::Inviscid);
        assert!(matches!(
            sym.reduce_flow(&planar, &profile, &n(1), Stress::Inviscid),
            Err(FluidError::WrongGeometry(_))
        ));
        assert!(matches!(
            reduce(LieSymmetry::Helical { twist: &n(0) }),
            Err(FluidError::InvalidParameter { .. })
        ));
        assert!(matches!(
            reduce(LieSymmetry::Helical { twist: &z }),
            Err(FluidError::NonConstantParameter(_))
        ));
        let varying = Stress::Newtonian {
            shear_viscosity: &y,
            bulk_viscosity: &n(0),
        };
        assert!(matches!(
            sym.reduce_flow(&chart, &profile, &n(1), varying),
            Err(FluidError::NonConstantParameter(_))
        ));
        let invalid = ExactMhd {
            flow: profile.clone(),
            magnetic_field: [z.div(&z).unwrap(), n(0), n(0)],
        };
        assert!(matches!(
            sym.reduce_ideal_mhd(&chart, &invalid, &n(1), &n(1)),
            Err(FluidError::OrbitDependentProfile(_))
        ));
        let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || reduce(sym));
        assert!(matches!(
            cancelled,
            Err(FluidError::Normalization(NormalizationError::Cancelled(_)))
        ));
    }

    #[test]
    fn lifted_fields_obey_the_infinitesimal_generators() -> Result<(), FluidError> {
        let chart = chart();
        let [x, y, z] = chart.xyz()?;
        let t = chart.time();
        let twist = n(-3);
        for symmetry in [
            LieSymmetry::Scaling,
            LieSymmetry::Galilean,
            LieSymmetry::Rotation,
            LieSymmetry::Helical { twist: &twist },
        ] {
            let solution = symmetry.invariant_ideal_mhd(&chart, &n(2), &n(2), &n(5))?;
            let (time, spatial, weight, spin, boost) = match symmetry {
                LieSymmetry::Scaling => {
                    (2 * &t, [x.clone(), y.clone(), z.clone()], n(-1), n(0), n(0))
                }
                LieSymmetry::Galilean => (n(0), [n(0), n(0), t.clone()], n(0), n(0), n(1)),
                LieSymmetry::Rotation => (n(0), [-&y, x.clone(), n(0)], n(0), n(1), n(0)),
                LieSymmetry::Helical { twist } => (
                    n(0),
                    [-twist * &y, twist * &x, n(1)],
                    n(0),
                    twist.clone(),
                    n(0),
                ),
            };
            let generator = |e: &Expr| -> Result<Expr, FluidError> {
                Ok(&time * chart.time_derivative(e)?
                    + super::super::geometry::dot(&spatial, &chart.gradient(e)?))
            };
            for invariant in &solution.invariants {
                assert_identity(&generator(invariant)?, n(0));
            }
            let mhd = solution.lifted;
            let pressure = mhd.flow.pressure;
            assert_identity(&generator(&pressure)?, 2 * &weight * pressure);
            for ([a, b, c], offset) in [(&mhd.flow.velocity, boost), (&mhd.magnetic_field, n(0))] {
                assert_identity(&generator(a)?, &weight * a - &spin * b);
                assert_identity(&generator(b)?, &weight * b + &spin * a);
                assert_identity(&generator(c)?, &weight * c + offset);
            }
        }
        Ok(())
    }
}
