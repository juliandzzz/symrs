//! Kane equations from translational and angular partial velocities.

use symrs::{Expr, Symbol, SymbolicExprMatrix, differentiate};

use super::kinematics::{Twist, Wrench};
use super::newton_euler::RigidBodyInertia;
use super::rotations::{Vector3, zeros};
use super::scalar::{
    MechanicsError, MechanicsLimits, check_len, distinct, independent, neg, total_derivative, value,
};

/// Independent generalized speed with its independent time derivative symbol.
#[derive(Clone, Debug)]
pub struct GeneralizedSpeed {
    speed: Symbol,
    rate: Symbol,
}

/// Translational/rotational kinematics and net active wrench about one body's COM.
#[derive(Clone, Debug)]
pub struct KaneBody {
    mass: Expr,
    inertia_at_center: SymbolicExprMatrix,
    com_velocity: Vector3,
    angular_velocity: Vector3,
    active: Wrench,
}

/// Generalized active and inertia forces. Their sum must vanish.
#[derive(Clone, Debug)]
pub struct KaneEquations {
    active: Vec<Expr>,
    inertia: Vec<Expr>,
}

impl GeneralizedSpeed {
    pub fn new(speed: Symbol, rate: Symbol) -> Self {
        Self { speed, rate }
    }
}

impl KaneBody {
    /// Velocities, forces, moments, and inertia are expressed in the inertial coordinate basis.
    pub fn new(
        mass: Expr,
        inertia_at_center: SymbolicExprMatrix,
        com_velocity: Vector3,
        angular_velocity: Vector3,
        active: Wrench,
    ) -> Self {
        Self {
            mass,
            inertia_at_center,
            com_velocity,
            angular_velocity,
            active,
        }
    }
}

impl KaneEquations {
    pub fn active_forces(&self) -> &[Expr] {
        &self.active
    }
    pub fn inertia_forces(&self) -> &[Expr] {
        &self.inertia
    }

    pub fn residuals(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
        self.active
            .iter()
            .zip(&self.inertia)
            .map(|(active, inertia)| Expr::add([active.clone(), inertia.clone()]))
    }
}

/// `coordinate_rates` defines the kinematic differential equations `q̇(q,u,t)`.
/// Kane's equations sum each wrench paired with the motion's partial derivative in `u`.
pub fn kane_equations(
    coordinates: &[Symbol],
    coordinate_rates: &[Expr],
    speeds: &[GeneralizedSpeed],
    bodies: &[KaneBody],
    time: &Symbol,
    limits: MechanicsLimits,
) -> Result<KaneEquations, MechanicsError> {
    limits.check_dimension(coordinates.len())?;
    limits.check_dimension(speeds.len())?;
    limits.check_dimension(bodies.len())?;
    check_len(
        "kinematic differential equations",
        coordinates.len(),
        coordinate_rates.len(),
    )?;
    limits.check(coordinate_rates)?;
    distinct(
        coordinates
            .iter()
            .chain(speeds.iter().flat_map(|u| [&u.speed, &u.rate]))
            .chain([time]),
    )?;
    let forbidden = speeds.iter().map(|u| u.rate.clone()).collect();
    for rate in coordinate_rates {
        independent(rate, &forbidden)?;
    }
    let rates: Vec<_> = speeds.iter().map(|u| value(&u.rate)).collect();
    let flow: Vec<_> = coordinates
        .iter()
        .zip(coordinate_rates)
        .chain(speeds.iter().map(|u| &u.speed).zip(&rates))
        .collect();
    let mut active = vec![vec![]; speeds.len()];
    let mut inertia = vec![vec![]; speeds.len()];
    for body in bodies {
        limits.check(
            body.com_velocity
                .iter()
                .chain(&body.angular_velocity)
                .chain(body.active.components())
                .chain([&body.mass]),
        )?;
        for component in body.com_velocity.iter().chain(&body.angular_velocity) {
            independent(component, &forbidden)?;
        }
        let inertia_wrench = inertial_wrench(body, &flow, time, limits)?;
        for (i, speed) in speeds.iter().enumerate() {
            let partial = |expr: &Expr| Ok(differentiate(expr, &speed.speed)?);
            let velocity = Twist::new(
                map_vector(&body.angular_velocity, partial)?,
                map_vector(&body.com_velocity, partial)?,
            );
            limits.check(velocity.components())?;
            active[i].push(body.active.power(&velocity));
            inertia[i].push(neg(inertia_wrench.power(&velocity)));
        }
    }
    let active: Vec<_> = active.into_iter().map(Expr::add).collect();
    let inertia: Vec<_> = inertia.into_iter().map(Expr::add).collect();
    limits.check(active.iter().chain(&inertia))?;
    for (a, i) in active.iter().zip(&inertia) {
        limits.check([&Expr::add([a.clone(), i.clone()])])?;
    }
    Ok(KaneEquations { active, inertia })
}

fn inertial_wrench(
    body: &KaneBody,
    flow: &[(&Symbol, &Expr)],
    time: &Symbol,
    limits: MechanicsLimits,
) -> Result<Wrench, MechanicsError> {
    let inertia =
        RigidBodyInertia::new(body.mass.clone(), zeros(), &body.inertia_at_center, limits)?;
    let derivative = |expr: &Expr| total_derivative(expr, time, flow.iter().copied(), limits);
    let acceleration = Twist::new(
        map_vector(&body.angular_velocity, derivative)?,
        map_vector(&body.com_velocity, derivative)?,
    );
    let velocity = Twist::new(body.angular_velocity.clone(), zeros());
    let wrench = inertia
        .momentum(&acceleration)
        .plus(&velocity.force_cross(&inertia.momentum(&velocity)));
    limits.check(wrench.components())?;
    Ok(wrench)
}

fn map_vector(
    [x, y, z]: &Vector3,
    f: impl Fn(&Expr) -> Result<Expr, MechanicsError>,
) -> Result<Vector3, MechanicsError> {
    Ok([f(x)?, f(y)?, f(z)?])
}
