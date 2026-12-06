//! Recursive Newton–Euler inverse dynamics for a serial chain with constant local inertias.

use symrs::{Expr, SymbolicExprMatrix};

use super::kinematics::{JointMotion, RigidTransform, ScrewAxis, Twist, Wrench};
use super::rotations::{Matrix3, Vector3, cross, dot, matrix3, matvec, plus, scale, zeros};
use super::scalar::{MechanicsError, MechanicsLimits, check_len, half, neg, prove_zero, sub};

/// Mass, center of mass, and symmetric COM inertia expressed in the link frame.
#[derive(Clone, Debug)]
pub struct RigidBodyInertia {
    mass: Expr,
    center: Vector3,
    about_center: Matrix3,
}

/// A moving joint and the inertias rigidly attached to its child frame.
#[derive(Clone, Debug)]
pub struct SerialLink {
    motion: JointMotion,
    body_axis: Twist,
    bodies: Vec<RigidBodyInertia>,
}

impl RigidBodyInertia {
    /// Checks symmetry; positive (semi)definiteness is the caller's physical model assumption.
    pub fn new(
        mass: Expr,
        center: Vector3,
        inertia_at_center: &SymbolicExprMatrix,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        let body = Self {
            mass,
            center,
            about_center: matrix3(inertia_at_center)?,
        };
        body.check(limits)?;
        for i in 0..3 {
            for j in i + 1..3 {
                if !prove_zero(
                    &sub(
                        body.about_center[i][j].clone(),
                        body.about_center[j][i].clone(),
                    ),
                    limits,
                )? {
                    return Err(MechanicsError::Unverified(
                        "center-of-mass inertia symmetry",
                    ));
                }
            }
        }
        Ok(body)
    }

    pub(super) fn from_inertial_frame(
        mass: Expr,
        tensor: &Matrix3,
        frame: &RigidTransform,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        let body = Self {
            mass,
            center: frame.apply_point(&zeros()),
            about_center: frame.rotate_tensor(tensor),
        };
        body.check(limits)?;
        Ok(body)
    }

    pub(super) fn momentum(&self, motion: &Twist) -> Wrench {
        let linear = scale(&motion.point_velocity(&self.center), &self.mass);
        let moment = plus(
            &matvec(&self.about_center, motion.angular()),
            &cross(&self.center, &linear),
        );
        Wrench::new(moment, linear)
    }

    fn check(&self, limits: MechanicsLimits) -> Result<(), MechanicsError> {
        limits.check(
            self.about_center
                .iter()
                .flatten()
                .chain(&self.center)
                .chain([&self.mass]),
        )
    }
}

impl SerialLink {
    /// Attaches one body to a joint screw in the parent frame followed by the child home pose.
    pub fn new(
        screw: ScrewAxis,
        home: RigidTransform,
        inertia: RigidBodyInertia,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        Self::from_motion(
            JointMotion::motion_then_home(screw, home),
            vec![inertia],
            limits,
        )
    }

    pub(super) fn from_motion(
        motion: JointMotion,
        bodies: Vec<RigidBodyInertia>,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        motion.check_home(limits)?;
        let body_axis = motion.body_axis();
        limits.check(body_axis.components())?;
        Ok(Self {
            motion,
            body_axis,
            bodies,
        })
    }

    fn motion_state(
        &self,
        position: &Expr,
        speed: &Expr,
        incoming_velocity: &Twist,
        limits: MechanicsLimits,
    ) -> Result<LinkMotion, MechanicsError> {
        let pose = self.motion.pose(position, limits)?;
        pose.check(limits)?;
        let parent_in_body = pose.inverse();
        let joint_velocity = self.body_axis.scaled(speed);
        let velocity = parent_in_body
            .transform_twist(incoming_velocity)
            .plus(&joint_velocity);
        limits.check(velocity.components())?;
        Ok(LinkMotion {
            pose,
            parent_in_body,
            joint_velocity,
            velocity,
        })
    }
}

/// Returns joint efforts to produce the requested motion and balance the specified tip load.
/// Gravity is expressed in the fixed base frame and tip load in the last link frame.
/// Link geometry, screw axes, and inertias are held constant in their declared frames.
pub fn newton_euler_inverse_dynamics(
    links: &[SerialLink],
    coordinates: &[Expr],
    velocities: &[Expr],
    accelerations: &[Expr],
    gravity: &Vector3,
    tip_load: &Wrench,
    limits: MechanicsLimits,
) -> Result<Vec<Expr>, MechanicsError> {
    limits.check_dimension(links.len())?;
    check_len("joint coordinates", links.len(), coordinates.len())?;
    check_len("joint velocities", links.len(), velocities.len())?;
    check_len("joint accelerations", links.len(), accelerations.len())?;
    limits.check(
        coordinates
            .iter()
            .chain(velocities)
            .chain(accelerations)
            .chain(gravity)
            .chain(tip_load.components()),
    )?;
    let local = forward_pass(
        links,
        coordinates,
        velocities,
        accelerations,
        gravity,
        limits,
    )?;
    backward_pass(links, &local, tip_load, limits)
}

pub(super) fn serial_lagrangian(
    links: &[SerialLink],
    coordinates: impl Iterator<Item = (Expr, Expr)>,
    gravity: &Vector3,
    limits: MechanicsLimits,
) -> Result<Expr, MechanicsError> {
    limits.check(gravity)?;
    let mut velocity = Twist::zero();
    let mut world = RigidTransform::identity();
    let mut lagrangian = Expr::integer(0);
    for (link, (q, dq)) in links.iter().zip(coordinates) {
        let motion = link.motion_state(&q, &dq, &velocity, limits)?;
        velocity = motion.velocity;
        world = world.compose(&motion.pose);
        world.check(limits)?;
        for body in &link.bodies {
            let kinetic = half(body.momentum(&velocity).power(&velocity));
            let gravity_term = Expr::mul([
                body.mass.clone(),
                dot(gravity, &world.apply_point(&body.center)),
            ]);
            lagrangian = Expr::add([lagrangian, kinetic, gravity_term]);
            limits.check([&lagrangian])?;
        }
    }
    Ok(lagrangian)
}

struct LinkMotion {
    pose: RigidTransform,
    parent_in_body: RigidTransform,
    joint_velocity: Twist,
    velocity: Twist,
}

struct LocalWrench {
    pose: RigidTransform,
    inertia_load: Wrench,
}

fn forward_pass(
    links: &[SerialLink],
    coordinates: &[Expr],
    velocities: &[Expr],
    accelerations: &[Expr],
    gravity: &Vector3,
    limits: MechanicsLimits,
) -> Result<Vec<LocalWrench>, MechanicsError> {
    let mut velocity = Twist::zero();
    let mut acceleration = Twist::new(zeros(), gravity.clone().map(neg));
    let mut local = Vec::with_capacity(links.len());
    for (((link, q), dq), ddq) in links
        .iter()
        .zip(coordinates)
        .zip(velocities)
        .zip(accelerations)
    {
        let motion = link.motion_state(q, dq, &velocity, limits)?;
        velocity = motion.velocity;
        acceleration = motion
            .parent_in_body
            .transform_twist(&acceleration)
            .plus(&link.body_axis.scaled(ddq))
            .plus(&velocity.bracket(&motion.joint_velocity));
        limits.check(acceleration.components())?;
        let mut inertia_load = Wrench::zero();
        for body in &link.bodies {
            inertia_load = inertia_load
                .plus(&body.momentum(&acceleration))
                .plus(&velocity.force_cross(&body.momentum(&velocity)));
            limits.check(inertia_load.components())?;
        }
        local.push(LocalWrench {
            pose: motion.pose,
            inertia_load,
        });
    }
    Ok(local)
}

fn backward_pass(
    links: &[SerialLink],
    local: &[LocalWrench],
    tip_load: &Wrench,
    limits: MechanicsLimits,
) -> Result<Vec<Expr>, MechanicsError> {
    let mut carried = tip_load.clone();
    let mut efforts = Vec::with_capacity(links.len());
    for (link, local) in links.iter().zip(local).rev() {
        let load = local.inertia_load.plus(&carried);
        let effort = load.power(&link.body_axis);
        limits.check([&effort])?;
        efforts.push(effort);
        carried = local.pose.transform_wrench(&load);
        limits.check(carried.components())?;
    }
    efforts.reverse();
    Ok(efforts)
}
