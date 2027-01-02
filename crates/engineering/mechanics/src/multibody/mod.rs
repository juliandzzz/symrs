//! Multibody generalized-coordinate Lagrangian/Kane/Newton-Euler dynamics and SO(3)/SE(3) kinematics.

mod dynamics;
mod inverse_kinematics;
mod kane;
mod kinematics;
mod lagrangian;
mod lie;
mod newton_euler;
mod quaternion;
mod rotations;
mod scalar;
mod urdf;

pub use dynamics::DynamicsError;
pub use inverse_kinematics::{
    IkBranch, planar_2r_inverse_kinematics, planar_3r_inverse_kinematics,
    spherical_wrist_inverse_kinematics,
};
pub use kane::{GeneralizedSpeed, KaneBody, KaneEquations, kane_equations};
pub use kinematics::{KinematicChain, RigidTransform, ScrewAxis, Twist, Wrench};
pub use lagrangian::{GeneralizedCoord, HamiltonianSystem, LagrangianSystem, ManipulatorEquations};
pub use lie::LieGroup;
pub use newton_euler::{RigidBodyInertia, SerialLink, newton_euler_inverse_dynamics};
pub use quaternion::{QuaternionChart, UnitQuaternion};
pub use rotations::{Rotation, Vector3, so3_hat, so3_vee};
pub use scalar::{MechanicsError, MechanicsLimits};
pub use urdf::{UrdfError, UrdfJointLimits, UrdfModel, UrdfSerialChain};

#[cfg(test)]
mod tests;
