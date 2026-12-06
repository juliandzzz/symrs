//! SE(3), twist and wrench coordinate changes, and product-of-exponentials kinematics.

use std::array::from_fn;

use symrs::{Expr, Symbol, SymbolicExprMatrix, differentiate};

use super::rotations::{
    Rotation, Vector3, certify_unit, cross, dot, hat_rows, matmul, minus, plus, scale, skew_vector,
    so3_vee, transpose, zeros,
};
use super::scalar::{
    MechanicsError, MechanicsLimits, check_len, distinct, neg, prove_zero, sub, value,
};

/// Active rigid transform `p ↦ R p + t` (local to parent frame).
#[derive(Clone, Debug)]
pub struct RigidTransform {
    rotation: Rotation,
    translation: Vector3,
}

/// A twist in angular-then-linear convention `(ω, v)`.
#[derive(Clone, Debug)]
pub struct Twist {
    angular: Vector3,
    linear: Vector3,
}

/// A wrench in moment-then-force convention `(n, f)`.
#[derive(Clone, Debug)]
pub struct Wrench {
    moment: Vector3,
    force: Vector3,
}

/// A normalized screw axis with coordinate in radians (rotary) or length (prismatic).
#[derive(Clone, Debug)]
pub struct ScrewAxis {
    twist: Twist,
    rotary: bool,
}

/// Serial forward kinematics and Jacobians, with a fixed terminal transform.
#[derive(Clone, Debug)]
pub struct KinematicChain {
    joints: Vec<JointMotion>,
    home: RigidTransform,
    limits: MechanicsLimits,
}

#[derive(Clone, Debug)]
pub(super) struct JointMotion {
    screw: ScrewAxis,
    placement: JointPlacement,
}

#[derive(Clone, Debug)]
enum JointPlacement {
    Identity,
    HomeBeforeMotion(RigidTransform),
    HomeAfterMotion(RigidTransform),
}

impl RigidTransform {
    pub fn new(rotation: Rotation, translation: Vector3) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    pub fn identity() -> Self {
        Self::new(Rotation::identity(), zeros())
    }

    pub fn try_from_matrix(
        matrix: &SymbolicExprMatrix,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        check_len("SE(3) matrix rows", 4, matrix.rows())?;
        check_len("SE(3) matrix columns", 4, matrix.columns())?;
        for i in 0..4 {
            if !prove_zero(
                &sub(matrix.entry(3, i)?, Expr::integer(i32::from(i == 3))),
                limits,
            )? {
                return Err(MechanicsError::Unverified(
                    "homogeneous transform bottom row",
                ));
            }
        }
        let rotation = Rotation::try_from_matrix(&leading_block(matrix)?, limits)?;
        let point = [
            matrix.entry(0, 3)?,
            matrix.entry(1, 3)?,
            matrix.entry(2, 3)?,
        ];
        limits.check(&point)?;
        Ok(Self::new(rotation, point))
    }

    pub fn matrix(&self) -> Result<SymbolicExprMatrix, MechanicsError> {
        augmented(self.rotation.coefficients(), &self.translation, 1)
    }

    pub fn compose(&self, rhs: &Self) -> Self {
        Self::new(
            self.rotation.compose(&rhs.rotation),
            self.apply_point(&rhs.translation),
        )
    }

    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        let translation = rotation.apply(&self.translation).map(neg);
        Self::new(rotation, translation)
    }

    pub fn apply_point(&self, point: &Vector3) -> Vector3 {
        plus(&self.rotation.apply(point), &self.translation)
    }

    pub fn rotate(&self, vector: &Vector3) -> Vector3 {
        self.rotation.apply(vector)
    }

    pub(super) fn rotate_tensor(
        &self,
        tensor: &super::rotations::Matrix3,
    ) -> super::rotations::Matrix3 {
        let rotation = self.rotation.coefficients();
        matmul(&matmul(rotation, tensor), &transpose(rotation))
    }

    /// `Ad_T V` maps a twist from local coordinates to parent coordinates.
    pub fn transform_twist(&self, twist: &Twist) -> Twist {
        let angular = self.rotate(&twist.angular);
        let linear = plus(
            &self.rotate(&twist.linear),
            &cross(&self.translation, &angular),
        );
        Twist::new(angular, linear)
    }

    /// `Ad_T^{-T} F` maps a wrench from local coordinates to parent coordinates.
    pub fn transform_wrench(&self, wrench: &Wrench) -> Wrench {
        let force = self.rotate(&wrench.force);
        let moment = plus(
            &self.rotate(&wrench.moment),
            &cross(&self.translation, &force),
        );
        Wrench::new(moment, force)
    }

    pub fn adjoint(&self) -> Result<SymbolicExprMatrix, MechanicsError> {
        let r = self.rotation.coefficients();
        let skew_rotation = matmul(&hat_rows(&self.translation), r);
        let entry = |i, j| match (i, j) {
            (0..=2, 0..=2) => r[i][j].clone(),
            (3..=5, 0..=2) => skew_rotation[i - 3][j].clone(),
            (3..=5, 3..=5) => r[i - 3][j - 3].clone(),
            _ => Expr::integer(0),
        };
        Ok(SymbolicExprMatrix::from_rows(
            (0..6)
                .map(|i| (0..6).map(|j| entry(i, j)).collect())
                .collect(),
        )?)
    }

    pub(super) fn check(&self, limits: MechanicsLimits) -> Result<(), MechanicsError> {
        limits.check(
            self.rotation
                .coefficients()
                .iter()
                .flatten()
                .chain(&self.translation),
        )
    }

    fn spatial_derivative(&self, coordinate: &Symbol) -> Result<Twist, MechanicsError> {
        let rotation = self.rotation.coefficients();
        let mut r_dot = from_fn(|_| zeros());
        let mut p_dot = zeros();
        for (i, row) in r_dot.iter_mut().enumerate() {
            p_dot[i] = differentiate(&self.translation[i], coordinate)?;
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = differentiate(&rotation[i][j], coordinate)?;
            }
        }
        let angular = skew_vector(&matmul(&r_dot, &transpose(rotation)));
        let linear = minus(&p_dot, &cross(&angular, &self.translation));
        Ok(Twist::new(angular, linear))
    }
}

impl Twist {
    pub fn new(angular: Vector3, linear: Vector3) -> Self {
        Self { angular, linear }
    }

    pub fn zero() -> Self {
        Self::new(zeros(), zeros())
    }

    pub fn components(&self) -> impl Iterator<Item = &Expr> {
        self.angular.iter().chain(&self.linear)
    }

    pub fn hat(&self) -> Result<SymbolicExprMatrix, MechanicsError> {
        augmented(&hat_rows(&self.angular), &self.linear, 0)
    }

    pub fn vee(
        matrix: &SymbolicExprMatrix,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        check_len("se(3) matrix rows", 4, matrix.rows())?;
        check_len("se(3) matrix columns", 4, matrix.columns())?;
        for i in 0..4 {
            if !prove_zero(&matrix.entry(3, i)?, limits)? {
                return Err(MechanicsError::Unverified("se(3) zero bottom row"));
            }
        }
        let angular = so3_vee(&leading_block(matrix)?, limits)?;
        let linear = [
            matrix.entry(0, 3)?,
            matrix.entry(1, 3)?,
            matrix.entry(2, 3)?,
        ];
        limits.check(&linear)?;
        Ok(Self::new(angular, linear))
    }

    /// Instantaneous velocity of a point specified in this twist's frame.
    pub fn point_velocity(&self, point: &Vector3) -> Vector3 {
        plus(&self.linear, &cross(&self.angular, point))
    }

    pub(super) fn scaled(&self, factor: &Expr) -> Self {
        Self::new(scale(&self.angular, factor), scale(&self.linear, factor))
    }

    pub(super) fn plus(&self, rhs: &Self) -> Self {
        Self::new(
            plus(&self.angular, &rhs.angular),
            plus(&self.linear, &rhs.linear),
        )
    }

    pub(super) fn bracket(&self, rhs: &Self) -> Self {
        Self::new(
            cross(&self.angular, &rhs.angular),
            plus(
                &cross(&self.angular, &rhs.linear),
                &cross(&self.linear, &rhs.angular),
            ),
        )
    }

    pub(super) fn force_cross(&self, wrench: &Wrench) -> Wrench {
        Wrench::new(
            plus(
                &cross(&self.angular, &wrench.moment),
                &cross(&self.linear, &wrench.force),
            ),
            cross(&self.angular, &wrench.force),
        )
    }

    pub(super) fn angular(&self) -> &Vector3 {
        &self.angular
    }
}

impl Wrench {
    pub fn new(moment: Vector3, force: Vector3) -> Self {
        Self { moment, force }
    }

    pub fn zero() -> Self {
        Self::new(zeros(), zeros())
    }

    pub fn components(&self) -> impl Iterator<Item = &Expr> {
        self.moment.iter().chain(&self.force)
    }

    pub fn power(&self, twist: &Twist) -> Expr {
        Expr::add([
            dot(&self.moment, &twist.angular),
            dot(&self.force, &twist.linear),
        ])
    }

    pub(super) fn plus(&self, rhs: &Self) -> Self {
        Self::new(
            plus(&self.moment, &rhs.moment),
            plus(&self.force, &rhs.force),
        )
    }
}

impl ScrewAxis {
    /// Builds a general helical screw from a unit axis, a point, and pitch per radian.
    pub fn helical(
        axis: Vector3,
        point: &Vector3,
        pitch: Expr,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check(axis.iter().chain(point).chain([&pitch]))?;
        certify_unit(&axis, limits)?;
        let linear = plus(&cross(point, &axis), &scale(&axis, &pitch));
        limits.check(&linear)?;
        Ok(Self {
            twist: Twist::new(axis, linear),
            rotary: true,
        })
    }

    pub fn revolute(
        axis: Vector3,
        point: &Vector3,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        Self::helical(axis, point, Expr::integer(0), limits)
    }

    pub fn prismatic(direction: Vector3, limits: MechanicsLimits) -> Result<Self, MechanicsError> {
        limits.check(&direction)?;
        certify_unit(&direction, limits)?;
        Ok(Self {
            twist: Twist::new(zeros(), direction),
            rotary: false,
        })
    }

    /// The caller normalized a nonzero direction before constructing the screw.
    pub(super) fn unit_origin_axis(direction: Vector3, rotary: bool) -> Self {
        let twist = if rotary {
            Twist::new(direction, zeros())
        } else {
            Twist::new(zeros(), direction)
        };
        Self { twist, rotary }
    }

    /// The normalized twist in angular-then-linear convention.
    pub fn twist(&self) -> &Twist {
        &self.twist
    }

    pub fn exponential(
        &self,
        coordinate: Expr,
        limits: MechanicsLimits,
    ) -> Result<RigidTransform, MechanicsError> {
        limits.check(self.twist.components().chain([&coordinate]))?;
        let result = if self.rotary {
            let w = &self.twist.angular;
            let v = &self.twist.linear;
            let rotation = Rotation::exp_unit_axis(w, coordinate.clone());
            let point = cross(w, v);
            let slide = scale(w, &Expr::mul([dot(w, v), coordinate]));
            RigidTransform::new(
                rotation.clone(),
                plus(&minus(&point, &rotation.apply(&point)), &slide),
            )
        } else {
            RigidTransform::new(Rotation::identity(), scale(&self.twist.linear, &coordinate))
        };
        result.check(limits)?;
        Ok(result)
    }

    pub(super) fn expressed_through(&self, transform: &RigidTransform) -> Twist {
        transform.transform_twist(&self.twist)
    }

    fn check(&self, limits: MechanicsLimits) -> Result<(), MechanicsError> {
        limits.check(self.twist.components())
    }
}

impl KinematicChain {
    /// Constructs a kinematic chain with the default symbolic mechanics limits.
    pub fn from_joints(
        joints: Vec<ScrewAxis>,
        home: RigidTransform,
    ) -> Result<Self, MechanicsError> {
        Self::new(joints, home, MechanicsLimits::default())
    }

    pub fn new(
        joints: Vec<ScrewAxis>,
        home: RigidTransform,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        let joints = joints
            .into_iter()
            .map(|screw| JointMotion {
                screw,
                placement: JointPlacement::Identity,
            })
            .collect();
        Self::from_motions(joints, home, limits)
    }

    pub(super) fn from_motions(
        joints: Vec<JointMotion>,
        home: RigidTransform,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check_dimension(joints.len())?;
        for joint in &joints {
            joint.check(limits)?;
        }
        home.check(limits)?;
        Ok(Self {
            joints,
            home,
            limits,
        })
    }

    /// The declared screw axes in serial joint order, before joint frame placements.
    pub fn screw_axes(&self) -> impl ExactSizeIterator<Item = &ScrewAxis> {
        self.joints.iter().map(|joint| &joint.screw)
    }

    /// The fixed terminal transform, composed after the last joint motion.
    pub fn home(&self) -> &RigidTransform {
        &self.home
    }

    pub fn forward(&self, coordinates: &[Expr]) -> Result<RigidTransform, MechanicsError> {
        self.pose_and_columns(coordinates, false)
            .map(|(pose, _)| pose)
    }

    /// Since twists are `(ω, v)`, the lower block is not the tool-origin velocity.
    pub fn spatial_jacobian(
        &self,
        coordinates: &[Expr],
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let (_, columns) = self.pose_and_columns(coordinates, true)?;
        self.jacobian(columns)
    }

    pub fn body_jacobian(
        &self,
        coordinates: &[Expr],
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let (pose, columns) = self.pose_and_columns(coordinates, true)?;
        let inverse = pose.inverse();
        self.jacobian(columns.iter().map(|column| inverse.transform_twist(column)))
    }

    /// Angular velocity and velocity of the tool origin, both in the space frame.
    pub fn geometric_jacobian(
        &self,
        coordinates: &[Expr],
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let (pose, columns) = self.pose_and_columns(coordinates, true)?;
        self.jacobian(columns.iter().map(|column| {
            Twist::new(
                column.angular.clone(),
                column.point_velocity(&pose.translation),
            )
        }))
    }

    /// Independent analytic construction: columns are `vee((∂T/∂qᵢ) T⁻¹)`.
    pub fn analytic_spatial_jacobian(
        &self,
        coordinates: &[Symbol],
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let (pose, columns) = self.analytic_columns(coordinates)?;
        pose.check(self.limits)?;
        self.jacobian(columns)
    }

    /// Independent analytic construction: columns are `vee(T⁻¹ (∂T/∂qᵢ))`.
    pub fn analytic_body_jacobian(
        &self,
        coordinates: &[Symbol],
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let (pose, columns) = self.analytic_columns(coordinates)?;
        let inverse = pose.inverse();
        self.jacobian(columns.iter().map(|column| inverse.transform_twist(column)))
    }

    fn analytic_columns(
        &self,
        coordinates: &[Symbol],
    ) -> Result<(RigidTransform, Vec<Twist>), MechanicsError> {
        check_len("joint coordinates", self.joints.len(), coordinates.len())?;
        distinct(coordinates)?;
        let pose = self.forward(&coordinates.iter().map(value).collect::<Vec<_>>())?;
        let columns = coordinates
            .iter()
            .map(|coordinate| pose.spatial_derivative(coordinate))
            .collect::<Result<_, _>>()?;
        Ok((pose, columns))
    }

    fn pose_and_columns(
        &self,
        coordinates: &[Expr],
        jacobian: bool,
    ) -> Result<(RigidTransform, Vec<Twist>), MechanicsError> {
        check_len("joint coordinates", self.joints.len(), coordinates.len())?;
        let mut prefix = RigidTransform::identity();
        let mut columns = Vec::new();
        for (axis, coordinate) in self.joints.iter().zip(coordinates) {
            if jacobian {
                columns.push(axis.space_axis(&prefix));
            }
            prefix = prefix.compose(&axis.pose(coordinate, self.limits)?);
            prefix.check(self.limits)?;
        }
        let pose = prefix.compose(&self.home);
        pose.check(self.limits)?;
        Ok((pose, columns))
    }

    fn jacobian(
        &self,
        columns: impl IntoIterator<Item = Twist>,
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        let mut rows = vec![vec![]; 6];
        for column in columns {
            self.limits.check(column.components())?;
            for (row, value) in rows.iter_mut().zip(column.components()) {
                row.push(value.clone());
            }
        }
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }
}

impl JointMotion {
    pub(super) fn home_then_motion(home: RigidTransform, screw: ScrewAxis) -> Self {
        Self {
            screw,
            placement: JointPlacement::HomeBeforeMotion(home),
        }
    }

    pub(super) fn motion_then_home(screw: ScrewAxis, home: RigidTransform) -> Self {
        Self {
            screw,
            placement: JointPlacement::HomeAfterMotion(home),
        }
    }

    pub(super) fn pose(
        &self,
        q: &Expr,
        limits: MechanicsLimits,
    ) -> Result<RigidTransform, MechanicsError> {
        let motion = self.screw.exponential(q.clone(), limits)?;
        Ok(match &self.placement {
            JointPlacement::Identity => motion,
            JointPlacement::HomeBeforeMotion(home) => home.compose(&motion),
            JointPlacement::HomeAfterMotion(home) => motion.compose(home),
        })
    }

    pub(super) fn body_axis(&self) -> Twist {
        match &self.placement {
            JointPlacement::HomeAfterMotion(home) => self.screw.expressed_through(&home.inverse()),
            _ => self.screw.twist.clone(),
        }
    }

    pub(super) fn check(&self, limits: MechanicsLimits) -> Result<(), MechanicsError> {
        self.screw.check(limits)?;
        self.check_home(limits)
    }

    pub(super) fn check_home(&self, limits: MechanicsLimits) -> Result<(), MechanicsError> {
        match &self.placement {
            JointPlacement::Identity => Ok(()),
            JointPlacement::HomeBeforeMotion(home) | JointPlacement::HomeAfterMotion(home) => {
                home.check(limits)
            }
        }
    }

    fn space_axis(&self, parent: &RigidTransform) -> Twist {
        match &self.placement {
            JointPlacement::HomeBeforeMotion(home) => {
                self.screw.expressed_through(&parent.compose(home))
            }
            _ => self.screw.expressed_through(parent),
        }
    }
}

fn augmented(
    rows: &[[Expr; 3]; 3],
    right: &Vector3,
    last: i32,
) -> Result<SymbolicExprMatrix, MechanicsError> {
    let mut homogeneous: Vec<Vec<Expr>> = rows
        .iter()
        .zip(right)
        .map(|(row, entry)| row.iter().chain([entry]).cloned().collect())
        .collect();
    homogeneous.push(vec![
        Expr::integer(0),
        Expr::integer(0),
        Expr::integer(0),
        Expr::integer(last),
    ]);
    Ok(SymbolicExprMatrix::from_rows(homogeneous)?)
}

fn leading_block(matrix: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix, MechanicsError> {
    let entries = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| matrix.entry(i, j))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SymbolicExprMatrix::from_rows(entries)?)
}
