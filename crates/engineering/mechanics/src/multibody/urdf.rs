//! Exact URDF tree import and a fixed-base single-chain adapter.

mod xml;

#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, Symbol, SymbolicExprMatrix};
use thiserror::Error;

use super::kinematics::JointMotion;
use super::newton_euler::serial_lagrangian;
use super::rotations::{Matrix3, zeros};
use super::scalar::{check_len, independent};
use super::{
    GeneralizedCoord, KinematicChain, LagrangianSystem, MechanicsError, MechanicsLimits,
    RigidBodyInertia, RigidTransform, Rotation, ScrewAxis, SerialLink, Vector3, Wrench,
    newton_euler_inverse_dynamics,
};
use xml::Element;

/// A validated, named URDF link tree. The root link is the fixed base.
#[derive(Clone, Debug)]
pub struct UrdfModel {
    name: String,
    links: Vec<Link>,
    root: usize,
}

/// A single root-to-leaf URDF chain with fixed joints folded into its poses and inertias.
#[derive(Clone, Debug)]
pub struct UrdfSerialChain {
    names: Vec<String>,
    kinematics: KinematicChain,
    links: Vec<SerialLink>,
    tip: RigidTransform,
    limits: MechanicsLimits,
}

/// Exact joint limit declarations. The symbolic dynamics do not enforce these limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UrdfJointLimits {
    position: Option<[BigRational; 2]>,
    effort: BigRational,
    velocity: BigRational,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum UrdfError {
    #[error("could not read URDF {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid URDF XML at byte {offset}: {reason}")]
    Xml { offset: usize, reason: &'static str },
    #[error("invalid URDF at byte {offset}: {reason}")]
    Invalid { offset: usize, reason: String },
    #[error("invalid URDF tree: {0}")]
    InvalidTree(String),
    #[error("URDF is not a single serial chain: link {0:?} has multiple children")]
    Branched(String),
    #[error(transparent)]
    Mechanics(#[from] MechanicsError),
}

impl UrdfModel {
    /// Parses UTF-8 XML 1.0 using standard URDF fixed-axis RPY and exact scalar values.
    /// Rationals `numerator/denominator` are accepted in addition to decimal/scientific literals.
    /// Inertials must describe physical tensors; symmetry is encoded by the URDF attributes,
    /// but positive semidefiniteness and moment inequalities are not checked.
    ///
    /// # Errors
    /// Rejects malformed XML, invalid or disconnected link graphs, unsupported joint dynamics,
    /// and inputs exceeding 128 XML levels or 4096 digits/decimal scale per numeric literal.
    /// DTDs, custom entities, CDATA and processing instructions other than the XML declaration
    /// are unsupported. Expand xacro before importing.
    pub fn from_xml(source: &str) -> Result<Self, UrdfError> {
        let robot = xml::document(source).map_err(|err| UrdfError::Xml {
            offset: err.offset,
            reason: err.reason,
        })?;
        parse_robot(&robot)
    }

    /// Reads a UTF-8 URDF file; resource references such as meshes are not opened.
    ///
    /// # Errors
    /// Returns an I/O error for unreadable files and the same model errors as [`Self::from_xml`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, UrdfError> {
        let path = path.as_ref();
        let source = fs::read_to_string(path).map_err(|source| UrdfError::Io {
            path: path.into(),
            source,
        })?;
        Self::from_xml(&source)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns a joint's declared limits, if it has a `<limit>` element.
    pub fn joint_limits(&self, name: &str) -> Option<&UrdfJointLimits> {
        self.links
            .iter()
            .flat_map(|link| &link.children)
            .find(|joint| joint.name == name)?
            .limits
            .as_ref()
    }

    /// Compiles the tree into one fixed-base chain in root-to-leaf order.
    ///
    /// # Errors
    /// Rejects branching instead of selecting a tip implicitly, and reports mechanics limits.
    pub fn to_serial_chain(&self) -> Result<UrdfSerialChain, UrdfError> {
        let limits = MechanicsLimits::default();
        let mut names = Vec::new();
        let mut staged = Vec::<(JointMotion, Vec<RigidBodyInertia>)>::new();
        let mut pending = RigidTransform::identity();
        let mut link = &self.links[self.root];
        while let Some(joint) = link.next_serial_joint()? {
            pending = pending.compose(&joint.home);
            pending.check(limits)?;
            if let Some(axis) = &joint.axis {
                limits.check_dimension(names.len() + 1)?;
                names.push(joint.name.clone());
                let home = std::mem::replace(&mut pending, RigidTransform::identity());
                staged.push((
                    JointMotion::home_then_motion(home, axis.clone()),
                    Vec::new(),
                ));
            }
            link = &self.links[joint.child];
            if let (Some((_, bodies)), Some(inertial)) = (staged.last_mut(), &link.inertial) {
                bodies.push(inertial.in_frame(&pending, limits)?);
            }
        }
        let motions = staged.iter().map(|(motion, _)| motion.clone()).collect();
        let links = staged
            .into_iter()
            .map(|(motion, bodies)| SerialLink::from_motion(motion, bodies, limits))
            .collect::<Result<_, _>>()?;
        let kinematics = KinematicChain::from_motions(motions, pending.clone(), limits)?;
        Ok(UrdfSerialChain {
            names,
            kinematics,
            links,
            tip: pending,
            limits,
        })
    }
}

impl UrdfSerialChain {
    /// Moving joint names in root-to-leaf order, the order used for all coordinate arrays.
    pub fn coordinate_names(&self) -> &[String] {
        &self.names
    }

    /// Terminal link pose relative to the root link, including the leading/trailing fixed joints.
    pub fn forward_kinematics(&self, positions: &[Expr]) -> Result<RigidTransform, MechanicsError> {
        self.kinematics.forward(positions)
    }

    /// Geometric Jacobian: angular velocity followed by terminal-origin linear velocity, in the base frame.
    pub fn jacobian(&self, positions: &[Expr]) -> Result<SymbolicExprMatrix, MechanicsError> {
        self.kinematics.geometric_jacobian(positions)
    }

    /// Required actuator efforts for base-frame gravity and a terminal-link-frame tip load.
    pub fn inverse_dynamics(
        &self,
        positions: &[Expr],
        velocities: &[Expr],
        accelerations: &[Expr],
        gravity: &Vector3,
        tip_load: &Wrench,
    ) -> Result<Vec<Expr>, MechanicsError> {
        newton_euler_inverse_dynamics(
            &self.links,
            positions,
            velocities,
            accelerations,
            gravity,
            &self.tip.transform_wrench(tip_load),
            self.limits,
        )
    }

    /// Builds the conservative Lagrangian for uniform, constant base-frame gravity and ordered coordinate jets.
    ///
    /// # Errors
    /// Requires one or more moving joints and one distinct coordinate jet per moving joint;
    /// reports mechanics errors for invalid symbols and any exceeded expression budget.
    pub fn lagrangian_system(
        &self,
        coordinates: Vec<GeneralizedCoord>,
        time: Symbol,
        gravity: &Vector3,
    ) -> Result<LagrangianSystem, MechanicsError> {
        check_len("joint coordinates", self.names.len(), coordinates.len())?;
        let phase_symbols = coordinates
            .iter()
            .flat_map(GeneralizedCoord::symbols)
            .chain([&time])
            .cloned()
            .collect();
        for component in gravity {
            independent(component, &phase_symbols)?;
        }
        let phase = coordinates
            .iter()
            .map(GeneralizedCoord::position_and_velocity);
        let energy = serial_lagrangian(&self.links, phase, gravity, self.limits)?;
        LagrangianSystem::new(energy, coordinates, time, self.limits)
    }
}

impl UrdfJointLimits {
    pub fn position(&self) -> Option<&[BigRational; 2]> {
        self.position.as_ref()
    }
    pub fn max_effort(&self) -> &BigRational {
        &self.effort
    }
    pub fn max_velocity(&self) -> &BigRational {
        &self.velocity
    }
}

#[derive(Clone, Debug)]
struct Link {
    name: String,
    inertial: Option<Inertial>,
    children: Vec<Joint>,
}

#[derive(Clone, Debug)]
struct Joint {
    name: String,
    child: usize,
    home: RigidTransform,
    axis: Option<ScrewAxis>,
    limits: Option<UrdfJointLimits>,
}

#[derive(Clone, Debug)]
struct Inertial {
    mass: Expr,
    tensor: Matrix3,
    pose: RigidTransform,
}

impl Link {
    fn next_serial_joint(&self) -> Result<Option<&Joint>, UrdfError> {
        match self.children.as_slice() {
            [] => Ok(None),
            [joint] => Ok(Some(joint)),
            _ => Err(UrdfError::Branched(self.name.clone())),
        }
    }
}

impl Inertial {
    fn in_frame(
        &self,
        placement: &RigidTransform,
        limits: MechanicsLimits,
    ) -> Result<RigidBodyInertia, MechanicsError> {
        RigidBodyInertia::from_inertial_frame(
            self.mass.clone(),
            &self.tensor,
            &placement.compose(&self.pose),
            limits,
        )
    }
}

fn parse_robot(robot: &Element<'_>) -> Result<UrdfModel, UrdfError> {
    if robot.tag() != "robot" {
        return Err(invalid(robot, "expected a <robot> root"));
    }
    if robot
        .attribute("version")
        .is_some_and(|version| version != "1.0")
    {
        return Err(invalid(robot, "only URDF version 1.0 is supported"));
    }
    let name = nonempty_attribute(robot, "name")?.to_owned();
    content(
        robot,
        &[
            "link",
            "joint",
            "material",
            "transmission",
            "gazebo",
            "ros2_control",
        ],
    )?;
    let mut links = Vec::new();
    let mut indices = BTreeMap::new();
    for node in robot.children().iter().filter(|node| node.tag() == "link") {
        let name = nonempty_attribute(node, "name")?;
        if indices.insert(name, links.len()).is_some() {
            return Err(invalid(node, format!("duplicate link {name:?}")));
        }
        content(node, &["inertial", "visual", "collision"])?;
        let inertial = child(node, "inertial")?.map(parse_inertial).transpose()?;
        links.push(Link {
            name: name.into(),
            inertial,
            children: Vec::new(),
        });
    }
    let mut parents = vec![false; links.len()];
    let mut joint_names = BTreeSet::new();
    for node in robot.children().iter().filter(|node| node.tag() == "joint") {
        let (parent, joint) = parse_joint(node, &indices)?;
        if !joint_names.insert(joint.name.clone()) {
            return Err(invalid(node, format!("duplicate joint {:?}", joint.name)));
        }
        if std::mem::replace(&mut parents[joint.child], true) {
            return Err(invalid(
                node,
                format!("link {:?} has multiple parents", links[joint.child].name),
            ));
        }
        links[parent].children.push(joint);
    }
    let root = validate_tree(&links, &parents)?;
    Ok(UrdfModel { name, links, root })
}

fn validate_tree(links: &[Link], parents: &[bool]) -> Result<usize, UrdfError> {
    let mut roots = parents
        .iter()
        .enumerate()
        .filter_map(|(i, parent)| (!parent).then_some(i));
    let root = roots
        .next()
        .filter(|_| roots.next().is_none())
        .ok_or_else(|| UrdfError::InvalidTree("expected exactly one root link".into()))?;
    let mut pending = vec![root];
    let mut reached = 0;
    // With at most one incoming joint per link, no cycle can be reachable from the root.
    while let Some(link) = pending.pop() {
        reached += 1;
        pending.extend(links[link].children.iter().map(|joint| joint.child));
    }
    if reached != links.len() {
        return Err(UrdfError::InvalidTree(
            "disconnected cycle in link graph".into(),
        ));
    }
    Ok(root)
}

fn parse_inertial(node: &Element<'_>) -> Result<Inertial, UrdfError> {
    content(node, &["origin", "mass", "inertia"])?;
    let mass = required_child(node, "mass")?;
    leaf(mass, &["value"])?;
    let mass = nonnegative(mass, "value")?;
    let inertia = required_child(node, "inertia")?;
    leaf(inertia, &["ixx", "ixy", "ixz", "iyy", "iyz", "izz"])?;
    let [xx, xy, xz, yy, yz, zz] = ["ixx", "ixy", "ixz", "iyy", "iyz", "izz"]
        .map(|attribute| scalar(inertia, attribute).and_then(expression));
    let (xx, xy, xz, yy, yz, zz) = (xx?, xy?, xz?, yy?, yz?, zz?);
    Ok(Inertial {
        mass: expression(mass)?,
        tensor: [
            [xx, xy.clone(), xz.clone()],
            [xy, yy, yz.clone()],
            [xz, yz, zz],
        ],
        pose: origin(node)?,
    })
}

fn parse_joint(
    node: &Element<'_>,
    indices: &BTreeMap<&str, usize>,
) -> Result<(usize, Joint), UrdfError> {
    content(
        node,
        &[
            "parent",
            "child",
            "origin",
            "axis",
            "limit",
            "dynamics",
            "mimic",
            "calibration",
            "safety_controller",
        ],
    )?;
    let name = nonempty_attribute(node, "name")?.into();
    let kind = match nonempty_attribute(node, "type")? {
        kind @ ("revolute" | "continuous" | "prismatic" | "fixed") => kind,
        unsupported => {
            return Err(invalid(
                node,
                format!("unsupported URDF joint type {unsupported:?}"),
            ));
        }
    };
    if let Some(mimic) = child(node, "mimic")? {
        return Err(invalid(mimic, "mimic joints are unsupported"));
    }
    if let Some(dynamics) = child(node, "dynamics")? {
        leaf(dynamics, &["damping", "friction"])?;
        for attribute in ["damping", "friction"] {
            if dynamics.attribute(attribute).is_some() && !scalar(dynamics, attribute)?.is_zero() {
                return Err(invalid(
                    dynamics,
                    "nonzero damping and friction are unsupported",
                ));
            }
        }
    }
    let parent = joint_link(node, "parent", indices)?;
    let target = joint_link(node, "child", indices)?;
    if parent == target {
        return Err(invalid(node, "joint parent and child must differ"));
    }
    let axis = child(node, "axis")?.map(parse_axis).transpose()?;
    let axis = if kind == "fixed" {
        None
    } else {
        Some(ScrewAxis::unit_origin_axis(
            axis.unwrap_or_else(|| [Expr::integer(1), Expr::integer(0), Expr::integer(0)]),
            kind != "prismatic",
        ))
    };
    let limits = joint_limits(node, kind)?;
    Ok((
        parent,
        Joint {
            name,
            child: target,
            home: origin(node)?,
            axis,
            limits,
        },
    ))
}

fn joint_link(
    node: &Element<'_>,
    role: &str,
    indices: &BTreeMap<&str, usize>,
) -> Result<usize, UrdfError> {
    let element = required_child(node, role)?;
    leaf(element, &["link"])?;
    let name = nonempty_attribute(element, "link")?;
    indices
        .get(name)
        .copied()
        .ok_or_else(|| invalid(element, format!("unknown {role} link {name:?}")))
}

fn parse_axis(node: &Element<'_>) -> Result<Vector3, UrdfError> {
    leaf(node, &["xyz"])?;
    let axis = triple(node, "xyz")?;
    let norm_squared: BigRational = axis.iter().map(|x| x * x).sum();
    if norm_squared.is_zero() {
        return Err(invalid(node, "joint axis must be nonzero"));
    }
    let scale = Expr::pow_rational(
        expression(norm_squared)?,
        BigRational::new((-1).into(), 2.into()),
    )
    .map_err(MechanicsError::from)?;
    let [x, y, z] = axis.map(expression);
    Ok([x?, y?, z?].map(|entry| Expr::mul([entry, scale.clone()])))
}

fn joint_limits(node: &Element<'_>, kind: &str) -> Result<Option<UrdfJointLimits>, UrdfError> {
    let bounded = matches!(kind, "revolute" | "prismatic");
    let Some(limit) = child(node, "limit")? else {
        return if bounded {
            Err(invalid(
                node,
                "revolute and prismatic joints require <limit>",
            ))
        } else {
            Ok(None)
        };
    };
    leaf(limit, &["lower", "upper", "effort", "velocity"])?;
    let bound = |key| limit.attribute(key).map(|_| scalar(limit, key)).transpose();
    let lower = bound("lower")?;
    let upper = bound("upper")?;
    let position = if bounded {
        let lower = lower.unwrap_or_default();
        let upper = upper.unwrap_or_default();
        if lower > upper {
            return Err(invalid(
                limit,
                "lower position limit exceeds upper position limit",
            ));
        }
        Some([lower, upper])
    } else {
        None
    };
    Ok(Some(UrdfJointLimits {
        position,
        effort: nonnegative(limit, "effort")?,
        velocity: nonnegative(limit, "velocity")?,
    }))
}

fn origin(parent: &Element<'_>) -> Result<RigidTransform, UrdfError> {
    let Some(node) = child(parent, "origin")? else {
        return Ok(RigidTransform::identity());
    };
    leaf(node, &["xyz", "rpy"])?;
    let read = |key| -> Result<Vector3, UrdfError> {
        if node.attribute(key).is_none() {
            return Ok(zeros());
        }
        let [x, y, z] = triple(node, key)?.map(expression);
        Ok([x?, y?, z?])
    };
    let [roll, pitch, yaw] = read("rpy")?;
    let rotation = Rotation::rz(yaw)
        .compose(&Rotation::ry(pitch))
        .compose(&Rotation::rx(roll));
    Ok(RigidTransform::new(rotation, read("xyz")?))
}

fn leaf(node: &Element<'_>, attributes: &[&str]) -> Result<(), UrdfError> {
    content(node, &[])?;
    if let Some(attr) = node
        .attribute_names()
        .find(|attr| !attributes.contains(attr))
    {
        return Err(invalid(
            node,
            format!("unexpected attribute {attr:?} on <{}>", node.tag()),
        ));
    }
    Ok(())
}

fn content(node: &Element<'_>, allowed: &[&str]) -> Result<(), UrdfError> {
    if node.has_text() {
        return Err(invalid(
            node,
            format!("unexpected text in <{}>", node.tag()),
        ));
    }
    if let Some(child) = node
        .children()
        .iter()
        .find(|child| !allowed.contains(&child.tag()))
    {
        return Err(invalid(
            child,
            format!("unexpected <{}> in <{}>", child.tag(), node.tag()),
        ));
    }
    Ok(())
}

fn required_child<'a>(node: &'a Element<'_>, tag: &str) -> Result<&'a Element<'a>, UrdfError> {
    child(node, tag)?.ok_or_else(|| invalid(node, format!("<{}> requires <{tag}>", node.tag())))
}

fn child<'a>(node: &'a Element<'_>, tag: &str) -> Result<Option<&'a Element<'a>>, UrdfError> {
    let mut matches = node.children().iter().filter(|child| child.tag() == tag);
    let one = matches.next();
    if let Some(duplicate) = matches.next() {
        return Err(invalid(
            duplicate,
            format!("duplicate <{tag}> in <{}>", node.tag()),
        ));
    }
    Ok(one)
}

fn nonempty_attribute<'a>(node: &'a Element<'_>, key: &str) -> Result<&'a str, UrdfError> {
    node.attribute(key)
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| {
            invalid(
                node,
                format!("<{}> requires a nonempty {key:?} attribute", node.tag()),
            )
        })
}

fn nonnegative(node: &Element<'_>, key: &str) -> Result<BigRational, UrdfError> {
    let value = scalar(node, key)?;
    if value.is_negative() {
        return Err(invalid(node, format!("{key:?} must be nonnegative")));
    }
    Ok(value)
}

fn scalar(node: &Element<'_>, key: &str) -> Result<BigRational, UrdfError> {
    let raw = nonempty_attribute(node, key)?.trim();
    rational(raw).ok_or_else(|| {
        invalid(
            node,
            format!("{key:?} is not a supported exact scalar: {raw:?}"),
        )
    })
}

fn triple(node: &Element<'_>, key: &str) -> Result<[BigRational; 3], UrdfError> {
    let raw = nonempty_attribute(node, key)?;
    let mut fields = raw.split_ascii_whitespace();
    let values = [fields.next(), fields.next(), fields.next()];
    if let ([Some(x), Some(y), Some(z)], None) = (values, fields.next())
        && let [Some(x), Some(y), Some(z)] = [x, y, z].map(rational)
    {
        return Ok([x, y, z]);
    }
    Err(invalid(
        node,
        format!("{key:?} must contain three supported exact scalars: {raw:?}"),
    ))
}

fn rational(raw: &str) -> Option<BigRational> {
    if raw.len() > 4096 {
        return None;
    }
    if raw.contains('/') {
        return raw.parse().ok();
    }
    let (mantissa, exponent) = match raw.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (raw, 0),
    };
    let magnitude = mantissa.strip_prefix(['-', '+']).unwrap_or(mantissa);
    let (whole, fraction) = magnitude.split_once('.').unwrap_or((magnitude, ""));
    if (whole.is_empty() && fraction.is_empty())
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let scale = exponent.checked_sub(i32::try_from(fraction.len()).ok()?)?;
    if scale.unsigned_abs() > 4096 {
        return None;
    }
    let digits = format!("{whole}{fraction}").parse().ok()?;
    let value = BigRational::from_integer(digits) * BigRational::from_integer(10.into()).pow(scale);
    Some(if mantissa.starts_with('-') {
        -value
    } else {
        value
    })
}

fn expression(value: BigRational) -> Result<Expr, UrdfError> {
    Ok(Expr::from_rational(value).map_err(MechanicsError::from)?)
}

fn invalid(node: &Element<'_>, reason: impl Into<String>) -> UrdfError {
    UrdfError::Invalid {
        offset: node.offset(),
        reason: reason.into(),
    }
}
