//! Exact URDF tree import and a fixed-base single-chain adapter.

mod xml;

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
    /// Revolute and prismatic joints require explicit lower and upper position limits.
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
        let lower = lower.ok_or_else(|| invalid(limit, "missing lower position limit"))?;
        let upper = upper.ok_or_else(|| invalid(limit, "missing upper position limit"))?;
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

#[cfg(test)]
mod tests {
    use symrs::{differentiate, parse_expr};

    use super::*;
    use crate::multibody::scalar::{prove_zero, sub, value};

    const PLANAR_RR: &str = include_str!("planar_rr.urdf");

    #[test]
    fn planar_rr_recovers_textbook_kinematics_and_mass_matrix() {
        let model = UrdfModel::from_xml(PLANAR_RR).unwrap();
        let chain = model.to_serial_chain().unwrap();
        assert_eq!(chain.coordinate_names(), ["shoulder", "elbow"]);
        let q = [Symbol::new("q1"), Symbol::new("q2")];
        let [q1, q2] = q.each_ref().map(value);
        let positions = [q1.clone(), q2.clone()];
        let [s1, c1, s2, c2] = [
            Expr::apply("sin", [q1.clone()]),
            Expr::apply("cos", [q1]),
            Expr::apply("sin", [q2.clone()]),
            Expr::apply("cos", [q2]),
        ];
        let c12 = sub(
            Expr::mul([c1.clone(), c2.clone()]),
            Expr::mul([s1.clone(), s2.clone()]),
        );
        let s12 = Expr::add([
            Expr::mul([s1.clone(), c2.clone()]),
            Expr::mul([c1.clone(), s2]),
        ]);
        let x = Expr::add([
            Expr::mul([Expr::integer(2), c1]),
            Expr::mul([Expr::integer(3), c12.clone()]),
        ]);
        let y = Expr::add([
            Expr::mul([Expr::integer(2), s1]),
            Expr::mul([Expr::integer(3), s12.clone()]),
        ]);
        let fk = chain
            .forward_kinematics(&positions)
            .unwrap()
            .matrix()
            .unwrap();
        assert_exact(fk.entry(0, 0).unwrap(), c12);
        assert_exact(fk.entry(1, 0).unwrap(), s12);
        assert_exact(fk.entry(0, 3).unwrap(), x.clone());
        assert_exact(fk.entry(1, 3).unwrap(), y.clone());
        let jacobian = chain.jacobian(&positions).unwrap();
        for (column, symbol) in q.iter().enumerate() {
            assert_exact(jacobian.entry(2, column).unwrap(), Expr::integer(1));
            assert_exact(
                jacobian.entry(3, column).unwrap(),
                differentiate(&x, symbol).unwrap(),
            );
            assert_exact(
                jacobian.entry(4, column).unwrap(),
                differentiate(&y, symbol).unwrap(),
            );
        }
        let coordinates = vec![coordinate(&q[0], "v1", "a1"), coordinate(&q[1], "v2", "a2")];
        let gravity = [Expr::integer(0), Expr::integer(-10), Expr::integer(0)];
        let lagrangian = chain
            .lagrangian_system(coordinates, Symbol::new("t"), &gravity)
            .unwrap();
        let equations = lagrangian.manipulator_equations().unwrap();
        let mass = equations.mass_matrix();
        assert_exact(
            mass.entry(0, 0).unwrap(),
            Expr::add([
                Expr::integer(37),
                Expr::mul([Expr::integer(20), c2.clone()]),
            ]),
        );
        let off_diagonal = Expr::add([Expr::integer(12), Expr::mul([Expr::integer(10), c2])]);
        assert_exact(mass.entry(0, 1).unwrap(), off_diagonal.clone());
        assert_exact(mass.entry(1, 0).unwrap(), off_diagonal);
        assert_exact(mass.entry(1, 1).unwrap(), Expr::integer(12));

        let residuals = lagrangian.euler_lagrange(&zeros()[..2]).unwrap();
        let rne = chain
            .inverse_dynamics(
                &positions,
                &[Expr::symbol("v1"), Expr::symbol("v2")],
                &[Expr::symbol("a1"), Expr::symbol("a2")],
                &gravity,
                &Wrench::zero(),
            )
            .unwrap();
        for (residual, effort) in residuals.into_iter().zip(rne) {
            assert_exact(effort, residual);
        }
    }

    #[test]
    fn reads_file_and_retains_exact_limit_declarations() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/multibody/urdf/planar_rr.urdf"
        );
        let model = UrdfModel::from_file(path).unwrap();
        assert_eq!(model.name(), "planar_rr");
        let limits = model.joint_limits("elbow").unwrap();
        assert_eq!(
            limits.position().unwrap(),
            &[
                -BigRational::new(5.into(), 2.into()),
                BigRational::new(5.into(), 2.into())
            ]
        );
        assert_eq!(limits.max_effort(), &BigRational::from_integer(40.into()));
        assert_eq!(limits.max_velocity(), &BigRational::from_integer(6.into()));
        assert!(matches!(
            UrdfModel::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/not_a_urdf_file")),
            Err(UrdfError::Io { .. })
        ));
    }

    #[test]
    fn fixed_payload_contributes_rotated_tensor_com_and_terminal_wrench() {
        let xml = r#"<robot name="payload">
            <link name="base"/><link name="moving"/><link name="load">
              <inertial><origin xyz="1 0 0" rpy="0 1 0"/><mass value="3"/>
                <inertia ixx="2" ixy="0" ixz="1" iyy="4" iyz="0" izz="5"/>
              </inertial>
            </link><link name="tool"/>
            <joint name="motor" type="continuous"><parent link="base"/><child link="moving"/><axis xyz="0 0 1"/></joint>
            <joint name="mount" type="fixed"><parent link="moving"/><child link="load"/><origin xyz="2 0 0"/></joint>
            <joint name="tip" type="fixed"><parent link="load"/><child link="tool"/><origin xyz="1 0 0" rpy="0 0 1"/></joint>
        </robot>"#;
        let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
        let q = Symbol::new("q");
        let expected_mass = parse_expr("27+2*sin(1)^2-2*sin(1)*cos(1)+5*cos(1)^2").unwrap();
        let gravity = [Expr::integer(0), Expr::integer(-1), Expr::integer(0)];
        let system = chain
            .lagrangian_system(vec![coordinate(&q, "v", "a")], Symbol::new("t"), &gravity)
            .unwrap();
        let equations = system.manipulator_equations().unwrap();
        assert_exact(
            equations.mass_matrix().entry(0, 0).unwrap(),
            expected_mass.clone(),
        );
        let expected_gravity = Expr::mul([Expr::integer(9), Expr::apply("cos", [value(&q)])]);
        assert_exact(
            equations.gravity_vector().entry(0, 0).unwrap(),
            expected_gravity.clone(),
        );
        let tool_force = Wrench::new(
            zeros(),
            [Expr::integer(0), Expr::integer(2), Expr::integer(0)],
        );
        let efforts = chain
            .inverse_dynamics(
                &[value(&q)],
                &[Expr::integer(0)],
                &[Expr::integer(1)],
                &gravity,
                &tool_force,
            )
            .unwrap();
        let tip_moment = Expr::mul([Expr::integer(6), Expr::apply("cos", [Expr::integer(1)])]);
        assert_exact(
            efforts[0].clone(),
            Expr::add([expected_mass, expected_gravity, tip_moment]),
        );
    }

    #[test]
    fn bounded_joints_require_both_endpoints_but_continuous_joints_do_not() {
        let parse = |kind: &str, bounds: &str| {
            UrdfModel::from_xml(&format!(
                r#"<robot name="arm"><link name="base"/><link name="tip"/>
                    <joint name="j" type="{kind}"><parent link="base"/><child link="tip"/>
                        <limit {bounds} effort="1" velocity="1"/>
                    </joint></robot>"#
            ))
        };
        for kind in ["revolute", "prismatic"] {
            for bounds in ["", r#"lower="-1""#, r#"upper="1""#] {
                assert!(matches!(
                    parse(kind, bounds),
                    Err(UrdfError::Invalid { .. })
                ));
            }
            let locked = parse(kind, r#"lower="0" upper="0""#).unwrap();
            assert_eq!(
                locked.joint_limits("j").unwrap().position(),
                Some(&[BigRational::zero(), BigRational::zero()])
            );
        }
        let continuous = parse("continuous", "").unwrap();
        assert_eq!(continuous.joint_limits("j").unwrap().position(), None);
        assert!(parse("continuous", r#"lower="bad""#).is_err());
    }

    #[test]
    fn prismatic_axis_is_local_normalized_and_uses_urdf_rpy_order() {
        let xml = r#"<robot name="slide"><link name="base"/><link name="mount"/><link name="slider"/>
            <joint name="fixed" type="fixed"><parent link="base"/><child link="mount"/><origin xyz="1.25 -2/3 1e-1"/></joint>
            <joint name="slide" type="prismatic"><parent link="mount"/><child link="slider"/>
                <origin xyz="2 0 0" rpy="1 2 3"/><axis xyz="0 3 4"/><limit lower="-3" upper="3" effort="5" velocity="6"/>
            </joint></robot>"#;
        let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
        let q = Expr::symbol("q");
        let pose = chain.forward_kinematics(std::slice::from_ref(&q)).unwrap();
        let rotated = Rotation::rz(Expr::integer(3)).apply(&Rotation::ry(Expr::integer(2)).apply(
            &Rotation::rx(Expr::integer(1)).apply(&[
                Expr::integer(0),
                Expr::rational(3, 5).unwrap(),
                Expr::rational(4, 5).unwrap(),
            ]),
        ));
        let fk = pose.matrix().unwrap();
        let jacobian = chain.jacobian(std::slice::from_ref(&q)).unwrap();
        let origin = [
            Expr::rational(13, 4).unwrap(),
            Expr::rational(-2, 3).unwrap(),
            Expr::rational(1, 10).unwrap(),
        ];
        for i in 0..3 {
            assert_exact(
                fk.entry(i, 3).unwrap(),
                Expr::add([
                    origin[i].clone(),
                    Expr::mul([rotated[i].clone(), q.clone()]),
                ]),
            );
            assert_exact(jacobian.entry(i, 0).unwrap(), Expr::integer(0));
            assert_exact(jacobian.entry(i + 3, 0).unwrap(), rotated[i].clone());
        }
    }

    #[test]
    fn folds_fixed_frames_before_and_between_moving_joints() {
        let xml = r#"<robot name="rp">
            <link name="base"/><link name="mount"/><link name="arm"/><link name="actuator"/>
            <link name="slider"><inertial><mass value="2"/>
                <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>
            </inertial></link>
            <joint name="mount" type="fixed"><parent link="base"/><child link="mount"/>
                <origin xyz="1 0 0" rpy="0 0 1"/>
            </joint>
            <joint name="rotor" type="continuous"><parent link="mount"/><child link="arm"/><axis xyz="0 0 1"/></joint>
            <joint name="offset" type="fixed"><parent link="arm"/><child link="actuator"/><origin xyz="3 0 0"/></joint>
            <joint name="slide" type="prismatic"><parent link="actuator"/><child link="slider"/><limit lower="-3" upper="3" effort="5" velocity="6"/></joint>
        </robot>"#;
        let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
        assert_eq!(chain.coordinate_names(), ["rotor", "slide"]);
        let origin = chain
            .forward_kinematics(&[Expr::integer(0), Expr::integer(2)])
            .unwrap()
            .apply_point(&zeros());
        assert_exact(origin[0].clone(), parse_expr("1+5*cos(1)").unwrap());
        assert_exact(origin[1].clone(), parse_expr("5*sin(1)").unwrap());
        let q = Symbol::new("q");
        let s = Symbol::new("s");
        let coords = vec![coordinate(&q, "vq", "aq"), coordinate(&s, "vs", "as")];
        let system = chain
            .lagrangian_system(coords.clone(), Symbol::new("t"), &zeros())
            .unwrap();
        let equations = system.manipulator_equations().unwrap();
        let mass = equations.mass_matrix();
        assert_exact(mass.entry(0, 0).unwrap(), parse_expr("2*(3+s)^2").unwrap());
        assert_exact(mass.entry(0, 1).unwrap(), Expr::integer(0));
        assert_exact(mass.entry(1, 0).unwrap(), Expr::integer(0));
        assert_exact(mass.entry(1, 1).unwrap(), Expr::integer(2));
        let gravity = [value(&q), Expr::integer(0), Expr::integer(0)];
        assert!(
            matches!(chain.lagrangian_system(coords, Symbol::new("t"), &gravity),
            Err(MechanicsError::ForbiddenSymbol(symbol)) if symbol == q)
        );
    }

    #[test]
    fn normalization_handles_irrational_axes_and_fixed_chain_has_no_coordinates() {
        let slide = r#"<robot name="slide"><link name="base"/><link name="tip"/>
            <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
                <axis xyz="1 1 0"/><limit lower="-3" upper="3" effort="5" velocity="6"/>
            </joint></robot>"#;
        let chain = UrdfModel::from_xml(slide)
            .unwrap()
            .to_serial_chain()
            .unwrap();
        let jacobian = chain.jacobian(&[Expr::integer(0)]).unwrap();
        let squared_norm = Expr::add([3, 4].map(|i| {
            let value = jacobian.entry(i, 0).unwrap();
            Expr::mul([value.clone(), value])
        }));
        assert_exact(squared_norm, Expr::integer(1));

        let fixed = r#"<robot name="fixed"><link name="base"/><link name="tip"/>
            <joint name="mount" type="fixed"><parent link="base"/><child link="tip"/><origin xyz="5 0 0"/></joint>
        </robot>"#;
        let chain = UrdfModel::from_xml(fixed)
            .unwrap()
            .to_serial_chain()
            .unwrap();
        assert!(chain.coordinate_names().is_empty());
        assert_eq!(
            chain
                .forward_kinematics(&[])
                .unwrap()
                .matrix()
                .unwrap()
                .entry(0, 3)
                .unwrap(),
            Expr::integer(5)
        );
        let jacobian = chain.jacobian(&[]).unwrap();
        assert_eq!((jacobian.rows(), jacobian.columns()), (6, 0));
        assert!(
            chain
                .inverse_dynamics(&[], &[], &[], &zeros(), &Wrench::zero())
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            chain.lagrangian_system(Vec::new(), Symbol::new("t"), &zeros()),
            Err(MechanicsError::Dimension { .. })
        ));
    }

    #[test]
    fn strict_xml_validates_even_ignored_metadata() {
        let valid = concat!(
            "\u{feff}",
            r#"<?xml version="1.0" encoding="utf-8" standalone="yes"?> <!-- header --> <robot name="α&amp;&#x3b2;&#32;bot"><link name="b"><visual><geometry><mesh filename="a&amp;b.stl"/></geometry></visual></link><gazebo>tré&#115;</gazebo></robot>"#
        );
        assert_eq!(UrdfModel::from_xml(valid).unwrap().name(), "α&β bot");
        for bad in [
            r#"<robot name="a"name="b"/>"#,
            r#"<robot name="a" name="b"/>"#,
            r#"<robot name="a"><link name="b"></robot>"#,
            r#"<robot name="a"><link name="b"/></robot><extra/>"#,
            r#"<robot name="a"><link name="b"/></robot>garbage"#,
            r#"<robot name="a"><link name="b"/><gazebo><a attr=x/></gazebo></robot>"#,
            r#"<robot name="a"><link name="b"/><gazebo>&unresolved;</gazebo></robot>"#,
            r#"<robot name="a"><link name="b"/><gazebo>&#xD800;</gazebo></robot>"#,
            r#"<robot name="a"><link name="b"/><gazebo>&#+32;</gazebo></robot>"#,
            r#"<robot name="a"><link name="b"/><gazebo><![CDATA[trailing]]></gazebo></robot>"#,
            r#"<!DOCTYPE robot [<!ENTITY x SYSTEM 'file:///unspecified'>]><robot name="&x;"/>"#,
            r#"<!-- bad -- comment --><robot name="a"/>"#,
            r#"<?xml version="1.1"?><robot name="a"/>"#,
            "<robot name='a\x01'/>",
        ] {
            assert!(
                matches!(UrdfModel::from_xml(bad), Err(UrdfError::Xml { .. })),
                "{bad}"
            );
        }
        let nested = format!("<robot name='x'>{}</robot>", "<gazebo>".repeat(130));
        assert!(matches!(
            UrdfModel::from_xml(&nested),
            Err(UrdfError::Xml {
                reason: "XML element nesting exceeds 128 levels",
                ..
            })
        ));
    }

    #[test]
    fn rejects_non_urdf_content_and_bad_exact_numbers() {
        for bad in [
            PLANAR_RR.replace(r#"xyz="0 0 1""#, r#"xyz="0 0 0""#),
            PLANAR_RR.replace(r#"xyz="0 0 1""#, r#"xyz="0 0""#),
            PLANAR_RR.replace("2.50", "1/0"),
            PLANAR_RR.replace("2.50", "1e2147483647"),
            PLANAR_RR.replace("2.50", "NaN"),
            PLANAR_RR.replace("2.50", "-3"),
            PLANAR_RR.replace(r#"effort="4e1""#, r#"effort="-4e1""#),
            PLANAR_RR.replace(
                r#"<mass value="5"/>"#,
                r#"<mass value="5"/><mass value="3"/>"#,
            ),
            PLANAR_RR.replace(r#"<mass value="5"/>"#, "<mass><value/></mass>"),
            PLANAR_RR.replace(
                r#"<mass value="5"/>"#,
                r#"<mass value="5">unexpected</mass>"#,
            ),
            PLANAR_RR.replace(
                r#"<child link="link2"/>"#,
                r#"<child link="link2"/><mimic joint="shoulder"/>"#,
            ),
            PLANAR_RR.replace(
                r#"<child link="link2"/>"#,
                r#"<child link="link2"/><dynamics damping="1"/>"#,
            ),
            PLANAR_RR.replace(r#"type="revolute""#, r#"type="floating""#),
        ] {
            assert!(
                matches!(UrdfModel::from_xml(&bad), Err(UrdfError::Invalid { .. })),
                "{bad}"
            );
        }
    }

    #[test]
    fn rejects_invalid_graphs_and_reports_branching_only_at_serial_conversion() {
        let branch = r#"<robot name="branched"><link name="base"/><link name="x"/><link name="y"/>
          <joint name="jx" type="fixed"><parent link="base"/><child link="x"/></joint>
          <joint name="jy" type="fixed"><parent link="base"/><child link="y"/></joint>
        </robot>"#;
        let model = UrdfModel::from_xml(branch).unwrap();
        assert!(
            matches!(model.to_serial_chain(), Err(UrdfError::Branched(link)) if link == "base")
        );
        let cycle = branch
            .replace(
                r#"name="jx" type="fixed"><parent link="base""#,
                r#"name="jx" type="fixed"><parent link="y""#,
            )
            .replace(
                r#"name="jy" type="fixed"><parent link="base""#,
                r#"name="jy" type="fixed"><parent link="x""#,
            );
        assert!(
            matches!(UrdfModel::from_xml(&cycle), Err(UrdfError::InvalidTree(reason)) if reason.contains("cycle"))
        );
        assert!(matches!(
            UrdfModel::from_xml(r#"<robot name="r"><link name="a"/><link name="b"/></robot>"#),
            Err(UrdfError::InvalidTree(_))
        ));
        for bad in [
            branch.replace(r#"<link name="y"/>"#, r#"<link name="x"/>"#),
            branch.replace(r#"name="jy""#, r#"name="jx""#),
            branch.replace(r#"<child link="y"/>"#, r#"<child link="x"/>"#),
            branch.replace(r#"<child link="y"/>"#, r#"<child link="base"/>"#),
            branch.replace(r#"<child link="y"/>"#, r#"<child link="missing"/>"#),
        ] {
            assert!(
                matches!(UrdfModel::from_xml(&bad), Err(UrdfError::Invalid { .. })),
                "{bad}"
            );
        }
    }

    fn coordinate(q: &Symbol, speed: &str, acceleration: &str) -> GeneralizedCoord {
        GeneralizedCoord::new(q.clone(), Symbol::new(speed), Symbol::new(acceleration))
    }

    fn assert_exact(actual: Expr, expected: Expr) {
        assert!(
            prove_zero(
                &sub(actual.clone(), expected.clone()),
                MechanicsLimits::default()
            )
            .unwrap(),
            "actual {actual:?}; expected {expected:?}"
        );
    }
}
