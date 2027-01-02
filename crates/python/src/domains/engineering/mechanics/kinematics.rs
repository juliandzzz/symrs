//! Exact rigid-body transformations, PoE forward kinematics, and closed-form IK.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_mechanics::multibody as m;

use crate::coerce::{Rows, Scalar, expressions, matrix, matrix_rows, scalars};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, matrix_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Rotation>()?;
    module.add_class::<RigidTransform>()?;
    module.add_class::<UnitQuaternion>()?;
    module.add_class::<ScrewAxis>()?;
    module.add_class::<KinematicChain>()?;
    module.add_function(wrap_pyfunction!(planar_2r_ik, module)?)?;
    module.add_function(wrap_pyfunction!(planar_3r_ik, module)?)?;
    module.add_function(wrap_pyfunction!(spherical_wrist_ik, module)?)?;
    Ok(())
}

/// An active three-dimensional rotation.
#[pyclass(frozen, module = "symrs.mechanics")]
#[derive(Clone)]
pub(super) struct Rotation(pub(super) m::Rotation);

#[pymethods]
impl Rotation {
    #[staticmethod]
    fn identity() -> Self {
        Self(m::Rotation::identity())
    }

    #[staticmethod]
    fn rx(angle: Scalar) -> Self {
        Self(m::Rotation::rx(angle.0))
    }

    #[staticmethod]
    fn ry(angle: Scalar) -> Self {
        Self(m::Rotation::ry(angle.0))
    }

    #[staticmethod]
    fn rz(angle: Scalar) -> Self {
        Self(m::Rotation::rz(angle.0))
    }

    #[staticmethod]
    fn from_axis_angle(py: Python<'_>, axis: [Scalar; 3], angle: Scalar) -> PyResult<Self> {
        py.detach(|| {
            m::Rotation::rodrigues(&axis.map(|x| x.0), angle.0, m::MechanicsLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn from_matrix(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            m::Rotation::try_from_matrix(&matrix(rows)?, m::MechanicsLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.matrix().map_err(symrs_error)?))
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    fn compose(&self, other: &Self) -> Self {
        Self(self.0.compose(&other.0))
    }

    fn apply(&self, vector: [Scalar; 3]) -> Vec<PyExpr> {
        expressions(self.0.apply(&vector.map(|x| x.0)))
    }
}

/// A rotation and translation acting on points in three-dimensional space.
#[pyclass(frozen, module = "symrs.mechanics")]
#[derive(Clone)]
pub(super) struct RigidTransform(pub(super) m::RigidTransform);

#[pymethods]
impl RigidTransform {
    #[new]
    fn new(rotation: &Rotation, translation: [Scalar; 3]) -> Self {
        Self(m::RigidTransform::new(
            rotation.0.clone(),
            translation.map(|x| x.0),
        ))
    }

    #[staticmethod]
    fn identity() -> Self {
        Self(m::RigidTransform::identity())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let matrix = self.0.matrix().map_err(symrs_error)?;
            Ok(inline_math(&format!("T = {}", matrix_latex(&matrix))))
        })
    }

    fn matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.matrix().map_err(symrs_error)?))
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    fn compose(&self, other: &Self) -> Self {
        Self(self.0.compose(&other.0))
    }

    fn apply_point(&self, point: [Scalar; 3]) -> Vec<PyExpr> {
        expressions(self.0.apply_point(&point.map(|x| x.0)))
    }
}

/// An exact unit quaternion in scalar-first order.
#[pyclass(frozen, module = "symrs.mechanics")]
struct UnitQuaternion(m::UnitQuaternion);

#[pymethods]
impl UnitQuaternion {
    #[new]
    fn new(py: Python<'_>, scalar: Scalar, vector: [Scalar; 3]) -> PyResult<Self> {
        py.detach(|| {
            m::UnitQuaternion::try_new(scalar.0, vector.map(|x| x.0), m::MechanicsLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn from_axis_angle(py: Python<'_>, axis: [Scalar; 3], angle: Scalar) -> PyResult<Self> {
        py.detach(|| {
            m::UnitQuaternion::from_axis_angle(
                &axis.map(|x| x.0),
                angle.0,
                m::MechanicsLimits::default(),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    #[getter]
    fn components(&self) -> Vec<PyExpr> {
        expressions(self.0.components().cloned())
    }

    fn rotation(&self) -> Rotation {
        Rotation(self.0.rotation())
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    fn compose(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .compose(&other.0, m::MechanicsLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }
}

/// A revolute, prismatic, or helical joint axis.
#[pyclass(frozen, module = "symrs.mechanics")]
#[derive(Clone)]
pub(super) struct ScrewAxis(pub(super) m::ScrewAxis);

#[pymethods]
impl ScrewAxis {
    #[staticmethod]
    fn revolute(py: Python<'_>, axis: [Scalar; 3], point: [Scalar; 3]) -> PyResult<Self> {
        py.detach(|| {
            m::ScrewAxis::revolute(
                axis.map(|x| x.0),
                &point.map(|x| x.0),
                m::MechanicsLimits::default(),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn prismatic(py: Python<'_>, axis: [Scalar; 3]) -> PyResult<Self> {
        py.detach(|| {
            m::ScrewAxis::prismatic(axis.map(|x| x.0), m::MechanicsLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn helical(
        py: Python<'_>,
        axis: [Scalar; 3],
        point: [Scalar; 3],
        pitch: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            m::ScrewAxis::helical(
                axis.map(|x| x.0),
                &point.map(|x| x.0),
                pitch.0,
                m::MechanicsLimits::default(),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }
}

/// Serial product-of-exponentials kinematic chain.
#[pyclass(frozen, module = "symrs.mechanics")]
struct KinematicChain(m::KinematicChain);

#[pymethods]
impl KinematicChain {
    #[new]
    fn new(
        py: Python<'_>,
        joints: Vec<PyRef<'_, ScrewAxis>>,
        home: &RigidTransform,
    ) -> PyResult<Self> {
        Self::from_joints(py, joints, home)
    }

    /// Construct a serial chain from ordered screw axes and a home pose.
    #[staticmethod]
    fn from_joints(
        py: Python<'_>,
        joints: Vec<PyRef<'_, ScrewAxis>>,
        home: &RigidTransform,
    ) -> PyResult<Self> {
        let joints = joints.into_iter().map(|j| j.0.clone()).collect();
        py.detach(|| {
            m::KinematicChain::from_joints(joints, home.0.clone())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let axes = self.0.screw_axes();
            let joint_count = axes.len();
            let home = self.0.home().matrix().map_err(symrs_error)?;
            let card = html::card(
                "KinematicChain",
                "Serial product-of-exponentials kinematics",
                &[
                    ("Joints", joint_count.to_string()),
                    ("Home transform", inline_math(&matrix_latex(&home))),
                ],
            );
            let rows: Vec<_> = axes
                .enumerate()
                .map(|(index, axis)| {
                    let twist = bmatrix([axis.twist().components().map(latex)]);
                    vec![(index + 1).to_string(), inline_math(&twist)]
                })
                .collect();
            let table = html::table(&["Joint", "Twist (angular then linear)"], &rows);
            Ok(format!("{card}{table}"))
        })
    }

    fn forward(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<RigidTransform> {
        py.detach(|| {
            self.0
                .forward(&scalars(coordinates))
                .map(RigidTransform)
                .map_err(symrs_error)
        })
    }

    fn spatial_jacobian(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .spatial_jacobian(&scalars(coordinates))
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Map joint rates to base-frame angular and Cartesian tool-origin velocity.
    fn geometric_jacobian(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .geometric_jacobian(&scalars(coordinates))
                    .map_err(symrs_error)?,
            )
        })
    }

    fn body_jacobian(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .body_jacobian(&scalars(coordinates))
                    .map_err(symrs_error)?,
            )
        })
    }
}

#[pyfunction]
#[pyo3(signature = (pose, lengths, branch="positive"))]
fn planar_2r_ik(
    py: Python<'_>,
    pose: [Scalar; 2],
    lengths: [Scalar; 2],
    branch: &str,
) -> PyResult<Vec<PyExpr>> {
    let branch = parse_branch(branch)?;
    py.detach(|| {
        m::planar_2r_inverse_kinematics(
            pose.map(|x| x.0),
            lengths.map(|x| x.0),
            branch,
            m::MechanicsLimits::default(),
        )
        .map(expressions)
        .map_err(symrs_error)
    })
}

#[pyfunction]
#[pyo3(signature = (pose, lengths, branch="positive"))]
fn planar_3r_ik(
    py: Python<'_>,
    pose: [Scalar; 3],
    lengths: [Scalar; 3],
    branch: &str,
) -> PyResult<Vec<PyExpr>> {
    let branch = parse_branch(branch)?;
    py.detach(|| {
        m::planar_3r_inverse_kinematics(
            pose.map(|x| x.0),
            lengths.map(|x| x.0),
            branch,
            m::MechanicsLimits::default(),
        )
        .map(expressions)
        .map_err(symrs_error)
    })
}

#[pyfunction]
#[pyo3(signature = (rotation, branch="positive"))]
fn spherical_wrist_ik(py: Python<'_>, rotation: &Rotation, branch: &str) -> PyResult<Vec<PyExpr>> {
    let branch = parse_branch(branch)?;
    py.detach(|| {
        m::spherical_wrist_inverse_kinematics(&rotation.0, branch, m::MechanicsLimits::default())
            .map(expressions)
            .map_err(symrs_error)
    })
}

fn parse_branch(value: &str) -> PyResult<m::IkBranch> {
    match value {
        "positive" => Ok(m::IkBranch::Positive),
        "negative" => Ok(m::IkBranch::Negative),
        _ => Err(PyValueError::new_err("branch must be positive or negative")),
    }
}
