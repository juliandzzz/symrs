//! Exact robotics models imported from URDF.

use std::path::PathBuf;

use pyo3::prelude::*;
use symrs::Expr;
use symrs_mechanics::multibody::{self as m, Vector3};

use super::dynamics::{LagrangianSystem, generalized_coordinates, tip_wrench};
use super::kinematics::RigidTransform;
use crate::coerce::{Rows, Scalar, Variable, expressions, fraction, matrix_rows, scalars};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<UrdfModel>()?;
    module.add_class::<UrdfJointLimits>()?;
    module.add_class::<UrdfSerialChain>()?;
    Ok(())
}

/// Robot kinematic tree parsed from URDF XML.
#[pyclass(frozen, module = "symrs.mechanics")]
struct UrdfModel(m::UrdfModel);

#[pymethods]
impl UrdfModel {
    /// Parse URDF XML without expanding external entities or includes.
    #[staticmethod]
    fn from_xml(py: Python<'_>, xml: &str) -> PyResult<Self> {
        py.detach(|| m::UrdfModel::from_xml(xml).map(Self).map_err(symrs_error))
    }

    /// Read and parse a UTF-8 URDF file.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| m::UrdfModel::from_file(path).map(Self).map_err(symrs_error))
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    /// Exact declared limits for a joint, or None if absent.
    fn joint_limits(&self, name: &str) -> Option<UrdfJointLimits> {
        self.0.joint_limits(name).cloned().map(UrdfJointLimits)
    }

    /// Convert a nonbranching robot to its base-to-tip serial chain.
    fn to_serial_chain(&self, py: Python<'_>) -> PyResult<UrdfSerialChain> {
        py.detach(|| {
            self.0
                .to_serial_chain()
                .map(UrdfSerialChain)
                .map_err(symrs_error)
        })
    }
}

/// Exact joint-limit declarations. Symbolic dynamics do not enforce these limits.
#[pyclass(frozen, module = "symrs.mechanics")]
struct UrdfJointLimits(m::UrdfJointLimits);

#[pymethods]
impl UrdfJointLimits {
    /// (Lower, upper) position bounds, if declared for this joint type.
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Option<(Py<PyAny>, Py<PyAny>)>> {
        self.0
            .position()
            .map(|[lower, upper]| Ok((fraction(py, lower)?, fraction(py, upper)?)))
            .transpose()
    }

    #[getter]
    fn max_effort(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.max_effort())
    }

    #[getter]
    fn max_velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.max_velocity())
    }
}

/// Exact serial-chain kinematics and rigid-body dynamics in URDF joint order.
#[pyclass(frozen, module = "symrs.mechanics")]
struct UrdfSerialChain(m::UrdfSerialChain);

#[pymethods]
impl UrdfSerialChain {
    /// Joint names in coordinate order; fixed joints do not have coordinates.
    #[getter]
    fn coordinate_names(&self) -> Vec<String> {
        self.0.coordinate_names().to_vec()
    }

    /// Pose of the terminal URDF link relative to the base.
    fn forward_kinematics(
        &self,
        py: Python<'_>,
        positions: Vec<Scalar>,
    ) -> PyResult<RigidTransform> {
        py.detach(|| {
            self.0
                .forward_kinematics(&scalars(positions))
                .map(RigidTransform)
                .map_err(symrs_error)
        })
    }

    /// Base-frame geometric Jacobian: angular rows, then terminal-point velocity rows.
    fn jacobian(&self, py: Python<'_>, positions: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.jacobian(&scalars(positions)).map_err(symrs_error)?))
    }

    /// Joint efforts for the supplied state, base-frame gravity, and terminal-frame (moment, force).
    /// Omit gravity and/or tip load to use zero.
    #[pyo3(signature = (positions, velocities, accelerations, gravity=None, tip_load=None))]
    fn inverse_dynamics(
        &self,
        py: Python<'_>,
        positions: Vec<Scalar>,
        velocities: Vec<Scalar>,
        accelerations: Vec<Scalar>,
        gravity: Option<[Scalar; 3]>,
        tip_load: Option<([Scalar; 3], [Scalar; 3])>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .inverse_dynamics(
                    &scalars(positions),
                    &scalars(velocities),
                    &scalars(accelerations),
                    &gravity_vector(gravity),
                    &tip_wrench(tip_load),
                )
                .map(expressions)
                .map_err(symrs_error)
        })
    }

    /// Derive the Lagrangian for ordered (q, q_dot, q_ddot) triples and base-frame gravity.
    /// The returned system computes Euler–Lagrange residuals and manipulator equations.
    /// Omit time and gravity to use symbol t and zero gravity, respectively.
    #[pyo3(signature = (coordinates, time=None, gravity=None))]
    fn lagrangian_system(
        &self,
        py: Python<'_>,
        coordinates: Vec<(Variable, Variable, Variable)>,
        time: Option<Variable>,
        gravity: Option<[Scalar; 3]>,
    ) -> PyResult<LagrangianSystem> {
        py.detach(|| {
            self.0
                .lagrangian_system(
                    generalized_coordinates(coordinates),
                    time.map_or_else(|| symrs::Symbol::new("t"), |x| x.0),
                    &gravity_vector(gravity),
                )
                .map(LagrangianSystem)
                .map_err(symrs_error)
        })
    }
}

fn gravity_vector(gravity: Option<[Scalar; 3]>) -> Vector3 {
    gravity.map_or_else(
        || std::array::from_fn(|_| Expr::integer(0)),
        |v| v.map(|x| x.0),
    )
}
