//! Lagrangian, Kane, and recursive Newton–Euler dynamics.

use pyo3::prelude::*;
use symrs_mechanics::multibody as m;

use super::kinematics::{RigidTransform, ScrewAxis};
use crate::coerce::{Rows, Scalar, Variable, expressions, matrix, matrix_rows, scalars, variables};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LagrangianSystem>()?;
    module.add_class::<HamiltonianSystem>()?;
    module.add_class::<KaneBody>()?;
    module.add_class::<SerialLink>()?;
    module.add_function(wrap_pyfunction!(kane_equations, module)?)?;
    module.add_function(wrap_pyfunction!(newton_euler_inverse_dynamics, module)?)?;
    Ok(())
}

/// Generalized coordinates and a Lagrangian in independent position and jet symbols.
#[pyclass(frozen, module = "symrs.mechanics")]
pub(super) struct LagrangianSystem(pub(super) m::LagrangianSystem);

#[pymethods]
impl LagrangianSystem {
    #[new]
    fn new(
        py: Python<'_>,
        lagrangian: Scalar,
        coordinates: Vec<(Variable, Variable, Variable)>,
        time: Variable,
    ) -> PyResult<Self> {
        Self::from_lagrangian(py, lagrangian, coordinates, time)
    }

    /// Construct a system from a Lagrangian and ordered (q, q_dot, q_ddot) triples.
    #[staticmethod]
    fn from_lagrangian(
        py: Python<'_>,
        lagrangian: Scalar,
        coordinates: Vec<(Variable, Variable, Variable)>,
        time: Variable,
    ) -> PyResult<Self> {
        let coords = generalized_coordinates(coordinates);
        py.detach(|| {
            m::LagrangianSystem::from_lagrangian(lagrangian.0, coords, time.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!("L = {}", latex(self.0.lagrangian())))
    }

    fn euler_lagrange(&self, py: Python<'_>, applied: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .euler_lagrange(&scalars(applied))
                .map(expressions)
                .map_err(symrs_error)
        })
    }

    /// Returns the mass matrix, Coriolis matrix and gravity column (M, C, g).
    fn manipulator_equations(&self, py: Python<'_>) -> PyResult<(Rows, Rows, Rows)> {
        py.detach(|| {
            let eq = self.0.manipulator_equations().map_err(symrs_error)?;
            Ok((
                matrix_rows(eq.mass_matrix())?,
                matrix_rows(eq.coriolis_matrix())?,
                matrix_rows(eq.gravity_vector())?,
            ))
        })
    }

    /// Compute the Hamiltonian by exact Legendre transform.
    fn to_hamiltonian(
        &self,
        py: Python<'_>,
        momenta: Vec<Variable>,
    ) -> PyResult<HamiltonianSystem> {
        py.detach(|| self.0.to_hamiltonian(&variables(momenta)))
            .map(HamiltonianSystem)
            .map_err(symrs_error)
    }

    /// Compute only the Hamiltonian expression, in the supplied momenta.
    fn hamiltonian(&self, py: Python<'_>, momenta: Vec<Variable>) -> PyResult<PyExpr> {
        Ok(self.to_hamiltonian(py, momenta)?.hamiltonian())
    }
}

/// Hamiltonian in independent position and momentum symbols.
#[pyclass(frozen, module = "symrs.mechanics")]
struct HamiltonianSystem(m::HamiltonianSystem);

#[pymethods]
impl HamiltonianSystem {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!("H = {}", latex(self.0.hamiltonian())))
    }

    /// Return the Hamiltonian expression.
    fn hamiltonian(&self) -> PyExpr {
        PyExpr::from_expr(self.0.hamiltonian().clone())
    }

    /// Return a column of the position rates followed by the momentum rates.
    fn equations(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.equations().map_err(symrs_error)?))
    }
}

/// A rigid body and its active wrench for Kane’s generalized equations.
#[pyclass(frozen, module = "symrs.mechanics")]
struct KaneBody(m::KaneBody);

#[pymethods]
impl KaneBody {
    #[new]
    fn new(
        mass: Scalar,
        inertia: Vec<Vec<Scalar>>,
        com_velocity: [Scalar; 3],
        angular_velocity: [Scalar; 3],
        moment: [Scalar; 3],
        force: [Scalar; 3],
    ) -> PyResult<Self> {
        let active = m::Wrench::new(moment.map(|x| x.0), force.map(|x| x.0));
        Ok(Self(m::KaneBody::new(
            mass.0,
            matrix(inertia)?,
            com_velocity.map(|x| x.0),
            angular_velocity.map(|x| x.0),
            active,
        )))
    }
}

/// Returns active forces, inertia forces, and Kane residuals, in speed order.
#[pyfunction]
fn kane_equations(
    py: Python<'_>,
    coordinates: Vec<Variable>,
    coordinate_rates: Vec<Scalar>,
    speeds: Vec<(Variable, Variable)>,
    bodies: Vec<PyRef<'_, KaneBody>>,
    time: Variable,
) -> PyResult<(Vec<PyExpr>, Vec<PyExpr>, Vec<PyExpr>)> {
    let bodies: Vec<_> = bodies.into_iter().map(|body| body.0.clone()).collect();
    let speeds: Vec<_> = speeds
        .into_iter()
        .map(|(speed, rate)| m::GeneralizedSpeed::new(speed.0, rate.0))
        .collect();
    py.detach(|| {
        let eq = m::kane_equations(
            &variables(coordinates),
            &scalars(coordinate_rates),
            &speeds,
            &bodies,
            &time.0,
            m::MechanicsLimits::default(),
        )
        .map_err(symrs_error)?;
        Ok((
            expressions(eq.active_forces().iter().cloned()),
            expressions(eq.inertia_forces().iter().cloned()),
            expressions(eq.residuals()),
        ))
    })
}

/// Link geometry and body inertia for recursive Newton–Euler dynamics.
#[pyclass(frozen, module = "symrs.mechanics")]
struct SerialLink(m::SerialLink);

#[pymethods]
impl SerialLink {
    #[new]
    fn new(
        py: Python<'_>,
        screw: &ScrewAxis,
        home: &RigidTransform,
        mass: Scalar,
        center: [Scalar; 3],
        inertia: Vec<Vec<Scalar>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let limits = m::MechanicsLimits::default();
            let inertia =
                m::RigidBodyInertia::new(mass.0, center.map(|x| x.0), &matrix(inertia)?, limits)
                    .map_err(symrs_error)?;
            m::SerialLink::new(screw.0.clone(), home.0.clone(), inertia, limits)
                .map(Self)
                .map_err(symrs_error)
        })
    }
}

/// Computes generalized efforts; tip_load is a (moment, force) pair.
#[pyfunction]
#[pyo3(signature = (links, coordinates, velocities, accelerations, gravity, tip_load=None))]
fn newton_euler_inverse_dynamics(
    py: Python<'_>,
    links: Vec<PyRef<'_, SerialLink>>,
    coordinates: Vec<Scalar>,
    velocities: Vec<Scalar>,
    accelerations: Vec<Scalar>,
    gravity: [Scalar; 3],
    tip_load: Option<([Scalar; 3], [Scalar; 3])>,
) -> PyResult<Vec<PyExpr>> {
    let links: Vec<_> = links.into_iter().map(|link| link.0.clone()).collect();
    let tip = tip_wrench(tip_load);
    py.detach(|| {
        m::newton_euler_inverse_dynamics(
            &links,
            &scalars(coordinates),
            &scalars(velocities),
            &scalars(accelerations),
            &gravity.map(|x| x.0),
            &tip,
            m::MechanicsLimits::default(),
        )
        .map(expressions)
        .map_err(symrs_error)
    })
}

pub(super) fn generalized_coordinates(
    coordinates: Vec<(Variable, Variable, Variable)>,
) -> Vec<m::GeneralizedCoord> {
    coordinates
        .into_iter()
        .map(|(q, dq, ddq)| m::GeneralizedCoord::new(q.0, dq.0, ddq.0))
        .collect()
}

pub(super) fn tip_wrench(load: Option<([Scalar; 3], [Scalar; 3])>) -> m::Wrench {
    load.map_or_else(m::Wrench::zero, |(moment, force)| {
        m::Wrench::new(moment.map(|x| x.0), force.map(|x| x.0))
    })
}
