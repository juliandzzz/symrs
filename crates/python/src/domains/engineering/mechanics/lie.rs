//! Staged Lie group charts with right-trivialized Jacobians.

use pyo3::prelude::*;
use symrs_mechanics::multibody::LieGroup as Group;

use crate::coerce::{Scalar, Variable, scalars};
use crate::core::latex::inline_math;
use crate::display::html;
use crate::numerics::StageProgram;
use crate::support::symrs_error;

/// Active rotations, rigid transforms or scalar-first unit quaternions.
#[pyclass(frozen, eq, module = "symrs.mechanics")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LieGroup {
    So3,
    Se3,
    UnitQuaternion,
}

impl LieGroup {
    fn group(&self) -> Group {
        match self {
            Self::So3 => Group::So3,
            Self::Se3 => Group::Se3,
            Self::UnitQuaternion => Group::UnitQuaternion,
        }
    }
}

#[pymethods]
impl LieGroup {
    #[getter]
    fn storage_dimension(&self) -> usize {
        self.group().storage_dimension()
    }
    #[getter]
    fn tangent_dimension(&self) -> usize {
        self.group().tangent_dimension()
    }

    /// Compile Exp(xi), followed per stage by its row-major right Jacobian.
    #[pyo3(signature = (stages=1))]
    fn exp(&self, py: Python<'_>, stages: usize) -> PyResult<StageProgram> {
        py.detach(|| self.group().exp(stages))
            .map(StageProgram::from)
            .map_err(symrs_error)
    }

    /// Compile principal Log(g), followed by the inverse right Jacobian.
    #[pyo3(signature = (stages=1))]
    fn log(&self, py: Python<'_>, stages: usize) -> PyResult<StageProgram> {
        py.detach(|| self.group().log(stages))
            .map(StageProgram::from)
            .map_err(symrs_error)
    }

    /// Compile f(g,p) and the derivative of f(g Exp(d),p) at d=0.
    /// List storage coordinates before any undifferentiated parameters.
    #[pyo3(signature = (variables, residuals, stages=1))]
    fn linearize(
        &self,
        py: Python<'_>,
        variables: Vec<Variable>,
        residuals: Vec<Scalar>,
        stages: usize,
    ) -> PyResult<StageProgram> {
        py.detach(|| {
            self.group().linearize(
                &crate::coerce::variables(variables),
                &scalars(residuals),
                stages,
            )
        })
        .map(StageProgram::from)
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            &format!("LieGroup.{self:?}"),
            "Right-trivialized derivatives",
            &[
                ("Storage dimension", self.storage_dimension().to_string()),
                ("Tangent dimension", self.tangent_dimension().to_string()),
            ],
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(match self {
            Self::So3 => r"\mathrm{SO}(3)",
            Self::Se3 => r"\mathrm{SE}(3)",
            Self::UnitQuaternion => r"\{q\in\mathbb{H}: \lVert q\rVert = 1\}",
        })
    }
}
