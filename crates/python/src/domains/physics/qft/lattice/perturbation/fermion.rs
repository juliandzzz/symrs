use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::perturbation::FermionAction;

use super::{four_momentum, matrix4_rows};
use crate::coerce::{Rows, Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html::card;
use crate::support::symrs_error;

/// Four-dimensional Euclidean fermion discretization in lattice units.
#[pyclass(frozen, eq, name = "FermionAction", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
pub(super) struct PyFermionAction(FermionAction);

#[pymethods]
impl PyFermionAction {
    /// Return the Wilson action with bare mass and Wilson parameter r.
    #[staticmethod]
    #[pyo3(signature = (mass=Scalar(Expr::integer(0)), r=Scalar(Expr::integer(1))), text_signature = "(mass=0, r=1)")]
    fn wilson(mass: Scalar, r: Scalar) -> Self {
        Self(FermionAction::wilson(mass.0, r.0))
    }

    /// Return the Wilson-Clover action with coefficient c_sw (tree-level value r).
    /// The free kernel coincides with Wilson; gluon vertices include the clover term.
    #[staticmethod]
    #[pyo3(signature = (mass=Scalar(Expr::integer(0)), r=Scalar(Expr::integer(1)), c_sw=Scalar(Expr::integer(1))), text_signature = "(mass=0, r=1, c_sw=1)")]
    fn clover(mass: Scalar, r: Scalar, c_sw: Scalar) -> Self {
        Self(FermionAction::clover(mass.0, r.0, c_sw.0))
    }

    /// Return the one-component staggered discretization with the standard eta phases.
    #[staticmethod]
    #[pyo3(signature = (mass=Scalar(Expr::integer(0))), text_signature = "(mass=0)")]
    fn staggered(mass: Scalar) -> Self {
        Self(FermionAction::staggered(mass.0))
    }

    /// Return the Shamir domain-wall action with r=1 and 0 < height < 2.
    /// The mass controls wall mixing. The fifth extent is in 1..=MAX_FIFTH_EXTENT.
    #[staticmethod]
    #[pyo3(signature = (height, fifth_extent, mass=Scalar(Expr::integer(0))), text_signature = "(height, fifth_extent, mass=0)")]
    fn domain_wall(height: Scalar, fifth_extent: usize, mass: Scalar) -> PyResult<Self> {
        FermionAction::domain_wall(height.0, fifth_extent, mass.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the Neuberger overlap with a Wilson kernel at mass -rho, r=1 and 0 < rho < 2.
    /// The massive operator is (1 - mass/(2*rho))*D_ov(0) + mass.
    #[staticmethod]
    #[pyo3(signature = (rho, mass=Scalar(Expr::integer(0))), text_signature = "(rho, mass=0)")]
    fn overlap(rho: Scalar, mass: Scalar) -> PyResult<Self> {
        FermionAction::overlap(rho.0, mass.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Discretization name: wilson, clover, staggered, domain_wall, or overlap.
    #[getter]
    fn kind(&self) -> &'static str {
        self.0.kind()
    }

    /// Exact bare mass Expr (boundary mixing mass for Shamir domain wall).
    #[getter]
    fn mass(&self) -> PyExpr {
        PyExpr::from_expr(self.0.mass().clone())
    }

    /// Extent of the fifth dimension as an int, or None for other actions.
    #[getter]
    fn fifth_extent(&self) -> Option<usize> {
        self.0.fifth_extent()
    }

    /// Return the color-stripped free kernel as rows of Expr at four-momentum p.
    /// Staggered uses 16×16 in the p+pi*A corner basis (direction 0 is the low bit).
    /// Shamir domain wall requires fifth=(row, column) and returns that 4×4 block.
    /// Other actions return 4×4 in the Euclidean chiral spin basis.
    #[pyo3(signature = (momentum, fifth=None))]
    fn kernel(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        fifth: Option<(usize, usize)>,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        py.detach(|| self.0.kernel(&momentum, fifth))
            .map(|matrix| matrix.into_iter().map(wrap_exprs).collect())
            .map_err(symrs_error)
    }

    /// Return the free propagator as rows of Expr, in the same basis as kernel().
    /// Shamir returns a block of the full 5D inverse. The overlap inverse retains
    /// its contact term. Poles of the inverse are excluded.
    #[pyo3(signature = (momentum, fifth=None))]
    fn propagator(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        fifth: Option<(usize, usize)>,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        py.detach(|| self.0.propagator(&momentum, fifth))
            .map(|matrix| matrix.into_iter().map(wrap_exprs).collect())
            .map_err(symrs_error)
    }

    /// Return 4×4 Expr rows for the coefficient of T_a A^a_mu(k) in D(p+k,p).
    /// Wilson and Clover only, with U=exp(i*g*A) and no Feynman-rule minus sign.
    #[pyo3(signature = (momentum, gluon_momentum, direction, coupling=Scalar(Expr::integer(1))), text_signature = "($self, momentum, gluon_momentum, direction, coupling=1)")]
    fn quark_gluon_vertex(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        gluon_momentum: Vec<Scalar>,
        direction: usize,
        coupling: Scalar,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        let gluon_momentum = four_momentum(gluon_momentum)?;
        py.detach(|| {
            self.0
                .quark_gluon_vertex(&momentum, &gluon_momentum, direction, &coupling.0)
        })
        .map(matrix4_rows)
        .map_err(symrs_error)
    }

    /// Return 4×4 Expr rows for the ordered T_a T_b coefficient in D(p+k+l,p).
    /// Wilson and Clover only. Pass directions=(mu, nu) for incoming gluons k and l.
    /// Exchange gluons for the opposite color order; no extra 2! or overall minus.
    #[pyo3(signature = (momentum, first_gluon_momentum, second_gluon_momentum, directions, coupling=Scalar(Expr::integer(1))), text_signature = "($self, momentum, first_gluon_momentum, second_gluon_momentum, directions, coupling=1)")]
    fn quark_two_gluon_vertex(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        first_gluon_momentum: Vec<Scalar>,
        second_gluon_momentum: Vec<Scalar>,
        directions: (usize, usize),
        coupling: Scalar,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        let first = four_momentum(first_gluon_momentum)?;
        let second = four_momentum(second_gluon_momentum)?;
        py.detach(|| {
            self.0
                .quark_two_gluon_vertex(&momentum, &first, &second, directions, &coupling.0)
        })
        .map(matrix4_rows)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "FermionAction(kind={:?}, mass={})",
            self.kind(),
            self.0.mass()
        )
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![
            ("Discretization", self.kind().to_owned()),
            ("Bare mass", inline_math(&latex(self.0.mass()))),
        ];
        if let Some(extent) = self.fifth_extent() {
            rows.push(("Fifth extent", extent.to_string()));
        }
        card(
            "Lattice fermion action",
            "Four-dimensional Euclidean lattice units",
            &rows,
        )
    }
}
