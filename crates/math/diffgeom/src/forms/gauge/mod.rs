//! Local matrix-valued gauge connections and Chern–Weil forms.
//!
//! In a fixed trivialization, `F = dA + A ∧ A` and a frame change `g` acts by
//! `A ↦ g⁻¹Ag + g⁻¹dg`. Matrix products of forms always include the wedge.

use symrs::{AssumptionError, Assumptions, Expr, Predicate, complex_conjugate};
use thiserror::Error;

use super::{Chart, FormError};
use crate::GeometryError;
use crate::scalar::{is_zero, negate, scale};

mod characteristic;
mod matrix;
#[cfg(test)]
mod tests;

pub use characteristic::pfaffian;
pub use matrix::MatrixForm;
use matrix::check_degree;

/// The defining matrix representation used by the local connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaugeGroup {
    /// General linear group in any supported matrix rank.
    Gl,
    U1,
    Su2,
    Su3,
    /// Special orthogonal group in a real, oriented orthonormal frame.
    So,
}

/// Invalid gauge data or exhausted symbolic exact-work limits.
#[derive(Debug, Error)]
pub enum GaugeError {
    #[error(transparent)]
    Form(#[from] FormError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    #[error("matrix forms must have positive rank")]
    EmptyMatrix,
    #[error("{group:?} requires matrix rank {expected}, got {actual}")]
    GroupRank {
        group: GaugeGroup,
        expected: usize,
        actual: usize,
    },
    #[error("the potential could not be certified to take values in the Lie algebra of {0:?}")]
    LieAlgebra(GaugeGroup),
    #[error("the frame change could not be certified to take values in {0:?}")]
    GroupMembership(GaugeGroup),
    #[error("the gauge matrix has zero determinant")]
    Singular,
    #[error("the supplied inverse could not be certified on both sides")]
    InvalidInverse,
    #[error("the Pfaffian requires an even matrix rank, got {0}")]
    OddPfaffianRank(usize),
    #[error("the Pfaffian requires a skew-symmetric matrix of two-forms")]
    NonSkewPfaffian,
    #[error("the Euler form requires a special orthogonal connection")]
    EulerGroup,
}

/// A degree-one potential with an exactly verified Lie-algebra constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaugeConnection {
    group: GaugeGroup,
    potential: MatrixForm,
}

impl GaugeConnection {
    /// Validates degree, defining rank, and the Lie-algebra equations.
    ///
    /// Chart coordinates are real. Use explicit `Re`/`Im` projections for
    /// independent parameters whose realness is otherwise unknown to the CAS.
    pub fn new(group: GaugeGroup, potential: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(1, potential.degree())?;
        check_group_rank(group, potential.rank())?;
        if group != GaugeGroup::Gl {
            let adjoint = adjoint(&potential)?;
            if !potential.add(&adjoint)?.is_zero()
                || (matches!(group, GaugeGroup::Su2 | GaugeGroup::Su3)
                    && !potential.trace()?.is_zero())
                || (group == GaugeGroup::So && !is_real_matrix(&potential)?)
            {
                return Err(GaugeError::LieAlgebra(group));
            }
        }
        Ok(Self { group, potential })
    }

    pub fn group(&self) -> GaugeGroup {
        self.group
    }

    pub fn potential(&self) -> &MatrixForm {
        &self.potential
    }

    /// Computes `F = dA + A ∧ A`.
    pub fn curvature(&self) -> Result<MatrixForm, GaugeError> {
        self.potential
            .exterior_derivative()?
            .add(&self.potential.wedge(&self.potential)?)
    }

    /// Computes `dX + A ∧ X − (−1)^deg(X) X ∧ A`.
    pub fn covariant_derivative(&self, form: &MatrixForm) -> Result<MatrixForm, GaugeError> {
        let left = self.potential.wedge(form)?;
        let right = form.wedge(&self.potential)?;
        let derivative = form.exterior_derivative()?.add(&left)?;
        if form.degree().rem_euclid(2) == 0 {
            derivative.subtract(&right)
        } else {
            derivative.add(&right)
        }
    }

    /// Computes the exact Bianchi residual `D_A F`.
    pub fn bianchi_residual(&self) -> Result<MatrixForm, GaugeError> {
        self.covariant_derivative(&self.curvature()?)
    }

    /// Changes frame by `A ↦ g⁻¹Ag + g⁻¹dg`, requiring `g` to be in this group.
    pub fn gauge_transform(&self, change: &GaugeTransform) -> Result<Self, GaugeError> {
        self.potential.require_compatible(change.matrix())?;
        check_group_change(self.group, change)?;
        let potential = change.conjugate(&self.potential)?.add(
            &change
                .inverse
                .wedge(&change.matrix.exterior_derivative()?)?,
        )?;
        Ok(Self {
            group: self.group,
            potential,
        })
    }

    /// Computes `F(A^g) − g⁻¹ F(A) g` on the domain of the frame change.
    pub fn curvature_covariance_residual(
        &self,
        change: &GaugeTransform,
    ) -> Result<MatrixForm, GaugeError> {
        self.gauge_transform(change)?
            .curvature()?
            .subtract(&change.conjugate(&self.curvature()?)?)
    }
}

/// A degree-zero frame change and its inverse, with their joint domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaugeTransform {
    matrix: MatrixForm,
    inverse: MatrixForm,
}

impl GaugeTransform {
    /// Constructs the inverse on the nonsingular domain without pivot restrictions.
    pub fn new(matrix: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(0, matrix.degree())?;
        let (adjugate_factor, constant) = characteristic_constant(&matrix)?;
        if is_zero(&constant) {
            return Err(GaugeError::Singular);
        }
        let factor = negate(Expr::pow(constant, -1).map_err(GeometryError::from)?);
        let inverse = adjugate_factor.scale(&factor)?;
        Ok(Self::on_joint_domain(matrix, inverse))
    }

    /// Verifies an explicit inverse by checking both `g g⁻¹ = 1` and `g⁻¹ g = 1`.
    pub fn with_inverse(matrix: MatrixForm, inverse: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(0, matrix.degree())?;
        check_degree(0, inverse.degree())?;
        let identity = matrix.diagonal_scalar(&Expr::integer(1))?;
        if !matrix.wedge(&inverse)?.subtract(&identity)?.is_zero()
            || !inverse.wedge(&matrix)?.subtract(&identity)?.is_zero()
        {
            return Err(GaugeError::InvalidInverse);
        }
        Ok(Self::on_joint_domain(matrix, inverse))
    }

    pub fn matrix(&self) -> &MatrixForm {
        &self.matrix
    }

    pub fn inverse(&self) -> &MatrixForm {
        &self.inverse
    }

    /// Transforms an endomorphism-valued form by `X ↦ g⁻¹ X g`.
    pub fn conjugate(&self, form: &MatrixForm) -> Result<MatrixForm, GaugeError> {
        self.inverse.wedge(form)?.wedge(&self.matrix)
    }

    fn on_joint_domain(matrix: MatrixForm, inverse: MatrixForm) -> Self {
        let domain = matrix
            .domain_conditions()
            .chain(inverse.domain_conditions())
            .cloned()
            .collect();
        Self {
            matrix: matrix.with_domain(&domain),
            inverse: inverse.with_domain(&domain),
        }
    }
}

fn check_group_rank(group: GaugeGroup, actual: usize) -> Result<(), GaugeError> {
    let expected = match group {
        GaugeGroup::U1 => 1,
        GaugeGroup::Su2 => 2,
        GaugeGroup::Su3 => 3,
        GaugeGroup::Gl | GaugeGroup::So => return Ok(()),
    };
    if expected != actual {
        return Err(GaugeError::GroupRank {
            group,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_group_change(group: GaugeGroup, change: &GaugeTransform) -> Result<(), GaugeError> {
    if group == GaugeGroup::Gl {
        return Ok(());
    }
    if !adjoint(change.matrix())?
        .subtract(change.inverse())?
        .is_zero()
    {
        return Err(GaugeError::GroupMembership(group));
    }
    if group != GaugeGroup::U1 {
        let (_, constant) = characteristic_constant(change.matrix())?;
        let expected = if change.matrix.rank().is_multiple_of(2) {
            1
        } else {
            -1
        };
        let determinant_residual =
            matrix::scalar_form(change.matrix.chart(), constant - Expr::integer(expected))?;
        if !determinant_residual.is_zero() {
            return Err(GaugeError::GroupMembership(group));
        }
    }
    if group == GaugeGroup::So && !is_real_matrix(change.matrix())? {
        return Err(GaugeError::GroupMembership(group));
    }
    Ok(())
}

fn adjoint(matrix: &MatrixForm) -> Result<MatrixForm, GaugeError> {
    let real = real_coordinates(matrix.chart())?;
    matrix.transposed(|expr| complex_conjugate(expr, Some(&real)))
}

fn is_real_matrix(matrix: &MatrixForm) -> Result<bool, GaugeError> {
    let real = real_coordinates(matrix.chart())?;
    let transpose = matrix.transposed(Clone::clone)?;
    Ok(matrix
        .transposed(|expr| complex_conjugate(expr, Some(&real)))?
        .subtract(&transpose)?
        .is_zero())
}

fn real_coordinates(chart: &Chart) -> Result<Assumptions, AssumptionError> {
    let mut real = Assumptions::new();
    for coordinate in chart.coordinates() {
        let coordinate = Expr::from(coordinate.clone());
        real.assume(
            Predicate::equal(coordinate.clone(), Expr::apply("Re", [coordinate])),
            true,
        )?;
    }
    Ok(real)
}

// Faddeev–LeVerrier: B₀ = 1, cₖ = −tr(g Bₖ₋₁)/k, Bₖ = g Bₖ₋₁ + cₖ.
// At rank n, cₙ = det(−g) and g Bₙ₋₁ = −cₙ·1 by Cayley–Hamilton.
fn characteristic_constant(matrix: &MatrixForm) -> Result<(MatrixForm, Expr), GaugeError> {
    let mut b = matrix.diagonal_scalar(&Expr::integer(1))?;
    let mut k = 1;
    loop {
        let product = matrix.wedge(&b)?;
        let c = scale(product.trace()?.coefficient(&[])?, -1, k);
        if k as usize == matrix.rank() {
            return Ok((b, c));
        }
        b = product.add(&matrix.diagonal_scalar(&c)?)?;
        k += 1;
    }
}
