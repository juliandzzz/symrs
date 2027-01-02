//! Exact recursive twisted intersection over the base rational-function field.

mod affine;
mod base_residue;
mod fiber;

#[cfg(test)]
mod tests;

pub use affine::AffineBetaFibration;
use symrs_algebra::{
    ParametricPolynomial as Poly, Polynomial, RationalFunction as RF,
    RationalFunctionMatrix as Matrix,
};
use symrs_core::Symbol;

use self::fiber::Fiber;

use super::PositiveGeometryError;

type GeometryResult<T> = Result<T, PositiveGeometryError>;

/// The logarithmic twist `u = ∏ P_i(z₁,z₂)^α_i`, over a generic rational-function parameter field.
#[derive(Clone, Debug)]
pub struct CoupledTwist2D {
    fiber: Symbol,
    base: Symbol,
    factors: Vec<(Polynomial, RF)>,
}

impl CoupledTwist2D {
    /// The first coordinate is integrated on the fiber; the second is the base.
    /// Other symbols are parameters, held fixed during both differentiations.
    pub fn new<A: Into<RF>>(
        fiber: Symbol,
        base: Symbol,
        factors: Vec<(Polynomial, A)>,
    ) -> GeometryResult<Self> {
        if fiber == base || factors.iter().any(|(p, _)| p.is_zero()) {
            return Err(PositiveGeometryError::CoupledCoordinates);
        }
        let factors = factors
            .into_iter()
            .map(|(p, a)| (p, a.into()))
            .collect::<Vec<_>>();
        for (_, exponent) in &factors {
            if [exponent.numerator(), exponent.denominator()]
                .iter()
                .any(|p| p.variables().contains(&fiber) || p.variables().contains(&base))
            {
                return Err(PositiveGeometryError::CoordinateExponent);
            }
        }
        Ok(Self {
            fiber,
            base,
            factors,
        })
    }

    /// The polynomial factors with their exponents, in input order.
    pub fn factors(&self) -> &[(Polynomial, RF)] {
        &self.factors
    }

    /// Returns the reciprocal twist, with the same coordinate order.
    pub fn dual(&self) -> Self {
        let mut result = self.clone();
        for (_, exponent) in &mut result.factors {
            *exponent = -&*exponent;
        }
        result
    }
}

/// A verified two-dimensional Gauss–Manin fibration over `Q(parameters)(z₂)`.
///
/// The fiber basis is `z₁^k dz₁/D` for `0 ≤ k < deg(D)-1`, where `D` is the
/// monic square-free denominator of the fiber twist. Fiber residues are
/// nonintegral. The input forms may have higher-order fiber poles, but must
/// have no fiber poles outside the twist divisor. Base resonance is admissible
/// when both projected forms have
/// meromorphic local primitives at the resonant puncture.
#[derive(Clone, Debug)]
pub struct GaussManinFibration {
    base_coordinate: Symbol,
    fiber: Fiber,
    pairing: Matrix,
    connection: Matrix,
    dual_connection: Matrix,
}

impl GaussManinFibration {
    pub fn new(twist: &CoupledTwist2D) -> GeometryResult<Self> {
        let fiber = Fiber::analyze(&twist.fiber, &twist.base, &twist.factors)?;
        let pairing = fiber.pairing()?;
        if pairing.determinant()?.is_zero() {
            return Err(PositiveGeometryError::FibrationInvariant(
                "singular fiber intersection matrix",
            ));
        }
        let fibration = Self {
            base_coordinate: twist.base.clone(),
            connection: fiber.connection(&twist.base, false)?,
            dual_connection: fiber.connection(&twist.base, true)?,
            fiber,
            pairing,
        };
        if !fibration.verify_connection_compatibility()? {
            return Err(PositiveGeometryError::FibrationInvariant(
                "incompatible Gauss–Manin connections",
            ));
        }
        Ok(fibration)
    }

    pub fn fiber_rank(&self) -> usize {
        self.pairing.rows()
    }

    pub fn fiber_intersection_matrix(&self) -> &Matrix {
        &self.pairing
    }

    /// Row convention: `∇e_a = Σ_b Ω_ab e_b dz₂`.
    pub fn gauss_manin_connection(&self) -> &Matrix {
        &self.connection
    }

    pub fn dual_gauss_manin_connection(&self) -> &Matrix {
        &self.dual_connection
    }

    /// Verifies `C′ = Ω C + C (Ω∨)^T` as a rational-function identity.
    pub fn verify_connection_compatibility(&self) -> GeometryResult<bool> {
        let derivative = differentiate_matrix(&self.pairing, &self.base_coordinate)?;
        let covariant = self
            .connection
            .mul(&self.pairing)?
            .add(&self.pairing.mul(&self.dual_connection.transpose()?)?)?;
        Ok(derivative == covariant)
    }

    /// Pairs two rational coefficients of `dz₁ ∧ dz₂` (in that coordinate order).
    pub fn intersection_number(&self, left: &RF, right: &RF) -> GeometryResult<RF> {
        let left = self.fiber.project(left, false)?;
        let right = self.fiber.project(right, true)?;
        let weighted = self.pairing.mul(&right.transpose()?)?;
        base_residue::pair(&self.base_coordinate, &self.connection, &left, &weighted)
    }
}

fn differentiate_matrix(matrix: &Matrix, variable: &Symbol) -> GeometryResult<Matrix> {
    let derivative = matrix
        .entries()
        .iter()
        .map(|f| f.partial_derivative(variable))
        .collect::<Result<_, _>>()?;
    Ok(Matrix::new(matrix.rows(), matrix.columns(), derivative)?)
}
