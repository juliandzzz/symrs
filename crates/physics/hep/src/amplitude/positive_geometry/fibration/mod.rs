//! Exact recursive twisted intersection over the base rational-function field.

mod affine;
mod base_residue;
mod fiber;
mod fiber_polynomial;

#[cfg(test)]
mod tests;

pub use affine::AffineBetaFibration;
use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction as RF, RationalFunctionMatrix as Matrix};
use symrs_core::Symbol;

use self::fiber::Fiber;
use self::fiber_polynomial::base_polynomial;
use super::PositiveGeometryError;

type GeometryResult<T> = Result<T, PositiveGeometryError>;

/// The logarithmic twist `u = ∏ P_i(z₁,z₂)^α_i`, with exact rational exponents.
#[derive(Clone, Debug)]
pub struct CoupledTwist2D {
    fiber: Symbol,
    base: Symbol,
    factors: Vec<(Polynomial, BigRational)>,
}

impl CoupledTwist2D {
    /// The first coordinate is integrated on the fiber; the second is the base.
    pub fn new(
        fiber: Symbol,
        base: Symbol,
        factors: Vec<(Polynomial, BigRational)>,
    ) -> GeometryResult<Self> {
        if fiber == base
            || factors.iter().any(|(p, _)| {
                p.is_zero() || p.variables().iter().any(|x| x != &fiber && x != &base)
            })
        {
            return Err(PositiveGeometryError::CoupledCoordinates);
        }
        Ok(Self {
            fiber,
            base,
            factors,
        })
    }

    /// The polynomial factors with their exponents, in input order.
    pub fn factors(&self) -> &[(Polynomial, BigRational)] {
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

/// A verified two-dimensional Gauss–Manin fibration over `Q(z₂)`.
///
/// The fiber basis is `z₁^k dz₁/D` for `0 ≤ k < deg(D)-1`, where `D` is the
/// monic square-free denominator of the fiber twist. Fiber residues are
/// nonintegral. The input forms may have higher-order fiber poles, but must
/// have no fiber poles outside the twist divisor. Base resonance is admissible
/// when both projected forms have
/// meromorphic local primitives at the resonant puncture.
#[derive(Clone, Debug)]
pub struct GaussManinFibration {
    fiber_coordinate: Symbol,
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
            fiber_coordinate: twist.fiber.clone(),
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
    pub fn intersection_number(&self, left: &RF, right: &RF) -> GeometryResult<BigRational> {
        let left =
            self.fiber
                .project(left, &self.fiber_coordinate, &self.base_coordinate, false)?;
        let right =
            self.fiber
                .project(right, &self.fiber_coordinate, &self.base_coordinate, true)?;
        let weighted = self.pairing.mul(&right.transpose()?)?;
        base_residue::pair(&self.base_coordinate, &self.connection, &left, &weighted)
    }
}

fn differentiate(f: &RF, variable: &Symbol) -> GeometryResult<RF> {
    let p = base_polynomial(f.numerator(), variable)?;
    let q = base_polynomial(f.denominator(), variable)?;
    Ok((p.derivative() * &q - &p * q.derivative()).to_rational_function(&(&q * &q), variable)?)
}

fn differentiate_matrix(matrix: &Matrix, variable: &Symbol) -> GeometryResult<Matrix> {
    let derivative = matrix
        .entries()
        .iter()
        .map(|f| differentiate(f, variable))
        .collect::<GeometryResult<_>>()?;
    Ok(Matrix::new(matrix.rows(), matrix.columns(), derivative)?)
}
