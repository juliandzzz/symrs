//! Exact Jones and Mueller calculus.
//!
//! Stokes coordinates are `(I, Q, U, V)` with `V = 2 Im(conj(E_x) E_y)`
//! for a Jones field. Positive angles rotate the x axis toward the y axis.

use std::array::from_fn;

use num_rational::BigRational;
use symrs::{cos, sin};
use symrs_core::{DomainCondition, Expr, ExprError, expand};
use thiserror::Error;

/// An exact complex number with separately represented real-valued parts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComplexExpr {
    real: Expr,
    imaginary: Expr,
}

/// A row-major Jones matrix acting on the transverse electric field `(E_x, E_y)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JonesMatrix([[ComplexExpr; 2]; 2]);

/// A row-major Mueller matrix acting on real Stokes vectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MuellerMatrix([[Expr; 4]; 4]);

/// The Stokes vector `(I, Q, U, V)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StokesVector([Expr; 4]);

/// A Jones field witnessing a pure Stokes vector.
///
/// The coherency matrix is `E E†`. It has rank one wherever the intensity
/// is nonzero, proving `I² = Q² + U² + V²` and degree of polarization one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PurePolarizationCertificate([ComplexExpr; 2]);

/// Reasons why a degree of polarization cannot be reported.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PolarizationError {
    /// The zero field has no defined degree of polarization.
    #[error("degree of polarization is undefined at zero intensity")]
    ZeroIntensity,
}

impl ComplexExpr {
    /// Constructs a complex expression from real-valued expressions.
    pub fn new(real: impl Into<Expr>, imaginary: impl Into<Expr>) -> Self {
        Self {
            real: real.into(),
            imaginary: imaginary.into(),
        }
    }

    /// Constructs an expression with zero imaginary part.
    pub fn from_real(real: impl Into<Expr>) -> Self {
        Self::new(real, 0)
    }

    /// Borrows the real part followed by the imaginary part.
    pub const fn parts(&self) -> (&Expr, &Expr) {
        (&self.real, &self.imaginary)
    }
}

impl JonesMatrix {
    /// Constructs a Jones matrix from row-major entries.
    pub const fn new(entries: [[ComplexExpr; 2]; 2]) -> Self {
        Self(entries)
    }

    /// Borrows the row-major Jones matrix entries.
    pub const fn entries(&self) -> &[[ComplexExpr; 2]; 2] {
        &self.0
    }

    /// A lossless waveplate with fast axis at `angle` and slow phase `exp(i retardance)`.
    /// Both arguments are real angles in radians.
    pub fn waveplate(angle: &Expr, retardance: &Expr) -> Self {
        let (c, s) = cos_sin(angle);
        let fast = projector(&c, &s);
        let slow = projector(&-&s, &c);
        let (re, im) = cos_sin(retardance);
        Self::new(from_fn(|r| {
            from_fn(|j| ComplexExpr::new(&fast[r][j] + &re * &slow[r][j], &im * &slow[r][j]))
        }))
    }

    /// An ideal linear polarizer with its transmission axis at `angle` radians.
    pub fn linear_polarizer(angle: &Expr) -> Self {
        let (c, s) = cos_sin(angle);
        Self::new(projector(&c, &s).map(|row| row.map(ComplexExpr::from_real)))
    }

    /// An active rotation of the field through `angle` radians.
    pub fn rotator(angle: &Expr) -> Self {
        let (c, s) = cos_sin(angle);
        Self::new([[c.clone(), -&s], [s, c]].map(|row| row.map(ComplexExpr::from_real)))
    }

    /// Returns the Jones matrix for applying `self` and then `next`.
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        Self::new(multiply_2x2(next.entries(), self.entries()))
    }

    /// Applies this element to a Jones field.
    pub fn apply(&self, field: &[ComplexExpr; 2]) -> [ComplexExpr; 2] {
        self.0
            .each_ref()
            .map(|row| complex_dot(&row[0], &row[1], &field[0], &field[1]))
    }

    /// Derives the Mueller matrix from `ρ ↦ J ρ J†`.
    ///
    /// In the stated Stokes convention, column `j` is the Stokes projection
    /// of `J σ_j J† / 2`, with the Pauli basis ordered `(1, σ_z, σ_x, σ_y)`.
    pub fn to_mueller(&self) -> MuellerMatrix {
        let adjoint = from_fn(|r| from_fn(|c| conjugate(&self.0[c][r])));
        let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let columns = pauli_basis().map(|basis| {
            let [[xx, xy], [_, yy]] = multiply_2x2(&multiply_2x2(&self.0, &basis), &adjoint);
            stokes_projection(&xx.real, &yy.real, &xy).map(|entry| &half * entry)
        });
        MuellerMatrix(from_fn(|r| from_fn(|c| columns[c][r].clone())))
    }
}

impl MuellerMatrix {
    /// Borrows the row-major Mueller matrix entries.
    pub const fn entries(&self) -> &[[Expr; 4]; 4] {
        &self.0
    }

    /// Propagates an arbitrary Stokes vector, including a partially polarized state.
    pub fn apply(&self, stokes: &StokesVector) -> StokesVector {
        StokesVector::new(
            self.0
                .each_ref()
                .map(|row| Expr::add(row.iter().zip(stokes.components()).map(|(a, b)| a * b))),
        )
    }
}

impl StokesVector {
    /// Constructs the Stokes vector from components in `(I, Q, U, V)` order.
    pub const fn new(components: [Expr; 4]) -> Self {
        Self(components)
    }

    /// Borrows the components in `(I, Q, U, V)` order.
    pub const fn components(&self) -> &[Expr; 4] {
        &self.0
    }
}

impl PurePolarizationCertificate {
    /// Takes the field as a witness for its Stokes vector.
    pub const fn new(field: [ComplexExpr; 2]) -> Self {
        Self(field)
    }

    /// Borrows the Jones field witnessing the rank-one coherency factorization.
    pub const fn field(&self) -> &[ComplexExpr; 2] {
        &self.0
    }

    /// Reconstructs the Stokes vector from the witness.
    pub fn stokes(&self) -> StokesVector {
        let [x, y] = self.field();
        StokesVector::new(stokes_projection(
            &norm_squared(x),
            &norm_squared(y),
            &complex_product(x, &conjugate(y)),
        ))
    }

    /// Checks exact component equality with a Stokes vector on their common domain.
    ///
    /// Returns `false` when algebraic expansion does not establish equality;
    /// identities among symbolic function values can require additional simplification.
    ///
    /// # Errors
    /// Propagates an error from symbolic expansion.
    pub fn verify_stokes(&self, candidate: &StokesVector) -> Result<bool, ExprError> {
        for (witnessed, proposed) in self
            .stokes()
            .components()
            .iter()
            .zip(candidate.components())
        {
            if !expand(&(witnessed - proposed))?.is_zero() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The exact degree, one wherever the intensity is nonzero.
    ///
    /// A symbolic intensity contributes a nonzero condition.
    ///
    /// # Errors
    /// Returns [`PolarizationError::ZeroIntensity`] if the intensity is known to be zero.
    pub fn degree_of_polarization(&self) -> Result<Expr, PolarizationError> {
        let [x, y] = self.field();
        let intensity = norm_squared(x) + norm_squared(y);
        if intensity.is_zero() {
            return Err(PolarizationError::ZeroIntensity);
        }
        let pure = Expr::integer(1).with_conditions(intensity.domain_conditions().iter().cloned());
        if intensity.as_rational().is_some() {
            Ok(pure)
        } else {
            Ok(pure.with_domain_condition(DomainCondition::NonZero(intensity)))
        }
    }
}

fn cos_sin(angle: &Expr) -> (Expr, Expr) {
    (
        symrs::math::trigsimp(&cos(angle)),
        symrs::math::trigsimp(&sin(angle)),
    )
}

fn projector(x: &Expr, y: &Expr) -> [[Expr; 2]; 2] {
    let xy = x * y;
    [[x * x, xy.clone()], [xy, y * y]]
}

fn multiply_2x2(
    left: &[[ComplexExpr; 2]; 2],
    right: &[[ComplexExpr; 2]; 2],
) -> [[ComplexExpr; 2]; 2] {
    from_fn(|r| from_fn(|c| complex_dot(&left[r][0], &left[r][1], &right[0][c], &right[1][c])))
}

fn complex_dot(a: &ComplexExpr, b: &ComplexExpr, x: &ComplexExpr, y: &ComplexExpr) -> ComplexExpr {
    let ax = complex_product(a, x);
    let by = complex_product(b, y);
    ComplexExpr::new(ax.real + by.real, ax.imaginary + by.imaginary)
}

fn complex_product(x: &ComplexExpr, y: &ComplexExpr) -> ComplexExpr {
    let (a, b) = x.parts();
    let (c, d) = y.parts();
    ComplexExpr::new(a * c - b * d, a * d + b * c)
}

fn conjugate(value: &ComplexExpr) -> ComplexExpr {
    ComplexExpr::new(&value.real, -&value.imaginary)
}

fn pauli_basis() -> [[[ComplexExpr; 2]; 2]; 4] {
    let real = ComplexExpr::from_real;
    [
        [[real(1), real(0)], [real(0), real(1)]],
        [[real(1), real(0)], [real(0), real(-1)]],
        [[real(0), real(1)], [real(1), real(0)]],
        [
            [real(0), ComplexExpr::new(0, -1)],
            [ComplexExpr::new(0, 1), real(0)],
        ],
    ]
}

fn stokes_projection(xx: &Expr, yy: &Expr, xy: &ComplexExpr) -> [Expr; 4] {
    [xx + yy, xx - yy, 2 * &xy.real, -2 * &xy.imaginary]
}

fn norm_squared(z: &ComplexExpr) -> Expr {
    let (x, y) = z.parts();
    x * x + y * y
}

#[cfg(test)]
mod tests;
