//! Exact Jones and Mueller calculus.
//!
//! Stokes coordinates are `(I, Q, U, V)` with `V = 2 Im(conj(E_x) E_y)`
//! for a Jones field. Positive angles rotate the x axis toward the y axis.

use std::array::from_fn;

use num_rational::BigRational;
use symrs::{cos, sin};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, expand};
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
        let (c2, s2) = cos_sin(&(2 * angle));
        let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let plus = &half + &half * &c2;
        let minus = &half - &half * c2;
        let off = &half * s2;
        let fast = [[plus.clone(), off.clone()], [off.clone(), minus.clone()]];
        let slow = [[minus, -&off], [-off, plus]];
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

    /// Reconstructs the Stokes vector with exact trigonometric identities reduced.
    pub fn stokes(&self) -> StokesVector {
        let [x, y] = self.field();
        StokesVector::new(
            stokes_projection(
                &norm_squared(x),
                &norm_squared(y),
                &complex_product(x, &conjugate(y)),
            )
            .map(|component| symrs::math::trigsimp(&component)),
        )
    }

    /// Checks exact component equality with a Stokes vector on their common domain.
    ///
    /// Returns `false` when algebraic expansion and bounded trigonometric
    /// simplification do not establish equality.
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
            if !symrs::math::trigsimp(&expand(&(witnessed - proposed))?).is_zero() {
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
        let [intensity, ..] = self.stokes().0;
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
    let square = |value: &Expr| {
        if let ExprView::Add([a, b]) = value.view() {
            (a * a + 2 * (a * b) + b * b).with_conditions(value.domain_conditions().iter().cloned())
        } else {
            value * value
        }
    };
    square(x) + square(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_waveplate_converts_diagonal_linear_to_circular() {
        let plate = JonesMatrix::waveplate(&0.into(), &half_pi());
        let input = [ComplexExpr::from_real(1), ComplexExpr::from_real(1)];
        let certificate = PurePolarizationCertificate::new(plate.apply(&input));
        let incident = PurePolarizationCertificate::new(input).stokes();
        assert_eq!(
            certificate.field(),
            &[ComplexExpr::from_real(1), ComplexExpr::new(0, 1)]
        );
        assert_eq!(certificate.stokes(), stokes([2, 0, 0, 2]));
        let mueller = plate.to_mueller();
        assert_eq!(
            mueller.entries(),
            &[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]]
                .map(|row| row.map(Expr::integer))
        );
        assert_eq!(mueller.apply(&incident), certificate.stokes());
        assert_eq!(certificate.degree_of_polarization(), Ok(1.into()));
    }

    #[test]
    fn symbolic_quarter_waveplate_preserves_and_certifies_unit_intensity() {
        let angle = Expr::symbol("theta");
        let plate = JonesMatrix::waveplate(&angle, &half_pi());
        let certificate = PurePolarizationCertificate::new(
            plate.apply(&[ComplexExpr::from_real(1), ComplexExpr::from_real(0)]),
        );
        let mut candidate = certificate.stokes();
        assert_eq!(candidate.0[0], Expr::integer(1));
        candidate.0[0] = Expr::integer(1);
        assert!(certificate.verify_stokes(&candidate).unwrap());
        candidate.0[0] = Expr::integer(2);
        assert!(!certificate.verify_stokes(&candidate).unwrap());
    }

    #[test]
    fn half_waveplate_and_rotator_act_with_the_documented_angle() {
        let quarter_pi = symrs::pi().div(&4.into()).expect("nonzero denominator");
        let horizontal = stokes([1, 1, 0, 0]);
        let rotated = JonesMatrix::rotator(&quarter_pi)
            .to_mueller()
            .apply(&horizontal);
        assert_eq!(rotated, stokes([1, 0, 1, 0]));
        let half_waveplate = JonesMatrix::waveplate(&quarter_pi, &symrs::pi());
        let output = half_waveplate.to_mueller().apply(&horizontal);
        assert_eq!(output, stokes([1, -1, 0, 0]));
        let polarizer = JonesMatrix::linear_polarizer(&quarter_pi).to_mueller();
        assert_eq!(polarizer.apply(&stokes([2, 0, 0, 0])), stokes([1, 0, 1, 0]));
    }

    #[test]
    fn propagation_order_and_extinction_use_jones_fields() {
        let polarizer = JonesMatrix::linear_polarizer(&0.into());
        let rotator = JonesMatrix::rotator(&half_pi());
        let horizontal = [ComplexExpr::from_real(1), ComplexExpr::from_real(0)];
        let reverse = polarizer.then(&rotator).apply(&horizontal);
        assert_eq!(
            reverse,
            [ComplexExpr::from_real(0), ComplexExpr::from_real(1)]
        );
        let extinguished =
            PurePolarizationCertificate::new(rotator.then(&polarizer).apply(&horizontal));
        assert_eq!(extinguished.stokes(), stokes([0, 0, 0, 0]));
        assert_eq!(
            extinguished.degree_of_polarization(),
            Err(PolarizationError::ZeroIntensity)
        );
    }

    #[test]
    fn conversion_matches_symbolic_action_for_arbitrary_complex_jones_entries() {
        let matrix = JonesMatrix::new([
            [symbolic("a"), symbolic("b")],
            [symbolic("c"), symbolic("d")],
        ]);
        let input = PurePolarizationCertificate::new([symbolic("x"), symbolic("y")]);
        let output = PurePolarizationCertificate::new(matrix.apply(input.field()));
        let propagated = matrix.to_mueller().apply(&input.stokes());
        assert_eq!(output.verify_stokes(&propagated), Ok(true));
        assert_eq!(output.verify_stokes(&stokes([1, 0, 0, 0])), Ok(false));
    }

    #[test]
    fn purity_is_an_exact_polynomial_identity_with_nonzero_intensity_required() {
        let certificate = PurePolarizationCertificate::new([symbolic("x"), symbolic("y")]);
        let pure = certificate.stokes();
        let [i, q, u, v] = pure.components();
        let residual = i * i - q * q - u * u - v * v;
        assert_eq!(expand(&residual), Ok(0.into()));
        let degree = certificate
            .degree_of_polarization()
            .expect("symbolic intensity");
        assert_eq!(
            degree,
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(i.clone()))
        );
    }

    fn stokes(components: [i64; 4]) -> StokesVector {
        StokesVector::new(components.map(Expr::integer))
    }

    fn half_pi() -> Expr {
        symrs::pi().div(&2.into()).expect("nonzero denominator")
    }

    fn symbolic(name: &str) -> ComplexExpr {
        ComplexExpr::new(
            Expr::symbol(format!("{name}_r")),
            Expr::symbol(format!("{name}_i")),
        )
    }
}
