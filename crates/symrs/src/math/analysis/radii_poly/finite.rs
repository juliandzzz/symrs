//! Newton–Banach certification of square rational polynomial systems.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero, pow};
use symrs_algebra::ball::{Error, RealBall, Result};
use symrs_algebra::{
    BinaryPrecision, Polynomial, RationalFunction, RationalFunctionMatrix, Symbol,
};

use super::{RadiiPolynomialBounds, RadiiPolynomialCertificate, validate_radius};

/// Existence and uniqueness in the closed `ℓ∞` ball about a rational center.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteRootCertificate {
    center: Vec<BigRational>,
    proof: RadiiPolynomialCertificate,
}

impl FiniteRootCertificate {
    /// Center of the proof box, in the supplied coordinate order.
    pub fn center(&self) -> &[BigRational] {
        &self.center
    }

    /// Exact radius, displacement bound and contraction bound of the proof.
    pub fn proof(&self) -> &RadiiPolynomialCertificate {
        &self.proof
    }

    /// Returns exact coordinate enclosures for the unique enclosed root.
    pub fn enclosures(&self, precision: BinaryPrecision) -> Vec<RealBall> {
        self.center
            .iter()
            .map(|coordinate| {
                RealBall::from_midpoint_radius(
                    coordinate.clone(),
                    self.proof.radius().clone(),
                    precision,
                )
                .expect("a certified radius is positive")
            })
            .collect()
    }
}

/// Certifies a unique zero of `system` in `||x - center||_∞ <= radius`.
///
/// `variables` lists distinct coordinates, including every variable appearing
/// in `system`. The system must be nonempty and square. The certifier uses
/// `T(x) = x - A F(x)` with the exact inverse `A = DF(center)^{-1}`, and
/// bounds `DT(x) = A(DF(center) - DF(x))` on the entire box with rational
/// binomial majorants. Since `A` is invertible, `T(x) = x` is equivalent
/// to `F(x) = 0`.
///
/// Returns [`Error::NoCertificate`] for a singular center Jacobian or an
/// inconclusive radii inequality, without making a claim about root existence.
pub fn certify_finite_fixed_point(
    system: &[Polynomial],
    variables: &[Symbol],
    center: &[BigRational],
    radius: &BigRational,
    precision: BinaryPrecision,
) -> Result<FiniteRootCertificate> {
    validate_radius(radius)?;
    if center.is_empty() || system.len() != center.len() || variables.len() != center.len() {
        return Err(Error::DimensionMismatch);
    }
    let coordinates: HashMap<_, _> = variables.iter().enumerate().map(|(i, v)| (v, i)).collect();
    if coordinates.len() != variables.len() {
        return Err(Error::Domain("root system coordinates must be distinct"));
    }
    let evaluations = evaluate_system(system, &coordinates, center, radius)?;
    let inverse = invert_jacobian(&evaluations)?;
    let (displacement, derivative_bound) = newton_bounds(&inverse, &evaluations);
    // The change majorants are polynomials with nonnegative coefficients and
    // zero constant term. Up to `radius`, their ratio to the test radius is
    // bounded by the ratio at `radius`, including after taking the row maximum.
    let slope = derivative_bound / radius;
    let proof =
        RadiiPolynomialBounds::from_exact(&displacement, &[BigRational::zero(), slope], precision)
            .certify(radius)?;
    Ok(FiniteRootCertificate {
        center: center.to_vec(),
        proof,
    })
}

struct EvaluatedRow {
    value: BigRational,
    jacobian: Vec<BigRational>,
    derivative_change_upper: BigRational,
}

fn evaluate_system(
    system: &[Polynomial],
    coordinates: &HashMap<&Symbol, usize>,
    center: &[BigRational],
    radius: &BigRational,
) -> Result<Vec<EvaluatedRow>> {
    let absolute: Vec<_> = center.iter().map(Signed::abs).collect();
    let enlarged: Vec<_> = absolute.iter().map(|x| x + radius).collect();
    system
        .iter()
        .map(|polynomial| {
            let indices: Vec<_> = polynomial
                .variables()
                .iter()
                .map(|symbol| {
                    coordinates.get(symbol).copied().ok_or(Error::Domain(
                        "root system variable missing from coordinates",
                    ))
                })
                .collect::<Result<_>>()?;
            let mut row = EvaluatedRow {
                value: BigRational::zero(),
                jacobian: vec![BigRational::zero(); center.len()],
                derivative_change_upper: BigRational::zero(),
            };
            for (powers, coefficient) in polynomial.terms() {
                if powers.len() != indices.len() {
                    return Err(Error::DimensionMismatch);
                }
                row.value += coefficient * monomial(powers, &indices, center, None);
                for (j, (&exponent, &coordinate)) in powers.iter().zip(&indices).enumerate() {
                    if exponent == 0 {
                        continue;
                    }
                    let derivative_coefficient =
                        coefficient * BigRational::from_integer(exponent.into());
                    row.jacobian[coordinate] +=
                        &derivative_coefficient * monomial(powers, &indices, center, Some(j));
                    // Subtract the constant term of the nonnegative binomial majorant.
                    let change = monomial(powers, &indices, &enlarged, Some(j))
                        - monomial(powers, &indices, &absolute, Some(j));
                    row.derivative_change_upper += derivative_coefficient.abs() * change;
                }
            }
            Ok(row)
        })
        .collect()
}

fn monomial(
    powers: &[u32],
    indices: &[usize],
    point: &[BigRational],
    derivative_index: Option<usize>,
) -> BigRational {
    powers
        .iter()
        .zip(indices)
        .enumerate()
        .map(|(i, (&exponent, &coordinate))| {
            pow(
                point[coordinate].clone(),
                (exponent - u32::from(derivative_index == Some(i))) as usize,
            )
        })
        .product()
}

fn invert_jacobian(rows: &[EvaluatedRow]) -> Result<Vec<BigRational>> {
    let entries = rows
        .iter()
        .flat_map(|row| row.jacobian.iter().cloned())
        .map(RationalFunction::from_rational)
        .collect();
    let matrix = RationalFunctionMatrix::new(rows.len(), rows.len(), entries)
        .expect("one Jacobian entry per coordinate and equation");
    matrix
        .inverse()
        .map_err(|_| Error::NoCertificate)
        .map(|inverse| {
            inverse
                .entries()
                .iter()
                .map(|entry| {
                    entry
                        .as_rational()
                        .expect("the inverse of an invertible rational matrix is rational")
                })
                .collect()
        })
}

fn newton_bounds(inverse: &[BigRational], rows: &[EvaluatedRow]) -> (BigRational, BigRational) {
    inverse.chunks_exact(rows.len()).fold(
        (BigRational::zero(), BigRational::zero()),
        |(displacement, contraction), row| {
            let correction: BigRational = row
                .iter()
                .zip(rows)
                .map(|(a, evaluation)| a * &evaluation.value)
                .sum();
            let derivative_change = row
                .iter()
                .zip(rows)
                .map(|(a, evaluation)| a.abs() * &evaluation.derivative_change_upper)
                .sum();
            (
                displacement.max(correction.abs()),
                contraction.max(derivative_change),
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::Expr;

    #[test]
    fn finite_newton_certifies_nearby_root_and_rejects_bad_radii() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let first = &x * &x + &y - Expr::integer(2);
        let second = &y * &y + &x - Expr::integer(2);
        let system = [
            Polynomial::from_expr(&first).unwrap(),
            Polynomial::from_expr(&second).unwrap(),
        ];
        // Reverse the coordinate order relative to the polynomials' internal ring.
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let center = [
            BigRational::new(9.into(), 10.into()),
            BigRational::new(11.into(), 10.into()),
        ];
        let radius = BigRational::new(1.into(), 5.into());
        let precision = BinaryPrecision::new(64).unwrap();
        let proof =
            certify_finite_fixed_point(&system, &variables, &center, &radius, precision).unwrap();
        let one = BigRational::from_integer(1.into());
        assert!(
            proof
                .enclosures(precision)
                .iter()
                .all(|ball| ball.contains(&one))
        );
        assert!(proof.proof().displacement_upper().is_positive());
        assert!(proof.proof().contraction_upper().is_positive());
        let tiny = BigRational::new(1.into(), 100.into());
        assert_eq!(
            certify_finite_fixed_point(&system, &variables, &center, &tiny, precision),
            Err(Error::NoCertificate)
        );
        let singular = BigRational::new((-1).into(), 2.into());
        let singular_center = [singular.clone(), singular];
        assert_eq!(
            certify_finite_fixed_point(&system, &variables, &singular_center, &radius, precision),
            Err(Error::NoCertificate)
        );
    }
}
