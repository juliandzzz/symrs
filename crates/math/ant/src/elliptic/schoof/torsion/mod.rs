//! Frobenius characteristic equation over the coordinate ring of odd torsion.

use symrs_algebra::modular::finite_field::{FiniteFieldError, FiniteFieldPolynomial as Poly};

pub(super) fn trace_residue(
    a: u64,
    rhs: &Poly,
    mut modulus: Poly,
    ell: u8,
) -> Result<u64, FiniteFieldError> {
    loop {
        let torsion = TorsionRing {
            a,
            rhs,
            modulus: &modulus,
        };
        match torsion.solve_trace(ell) {
            Ok(trace) => return Ok(trace),
            Err(TorsionFailure::Field(error)) => return Err(error),
            Err(TorsionFailure::Refine(factor)) => {
                if !factor
                    .degree()
                    .is_some_and(|degree| degree > 0 && Some(degree) < modulus.degree())
                {
                    return Err(FiniteFieldError::InvariantViolation(
                        "Schoof refinement must strictly lower positive modulus degree",
                    ));
                }
                // Every remaining geometric point has exact order ℓ, so any nonempty
                // factor still determines t (π is invertible on E[ℓ]).
                modulus = factor;
            }
        }
    }
}

pub(super) fn trace_parity(rhs: &Poly) -> Result<u64, FiniteFieldError> {
    let field = rhs.field();
    let x = Poly::indeterminate(field);
    let fixed = pow_mod(&x, field.characteristic(), rhs)?.subtract(&x)?;
    // A separable cubic has 0, 1 or 3 roots over F_p. The other affine points
    // come in pairs; the point at infinity contributes one.
    Ok(u64::from(fixed.gcd(rhs)?.degree() == Some(0)))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AffinePoint {
    x: Poly,
    // Actual ordinate is y * y_coeff, with y² = F(x) at the universal point.
    y_coeff: Poly,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Point {
    Infinity,
    Affine(AffinePoint),
}

#[derive(Debug)]
enum TorsionFailure {
    Field(FiniteFieldError),
    Refine(Poly),
}

impl From<FiniteFieldError> for TorsionFailure {
    fn from(error: FiniteFieldError) -> Self {
        Self::Field(error)
    }
}

struct TorsionRing<'a> {
    a: u64,
    rhs: &'a Poly,
    modulus: &'a Poly,
}

impl TorsionRing<'_> {
    fn solve_trace(&self, ell: u8) -> Result<u64, TorsionFailure> {
        let field = self.rhs.field();
        let p = field.characteristic();
        let universal = AffinePoint {
            x: Poly::indeterminate(field).remainder(self.modulus)?,
            y_coeff: Poly::one(field),
        };
        let y_frobenius = pow_mod(self.rhs, (p - 1) / 2, self.modulus)?;
        let pi = self.frobenius(&universal, &y_frobenius)?;
        let pi_squared = self.frobenius(&pi, &y_frobenius)?;
        let p_times_point = self.multiply(&Point::Affine(universal), p % u64::from(ell))?;
        let target = self.add(&Point::Affine(pi_squared), &p_times_point)?;
        let pi = Point::Affine(pi);
        let mut multiple = Point::Infinity;
        for t in 0..ell {
            if target == multiple {
                return Ok(u64::from(t));
            }
            multiple = self.add(&multiple, &pi)?;
        }
        Err(FiniteFieldError::InvariantViolation(
            "no Schoof trace residue satisfies the Frobenius equation",
        )
        .into())
    }

    fn frobenius(
        &self,
        point: &AffinePoint,
        y_frobenius: &Poly,
    ) -> Result<AffinePoint, FiniteFieldError> {
        let p = self.rhs.field().characteristic();
        Ok(AffinePoint {
            x: pow_mod(&point.x, p, self.modulus)?,
            y_coeff: multiply_mod(
                &pow_mod(&point.y_coeff, p, self.modulus)?,
                y_frobenius,
                self.modulus,
            )?,
        })
    }

    fn multiply(&self, point: &Point, mut scalar: u64) -> Result<Point, TorsionFailure> {
        let mut sum = Point::Infinity;
        let mut summand = point.clone();
        while scalar != 0 {
            if scalar % 2 == 1 {
                sum = self.add(&sum, &summand)?;
            }
            scalar >>= 1;
            if scalar != 0 {
                summand = self.add(&summand, &summand)?;
            }
        }
        Ok(sum)
    }

    fn add(&self, left: &Point, right: &Point) -> Result<Point, TorsionFailure> {
        let (left, right) = match (left, right) {
            (Point::Infinity, point) | (point, Point::Infinity) => return Ok(point.clone()),
            (Point::Affine(left), Point::Affine(right)) => (left, right),
        };
        let dx = right.x.subtract(&left.x)?;
        let dy = right.y_coeff.subtract(&left.y_coeff)?;
        let slope = if dx.is_zero() {
            if dy.is_zero() {
                self.double_slope(left)?
            } else if right.y_coeff.add(&left.y_coeff)?.is_zero() {
                return Ok(Point::Infinity);
            } else {
                return Err(TorsionFailure::Refine(dy.gcd(self.modulus)?));
            }
        } else {
            self.divide(&dy, &dx)?
        };
        let slope_squared = multiply_mod(&slope, &slope, self.modulus)?;
        let x = multiply_mod(self.rhs, &slope_squared, self.modulus)?
            .subtract(&left.x)?
            .subtract(&right.x)?;
        let y_coeff =
            multiply_mod(&slope, &left.x.subtract(&x)?, self.modulus)?.subtract(&left.y_coeff)?;
        Ok(Point::Affine(AffinePoint { x, y_coeff }))
    }

    fn double_slope(&self, point: &AffinePoint) -> Result<Poly, TorsionFailure> {
        let field = self.rhs.field();
        let three = Poly::from_coefficients(field, &[3])?;
        let a = Poly::from_coefficients(field, &[self.a])?;
        let x_squared = multiply_mod(&point.x, &point.x, self.modulus)?;
        let numerator = x_squared.multiply(&three)?.add(&a)?;
        let fy = multiply_mod(self.rhs, &point.y_coeff, self.modulus)?;
        self.divide(&numerator, &fy.add(&fy)?)
    }

    fn divide(&self, numerator: &Poly, denominator: &Poly) -> Result<Poly, TorsionFailure> {
        let Some(inverse) = denominator.inverse_mod(self.modulus)? else {
            return Err(TorsionFailure::Refine(denominator.gcd(self.modulus)?));
        };
        Ok(multiply_mod(numerator, &inverse, self.modulus)?)
    }
}

fn pow_mod(base: &Poly, mut exponent: u64, modulus: &Poly) -> Result<Poly, FiniteFieldError> {
    let mut power = base.remainder(modulus)?;
    let mut result = Poly::one(base.field());
    while exponent != 0 {
        if exponent % 2 == 1 {
            result = multiply_mod(&result, &power, modulus)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            power = multiply_mod(&power, &power, modulus)?;
        }
    }
    Ok(result)
}

fn multiply_mod(left: &Poly, right: &Poly, modulus: &Poly) -> Result<Poly, FiniteFieldError> {
    left.multiply(right)?.remainder(modulus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::schoof::division_polynomials::odd_division_polynomial;
    use symrs_algebra::modular::finite_field::PrimeField;

    #[test]
    fn residue_restarts_on_a_proper_torsion_factor() {
        // E(F_7): y² = x³ + 1 has order 12, so Frobenius on E[3] has a
        // one-dimensional fixed space and a nontrivial unipotent part.
        let field = PrimeField::new(7).unwrap();
        let rhs = Poly::from_coefficients(field, &[1, 0, 0, 1]).unwrap();
        let modulus = odd_division_polynomial(0, 1, &rhs, 3).unwrap();
        let torsion = TorsionRing {
            a: 0,
            rhs: &rhs,
            modulus: &modulus,
        };
        let Err(TorsionFailure::Refine(factor)) = torsion.solve_trace(3) else {
            panic!("the first affine attempt must encounter a zero divisor");
        };
        assert_eq!(factor.degree(), Some(1));
        assert_eq!(trace_residue(0, &rhs, modulus, 3).unwrap(), 2);
    }

    #[test]
    fn equal_abscissas_with_mixed_ordinate_signs_refine_by_gcd() {
        let field = PrimeField::new(7).unwrap();
        let rhs = Poly::from_coefficients(field, &[1, 0, 0, 1]).unwrap();
        let modulus = odd_division_polynomial(0, 1, &rhs, 3).unwrap();
        let torsion = TorsionRing {
            a: 0,
            rhs: &rhs,
            modulus: &modulus,
        };
        let x = Poly::indeterminate(field);
        let left = Point::Affine(AffinePoint {
            x: x.clone(),
            y_coeff: Poly::one(field),
        });
        // At x = 0 the right ordinate equals the left. At the other roots
        // of ψ₃, x³ = 3 and the right ordinate is its negative.
        let right = Point::Affine(AffinePoint {
            x: x.clone(),
            y_coeff: Poly::from_coefficients(field, &[1, 0, 0, 4]).unwrap(),
        });
        let Err(TorsionFailure::Refine(factor)) = torsion.add(&left, &right) else {
            panic!("mixed signs must cause a refinement");
        };
        assert_eq!(factor, x);
    }
}
