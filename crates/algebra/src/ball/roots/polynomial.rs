//! Simultaneous complex root isolation for exact rational polynomials.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use crate::UniPolynomial;
use crate::ball::{ComplexBall, Error, RealBall, Result};
use crate::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Point, HighPrecisionError, HighPrecisionReal as Real,
    MAX_BINARY_PRECISION_BITS,
};
use crate::rational::univariate_prs::{IntUniPoly, primitive_gcd};

/// Isolates every distinct complex root of a nonzero polynomial over Q.
///
/// Each disjoint rectangle contains one root, regardless of multiplicity, with
/// coordinate radii at most `2^-precision`. Real roots have exactly zero imaginary
/// part. The rectangles retain guard digits in their rational endpoints; further
/// arithmetic uses the requested grid. No partial root list is returned on failure.
///
/// # Errors
/// Zero has no finite root set. A precision or arithmetic limit, cancellation,
/// or failure to prove isolation at the available precision returns an error.
pub fn certify_polynomial_roots(
    polynomial: &UniPolynomial,
    precision: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    check_cancelled()?;
    let degree = polynomial
        .degree()
        .ok_or(Error::Domain("zero polynomial"))?;
    if degree == 0 {
        return Ok(Vec::new());
    }
    let primitive = IntUniPoly::try_from_uni_polynomial(polynomial)?;
    let repeated = primitive_gcd(&primitive, &primitive.derivative())?;
    let monic = primitive
        .exact_div(&repeated)
        .ok_or(Error::NoCertificate)?
        .to_monic();
    let coefficients = monic.coefficients();
    let zero = coefficients[0].is_zero();
    let nonzero = &coefficients[usize::from(zero)..];
    let mut roots = match nonzero {
        [_] => Vec::new(),
        [constant, _] => vec![ComplexBall::from_real(RealBall::from_rational(
            &-constant, precision,
        ))],
        _ => isolate(nonzero, precision)?,
    };
    if zero {
        roots.push(ComplexBall::zero(precision));
    }
    roots.sort_by(|a, b| a.midpoint().cmp(&b.midpoint()));
    Ok(roots)
}

fn isolate(coefficients: &[BigRational], target: BinaryPrecision) -> Result<Vec<ComplexBall>> {
    let tolerance = BigRational::new(BigInt::one(), BigInt::one() << target.bits());
    let mut work = BinaryPrecision::new((target.bits() + 32).min(MAX_BINARY_PRECISION_BITS))
        .map_err(arithmetic_error)?;
    loop {
        check_cancelled()?;
        let attempt = if let [constant, linear, _] = coefficients {
            quadratic(constant, linear, work, target)
        } else {
            let candidates = aberth(coefficients, work).map_err(arithmetic_error);
            candidates.and_then(|points| gershgorin(coefficients, &points, target))
        };
        match attempt {
            Ok(mut boxes) if isolated(&boxes, &tolerance)? => {
                for root in &mut boxes {
                    if root.imaginary().contains_zero() {
                        *root = ComplexBall::from_real(root.real().clone());
                    }
                }
                return Ok(boxes);
            }
            Ok(_) | Err(Error::NoCertificate) => {}
            Err(error) => return Err(error),
        }
        work = work.next_adaptive().ok_or(Error::NoCertificate)?;
    }
}

fn quadratic(
    constant: &BigRational,
    linear: &BigRational,
    work: BinaryPrecision,
    target: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    // Complete the square exactly before rounding, even for near-double roots.
    let center = -linear / BigInt::from(2);
    let square = &center * &center - constant;
    let delta = RealBall::from_rational(&square.abs(), work).sqrt()?;
    let offset = |value| RealBall::from_midpoint_radius(value, delta.radius().clone(), target);
    if square.is_negative() {
        let z = ComplexBall::new(
            RealBall::from_rational(&center, target),
            offset(delta.midpoint().clone())?,
        );
        Ok(vec![z.conjugate(), z])
    } else {
        Ok(vec![
            ComplexBall::from_real(offset(&center - delta.midpoint())?),
            ComplexBall::from_real(offset(&center + delta.midpoint())?),
        ])
    }
}

fn isolated(roots: &[ComplexBall], tolerance: &BigRational) -> Result<bool> {
    for (i, root) in roots.iter().enumerate() {
        check_cancelled()?;
        let (x, y) = root.midpoint();
        // Relative accuracy near zero also separates a deflated exact zero.
        let bound = tolerance * x.abs().max(y.abs()).min(BigRational::one());
        if root.contains_zero()
            || root.real().radius() > &bound
            || root.imaginary().radius() > &bound
            || roots[..i].iter().any(|other| other.overlaps(root))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn aberth(
    coefficients: &[BigRational],
    work: BinaryPrecision,
) -> std::result::Result<Vec<Point>, HighPrecisionError> {
    let rounded = coefficients
        .iter()
        .map(|q| Real::from_rational(q, work).map(Point::from_real))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut points = starting_points(coefficients, work)?;
    // The correction threshold must shrink with the *working* grid. Stopping
    // at target accuracy can leave a whole cluster unresolved on every retry.
    let grid = Real::from_rational(
        &BigRational::new(points.len().into(), BigInt::one() << work.bits()),
        work,
    )?;
    let mut best: Option<Real> = None;
    let mut stale = 0u32;
    loop {
        check_cancelled()?;
        let mut largest = Real::zero(work);
        for i in 0..points.len() {
            check_cancelled()?;
            let step = correction(&rounded, &points, i)?;
            points[i] = points[i].checked_sub(&step)?;
            for size in [step.real().abs(), step.imaginary().abs()] {
                if size.compare(&largest)?.is_gt() {
                    largest = size;
                }
            }
        }
        // On a plateau try the proof now; failure triggers precision doubling.
        if largest.compare(&grid)?.is_le() || stale > work.bits().ilog2() {
            return Ok(points);
        }
        if let Some(old) = &best
            && !largest.compare(old)?.is_lt()
        {
            stale += 1;
        } else {
            best = Some(largest);
            stale = 0;
        }
    }
}

fn starting_points(
    coefficients: &[BigRational],
    work: BinaryPrecision,
) -> std::result::Result<Vec<Point>, HighPrecisionError> {
    let n = coefficients.len() - 1;
    // A dyadic Fujiwara bound needs only coefficient bit lengths. Rotate the
    // initial polygon off both axes to break conjugate symmetry for real roots.
    let exponent = coefficients[..n]
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let bits = a.numer().bits().saturating_sub(a.denom().bits()) + 1;
            bits.div_ceil((n - i) as u64)
        })
        .max()
        .unwrap_or(0);
    let radius = Real::from_integer(&(BigInt::from(2) << exponent), work)?;
    let angle = Real::pi(work)?.checked_div(&Real::from_integer(&n.into(), work)?)?;
    let rotation = |theta: Real| Point::new(theta.cos()?, theta.sin()?);
    let turn = rotation(angle.checked_add(&angle)?)?;
    let mut point = Point::from_real(radius).checked_mul(&rotation(
        angle.checked_div(&Real::from_integer(&2.into(), work)?)?,
    )?)?;
    let mut points = Vec::with_capacity(n);
    for _ in 0..n {
        check_cancelled()?;
        points.push(point.clone());
        point = point.checked_mul(&turn)?;
    }
    Ok(points)
}

fn correction(
    coefficients: &[Point],
    points: &[Point],
    i: usize,
) -> std::result::Result<Point, HighPrecisionError> {
    let z = &points[i];
    let (value, derivative) = z.polynomial_value_derivative(coefficients)?;
    if value.is_zero() {
        return Ok(value);
    }
    let one = Point::one(z.precision());
    let mut repulsion = Point::zero(z.precision());
    for (j, other) in points.iter().enumerate() {
        check_cancelled()?;
        if j != i {
            repulsion = repulsion.checked_add(&one.checked_div(&z.checked_sub(other)?)?)?;
        }
    }
    value.checked_div(&derivative.checked_sub(&value.checked_mul(&repulsion)?)?)
}

fn arithmetic_error(error: HighPrecisionError) -> Error {
    match error {
        HighPrecisionError::Cancelled(reason) => Error::Cancelled(reason),
        HighPrecisionError::DivisionByZero => Error::NoCertificate,
        _ => Error::Limit("polynomial root arithmetic"),
    }
}

// For w_i = p(z_i)/prod_{j!=i}(z_i-z_j), diag(z) - w 1^T has characteristic
// polynomial p by interpolation. Its row disks fit inside |z-z_i| <= n |w_i|.
// Disjoint enclosing boxes therefore account for all n roots, one per box.
fn gershgorin(
    coefficients: &[BigRational],
    points: &[Point],
    target: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    let centers: Vec<_> = points
        .iter()
        .map(ComplexBall::from_high_precision)
        .collect();
    let work = centers[0].precision();
    let mut boxes = Vec::with_capacity(points.len());
    for (i, center) in centers.iter().enumerate() {
        check_cancelled()?;
        let mut value = ComplexBall::one(work);
        for coefficient in coefficients[..points.len()].iter().rev() {
            check_cancelled()?;
            let a = ComplexBall::from_real(RealBall::from_rational(coefficient, work));
            value = value.mul(center).add(&a);
        }
        let mut denominator = ComplexBall::one(work);
        for (j, other) in centers.iter().enumerate() {
            check_cancelled()?;
            if i != j {
                denominator = denominator.mul(&center.sub(other));
            }
        }
        let lower = denominator
            .real()
            .abs()
            .lower()
            .max(denominator.imaginary().abs().lower());
        if lower.is_zero() {
            return Err(Error::NoCertificate);
        }
        let upper = value.real().abs().upper() + value.imaginary().abs().upper();
        let radius = upper * BigInt::from(points.len()) / lower;
        let (x, y) = center.midpoint();
        let real = RealBall::from_midpoint_radius(x.clone(), radius.clone(), target)?;
        let imaginary = RealBall::from_midpoint_radius(y.clone(), radius, target)?;
        // Widen a box touching the real axis to be conjugation-invariant before
        // testing separation. Its unique root must then be real.
        let imaginary = if imaginary.contains_zero() {
            imaginary.hull(&imaginary.neg())
        } else {
            imaginary
        };
        boxes.push(ComplexBall::new(real, imaginary));
    }
    Ok(boxes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    fn integers(values: &[i32]) -> UniPolynomial {
        UniPolynomial::from_coefficients(
            values.iter().map(|&v| BigRational::from_integer(v.into())),
        )
    }

    #[test]
    fn certifies_clustered_real_roots_with_exact_multiplicity_removal() {
        let unit = BigRational::one();
        let gap = BigRational::new(BigInt::one(), BigInt::one() << 100u32);
        let neighbor = &unit + &gap;
        let factor = integers(&[-1, 1]);
        let p = factor
            .mul(&factor)
            .mul(&UniPolynomial::from_coefficients([
                -&neighbor,
                unit.clone(),
            ]))
            .mul(&integers(&[2, 1]))
            .mul(&integers(&[0, 0, 1]));
        for bits in [80, 160, 320] {
            let target = BinaryPrecision::new(bits).unwrap();
            let roots = certify_polynomial_roots(&p, target).unwrap();
            assert_eq!(roots.len(), 4);
            let expected = [
                BigRational::from_integer((-2).into()),
                BigRational::zero(),
                unit.clone(),
                neighbor.clone(),
            ];
            for (root, value) in roots.iter().zip(&expected) {
                assert!(root.is_real() && root.real().contains(value));
                assert_eq!(root.precision(), target);
                assert!(
                    root.real().radius() <= &BigRational::new(BigInt::one(), BigInt::one() << bits)
                );
            }
            assert!(roots.windows(2).all(|pair| pair[0].disjoint(&pair[1])));
        }
    }

    #[test]
    fn certifies_complex_constellations_at_multiple_degrees() {
        let target = BinaryPrecision::new(128).unwrap();
        for n in [5, 12, 24] {
            let p = UniPolynomial::monomial(n, BigRational::one()).sub(&integers(&[2]));
            let roots = certify_polynomial_roots(&p, target).unwrap();
            assert_eq!(roots.len(), n);
            assert_eq!(
                roots.iter().filter(|z| z.is_real()).count(),
                if n % 2 == 0 { 2 } else { 1 }
            );
            for (i, root) in roots.iter().enumerate() {
                assert!(roots[..i].iter().all(|other| other.disjoint(root)));
                assert!(
                    root.pow_u32(n as u32)
                        .contains(&BigRational::from_integer(2.into()), &BigRational::zero())
                );
                assert!(roots.iter().any(|other| other.overlaps(&root.conjugate())));
            }
        }
    }

    #[test]
    fn rejects_zero_polynomials_and_cancellation_without_partial_answers() {
        let target = BinaryPrecision::new(100).unwrap();
        assert!(
            certify_polynomial_roots(&integers(&[3]), target)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            certify_polynomial_roots(&UniPolynomial::zero(), target),
            Err(Error::Domain(_))
        ));
        let token = CancellationToken::new();
        token.cancel();
        let attempt = with_cancellation(&token, || {
            certify_polynomial_roots(&integers(&[-1, 0, 0, 1]), target)
        });
        assert!(matches!(attempt, Err(Error::Cancelled(_))));
    }
}
