//! Root selection and interval Newton refinement of a single algebraic embedding.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::check_cancelled;

use super::{ExtensionError, IntUniPoly, UniPolynomial};
use crate::ball::{ComplexBall, Error, RealBall, certify_polynomial_roots};
use crate::extension::{complex_root::contains_root, rational::factor_rational};
use crate::factorization::FactorizationLimits;
use crate::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};

type Isolated = (IntUniPoly, ComplexBall);

pub(super) fn rational(value: BigRational) -> Isolated {
    let (num, den) = value.into_raw();
    let value = BigRational::new(num, den);
    let root = ComplexBall::from_real(RealBall::from_rational(&value, initial_precision()));
    let (num, den) = value.into_raw();
    (IntUniPoly::from_coefficients([-num, den]), root)
}

pub(super) fn initial_precision() -> BinaryPrecision {
    BinaryPrecision::new(64).expect("64-bit precision is supported")
}

pub(super) fn increase(p: BinaryPrecision) -> Result<BinaryPrecision, ExtensionError> {
    p.next_adaptive().ok_or(ExtensionError::ResourceLimit)
}

pub(super) fn ball_error(error: Error) -> ExtensionError {
    match error {
        Error::Cancelled(e) => ExtensionError::Cancelled(e),
        Error::Limit(_) => ExtensionError::ResourceLimit,
        _ => ExtensionError::CertificationFailed,
    }
}

pub(super) fn roots(polynomial: &UniPolynomial) -> Result<Vec<Isolated>, ExtensionError> {
    check_cancelled()?;
    if polynomial.is_zero() {
        return Err(ExtensionError::ZeroPolynomial);
    }
    let mut roots = Vec::new();
    for (f, _) in factor_rational(polynomial, FactorizationLimits::unbounded())? {
        if f.degree() == Some(1) {
            roots.push(rational(-f.coefficient(0) / f.coefficient(1)));
            continue;
        }
        let mut p = initial_precision();
        loop {
            let boxes = certify_polynomial_roots(&f, p).map_err(ball_error)?;
            // Disjoint boxes suffice for isolation, but exact equality also
            // needs injectivity on each enlarged square.
            let certified = boxes
                .into_iter()
                .map(|z| certify(&f, z))
                .collect::<Result<Option<Vec<_>>, _>>()?;
            if let Some(orbit) = certified {
                roots.extend(orbit);
                break;
            }
            p = increase(p)?;
        }
    }
    Ok(roots)
}

pub(super) fn select(
    polynomial: &UniPolynomial,
    isolator: &ComplexBall,
) -> Result<Isolated, ExtensionError> {
    check_cancelled()?;
    if polynomial.degree() <= Some(0) {
        return Err(ExtensionError::InvalidMinimalPolynomial);
    }
    let factors = factor_rational(polynomial, FactorizationLimits::unbounded())?;
    let mut p = initial_precision();
    loop {
        let mut selected = None;
        for (f, _) in &factors {
            if !evaluate(f, isolator)?.contains_zero() {
                continue;
            }
            for root in certify_polynomial_roots(f, p).map_err(ball_error)? {
                let Some(common) = root.intersect(isolator) else {
                    continue;
                };
                // A mere overlap does not certify membership. Winding on the
                // intersection also decides equality on closed sides and corners.
                if !isolator.encloses(&root) && !contains_root(f, &common)? {
                    continue;
                }
                if selected.replace((f, at_precision(&common, p)?)).is_some() {
                    return Err(ExtensionError::AmbiguousEmbedding);
                }
            }
        }
        let (f, z) = selected.ok_or(ExtensionError::AmbiguousEmbedding)?;
        if let Some(value) = certify(f, z)? {
            return Ok(value);
        }
        p = increase(p)?;
    }
}

// Unlike an external rectangle, `image` is known algebraically to contain a
// zero of the resultant. It suffices to exclude every other factor and prove
// local injectivity of the survivor, without solving for all its conjugates.
pub(super) fn recover(
    polynomial: &UniPolynomial,
    irreducible: bool,
    image: impl Fn(BinaryPrecision) -> Result<ComplexBall, ExtensionError>,
) -> Result<Isolated, ExtensionError> {
    recover_with_limits(
        polynomial,
        irreducible,
        FactorizationLimits::unbounded(),
        image,
    )
}

pub(super) fn recover_with_limits(
    polynomial: &UniPolynomial,
    irreducible: bool,
    limits: FactorizationLimits,
    image: impl Fn(BinaryPrecision) -> Result<ComplexBall, ExtensionError>,
) -> Result<Isolated, ExtensionError> {
    if irreducible && polynomial.degree() == Some(1) {
        return Ok(rational(
            -polynomial.coefficient(0) / polynomial.coefficient(1),
        ));
    }
    let mut factors = if irreducible {
        vec![(polynomial.clone(), 1)]
    } else {
        factor_rational(polynomial, limits)?
    };
    let mut p = initial_precision();
    loop {
        check_cancelled()?;
        let z = image(p)?;
        let mut i = 0;
        while i < factors.len() {
            if evaluate(&factors[i].0, &z)?.contains_zero() {
                i += 1;
            } else {
                factors.swap_remove(i);
            }
        }
        if factors.is_empty() {
            return Err(ExtensionError::CertificationFailed);
        }
        if let [(f, _)] = factors.as_slice()
            && let Some(value) = certify(f, z)?
        {
            return Ok(value);
        }
        p = increase(p)?;
    }
}

fn certify(f: &UniPolynomial, z: ComplexBall) -> Result<Option<Isolated>, ExtensionError> {
    if f.degree() == Some(1) {
        return Ok(Some(rational(-f.coefficient(0) / f.coefficient(1))));
    }
    if z.contains_zero() {
        return Ok(None);
    }
    // A divided difference is the average of f' along a segment. A convex
    // derivative enclosure missing zero proves injectivity on this square.
    let radius = max_radius(&z) * BigInt::from(3);
    let (x, y) = z.midpoint();
    let square = ComplexBall::new(
        RealBall::from_midpoint_radius(x.clone(), radius.clone(), z.precision())
            .map_err(ball_error)?,
        RealBall::from_midpoint_radius(y.clone(), radius, z.precision()).map_err(ball_error)?,
    );
    if evaluate(&f.derivative(), &square)?.contains_zero() {
        return Ok(None);
    }
    // If the rectangle touches the real axis, the enlarged square contains
    // the conjugate too. Uniqueness forces the imaginary part to vanish.
    let root = if z.imaginary().contains_zero() {
        ComplexBall::from_real(z.real().clone())
    } else {
        z
    };
    let mut minpoly = IntUniPoly::try_from_uni_polynomial(f)?;
    if minpoly.leading_coeff().is_some_and(Signed::is_negative) {
        minpoly = minpoly.negate();
    }
    Ok(Some((minpoly, root)))
}

pub(super) fn refine(
    poly: &IntUniPoly,
    root: &ComplexBall,
    target: BinaryPrecision,
) -> Result<ComplexBall, ExtensionError> {
    check_cancelled()?;
    let tolerance = BigRational::new(BigInt::one(), BigInt::one() << target.bits());
    if max_radius(root) <= &tolerance {
        return at_precision(root, target);
    }
    let f = poly.to_uni_polynomial();
    let derivative = f.derivative();
    let bits = target
        .bits()
        .saturating_add(32)
        .min(MAX_BINARY_PRECISION_BITS);
    let mut work = BinaryPrecision::new(bits).map_err(|_| ExtensionError::ResourceLimit)?;
    let mut z = at_precision(root, work)?;
    loop {
        check_cancelled()?;
        let d = evaluate(&derivative, &z)?;
        if !d.contains_zero() {
            let (x, y) = z.midpoint();
            let center = ComplexBall::from_rationals(x, y, work);
            let step = evaluate(&f, &center)?.div(&d).map_err(ball_error)?;
            let next = z
                .intersect(&center.sub(&step))
                .ok_or(ExtensionError::CertificationFailed)?;
            if max_radius(&next) <= &tolerance {
                return at_precision(&next, target);
            }
            let contracting = max_radius(&next) * BigInt::from(2) <= *max_radius(&z);
            z = next;
            if contracting {
                continue;
            }
        }
        work = increase(work)?;
        z = at_precision(&z, work)?;
    }
}

fn max_radius(z: &ComplexBall) -> &BigRational {
    z.real().radius().max(z.imaginary().radius())
}

fn at_precision(z: &ComplexBall, p: BinaryPrecision) -> Result<ComplexBall, ExtensionError> {
    let retag = |r: &RealBall| {
        RealBall::from_midpoint_radius(r.midpoint().clone(), r.radius().clone(), p)
            .map_err(ball_error)
    };
    Ok(ComplexBall::new(retag(z.real())?, retag(z.imaginary())?))
}

pub(super) fn evaluate(f: &UniPolynomial, z: &ComplexBall) -> Result<ComplexBall, ExtensionError> {
    let mut value = ComplexBall::zero(z.precision());
    for c in f.coefficients().iter().rev() {
        check_cancelled()?;
        value = value
            .mul(z)
            .add(&ComplexBall::from_real(RealBall::from_rational(
                c,
                z.precision(),
            )));
    }
    Ok(value)
}
