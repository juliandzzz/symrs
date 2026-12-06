//! Projective maps on the Riemann sphere and Schwarz–Christoffel derivatives.

use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::GaussianRational;
use thiserror::Error;

use crate::math::primitives::complex_branch::{principal_power, principal_sqrt};
use crate::{ExactConstant, Expr, Symbol};

/// A finite coordinate or the unique point at infinity.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RiemannPoint<T = GaussianRational> {
    Finite(T),
    Infinity,
}

/// A fractional linear map `(az+b)/(cz+d)` over Q(i).
/// Equality is projective: multiplying all four entries by a nonzero scalar
/// does not change the map.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mobius([GaussianRational; 4]);

/// The exact fixed points, with finite algebraic points represented symbolically.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FixedPoints {
    All,
    One(RiemannPoint<Expr>),
    Two([RiemannPoint<Expr>; 2]),
}

/// The classification in which loxodromic excludes the hyperbolic case.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MobiusKind {
    Identity,
    Parabolic,
    Elliptic,
    Hyperbolic,
    Loxodromic,
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ConformalError {
    #[error("a Möbius matrix must have nonzero determinant")]
    SingularMatrix,
    #[error("each Möbius interpolation triple must contain distinct points")]
    RepeatedInterpolationPoint,
    #[error("the homogeneous numerator and denominator of the cross-ratio both vanish")]
    IndeterminateCrossRatio,
    #[error("a Schwarz–Christoffel polygon requires at least three prevertices")]
    TooFewPrevertices,
    #[error("Schwarz–Christoffel prevertices must be distinct")]
    RepeatedPrevertex,
    #[error("a prevertex or angle has a zero rational denominator")]
    InvalidRational,
    #[error("each interior angle in units of π must be strictly between zero and two")]
    InvalidInteriorAngle,
    #[error("interior angles in units of π must sum to the vertex count minus two")]
    InvalidAngleSum,
}

impl Mobius {
    pub fn new(
        a: GaussianRational,
        b: GaussianRational,
        c: GaussianRational,
        d: GaussianRational,
    ) -> Result<Self, ConformalError> {
        let matrix = [a, b, c, d];
        if determinant(&matrix).is_zero() {
            return Err(ConformalError::SingularMatrix);
        }
        Ok(Self::normalize(matrix))
    }

    /// Constructs the unique map taking `source[i]` to `target[i]`.
    pub fn from_three_points(
        source: [&RiemannPoint; 3],
        target: [&RiemannPoint; 3],
    ) -> Result<Self, ConformalError> {
        let source = Self::canonical_frame(source)?;
        let target = Self::canonical_frame(target)?;
        Ok(target.inverse().compose(&source))
    }

    /// Returns `[a, b, c, d]`, scaled so the first nonzero entry is one.
    #[must_use]
    pub const fn coefficients(&self) -> &[GaussianRational; 4] {
        &self.0
    }

    #[must_use]
    pub fn apply(&self, point: &RiemannPoint) -> RiemannPoint {
        let [a, b, c, d] = &self.0;
        let [x, y] = homogeneous(point);
        affine(
            a.clone() * x.clone() + b.clone() * y.clone(),
            c.clone() * x + d.clone() * y,
        )
    }

    /// Returns `self ∘ inner`, with `inner` applied first.
    #[must_use]
    pub fn compose(&self, inner: &Self) -> Self {
        let [a, b, c, d] = &self.0;
        let [e, f, g, h] = &inner.0;
        Self::normalize([
            a.clone() * e.clone() + b.clone() * g.clone(),
            a.clone() * f.clone() + b.clone() * h.clone(),
            c.clone() * e.clone() + d.clone() * g.clone(),
            c.clone() * f.clone() + d.clone() * h.clone(),
        ])
    }

    #[must_use]
    pub fn inverse(&self) -> Self {
        let [a, b, c, d] = &self.0;
        Self::normalize([d.clone(), -b.clone(), -c.clone(), a.clone()])
    }

    #[must_use]
    pub fn fixed_points(&self) -> FixedPoints {
        let [a, b, c, d] = &self.0;
        let delta = a.clone() - d.clone();
        if c.is_zero() {
            return if !delta.is_zero() {
                FixedPoints::Two([
                    RiemannPoint::Finite(gaussian_expr(quotient(&-b.clone(), &delta))),
                    RiemannPoint::Infinity,
                ])
            } else if b.is_zero() {
                FixedPoints::All
            } else {
                FixedPoints::One(RiemannPoint::Infinity)
            };
        }
        let two_c = GaussianRational::from_integer(2) * c.clone();
        let center = gaussian_expr(quotient(&delta, &two_c));
        let discriminant =
            delta.clone() * delta + GaussianRational::from_integer(4) * b.clone() * c.clone();
        if discriminant.is_zero() {
            return FixedPoints::One(RiemannPoint::Finite(center));
        }
        let radicand = gaussian_expr(quotient(&discriminant, &(two_c.clone() * two_c)));
        let root = principal_sqrt(radicand).expect("square root of an exact Gaussian rational");
        FixedPoints::Two([
            RiemannPoint::Finite(Expr::add([center.clone(), root.clone()])),
            RiemannPoint::Finite(Expr::add([center, Expr::mul([Expr::integer(-1), root])])),
        ])
    }

    #[must_use]
    pub fn classify(&self) -> MobiusKind {
        let [a, b, c, d] = &self.0;
        if a == d && b.is_zero() && c.is_zero() {
            return MobiusKind::Identity;
        }
        let trace = a.clone() + d.clone();
        let invariant = quotient(&(trace.clone() * trace), &determinant(&self.0));
        match invariant.as_rational() {
            Some(value) if !value.is_negative() => {
                let four = BigRational::from_integer(4.into());
                match value.cmp(&four) {
                    std::cmp::Ordering::Less => MobiusKind::Elliptic,
                    std::cmp::Ordering::Equal => MobiusKind::Parabolic,
                    std::cmp::Ordering::Greater => MobiusKind::Hyperbolic,
                }
            }
            _ => MobiusKind::Loxodromic,
        }
    }

    fn normalize(mut matrix: [GaussianRational; 4]) -> Self {
        let pivot = matrix
            .iter()
            .find(|value| !value.is_zero())
            .expect("nonsingular matrix");
        if pivot != &GaussianRational::one() {
            let pivot = pivot.clone();
            for value in &mut matrix {
                *value = quotient(value, &pivot);
            }
        }
        Self(matrix)
    }

    fn canonical_frame([zero, one, pole]: [&RiemannPoint; 3]) -> Result<Self, ConformalError> {
        if zero == one || zero == pole || one == pole {
            return Err(ConformalError::RepeatedInterpolationPoint);
        }
        let [zero, one, pole] = [homogeneous(zero), homogeneous(one), homogeneous(pole)];
        let top_scale = bracket(&one, &pole);
        let bottom_scale = bracket(&one, &zero);
        let [zx, zy] = zero;
        let [px, py] = pole;
        Ok(Self::normalize([
            zy * top_scale.clone(),
            -zx * top_scale,
            py * bottom_scale.clone(),
            -px * bottom_scale,
        ]))
    }
}

/// Returns `(a-c)(b-d)/((a-d)(b-c))` using projective differences at infinity.
/// Coincident points are allowed unless both products vanish.
pub fn cross_ratio(
    a: &RiemannPoint,
    b: &RiemannPoint,
    c: &RiemannPoint,
    d: &RiemannPoint,
) -> Result<RiemannPoint, ConformalError> {
    let [a, b, c, d] = [
        homogeneous(a),
        homogeneous(b),
        homogeneous(c),
        homogeneous(d),
    ];
    let numerator = bracket(&a, &c) * bracket(&b, &d);
    let denominator = bracket(&a, &d) * bracket(&b, &c);
    if numerator.is_zero() && denominator.is_zero() {
        return Err(ConformalError::IndeterminateCrossRatio);
    }
    Ok(affine(numerator, denominator))
}

/// Constructs the Schwarz–Christoffel derivative with unit scale on the open
/// upper half-plane. Each pair is a real prevertex (or infinity) and its
/// interior angle in units of π. An infinite prevertex has no explicit factor.
/// This does not solve for the prevertices of a prescribed polygon.
pub fn schwarz_christoffel_integrand(
    variable: &Symbol,
    prevertices: &[(RiemannPoint<BigRational>, BigRational)],
) -> Result<Expr, ConformalError> {
    if prevertices.len() < 3 {
        return Err(ConformalError::TooFewPrevertices);
    }
    let mut seen = HashSet::with_capacity(prevertices.len());
    let mut angle_sum = BigRational::zero();
    let one = BigRational::one();
    let two = &one + &one;
    let z = Expr::from(variable);
    let mut factors = Vec::new();
    for (point, angle) in prevertices {
        let angle = normalize_rational(angle)?;
        if !angle.is_positive() || angle >= two {
            return Err(ConformalError::InvalidInteriorAngle);
        }
        angle_sum += &angle;
        let point = match point {
            RiemannPoint::Finite(value) => Some(normalize_rational(value)?),
            RiemannPoint::Infinity => None,
        };
        if !seen.insert(point.clone()) {
            return Err(ConformalError::RepeatedPrevertex);
        }
        if let Some(value) = point
            && angle != one
        {
            let base = Expr::add([z.clone(), Expr::from_normalized_rational(-value)]);
            let exponent = Expr::from_normalized_rational(angle - &one);
            factors
                .push(principal_power(base, exponent).expect("symbolic base and valid exponent"));
        }
    }
    if angle_sum != BigRational::from_integer((prevertices.len() - 2).into()) {
        return Err(ConformalError::InvalidAngleSum);
    }
    Ok(Expr::mul(factors))
}

fn determinant([a, b, c, d]: &[GaussianRational; 4]) -> GaussianRational {
    a.clone() * d.clone() - b.clone() * c.clone()
}

fn homogeneous(point: &RiemannPoint) -> [GaussianRational; 2] {
    match point {
        RiemannPoint::Finite(value) => [value.clone(), GaussianRational::one()],
        RiemannPoint::Infinity => [GaussianRational::one(), GaussianRational::zero()],
    }
}

fn affine(numerator: GaussianRational, denominator: GaussianRational) -> RiemannPoint {
    if denominator.is_zero() {
        RiemannPoint::Infinity
    } else {
        RiemannPoint::Finite(quotient(&numerator, &denominator))
    }
}

fn bracket([x, y]: &[GaussianRational; 2], [u, v]: &[GaussianRational; 2]) -> GaussianRational {
    x.clone() * v.clone() - y.clone() * u.clone()
}

fn quotient(value: &GaussianRational, nonzero: &GaussianRational) -> GaussianRational {
    value
        .try_div(nonzero)
        .expect("nonzero projective denominator")
}

fn gaussian_expr(value: GaussianRational) -> Expr {
    Expr::add([
        Expr::from_normalized_rational(value.real_part().clone()),
        Expr::mul([
            Expr::from_normalized_rational(value.imaginary_part().clone()),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
        ]),
    ])
}

fn normalize_rational(value: &BigRational) -> Result<BigRational, ConformalError> {
    if value.denom().is_zero() {
        return Err(ConformalError::InvalidRational);
    }
    Ok(value.reduced())
}
