//! Simple polygons and exact bounded enclosures of oriented half-planes.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;
use symrs_algebra::rational::univariate_prs::{
    IntUniPoly, cauchy_index, count_real_roots_in_interval,
};
use symrs_algebra::{GaussianRational, UniPolynomial};
use thiserror::Error;

/// An open region bounded by a simple polygon or an oriented line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Contour(Boundary);

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ContourError {
    #[error("a polygon contour requires at least three vertices")]
    TooFewVertices,
    #[error("the polygon contour must be simple with distinct vertices and nonzero area")]
    NonSimplePolygon,
    #[error("the lower-left corner must lie strictly below and left of the upper-right corner")]
    InvalidRectangle,
    #[error("the direction of a half-plane boundary must be nonzero")]
    ZeroDirection,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Boundary {
    Polygon(Vec<GaussianRational>),
    HalfPlane(Box<HalfPlane>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HalfPlane {
    origin: GaussianRational,
    direction: GaussianRational,
}

impl Contour {
    /// Constructs a simple polygon closed implicitly at its first vertex.
    /// Either input orientation is accepted; queries use positive orientation.
    pub fn polygon(mut vertices: Vec<GaussianRational>) -> Result<Self, ContourError> {
        if vertices.len() < 3 {
            return Err(ContourError::TooFewVertices);
        }
        if !is_simple(&vertices) {
            return Err(ContourError::NonSimplePolygon);
        }
        let twice_area: BigRational = edges(&vertices)
            .map(|(a, b)| a.real_part() * b.imaginary_part() - a.imaginary_part() * b.real_part())
            .sum();
        match twice_area.cmp(&BigRational::zero()) {
            Ordering::Less => vertices[1..].reverse(),
            Ordering::Equal => return Err(ContourError::NonSimplePolygon),
            Ordering::Greater => {}
        }
        Ok(Self(Boundary::Polygon(vertices)))
    }

    /// Constructs an axis-aligned box from its opposite corners.
    pub fn rectangle(
        lower_left: GaussianRational,
        upper_right: GaussianRational,
    ) -> Result<Self, ContourError> {
        if lower_left.real_part() >= upper_right.real_part()
            || lower_left.imaginary_part() >= upper_right.imaginary_part()
        {
            return Err(ContourError::InvalidRectangle);
        }
        let lower_right = gaussian(
            upper_right.real_part().clone(),
            lower_left.imaginary_part().clone(),
        );
        let upper_left = gaussian(
            lower_left.real_part().clone(),
            upper_right.imaginary_part().clone(),
        );
        Ok(Self(Boundary::Polygon(vec![
            lower_left,
            lower_right,
            upper_right,
            upper_left,
        ])))
    }

    /// Constructs the half-plane to the left of the oriented line
    /// `origin + t*direction` for real `t`. Direction `1` selects the upper side.
    pub fn left_half_plane(
        origin: GaussianRational,
        direction: GaussianRational,
    ) -> Result<Self, ContourError> {
        if direction.is_zero() {
            return Err(ContourError::ZeroDirection);
        }
        Ok(Self(Boundary::HalfPlane(Box::new(HalfPlane {
            origin,
            direction,
        }))))
    }

    fn half_plane_line(&self) -> Option<(&GaussianRational, &GaussianRational)> {
        match &self.0 {
            Boundary::Polygon(_) => None,
            Boundary::HalfPlane(plane) => Some((&plane.origin, &plane.direction)),
        }
    }

    fn enclosure(&self, polynomials: &[&[GaussianRational]]) -> Cow<'_, [GaussianRational]> {
        match &self.0 {
            Boundary::Polygon(vertices) => Cow::Borrowed(vertices),
            Boundary::HalfPlane(plane) => {
                let HalfPlane { origin, direction } = plane.as_ref();
                let bound = polynomials
                    .iter()
                    .map(|p| root_bound(p))
                    .max()
                    .expect("at least one polynomial");
                let inverse = GaussianRational::one()
                    .try_div(direction)
                    .expect("nonzero direction");
                let radius = bound * norm_one(&inverse) + norm_one(&(origin.clone() * inverse));
                // In the coordinate w = (z - origin)/direction, every root has |w| < radius.
                let horizontal = direction.clone() * gaussian(radius, BigRational::zero());
                let vertical = GaussianRational::imaginary_unit() * horizontal.clone();
                let left = origin.clone() - horizontal.clone();
                let right = origin.clone() + horizontal;
                let top_right = right.clone() + vertical.clone();
                let top_left = left.clone() + vertical;
                Cow::Owned(vec![left, right, top_right, top_left])
            }
        }
    }

    /// Counts interior zeros with multiplicity. Coefficients are dense, in
    /// increasing degree order. Boundary errors give the zero-based index of
    /// the positively oriented edge (the half-plane boundary line is edge 0).
    pub fn zero_count(&self, polynomial: &[GaussianRational]) -> Result<usize, WindingError> {
        let polynomial = nonzero_coefficients(polynomial).ok_or(WindingError::ZeroPolynomial)?;
        let vertices = self.enclosure(&[polynomial]);
        let images = edges(&vertices)
            .map(|(start, end)| edge_image(polynomial, start, end))
            .collect::<Result<_, _>>()?;
        Ok(polynomial_count(winding_number(images)?))
    }

    /// Returns interior zeros minus poles of `numerator/denominator`, with
    /// multiplicity. Shared boundary factors are canceled before testing for
    /// actual boundary zeros or poles. Coefficients are in increasing degree order.
    pub fn argument_principle(
        &self,
        numerator: &[GaussianRational],
        denominator: &[GaussianRational],
    ) -> Result<isize, WindingError> {
        let denominator = nonzero_coefficients(denominator).ok_or(WindingError::ZeroDenominator)?;
        let numerator = nonzero_coefficients(numerator).ok_or(WindingError::ZeroPolynomial)?;
        let vertices = self.enclosure(&[numerator, denominator]);
        let images = edges(&vertices)
            .enumerate()
            .map(|(edge, (start, end))| {
                let numerator = edge_image(numerator, start, end)?;
                let denominator = edge_image(denominator, start, end)?;
                reduced_quotient_image(&numerator, &denominator, edge)
            })
            .collect::<Result<_, _>>()?;
        let winding = winding_number(images)?;
        Ok(
            isize::try_from(winding)
                .expect("absolute winding is bounded by the polynomial degrees"),
        )
    }

    /// Certifies and returns the common interior zero count of `base` and
    /// `base + perturbation` when `|perturbation| < |base|` on the boundary.
    /// Coefficients are in increasing degree order. On a half-plane the
    /// homotopy must also retain degree at infinity.
    pub fn rouche_count(
        &self,
        base: &[GaussianRational],
        perturbation: &[GaussianRational],
    ) -> Result<usize, WindingError> {
        let base = nonzero_coefficients(base).ok_or(WindingError::ZeroPolynomial)?;
        let perturbation = nonzero_coefficients(perturbation).unwrap_or_default();
        let images = if let Some((origin, direction)) = self.half_plane_line() {
            let end = origin.clone() + direction.clone();
            let reference = edge_image(base, origin, &end)?;
            let delta = edge_image(perturbation, origin, &end)?;
            if !strict_dominance(&reference, &delta, Interval::RealLine)? {
                return Err(WindingError::NoStrictDominance { edge: 0 });
            }
            // Dominance all along the line bounds the leading-coefficient ratio by one.
            // Hence degree can drop only at the final polynomial, by exact cancellation.
            if perturbation.len() == base.len()
                && (base[base.len() - 1].clone() + perturbation[base.len() - 1].clone()).is_zero()
            {
                return Err(WindingError::DegreeDropAtInfinity);
            }
            let vertices = self.enclosure(&[base]);
            edges(&vertices)
                .map(|(start, end)| edge_image(base, start, end))
                .collect::<Result<_, _>>()?
        } else {
            let vertices = self.enclosure(&[base]);
            edges(&vertices)
                .enumerate()
                .map(|(edge, (start, end))| {
                    let reference = edge_image(base, start, end)?;
                    let delta = edge_image(perturbation, start, end)?;
                    if !strict_dominance(&reference, &delta, Interval::Unit)? {
                        return Err(WindingError::NoStrictDominance { edge });
                    }
                    Ok(reference)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(polynomial_count(winding_number(images)?))
    }
}

fn edges(
    vertices: &[GaussianRational],
) -> impl Iterator<Item = (&GaussianRational, &GaussianRational)> {
    vertices.iter().zip(vertices.iter().cycle().skip(1))
}

fn is_simple(vertices: &[GaussianRational]) -> bool {
    if vertices.iter().collect::<HashSet<_>>().len() != vertices.len() {
        return false;
    }
    let count = vertices.len();
    for (i, (a, b)) in edges(vertices).enumerate() {
        let next = &vertices[(i + 2) % count];
        if side(a, b, next).is_eq() && (within_bounds(a, b, next) || within_bounds(b, next, a)) {
            return false;
        }
        for (j, (c, d)) in edges(vertices).enumerate().skip(i + 2) {
            if !(i == 0 && j == count - 1) && intersects(a, b, c, d) {
                return false;
            }
        }
    }
    true
}

fn intersects(
    a: &GaussianRational,
    b: &GaussianRational,
    c: &GaussianRational,
    d: &GaussianRational,
) -> bool {
    let [c_side, d_side] = [side(a, b, c), side(a, b, d)];
    let [a_side, b_side] = [side(c, d, a), side(c, d, b)];
    let opposite = |left: Ordering, right: Ordering| !left.is_eq() && right == left.reverse();
    (opposite(c_side, d_side) && opposite(a_side, b_side))
        || (c_side.is_eq() && within_bounds(a, b, c))
        || (d_side.is_eq() && within_bounds(a, b, d))
        || (a_side.is_eq() && within_bounds(c, d, a))
        || (b_side.is_eq() && within_bounds(c, d, b))
}

fn side(a: &GaussianRational, b: &GaussianRational, p: &GaussianRational) -> Ordering {
    let dx = b.real_part() - a.real_part();
    let dy = b.imaginary_part() - a.imaginary_part();
    (dx * (p.imaginary_part() - a.imaginary_part())).cmp(&(dy * (p.real_part() - a.real_part())))
}

fn within_bounds(a: &GaussianRational, b: &GaussianRational, p: &GaussianRational) -> bool {
    let between = |left: &BigRational, right: &BigRational, value: &BigRational| {
        left.min(right) <= value && value <= left.max(right)
    };
    between(a.real_part(), b.real_part(), p.real_part())
        && between(a.imaginary_part(), b.imaginary_part(), p.imaginary_part())
}

fn root_bound(coefficients: &[GaussianRational]) -> BigRational {
    let (leading, lower) = coefficients.split_last().expect("nonzero polynomial");
    let ratio_bound = lower.iter().map(norm_one).max().unwrap_or_default()
        * norm_one(
            &GaussianRational::one()
                .try_div(leading)
                .expect("nonzero leading coefficient"),
        );
    BigRational::one() + ratio_bound
}

fn norm_one(value: &GaussianRational) -> BigRational {
    value.real_part().abs() + value.imaginary_part().abs()
}

fn gaussian(real: BigRational, imaginary: BigRational) -> GaussianRational {
    GaussianRational::new(real, imaginary).expect("normalized rational coordinates")
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum WindingError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("the identically zero polynomial does not have a finite zero count")]
    ZeroPolynomial,
    #[error("the denominator polynomial is identically zero")]
    ZeroDenominator,
    #[error("a zero lies on contour edge {edge}")]
    BoundaryZero { edge: usize },
    #[error("a pole lies on contour edge {edge}")]
    BoundaryPole { edge: usize },
    #[error("strict Rouché dominance fails on boundary edge {edge}")]
    NoStrictDominance { edge: usize },
    #[error("the Rouché homotopy drops degree at infinity")]
    DegreeDropAtInfinity,
}

fn polynomial_count(winding: i128) -> usize {
    usize::try_from(winding).expect("polynomial winding is a nonnegative root count")
}

fn nonzero_coefficients(coefficients: &[GaussianRational]) -> Option<&[GaussianRational]> {
    coefficients
        .iter()
        .rposition(|c| !c.is_zero())
        .map(|degree| &coefficients[..=degree])
}

fn winding_number(images: Vec<EdgeImage>) -> Result<i128, WindingError> {
    // The determinant-one shear (x,y) -> (x,y+s*x) keeps index poles away
    // from vertices. Each nonzero vertex rules out at most one slope.
    let forbidden = images
        .iter()
        .filter_map(|image| {
            let re = image.real.coefficient(0);
            (!re.is_zero()).then(|| -image.imaginary.coefficient(0) / re)
        })
        .collect::<HashSet<_>>();
    let slope = (0..=forbidden.len())
        .map(|s| BigRational::from_integer(s.into()))
        .find(|s| !forbidden.contains(s))
        .expect("one candidate more than the excluded slopes");
    let zero = BigRational::zero();
    let one = BigRational::one();
    let mut twice_winding = 0_i128;
    for (edge, image) in images.into_iter().enumerate() {
        let sheared = image.imaginary + image.real.scale(&slope);
        let denominator = IntUniPoly::try_from_uni_polynomial(&sheared)?;
        let numerator = IntUniPoly::try_from_uni_polynomial(&image.real)?;
        let index = cauchy_index(&denominator, &numerator, Some(&zero), Some(&one))?
            .ok_or(WindingError::BoundaryZero { edge })?;
        twice_winding += i128::from(index);
    }
    assert_eq!(
        twice_winding % 2,
        0,
        "each complete winding gives two index crossings"
    );
    Ok(twice_winding / 2)
}

fn reduced_quotient_image(
    numerator: &EdgeImage,
    denominator: &EdgeImage,
    edge: usize,
) -> Result<EdgeImage, WindingError> {
    // Express P/Q as (P*conj(Q))/|Q|² along the real edge parameter.
    // Cancel common real factors before checking for nonremovable poles.
    let real = &numerator.real * &denominator.real + &numerator.imaginary * &denominator.imaginary;
    let imaginary =
        &numerator.imaginary * &denominator.real - &numerator.real * &denominator.imaginary;
    let norm = denominator.norm_squared();
    let zeros = real.gcd(&imaginary);
    let common = zeros.gcd(&norm);
    if Interval::Unit.has_root(exact_quotient(&norm, &common))? {
        return Err(WindingError::BoundaryPole { edge });
    }
    // Report the first bad edge even if a later edge has a pole.
    if Interval::Unit.has_root(exact_quotient(&zeros, &common))? {
        return Err(WindingError::BoundaryZero { edge });
    }
    // The remaining denominator is nonzero and real, so it leaves the
    // ratio of the two sheared coordinates (and its Cauchy index) unchanged.
    Ok(EdgeImage {
        real: exact_quotient(&real, &common),
        imaginary: exact_quotient(&imaginary, &common),
    })
}

fn exact_quotient(dividend: &UniPolynomial, divisor: &UniPolynomial) -> UniPolynomial {
    dividend
        .exact_quotient(divisor)
        .expect("exact division by a common factor")
}

fn strict_dominance(
    base: &EdgeImage,
    perturbation: &EdgeImage,
    interval: Interval,
) -> Result<bool, symrs_core::Cancelled> {
    let difference = base.norm_squared() - perturbation.norm_squared();
    Ok(difference.coefficient(0).is_positive() && !interval.has_root(difference)?)
}

fn edge_image(
    coefficients: &[GaussianRational],
    start: &GaussianRational,
    end: &GaussianRational,
) -> Result<EdgeImage, symrs_core::Cancelled> {
    let x = UniPolynomial::from_coefficients([
        start.real_part().clone(),
        end.real_part() - start.real_part(),
    ]);
    let y = UniPolynomial::from_coefficients([
        start.imaginary_part().clone(),
        end.imaginary_part() - start.imaginary_part(),
    ]);
    let mut real = UniPolynomial::zero();
    let mut imaginary = UniPolynomial::zero();
    for coefficient in coefficients.iter().rev() {
        symrs_core::check_cancelled()?;
        let next_real =
            &real * &x - &imaginary * &y + UniPolynomial::constant(coefficient.real_part().clone());
        imaginary = &real * &y
            + &imaginary * &x
            + UniPolynomial::constant(coefficient.imaginary_part().clone());
        real = next_real;
    }
    Ok(EdgeImage { real, imaginary })
}

struct EdgeImage {
    real: UniPolynomial,
    imaginary: UniPolynomial,
}

impl EdgeImage {
    fn norm_squared(&self) -> UniPolynomial {
        &self.real * &self.real + &self.imaginary * &self.imaginary
    }
}

#[derive(Clone, Copy)]
enum Interval {
    Unit,
    RealLine,
}

impl Interval {
    fn has_root(self, polynomial: UniPolynomial) -> Result<bool, symrs_core::Cancelled> {
        if polynomial.degree() <= Some(0) {
            return Ok(polynomial.is_zero());
        }
        let zero = BigRational::zero();
        let one = BigRational::one();
        let (lower, upper) = match self {
            Self::Unit => {
                // The PRS counts only interior roots; each contour edge is closed.
                if polynomial.coefficient(0).is_zero() || polynomial.evaluate(&one).is_zero() {
                    return Ok(true);
                }
                (Some(&zero), Some(&one))
            }
            Self::RealLine => (None, None),
        };
        let integer = IntUniPoly::try_from_uni_polynomial(&polynomial)?;
        Ok(count_real_roots_in_interval(&integer, lower, upper)? != 0)
    }
}
