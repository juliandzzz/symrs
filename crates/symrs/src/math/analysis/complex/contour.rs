//! Simple polygons and exact bounded enclosures of oriented half-planes.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::GaussianRational;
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

    pub(super) fn half_plane_line(&self) -> Option<(&GaussianRational, &GaussianRational)> {
        match &self.0 {
            Boundary::Polygon(_) => None,
            Boundary::HalfPlane(plane) => Some((&plane.origin, &plane.direction)),
        }
    }

    pub(super) fn enclosure(
        &self,
        polynomials: &[&[GaussianRational]],
    ) -> Cow<'_, [GaussianRational]> {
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
}

pub(super) fn edges(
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
