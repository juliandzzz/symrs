use num_rational::BigRational;

use crate::curves::CurveError;
use crate::polynomial::NewtonPolygon as Hull;

/// The convex hull of the translated support plus the nonnegative quadrant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewtonPolygon {
    vertices: Vec<(u32, u32)>,
    exponents: Vec<(u32, u32)>,
}

impl NewtonPolygon {
    /// Finite vertices `(x_exponent, y_exponent)` in increasing `y_exponent`.
    pub fn vertices(&self) -> &[(u32, u32)] {
        &self.vertices
    }

    /// Compact faces with strictly positive weight on each axis.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = NewtonEdge> + '_ {
        self.vertices
            .windows(2)
            .zip(&self.exponents)
            .map(|(pair, &exponent)| NewtonEdge {
                endpoints: [pair[0], pair[1]],
                exponent,
            })
    }
}

/// A compact edge of the local Newton polygon.
///
/// Endpoints are `(x_exponent, y_exponent)` in increasing `y_exponent` order.
/// The diagram has `y_exponent` on its horizontal axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NewtonEdge {
    endpoints: [(u32, u32); 2],
    exponent: (u32, u32),
}

impl NewtonEdge {
    pub const fn endpoints(&self) -> [(u32, u32); 2] {
        self.endpoints
    }

    /// The negative slope of this edge, i.e. minus the Puiseux exponent.
    pub fn slope(&self) -> BigRational {
        let (p, q) = self.exponent();
        -BigRational::new_raw(p.into(), q.into())
    }

    pub(super) fn exponent(&self) -> (u32, u32) {
        self.exponent
    }
}

pub(super) fn lower_polygon(
    support: impl Iterator<Item = (u32, u32)>,
) -> Result<NewtonPolygon, CurveError> {
    let hull = Hull::from_puiseux_support(support)?;
    let vertices = hull
        .vertices()
        .iter()
        .map(|(j, i)| {
            (
                u32::try_from(i.numer()).expect("input x exponent"),
                u32::try_from(j).expect("input y exponent"),
            )
        })
        .collect();
    let exponents = hull
        .segments()
        .map(|segment| {
            let weight = segment.root_valuation();
            (
                u32::try_from(weight.numer()).expect("positive x difference"),
                u32::try_from(weight.denom()).expect("positive y difference"),
            )
        })
        .collect();
    Ok(NewtonPolygon {
        vertices,
        exponents,
    })
}
