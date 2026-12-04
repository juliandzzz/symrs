use std::collections::BTreeMap;

use num_rational::BigRational;

/// The convex hull of the translated support plus the nonnegative quadrant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewtonPolygon {
    vertices: Vec<(u32, u32)>,
}

impl NewtonPolygon {
    /// Finite vertices `(x_exponent, y_exponent)` in increasing `y_exponent`.
    pub fn vertices(&self) -> &[(u32, u32)] {
        &self.vertices
    }

    /// Compact faces with strictly positive weight on each axis.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = NewtonEdge> + '_ {
        self.vertices.windows(2).map(|pair| NewtonEdge {
            endpoints: [pair[0], pair[1]],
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
}

impl NewtonEdge {
    pub const fn endpoints(&self) -> [(u32, u32); 2] {
        self.endpoints
    }

    /// The negative slope of this edge, i.e. minus the Puiseux exponent.
    pub fn slope(&self) -> BigRational {
        let (p, q) = self.exponent();
        -BigRational::new(p.into(), q.into())
    }

    pub(super) fn exponent(&self) -> (u32, u32) {
        let [(i0, j0), (i1, j1)] = self.endpoints;
        let (p, q) = (i0 - i1, j1 - j0);
        let (mut a, mut b) = (p, q);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        (p / a, q / a)
    }
}

pub(super) fn lower_polygon(support: impl Iterator<Item = (u32, u32)>) -> NewtonPolygon {
    let mut min_x_for_y = BTreeMap::<u32, u32>::new();
    for (i, j) in support {
        min_x_for_y
            .entry(j)
            .and_modify(|x| *x = (*x).min(i))
            .or_insert(i);
    }
    let mut hull = Vec::new();
    for (j, i) in min_x_for_y {
        if hull.last().is_some_and(|&(x, _)| i >= x) {
            continue;
        }
        while hull.len() >= 2 && turn(hull[hull.len() - 2], hull[hull.len() - 1], (i, j)) <= 0 {
            hull.pop();
        }
        hull.push((i, j));
    }
    NewtonPolygon { vertices: hull }
}

fn turn((i0, j0): (u32, u32), (i1, j1): (u32, u32), (i2, j2): (u32, u32)) -> i128 {
    (i128::from(i2) - i128::from(i0)) * i128::from(j1 - j0)
        - (i128::from(i1) - i128::from(i0)) * i128::from(j2 - j0)
}
