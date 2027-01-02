//! Exact lower Newton hulls. A root valuation is the negative slope;
//! all terms on a supporting line participate in its leading polynomial.

use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::{Div, Mul, Sub};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use symrs_core::{Cancelled, check_cancelled};

/// A power and its (possibly fractional) valuation.
pub type NewtonPoint<X = BigInt> = (X, BigRational);

/// Strict vertices of the lower convex hull, with the full support of each face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewtonPolygon<X = BigInt, T = ()> {
    // Strict corners form a contiguous prefix. The remaining points are
    // grouped by face, with their offsets relative to the end of that prefix.
    points: Vec<NewtonPoint<X>>,
    payloads: Vec<Vec<T>>,
    offsets: Vec<usize>,
}

impl Default for NewtonPolygon {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            payloads: Vec::new(),
            offsets: Vec::new(),
        }
    }
}

enum Faces {
    All,
    PositiveValuation,
}

/// A maximal finite face, oriented from smaller to larger power.
#[derive(Debug, Eq, PartialEq)]
pub struct NewtonSegment<'a, X = BigInt, T = ()> {
    start: &'a NewtonPoint<X>,
    end: &'a NewtonPoint<X>,
    left: &'a [T],
    right: &'a [T],
    interior: &'a [NewtonPoint<X>],
    payloads: &'a [Vec<T>],
}

impl<X, T> Copy for NewtonSegment<'_, X, T> {}
impl<X, T> Clone for NewtonSegment<'_, X, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl NewtonPolygon {
    /// Construct from nonzero coefficients in any order. Omit infinite valuations.
    pub fn from_points<X: Into<BigInt>>(
        points: impl IntoIterator<Item = (X, BigRational)>,
    ) -> Result<Self, Cancelled> {
        Self::lower_hull(
            points.into_iter().map(|(x, y)| (x.into(), y, None)),
            Faces::All,
        )
    }

    /// Integral valuations, e.g. `(degree, ord_p(coefficient))`.
    pub fn from_integer_points<X: Into<BigInt>, Y: Into<BigInt>>(
        points: impl IntoIterator<Item = (X, Y)>,
    ) -> Result<Self, Cancelled> {
        Self::from_points(
            points
                .into_iter()
                .map(|(x, y)| (x, BigRational::from_integer(y.into()))),
        )
    }

    /// Local Puiseux diagram for terms `x^i y^j`: plot `(j, i)` and retain
    /// just the compact faces of the support plus the positive quadrant.
    pub fn from_puiseux_support<I: Into<BigInt>, J: Into<BigInt>>(
        support: impl IntoIterator<Item = (I, J)>,
    ) -> Result<Self, Cancelled> {
        Self::lower_hull(
            support
                .into_iter()
                .map(|(i, j)| (j.into(), BigRational::from_integer(i.into()), None)),
            Faces::PositiveValuation,
        )
    }
}

impl NewtonPolygon<BigRational> {
    /// Lower hull for affine weights `y + x * alpha` with rational `x` and `y`.
    pub fn from_rational_points(
        points: impl IntoIterator<Item = NewtonPoint<BigRational>>,
    ) -> Result<Self, Cancelled> {
        Self::lower_hull(points.into_iter().map(|(x, y)| (x, y, None)), Faces::All)
    }
}

impl<T> NewtonPolygon<BigInt, T> {
    /// Like [`NewtonPolygon::from_points`], retaining every tied term in input order.
    pub fn from_terms<X: Into<BigInt>>(
        terms: impl IntoIterator<Item = (X, BigRational, T)>,
    ) -> Result<Self, Cancelled> {
        Self::lower_hull(
            terms
                .into_iter()
                .map(|(x, y, term)| (x.into(), y, Some(term))),
            Faces::All,
        )
    }

    pub fn slope_multiplicities(
        &self,
    ) -> impl ExactSizeIterator<Item = (BigRational, BigUint)> + '_ {
        self.segments().map(|s| (s.slope(), s.multiplicity()))
    }
}

impl<T> NewtonPolygon<BigRational, T> {
    /// Like [`NewtonPolygon::from_rational_points`], retaining every tied term.
    pub fn from_rational_terms(
        terms: impl IntoIterator<Item = (BigRational, BigRational, T)>,
    ) -> Result<Self, Cancelled> {
        Self::lower_hull(
            terms.into_iter().map(|(x, y, term)| (x, y, Some(term))),
            Faces::All,
        )
    }
}

impl<X, T> NewtonPolygon<X, T> {
    /// Strict corners in increasing power order. For an ordinary polynomial the
    /// first power counts the exactly zero roots, absent from the finite segments.
    pub fn vertices(&self) -> &[NewtonPoint<X>] {
        &self.points[..self.offsets.len()]
    }

    pub fn segments(
        &self,
    ) -> impl ExactSizeIterator<Item = NewtonSegment<'_, X, T>> + DoubleEndedIterator {
        let corners = self.offsets.len();
        self.offsets.windows(2).enumerate().map(move |(i, span)| {
            let range = corners + span[0]..corners + span[1];
            NewtonSegment {
                start: &self.points[i],
                end: &self.points[i + 1],
                left: &self.payloads[i],
                right: &self.payloads[i + 1],
                interior: &self.points[range.clone()],
                payloads: &self.payloads[range],
            }
        })
    }

    fn lower_hull(
        terms: impl Iterator<Item = (X, BigRational, Option<T>)>,
        faces: Faces,
    ) -> Result<Self, Cancelled>
    where
        X: Ord,
        for<'a> &'a X: Sub<&'a X, Output = X>,
        BigRational: Mul<X, Output = BigRational>,
    {
        let mut minima = BTreeMap::<X, (BigRational, Vec<T>)>::new();
        for (x, y, payload) in terms {
            check_cancelled()?;
            let payloads = match minima.entry(x) {
                Entry::Vacant(slot) => &mut slot.insert((y, Vec::new())).1,
                Entry::Occupied(slot) => {
                    let (lowest, payloads) = slot.into_mut();
                    match y.cmp(lowest) {
                        Ordering::Greater => continue,
                        Ordering::Less => {
                            *lowest = y;
                            payloads.clear();
                        }
                        Ordering::Equal => {}
                    }
                    payloads
                }
            };
            payloads.extend(payload);
        }
        let mut points = Vec::<NewtonPoint<X>>::new();
        let mut payloads = Vec::new();
        let mut offsets = Vec::new();
        let mut interior = Vec::new();
        for (x, (y, terms)) in minima {
            check_cancelled()?;
            if matches!(faces, Faces::PositiveValuation) && points.last().is_some_and(|p| p.1 <= y)
            {
                continue;
            }
            while let [.., a, b] = points.as_slice() {
                check_cancelled()?;
                let left = (&b.1 - &a.1) * (&x - &b.0);
                let right = (&y - &b.1) * (&b.0 - &a.0);
                if left < right {
                    break;
                }
                let point = points.pop().expect("right endpoint");
                let tied = payloads.pop().expect("right endpoint terms");
                offsets.pop();
                if left == right {
                    interior.push((point, tied));
                    break;
                }
                // Lowering a chord discards the entire old face, not just its end.
                interior.truncate(*offsets.last().expect("left endpoint"));
            }
            offsets.push(interior.len());
            points.push((x, y));
            payloads.push(terms);
        }
        for (point, terms) in interior {
            check_cancelled()?;
            points.push(point);
            payloads.push(terms);
        }
        Ok(Self {
            points,
            payloads,
            offsets,
        })
    }
}

impl<'a, X, T> NewtonSegment<'a, X, T> {
    pub const fn start(self) -> &'a NewtonPoint<X> {
        self.start
    }
    pub const fn end(self) -> &'a NewtonPoint<X> {
        self.end
    }

    /// Distinct boundary points with their tied payloads, including both endpoints.
    pub fn support(self) -> impl DoubleEndedIterator<Item = (&'a NewtonPoint<X>, &'a [T])> {
        std::iter::once((self.start, self.left))
            .chain(
                self.interior
                    .iter()
                    .zip(self.payloads.iter().map(Vec::as_slice)),
            )
            .chain(std::iter::once((self.end, self.right)))
    }

    pub fn points(self) -> impl DoubleEndedIterator<Item = &'a NewtonPoint<X>> {
        self.support().map(|(point, _)| point)
    }

    /// All dominant terms in increasing power order, including repeated weights.
    pub fn payloads(self) -> impl DoubleEndedIterator<Item = &'a T> {
        self.support().flat_map(|(_, terms)| terms)
    }
}

impl<T> NewtonSegment<'_, BigInt, T> {
    pub fn multiplicity(self) -> BigUint {
        (&self.end.0 - &self.start.0).into_parts().1
    }
}

impl<X, T> NewtonSegment<'_, X, T>
where
    for<'a> &'a X: Sub<&'a X, Output = X>,
    BigRational: Div<X, Output = BigRational>,
{
    pub fn slope(self) -> BigRational {
        (&self.end.1 - &self.start.1) / (&self.end.0 - &self.start.0)
    }

    pub fn root_valuation(self) -> BigRational {
        -self.slope()
    }

    /// Common minimum of `y + x * alpha` at `alpha = -slope`.
    pub fn intercept(self) -> BigRational
    where
        for<'a> BigRational: Mul<&'a X, Output = BigRational>,
    {
        &self.start.1 - self.slope() * &self.start.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(a: i64, b: i64) -> BigRational {
        BigRational::new(a.into(), b.into())
    }

    #[test]
    fn rational_faces_retain_ties_and_share_corner_payloads() {
        let hull = NewtonPolygon::from_rational_terms([
            (q(1, 2), q(1, 1), "dominated"),
            (q(1, 1), q(1, 1), "right"),
            (q(0, 1), q(1, 2), "middle"),
            (q(-1, 2), q(1, 1), "left"),
            (q(1, 2), q(0, 1), "corner"),
            (q(0, 1), q(1, 2), "tie"),
            (q(1, 2), q(0, 1), "corner tie"),
            (q(0, 1), q(2, 1), "higher"),
        ])
        .unwrap();
        assert_eq!(hull.vertices().len(), 3);
        let mut faces = hull.segments().rev();
        let right = faces.next().unwrap();
        assert_eq!(right.root_valuation(), q(-2, 1));
        assert_eq!(right.intercept(), q(-1, 1));
        assert_eq!(
            right.payloads().copied().collect::<Vec<_>>(),
            ["corner", "corner tie", "right"]
        );
        let left = faces.next().unwrap();
        assert_eq!(left.root_valuation(), q(1, 1));
        assert_eq!(left.intercept(), q(1, 2));
        assert_eq!(left.points().count(), 3);
        assert_eq!(
            left.payloads().copied().collect::<Vec<_>>(),
            ["left", "middle", "tie", "corner", "corner tie"]
        );
    }

    #[test]
    fn consecutive_faces_slice_their_own_interiors_in_order() {
        let hull =
            NewtonPolygon::from_terms((0i64..=8).map(|i| (i, q((i - 4).abs(), 1), i))).unwrap();
        assert_eq!(hull.vertices().len(), 3);
        let mut faces = hull.segments();
        assert_eq!(
            faces
                .next()
                .unwrap()
                .payloads()
                .copied()
                .collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );
        assert_eq!(
            faces
                .next()
                .unwrap()
                .payloads()
                .copied()
                .collect::<Vec<_>>(),
            [4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn lowering_a_face_discards_its_old_interior() {
        let hull =
            NewtonPolygon::from_terms((0..=4).map(|i| (i, q(if i == 4 { -1 } else { 0 }, 1), i)))
                .unwrap();
        let face = hull.segments().next().unwrap();
        assert_eq!(face.payloads().copied().collect::<Vec<_>>(), [0, 4]);
        assert_eq!(face.multiplicity(), 4u32.into());
        let line =
            NewtonPolygon::from_rational_points((0..=4096).map(|i| (q(i, 3), q(i, 2)))).unwrap();
        assert_eq!(line.vertices().len(), 2);
        let face = line.segments().next().unwrap();
        assert_eq!(face.slope(), q(3, 2));
        assert_eq!(face.points().count(), 4097);
    }

    #[test]
    fn padic_zero_roots_and_finite_multiplicities() {
        let hull =
            NewtonPolygon::from_integer_points([(7, 0), (3, 3), (2, 2), (4, 1), (4, 5)]).unwrap();
        assert_eq!(hull.vertices()[0].0, 2.into());
        assert_eq!(
            hull.slope_multiplicities().collect::<Vec<_>>(),
            [(q(-1, 2), 2u32.into()), (q(-1, 3), 3u32.into())]
        );
        let rising = NewtonPolygon::from_integer_points([(0, 0), (1, 1), (2, 2)]).unwrap();
        assert_eq!(rising.segments().next().unwrap().root_valuation(), q(-1, 1));
        assert_eq!(rising.vertices().len(), 2);
    }

    #[test]
    fn puiseux_support_keeps_only_strictly_positive_weights() {
        let hull =
            NewtonPolygon::from_puiseux_support([(6, 0), (3, 2), (0, 5), (0, 8), (2, 11), (4, 2)])
                .unwrap();
        assert_eq!(
            hull.segments()
                .map(NewtonSegment::root_valuation)
                .collect::<Vec<_>>(),
            [q(3, 2), q(1, 1)]
        );
        assert_eq!(hull.vertices().last(), Some(&(5.into(), q(0, 1))));
    }

    #[test]
    fn fractional_heights_and_full_widths_do_not_overflow() {
        let hull = NewtonPolygon::from_points([(0u64, q(1, 3)), (u64::MAX, q(-1, 2))]).unwrap();
        let face = hull.segments().next().unwrap();
        assert_eq!(face.slope(), q(-5, 6) / BigInt::from(u64::MAX));
        let signed = NewtonPolygon::from_integer_points([(i64::MIN, 5), (i64::MAX, -2)]).unwrap();
        assert_eq!(
            signed.segments().next().unwrap().multiplicity(),
            u64::MAX.into()
        );
        assert!(NewtonPolygon::default().segments().next().is_none());
    }

    #[test]
    fn strictly_convex_input_retains_every_vertex() {
        for n in [256usize, 1024, 4096] {
            let timer = std::time::Instant::now();
            let polygon =
                NewtonPolygon::from_integer_points((0..n).rev().map(|k| (k, k * k))).unwrap();
            eprintln!("Newton points {n}: {:?}", timer.elapsed());
            assert_eq!(polygon.segments().len(), n - 1);
            assert_eq!(
                polygon.segments().last().unwrap().slope(),
                BigRational::from_integer((2 * n - 3).into())
            );
        }
    }
}
