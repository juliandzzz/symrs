//! Certified nonreal roots of rational polynomials.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::ExtensionError;
use super::rational::{add, coefficients, sign_variations, signed_remainders, validated_modulus};
use super::root::real_root_count;
use crate::univariate::UniPolynomial;
use crate::{Expr, Symbol};

type Bounds<'a> = (&'a BigRational, &'a BigRational);

/// A certified nonreal root of an irreducible polynomial over Q.
///
/// Indices start at zero and list each upper-half-plane root immediately
/// followed by its conjugate. To order the upper roots, let `B` be two plus
/// the ceiling of the largest absolute nonleading coefficient of the monic
/// polynomial. Start with `(-B, B) × (B/2^k, B)` for the smallest `k >= 1`
/// for which the rectangle contains all upper roots and none on its boundary.
/// Visit nonempty children in increasing split-coordinate order, stopping at
/// a single root. Split the longer side (real axis on ties) at the first
/// root-free cut among the fractions `1/2, 1/2 + 1/4, 1/2 + 1/8, …` of its
/// width, measured from the lower endpoint. This is not lexicographic order
/// on complex coordinates.
#[derive(Clone, Debug)]
pub struct ComplexAlgebraicRoot {
    minimal_polynomial: UniPolynomial,
    index: usize,
    rectangle: Rectangle,
}

impl ComplexAlgebraicRoot {
    /// Certifies that `index` selects a nonreal root of `min_poly`.
    /// Ascending coefficients are normalized to a monic polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`ExtensionError::InvalidMinimalPolynomial`] for nonpositive
    /// degree, [`ExtensionError::ReducibleMinimalPolynomial`] for a reducible
    /// polynomial, or [`ExtensionError::RootIndexOutOfBounds`] if `index` is
    /// not among the nonreal roots. Propagates exact certification failures and
    /// factorization resource limits.
    pub fn new(
        min_poly: impl IntoIterator<Item = BigRational>,
        index: usize,
    ) -> Result<Self, ExtensionError> {
        let minimal_polynomial = validated_modulus(min_poly.into_iter().collect())?;
        let degree = minimal_polynomial
            .degree()
            .expect("a validated minimal polynomial has positive degree");
        let root_count = degree - real_root_count(&minimal_polynomial);
        if index >= root_count {
            return Err(ExtensionError::RootIndexOutOfBounds { index, root_count });
        }

        let mut count = root_count / 2;
        let mut rank = index / 2;
        let mut rectangle = Rectangle::upper_half(&minimal_polynomial, count)?;
        while count > 1 {
            let (lower, higher, lower_count) = rectangle.split(&minimal_polynomial)?;
            let higher_count = count
                .checked_sub(lower_count)
                .ok_or(ExtensionError::CertificationFailed)?;
            if rank < lower_count {
                rectangle = lower;
                count = lower_count;
            } else {
                rectangle = higher;
                rank -= lower_count;
                count = higher_count;
            }
        }
        if index % 2 == 1 {
            rectangle.imaginary = (-rectangle.imaginary.1, -rectangle.imaginary.0);
        }
        Ok(Self {
            minimal_polynomial,
            index,
            rectangle,
        })
    }

    /// Ascending coefficients of the normalized monic minimal polynomial.
    pub fn minimal_polynomial(&self) -> impl Iterator<Item = BigRational> + '_ {
        coefficients(&self.minimal_polynomial)
    }

    /// Zero-based position in the documented order of nonreal roots.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Lower and upper rational bounds on the real and imaginary coordinates,
    /// respectively. Exactly the selected root lies strictly inside.
    pub fn rectangle(&self) -> (Bounds<'_>, Bounds<'_>) {
        let Rectangle { real, imaginary } = &self.rectangle;
        ((&real.0, &real.1), (&imaginary.0, &imaginary.1))
    }

    /// Narrows both rectangle dimensions to at most `10^-decimal_digits`.
    /// Each bound is monotone, and refinement does not change the root index.
    ///
    /// # Errors
    ///
    /// Returns [`ExtensionError::CertificationFailed`] if subdivision cannot
    /// certify the new rectangle.
    pub fn refine(
        &mut self,
        decimal_digits: u32,
    ) -> Result<(Bounds<'_>, Bounds<'_>), ExtensionError> {
        let target = BigRational::new(BigInt::one(), BigInt::from(10).pow(decimal_digits));
        while &self.rectangle.real.1 - &self.rectangle.real.0 > target
            || &self.rectangle.imaginary.1 - &self.rectangle.imaginary.0 > target
        {
            let (lower, higher, lower_count) = self.rectangle.split(&self.minimal_polynomial)?;
            self.rectangle = match lower_count {
                0 => higher,
                1 => lower,
                _ => return Err(ExtensionError::CertificationFailed),
            };
        }
        Ok(self.rectangle())
    }

    /// Renders `ComplexRoot(poly, index)` using `t` as the polynomial variable.
    pub fn to_expr(&self) -> Expr {
        let polynomial = self.minimal_polynomial.to_polynomial(&Symbol::new("t"));
        Expr::apply(
            "ComplexRoot",
            [polynomial.to_expr(), Expr::integer(self.index)],
        )
    }

    pub(super) fn presentation(&self) -> (UniPolynomial, usize, Expr) {
        (self.minimal_polynomial.clone(), self.index, self.to_expr())
    }
}

impl PartialEq for ComplexAlgebraicRoot {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.minimal_polynomial == other.minimal_polynomial
    }
}

impl Eq for ComplexAlgebraicRoot {}

#[derive(Clone, Debug)]
struct Rectangle {
    real: (BigRational, BigRational),
    imaginary: (BigRational, BigRational),
}

impl Rectangle {
    fn upper_half(polynomial: &UniPolynomial, count: usize) -> Result<Self, ExtensionError> {
        let degree = polynomial.degree().expect("positive degree");
        let bound = BigRational::from_integer(BigInt::from(2))
            + coefficients(polynomial)
                .take(degree)
                .map(|coefficient| coefficient.abs())
                .max()
                .expect("positive degree")
                .ceil();
        let two = BigInt::from(2);
        let mut rectangle = Self {
            real: (-&bound, bound.clone()),
            imaginary: (&bound / &two, bound),
        };
        // Cauchy bounds the outer sides; halving the positive margin eventually
        // admits every upper root without touching the real roots.
        loop {
            if let Some(inside) = rectangle.root_count(polynomial)? {
                if inside == count {
                    return Ok(rectangle);
                }
                if inside > count {
                    return Err(ExtensionError::CertificationFailed);
                }
            }
            rectangle.imaginary.0 /= &two;
        }
    }

    fn split(&self, polynomial: &UniPolynomial) -> Result<(Self, Self, usize), ExtensionError> {
        let real_width = &self.real.1 - &self.real.0;
        let imag_width = &self.imaginary.1 - &self.imaginary.0;
        let split_real = real_width >= imag_width;
        let (low, width) = if split_real {
            (&self.real.0, real_width)
        } else {
            (&self.imaginary.0, imag_width)
        };
        let two = BigInt::from(2);
        let half = BigRational::new(BigInt::one(), two.clone());
        let mut fraction = half.clone();
        let mut offset = &half / &two;
        // At most degree distinct cut lines can hit a root. Every candidate
        // leaves both children no wider than 3/4 of the parent on the split axis.
        for _ in 0..=polynomial.degree().expect("positive degree") {
            let cut = low + &width * &fraction;
            let mut lower = self.clone();
            if split_real {
                lower.real.1 = cut.clone();
            } else {
                lower.imaginary.1 = cut.clone();
            }
            if let Some(count) = lower.root_count(polynomial)? {
                let mut higher = self.clone();
                if split_real {
                    higher.real.0 = cut;
                } else {
                    higher.imaginary.0 = cut;
                }
                return Ok((lower, higher, count));
            }
            fraction = &half + &offset;
            offset /= &two;
        }
        Err(ExtensionError::CertificationFailed)
    }

    // None denotes a boundary root, for which the winding number is undefined.
    fn root_count(&self, polynomial: &UniPolynomial) -> Result<Option<usize>, ExtensionError> {
        let (left, right) = (&self.real.0, &self.real.1);
        let (bottom, top) = (&self.imaginary.0, &self.imaginary.1);
        let corners = [(left, bottom), (right, bottom), (right, top), (left, top)];
        let edges = std::array::from_fn::<_, 4, _>(|i| {
            edge_image(polynomial, corners[i], corners[(i + 1) % 4])
        });
        let corner_images = edges
            .each_ref()
            .map(|(real, imag)| (real.coefficient(0), imag.coefficient(0)));
        if corner_images
            .iter()
            .any(|(x, y)| x.is_zero() && y.is_zero())
        {
            return Ok(None);
        }
        // The shear (x, y) -> (x, y + slope*x) preserves orientation and
        // keeps the Cauchy-index poles away from the contour vertices.
        let slope = (0..=4)
            .map(|s| BigRational::from_integer(BigInt::from(s)))
            .find(|s| corner_images.iter().all(|(x, y)| !(y + s * x).is_zero()))
            .expect("four nonzero corner images exclude at most four slopes");

        let zero = BigRational::zero();
        let one = BigRational::one();
        let (mut starts, mut ends) = (0, 0);
        for (real, imag) in edges {
            let denominator = add(&imag, &real.scale(&slope));
            let sequence = signed_remainders(denominator, real);
            let gcd = sequence.last().expect("denominator is not zero");
            if gcd.degree() != Some(0) {
                let sturm = signed_remainders(gcd.clone(), gcd.derivative());
                if sign_variations(&sturm, &zero) != sign_variations(&sturm, &one) {
                    return Ok(None);
                }
            }
            starts += sign_variations(&sequence, &zero);
            ends += sign_variations(&sequence, &one);
        }
        // Each counterclockwise winding contributes two net jumps of
        // Re/Im from negative to positive infinity.
        let twice_count = starts
            .checked_sub(ends)
            .filter(|count| count % 2 == 0)
            .ok_or(ExtensionError::CertificationFailed)?;
        Ok(Some(twice_count / 2))
    }
}

fn edge_image(
    polynomial: &UniPolynomial,
    start: (&BigRational, &BigRational),
    end: (&BigRational, &BigRational),
) -> (UniPolynomial, UniPolynomial) {
    let x = UniPolynomial::from_coefficients([start.0.clone(), end.0 - start.0]);
    let y = UniPolynomial::from_coefficients([start.1.clone(), end.1 - start.1]);
    let (mut real, mut imag) = (UniPolynomial::zero(), UniPolynomial::zero());
    for power in (0..=polynomial.degree().expect("positive degree")).rev() {
        let next_imag = add(&real.mul(&y), &imag.mul(&x));
        real = add(
            &real.mul(&x).sub(&imag.mul(&y)),
            &UniPolynomial::constant(polynomial.coefficient(power)),
        );
        imag = next_imag;
    }
    (real, imag)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(integer: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(integer))
    }

    fn root(polynomial: &[i64], index: usize) -> ComplexAlgebraicRoot {
        ComplexAlgebraicRoot::new(polynomial.iter().copied().map(q), index).unwrap()
    }

    #[test]
    fn imaginary_unit_refines_past_machine_precision() {
        let mut positive = root(&[1, 0, 1], 0);
        let normalized = root(&[-3, 0, -3], 0);
        let negative = root(&[1, 0, 1], 1);
        let ((left, right), (bottom, top)) = positive.rectangle();
        let ((conj_left, conj_right), (conj_bottom, conj_top)) = negative.rectangle();
        assert_eq!((left, right), (conj_left, conj_right));
        assert_eq!((-top, -bottom), (conj_bottom.clone(), conj_top.clone()));
        assert!(bottom.is_positive());

        let ((left, right), (bottom, top)) = positive.refine(80).unwrap();
        let target = BigRational::new(BigInt::one(), BigInt::from(10).pow(80));
        assert!(left < &q(0) && right > &q(0) && right - left <= target);
        assert!(bottom < &q(1) && top > &q(1) && top - bottom <= target);
        assert_eq!(positive, normalized);
        assert_ne!(positive, negative);
        assert_eq!(positive.index(), 0);
        assert_eq!(
            positive.minimal_polynomial().collect::<Vec<_>>(),
            [q(1), q(0), q(1)]
        );
        let t = Expr::symbol("t");
        let polynomial = Expr::add([Expr::integer(1), Expr::pow(t, 2).unwrap()]);
        assert_eq!(
            positive.to_expr(),
            Expr::apply("ComplexRoot", [polynomial, Expr::integer(0)])
        );
    }

    #[test]
    fn out_of_range_counts_only_nonreal_roots() {
        let cases: [(&[i64], usize, usize); 4] = [
            (&[-2, 0, 0, 1], 2, 2),
            (&[-2, 0, 1], 0, 0),
            (&[-1, 1], 5, 0),
            (&[1, 0, 0, 0, 1], 4, 4),
        ];
        for (polynomial, index, root_count) in cases {
            assert_eq!(
                ComplexAlgebraicRoot::new(polynomial.iter().copied().map(q), index),
                Err(ExtensionError::RootIndexOutOfBounds { index, root_count }),
            );
        }
        let mut upper = root(&[-2, 0, 0, 1], 0);
        let ((_, right), (bottom, _)) = upper.refine(3).unwrap();
        assert!(right.is_negative() && bottom.is_positive());
    }

    #[test]
    fn tiny_imaginary_parts_are_separated_exactly_from_the_real_axis() {
        let height = BigRational::new(BigInt::one(), BigInt::one() << 60usize);
        let mut upper = ComplexAlgebraicRoot::new([&height * &height, q(0), q(1)], 0).unwrap();
        let ((left, right), (bottom, top)) = upper.refine(20).unwrap();
        assert!(left.is_negative() && right.is_positive());
        assert!(bottom.is_positive() && bottom < &height && top > &height);
    }

    #[test]
    fn traversal_orders_quadrants_and_retries_root_bearing_splits() {
        for (index, (pos_real, pos_imag)) in
            [(false, true), (false, false), (true, true), (true, false)]
                .into_iter()
                .enumerate()
        {
            let mut root = root(&[1, 0, 0, 0, 1], index);
            let ((left, right), (bottom, top)) = root.refine(3).unwrap();
            assert!(if pos_real {
                left.is_positive()
            } else {
                right.is_negative()
            });
            assert!(if pos_imag {
                bottom.is_positive()
            } else {
                top.is_negative()
            });
        }
        // Both upper roots of t^4 + 3t^2 + 1 lie on the first vertical midpoint.
        let mut first = root(&[1, 0, 3, 0, 1], 0);
        let mut second = root(&[1, 0, 3, 0, 1], 2);
        assert!(first.refine(2).unwrap().1.1 < &q(1));
        assert!(second.refine(2).unwrap().1.0 > &q(1));
    }
}
