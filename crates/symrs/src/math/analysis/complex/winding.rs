//! Algebraic winding and Rouché certificates for polynomial contour images.

use std::cmp::Ordering;
use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{GaussianRational, UniPolynomial};
use thiserror::Error;

use super::contour::{Contour, edges};

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum WindingError {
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

impl Contour {
    /// Counts interior zeros with multiplicity. Coefficients are dense, in
    /// increasing degree order. Boundary errors give the zero-based index of
    /// the positively oriented edge (the half-plane boundary line is edge 0).
    pub fn zero_count(&self, polynomial: &[GaussianRational]) -> Result<usize, WindingError> {
        let polynomial = nonzero_coefficients(polynomial).ok_or(WindingError::ZeroPolynomial)?;
        let vertices = self.enclosure(&[polynomial]);
        let images = edges(&vertices).map(|(start, end)| edge_image(polynomial, start, end));
        let count = checked_winding(images.map(Ok))?;
        Ok(polynomial_count(count))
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
        let winding = checked_winding(edges(&vertices).enumerate().map(|(edge, (start, end))| {
            let numerator = edge_image(numerator, start, end);
            let denominator = edge_image(denominator, start, end);
            reduced_quotient_image(&numerator, &denominator, edge)
        }))?;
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
            let reference = edge_image(base, origin, &end);
            let delta = edge_image(perturbation, origin, &end);
            if !strict_dominance(&reference, &delta, Interval::RealLine) {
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
                .collect()
        } else {
            let vertices = self.enclosure(&[base]);
            edges(&vertices)
                .enumerate()
                .map(|(edge, (start, end))| {
                    let reference = edge_image(base, start, end);
                    let delta = edge_image(perturbation, start, end);
                    if !strict_dominance(&reference, &delta, Interval::Unit) {
                        return Err(WindingError::NoStrictDominance { edge });
                    }
                    Ok(reference)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(polynomial_count(winding_number(images)))
    }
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

fn checked_winding(
    images: impl Iterator<Item = Result<EdgeImage, WindingError>>,
) -> Result<i128, WindingError> {
    let images = images
        .enumerate()
        .map(|(edge, image)| {
            let image = image?;
            if Interval::Unit.has_root(image.real.gcd(&image.imaginary)) {
                return Err(WindingError::BoundaryZero { edge });
            }
            Ok(image)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(winding_number(images))
}

fn winding_number(images: Vec<EdgeImage>) -> i128 {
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
    let twice_winding: i128 = images
        .into_iter()
        .map(|image| {
            let denominator = image.imaginary + image.real.scale(&slope);
            signed_index(denominator, image.real, Interval::Unit)
        })
        .sum();
    assert_eq!(
        twice_winding % 2,
        0,
        "each complete winding gives two index crossings"
    );
    twice_winding / 2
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
    let common = real.gcd(&imaginary).gcd(&norm);
    if Interval::Unit.has_root(exact_quotient(&norm, &common)) {
        return Err(WindingError::BoundaryPole { edge });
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

fn strict_dominance(base: &EdgeImage, perturbation: &EdgeImage, interval: Interval) -> bool {
    let difference = base.norm_squared() - perturbation.norm_squared();
    difference.coefficient(0).is_positive() && !interval.has_root(difference)
}

fn edge_image(
    coefficients: &[GaussianRational],
    start: &GaussianRational,
    end: &GaussianRational,
) -> EdgeImage {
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
        let next_real =
            &real * &x - &imaginary * &y + UniPolynomial::constant(coefficient.real_part().clone());
        imaginary = &real * &y
            + &imaginary * &x
            + UniPolynomial::constant(coefficient.imaginary_part().clone());
        real = next_real;
    }
    EdgeImage { real, imaginary }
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
    fn has_root(self, polynomial: UniPolynomial) -> bool {
        if polynomial.is_zero() {
            return true;
        }
        if matches!(self, Self::Unit) && self.endpoint_signs(&polynomial).contains(&Ordering::Equal)
        {
            return true;
        }
        let derivative = polynomial.derivative();
        signed_index(polynomial, derivative, self) != 0
    }

    fn endpoint_signs(self, polynomial: &UniPolynomial) -> [Ordering; 2] {
        let zero = BigRational::zero();
        match self {
            Self::Unit => [
                polynomial.coefficient(0).cmp(&zero),
                polynomial.evaluate(&BigRational::one()).cmp(&zero),
            ],
            Self::RealLine => {
                let degree = polynomial.degree().expect("nonzero Sturm member");
                let sign = polynomial[degree].cmp(&zero);
                [
                    if degree % 2 == 0 {
                        sign
                    } else {
                        sign.reverse()
                    },
                    sign,
                ]
            }
        }
    }
}

// Signed Sturm endpoint variations give the index of numerator/denominator.
// Callers exclude endpoint poles. Only the two latest PRS terms are needed.
fn signed_index(
    mut denominator: UniPolynomial,
    mut numerator: UniPolynomial,
    interval: Interval,
) -> i128 {
    let mut previous = [Ordering::Equal; 2];
    let mut index = 0;
    loop {
        let signs = interval.endpoint_signs(&denominator);
        for (endpoint, sign) in signs.into_iter().enumerate() {
            if !sign.is_eq() {
                if !previous[endpoint].is_eq() && previous[endpoint] != sign {
                    index += if endpoint == 0 { 1 } else { -1 };
                }
                previous[endpoint] = sign;
            }
        }
        let Some((_, remainder)) = denominator.div_rem(&numerator) else {
            return index;
        };
        (denominator, numerator) = (numerator, -remainder);
    }
}
