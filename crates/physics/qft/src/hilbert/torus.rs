//! Rational Laurent polynomials on compact-group maximal tori.
//!
//! Coordinates of product groups concatenate in factor order. An SU(2)
//! coordinate is the first eigenvalue, with fundamental character
//! `x + x⁻¹`. For SU(3) the coordinates are the first two eigenvalues,
//! and the third is `(xy)⁻¹`. Spin(4) takes the left SU(2) coordinate
//! followed by the right one. SO(5) uses two plane rotations, with
//! vector character `1 + x + x⁻¹ + y + y⁻¹`.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::lie::LieError;
use symrs_algebra::polynomial::LaurentPoly;
use thiserror::Error;

use super::Su3Rep;
use super::character::{self, Laurent};

/// Sparse Laurent polynomial in `N` variables, with arbitrary-precision
/// integer exponents and rational coefficients.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LaurentPolynomial<const N: usize>(LaurentPoly<N, BigRational>);

/// Compact factor supplying the torus coordinates and Weyl measure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeylFactor {
    U1,
    Su2,
    Su3,
    Spin4,
    So5,
}

/// Incompatible torus ranks.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum TorusError {
    #[error("polynomial rank {polynomial} does not match product factor rank {factors}")]
    HaarRank { polynomial: usize, factors: usize },
    #[error("tensor product of ranks {left} and {right} does not have output rank {output}")]
    TensorRank {
        left: usize,
        right: usize,
        output: usize,
    },
}

impl<const N: usize> LaurentPolynomial<N> {
    /// The constant polynomial 1.
    pub fn one() -> Self {
        Self(LaurentPoly::one())
    }

    /// A single monomial; a zero coefficient produces the zero polynomial.
    pub fn monomial(exponents: [BigInt; N], coefficient: BigRational) -> Self {
        std::iter::once((exponents, coefficient)).collect()
    }

    /// Nonzero coefficients with exponent vectors in lexicographic order.
    pub fn terms(&self) -> impl Iterator<Item = (&[BigInt; N], &BigRational)> {
        self.0.terms()
    }

    /// The coefficient of the specified monomial, if nonzero.
    pub fn coefficient(&self, exponents: &[BigInt; N]) -> Option<&BigRational> {
        self.0.as_map().get(exponents)
    }

    /// Adds `scale * rhs` on the same torus, combining coincident monomials.
    pub fn add_scaled(&mut self, rhs: &Self, scale: &BigRational) {
        if !scale.is_zero() {
            for (weight, coefficient) in rhs.terms() {
                self.0.add_term(weight.clone(), scale * coefficient);
            }
        }
    }

    /// Multiplies two polynomials on the same torus.
    pub fn multiply(&self, rhs: &Self) -> Self {
        Self(self.0.multiply(&rhs.0))
    }

    /// Substitutes `xi -> xi^power` in every variable. Power zero evaluates
    /// at the identity, and negative powers include torus inversion.
    pub fn adams(&self, power: &BigInt) -> Self {
        Self(self.0.map_exponents(|exponent| exponent * power))
    }

    /// Multiplies on disjoint torus coordinates; left coordinates come first.
    ///
    /// # Errors
    ///
    /// Returns [`TorusError::TensorRank`] unless `OUT == N + M`.
    pub fn tensor_product<const M: usize, const OUT: usize>(
        &self,
        rhs: &LaurentPolynomial<M>,
    ) -> Result<LaurentPolynomial<OUT>, TorusError> {
        if N.checked_add(M) != Some(OUT) {
            return Err(TorusError::TensorRank {
                left: N,
                right: M,
                output: OUT,
            });
        }
        Ok(self.tensor(rhs))
    }

    /// Takes the constant term against the normalized two-sided Weyl density.
    ///
    /// Input need not be Weyl invariant. For instance the SU(2) torus
    /// monomial `x²` gives `-1/2`, whereas the full character
    /// `x² + 1 + x⁻²` gives zero. With only U(1) factors this is the
    /// ordinary multivariate constant term.
    ///
    /// # Errors
    ///
    /// Returns [`TorusError::HaarRank`] if the product torus rank is not `N`.
    pub fn normalized_haar(&self, factors: &[WeylFactor]) -> Result<BigRational, TorusError> {
        let rank: usize = factors.iter().map(|factor| factor.rank()).sum();
        if rank != N {
            return Err(TorusError::HaarRank {
                polynomial: N,
                factors: rank,
            });
        }
        let numerator: BigRational = self
            .terms()
            .filter_map(|(weight, coefficient)| {
                monomial_haar_numerator(weight, factors)
                    .map(|multiplicity| coefficient * multiplicity)
            })
            .sum();
        let order: BigInt = factors
            .iter()
            .map(|factor| BigInt::from(factor.weyl_order()))
            .product();
        Ok(numerator / order)
    }

    fn tensor<const M: usize, const OUT: usize>(
        &self,
        rhs: &LaurentPolynomial<M>,
    ) -> LaurentPolynomial<OUT> {
        let mut result = LaurentPoly::default();
        result.add_product_by(&self.0, &rhs.0, |left, right| {
            std::array::from_fn(|i| {
                if i < N {
                    left[i].clone()
                } else {
                    right[i - N].clone()
                }
            })
        });
        LaurentPolynomial(result)
    }
}

impl<const N: usize> FromIterator<([BigInt; N], BigRational)> for LaurentPolynomial<N> {
    fn from_iter<T: IntoIterator<Item = ([BigInt; N], BigRational)>>(terms: T) -> Self {
        Self(terms.into_iter().collect())
    }
}

impl WeylFactor {
    /// Number of torus coordinates used by this factor.
    pub const fn rank(self) -> usize {
        match self {
            Self::U1 | Self::Su2 => 1,
            Self::Su3 | Self::Spin4 | Self::So5 => 2,
        }
    }

    const fn weyl_order(self) -> u8 {
        match self {
            Self::U1 => 1,
            Self::Su2 => 2,
            Self::Su3 => 6,
            Self::Spin4 => 4,
            Self::So5 => 8,
        }
    }
}

/// U(1) character of an integer charge.
pub fn u1_character(charge: impl Into<BigInt>) -> LaurentPolynomial<1> {
    LaurentPolynomial::monomial([charge.into()], BigRational::one())
}

/// SU(2) character of highest weight `2j`.
pub fn su2_character(highest_weight: u32) -> LaurentPolynomial<1> {
    lift(&character::su2_character(highest_weight))
}

/// SU(3) character for the specified Dynkin labels.
pub fn su3_character(rep: Su3Rep) -> LaurentPolynomial<2> {
    lift(&character::su3_character(rep))
}

/// Spin(4) character whose highest weights are `[2j_left, 2j_right]`.
pub fn spin4_character([left, right]: [u32; 2]) -> LaurentPolynomial<2> {
    su2_character(left).tensor(&su2_character(right))
}

/// SO(5) tensor character in integral orthogonal coordinates. The vector,
/// adjoint and Weyl tensor have highest weights `[1, 0]`, `[1, 1]` and `[2, 2]`.
///
/// # Errors
///
/// Returns a Lie error for a non-dominant weight (`first < second`) or
/// if character generation exceeds the default Lie computation limits.
pub fn so5_character(highest_weight: [u16; 2]) -> Result<LaurentPolynomial<2>, LieError> {
    character::so5_character(highest_weight).map(|character| lift(&character))
}

fn lift<const N: usize>(integer: &Laurent<N>) -> LaurentPolynomial<N> {
    integer
        .terms()
        .map(|(weight, coefficient)| {
            (
                weight.map(BigInt::from),
                BigRational::from_integer(coefficient.clone()),
            )
        })
        .collect()
}

fn monomial_haar_numerator(exponents: &[BigInt], factors: &[WeylFactor]) -> Option<BigInt> {
    let mut weight = BigInt::one();
    let mut offset = 0;
    for &factor in factors {
        match factor {
            WeylFactor::U1 if !exponents[offset].is_zero() => return None,
            WeylFactor::U1 => {}
            WeylFactor::Su2 => weight *= character::su2_haar_weight(&exponents[offset])?,
            WeylFactor::Su3 => {
                weight *= character::su3_haar_weight([&exponents[offset], &exponents[offset + 1]])?;
            }
            WeylFactor::So5 => {
                weight *= character::so5_haar_weight([&exponents[offset], &exponents[offset + 1]])?;
            }
            WeylFactor::Spin4 => {
                weight *= character::su2_haar_weight(&exponents[offset])?;
                weight *= character::su2_haar_weight(&exponents[offset + 1])?;
            }
        }
        offset += factor.rank();
    }
    Some(weight)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so5_integrates_characters_and_nonclass_weights() {
        let factors = [WeylFactor::So5];
        let vector = so5_character([1, 0]).expect("vector");
        let curvature = so5_character([2, 2]).expect("Weyl curvature");
        let one = BigRational::one();
        assert_eq!(vector.terms().count(), 5);
        assert_eq!(
            curvature.terms().map(|(_, c)| c).sum::<BigRational>(),
            BigRational::from_integer(35.into())
        );
        assert_eq!(vector.normalized_haar(&factors), Ok(BigRational::ZERO));
        assert_eq!(
            curvature.multiply(&curvature).normalized_haar(&factors),
            Ok(one.clone())
        );
        let short_root = LaurentPolynomial::monomial([1.into(), 0.into()], one);
        assert_eq!(
            short_root.normalized_haar(&factors),
            Ok(BigRational::new((-1).into(), 4.into()))
        );
        assert_eq!(so5_character([0, 1]), Err(LieError::NonDominantWeight));
    }
}
