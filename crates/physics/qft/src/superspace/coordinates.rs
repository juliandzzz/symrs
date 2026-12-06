//! Four-coordinate exterior algebra, covariant derivatives, and Berezin integration.

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

use super::components::ComponentPolynomial;
use super::spinors::{LorentzIndex, SpinorIndex, epsilon_lower, sigma};
use super::{Gaussian, pow_by_squaring, rational};

/// An upper-index coordinate `θ^α` or `θ̄^dotα`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Theta {
    Undotted(SpinorIndex),
    Dotted(SpinorIndex),
}

/// A polynomial in four odd coordinates with component-jet coefficients.
#[must_use]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SuperspacePolynomial([ComponentPolynomial; 16]);

impl SuperspacePolynomial {
    pub fn zero() -> Self {
        Self::default()
    }

    pub fn one() -> Self {
        Self::component(ComponentPolynomial::one())
    }

    pub fn constant(value: Gaussian) -> Self {
        Self::component(ComponentPolynomial::constant(value))
    }

    pub fn component(value: ComponentPolynomial) -> Self {
        Self::basis(0, value)
    }

    pub fn coordinate(coordinate: Theta) -> Self {
        Self::basis(coordinate.bit(), ComponentPolynomial::one())
    }

    /// Nonzero coefficients with the exterior generators to their left, in canonical order.
    pub fn coefficients(
        &self,
    ) -> impl Iterator<Item = (impl Iterator<Item = Theta>, &ComponentPolynomial)> {
        self.nonzero_slots().map(|(mask, coefficient)| {
            let coordinates = Theta::ALL
                .into_iter()
                .filter(move |theta| mask & theta.bit() != 0);
            (coordinates, coefficient)
        })
    }

    pub fn is_zero(&self) -> bool {
        self.0.iter().all(ComponentPolynomial::is_zero)
    }

    pub fn scale(&self, coefficient: &Gaussian) -> Self {
        Self(std::array::from_fn(|mask| self.0[mask].scale(coefficient)))
    }

    pub fn pow(&self, exponent: usize) -> Self {
        pow_by_squaring(self, exponent, Self::one(), |left, right| left * right)
    }

    /// Set all four odd coordinates to zero.
    pub fn body(&self) -> ComponentPolynomial {
        self.0[0].clone()
    }

    /// Differentiate the component jets, holding the odd coordinates fixed.
    pub fn partial(&self, index: LorentzIndex) -> Self {
        Self(std::array::from_fn(|mask| self.0[mask].partial(index)))
    }

    /// Left odd derivative at fixed `x`, with `∂_θ(θ f) = f − θ ∂_θ f`.
    pub fn left_derivative(&self, coordinate: Theta) -> Self {
        let bit = coordinate.bit();
        let mut result = Self::zero();
        for (mask, coefficient) in self.nonzero_slots().filter(|(mask, _)| mask & bit != 0) {
            let preceding = (mask & (bit - 1)).count_ones();
            result.0[mask ^ bit] = if preceding.is_multiple_of(2) {
                coefficient.clone()
            } else {
                -coefficient
            };
        }
        result
    }

    /// `D_α = ∂/∂θ^α + i σ^μ_αdotα θ̄^dotα ∂_μ`.
    pub fn d(&self, alpha: SpinorIndex) -> Self {
        let mut result = self.left_derivative(Theta::Undotted(alpha));
        for mu in LorentzIndex::ALL {
            let derivative = self.partial(mu);
            for dot in SpinorIndex::ALL {
                result.add_coordinate_multiple(
                    Theta::Dotted(dot),
                    &(Gaussian::imaginary_unit() * sigma(mu, alpha, dot)),
                    &derivative,
                );
            }
        }
        result
    }

    /// `D̄_dotα = −∂/∂θ̄^dotα − i θ^α σ^μ_αdotα ∂_μ`.
    pub fn dbar(&self, dot: SpinorIndex) -> Self {
        let mut result = -&self.left_derivative(Theta::Dotted(dot));
        for mu in LorentzIndex::ALL {
            let derivative = self.partial(mu);
            for alpha in SpinorIndex::ALL {
                result.add_coordinate_multiple(
                    Theta::Undotted(alpha),
                    &(-Gaussian::imaginary_unit() * sigma(mu, alpha, dot)),
                    &derivative,
                );
            }
        }
        result
    }

    /// `D^α D_α = 2 D_2 D_1`, with `ε^12 = +1`.
    pub fn d_squared(&self) -> Self {
        self.d(SpinorIndex::One)
            .d(SpinorIndex::Two)
            .scale(&Gaussian::from_integer(2))
    }

    /// `D̄_dotα D̄^dotα = 2 D̄_1 D̄_2`, with `ε^dot1dot2 = +1`.
    pub fn dbar_squared(&self) -> Self {
        self.dbar(SpinorIndex::Two)
            .dbar(SpinorIndex::One)
            .scale(&Gaussian::from_integer(2))
    }

    /// Integrate over `θ` at fixed `x`, preserving `θ̄` and normalizing `∫d²θ θ² = 1`.
    pub fn berezin_theta(&self) -> Self {
        self.integrate_pair(THETA_PAIR, &rational(1, THETA_SQUARE_COEFFICIENT))
    }

    /// Integrate over `θ̄` at fixed `x`, preserving `θ` and normalizing `∫d²θ̄ θ̄² = 1`.
    pub fn berezin_bar_theta(&self) -> Self {
        self.integrate_pair(BAR_PAIR, &rational(1, BAR_SQUARE_COEFFICIENT))
    }

    /// Full Berezin integral, normalized by `∫d⁴θ θ²θ̄² = 1`.
    pub fn berezin(&self) -> ComponentPolynomial {
        self.0[THETA_PAIR | BAR_PAIR].scale(&rational(
            1,
            THETA_SQUARE_COEFFICIENT * BAR_SQUARE_COEFFICIENT,
        ))
    }
}

/// The contraction `θ² = θ^α θ_α = −2 θ¹ θ²` (on the right the superscripts are indices).
pub fn theta_squared() -> SuperspacePolynomial {
    SuperspacePolynomial::basis(
        THETA_PAIR,
        ComponentPolynomial::constant(Gaussian::from_integer(THETA_SQUARE_COEFFICIENT)),
    )
}

/// The contraction `θ̄² = θ̄_dotα θ̄^dotα = 2 θ̄¹ θ̄²`.
pub fn bar_theta_squared() -> SuperspacePolynomial {
    SuperspacePolynomial::basis(
        BAR_PAIR,
        ComponentPolynomial::constant(Gaussian::from_integer(BAR_SQUARE_COEFFICIENT)),
    )
}

impl AddAssign<&Self> for SuperspacePolynomial {
    fn add_assign(&mut self, rhs: &Self) {
        for (mask, coefficient) in rhs.nonzero_slots() {
            self.0[mask] += coefficient;
        }
    }
}

impl Add for &SuperspacePolynomial {
    type Output = SuperspacePolynomial;

    fn add(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        result += rhs;
        result
    }
}

impl Sub for &SuperspacePolynomial {
    type Output = SuperspacePolynomial;

    fn sub(self, rhs: Self) -> Self::Output {
        SuperspacePolynomial(std::array::from_fn(|mask| &self.0[mask] - &rhs.0[mask]))
    }
}

impl Mul for &SuperspacePolynomial {
    type Output = SuperspacePolynomial;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = SuperspacePolynomial::zero();
        for (a, left) in self.nonzero_slots() {
            for (b, right) in rhs.nonzero_slots() {
                if a & b == 0 {
                    let negative = exterior_sign(a, b);
                    let cross_odd = b.count_ones() % 2 != 0;
                    result.0[a | b].add_product(left, right, negative, cross_odd);
                }
            }
        }
        result
    }
}

impl Neg for &SuperspacePolynomial {
    type Output = SuperspacePolynomial;

    fn neg(self) -> Self::Output {
        SuperspacePolynomial(std::array::from_fn(|mask| -&self.0[mask]))
    }
}

const THETA_PAIR: usize =
    Theta::Undotted(SpinorIndex::One).bit() | Theta::Undotted(SpinorIndex::Two).bit();
const BAR_PAIR: usize =
    Theta::Dotted(SpinorIndex::One).bit() | Theta::Dotted(SpinorIndex::Two).bit();
const THETA_SQUARE_COEFFICIENT: i64 = 2 * epsilon_lower(SpinorIndex::One, SpinorIndex::Two) as i64;
const BAR_SQUARE_COEFFICIENT: i64 = -THETA_SQUARE_COEFFICIENT;

impl SuperspacePolynomial {
    fn basis(mask: usize, value: ComponentPolynomial) -> Self {
        let mut result = Self::zero();
        result.0[mask] = value;
        result
    }

    fn nonzero_slots(&self) -> impl Iterator<Item = (usize, &ComponentPolynomial)> {
        self.0
            .iter()
            .enumerate()
            .filter(|(_, coefficient)| !coefficient.is_zero())
    }

    fn add_coordinate_multiple(&mut self, coordinate: Theta, scale: &Gaussian, polynomial: &Self) {
        if scale.is_zero() {
            return;
        }
        let bit = coordinate.bit();
        for (mask, coefficient) in polynomial
            .nonzero_slots()
            .filter(|(mask, _)| mask & bit == 0)
        {
            let value = coefficient.scale(scale);
            self.0[mask | bit] += &if exterior_sign(bit, mask) {
                -&value
            } else {
                value
            };
        }
    }

    fn integrate_pair(&self, pair: usize, normalizer: &Gaussian) -> Self {
        let mut result = Self::zero();
        for (mask, coefficient) in self.nonzero_slots().filter(|(mask, _)| mask & pair == pair) {
            result.0[mask ^ pair] = coefficient.scale(normalizer);
        }
        result
    }
}

impl Theta {
    const ALL: [Self; 4] = [
        Self::Undotted(SpinorIndex::One),
        Self::Undotted(SpinorIndex::Two),
        Self::Dotted(SpinorIndex::One),
        Self::Dotted(SpinorIndex::Two),
    ];

    const fn bit(self) -> usize {
        match self {
            Self::Undotted(index) => 1 << index.slot(),
            Self::Dotted(index) => 1 << (index.slot() + 2),
        }
    }
}

fn exterior_sign(mut left: usize, right: usize) -> bool {
    let mut negative = false;
    while left != 0 {
        let lower_than_first = (1 << left.trailing_zeros()) - 1;
        negative ^= !(right & lower_than_first).count_ones().is_multiple_of(2);
        left &= left - 1;
    }
    negative
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficients_keep_coordinates_in_native_order() {
        let theta = Theta::Undotted(SpinorIndex::Two);
        let bar_theta = Theta::Dotted(SpinorIndex::One);
        let polynomial =
            &SuperspacePolynomial::coordinate(bar_theta) * &SuperspacePolynomial::coordinate(theta);
        let mut terms = polynomial.coefficients();
        let (coordinates, coefficient) = terms.next().unwrap();
        assert_eq!(coordinates.collect::<Vec<_>>(), [theta, bar_theta]);
        assert_eq!(
            coefficient,
            &ComponentPolynomial::constant(Gaussian::from_integer(-1))
        );
        assert!(terms.next().is_none());
    }
}
