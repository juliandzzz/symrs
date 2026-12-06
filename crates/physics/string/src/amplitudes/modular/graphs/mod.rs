//! Two-loop modular graph Laplacians and exact cusp Laurent polynomials.
//!
//! The cusp variable is `y = π Im(τ)`. The Laurent part is what remains of the
//! constant Fourier mode in `Re(τ)` after dropping exponentially small terms
//! as `y → ∞`. For an individual Eisenstein series and for `C111`, the Laurent
//! part is the whole constant mode. For `C211` and for products such as `E2²`,
//! the constant mode also has exponential terms. In particular, multiplying
//! Laurent parts gives the Laurent part of a product, not its full constant mode.
//! For Laplace identities of the full functions, see [`lattice`].
//!
//! The normalization follows D’Hoker and Duke, [*Fourier series of modular
//! graph functions*](https://arxiv.org/abs/1708.07998), equations (1.3), (1.5),
//! (1.13), and (1.16).

pub mod lattice;

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// A finite Laurent polynomial in `y`, with rational coefficients times
/// monomials in formal odd zeta values `ζ(3), ζ(5), …`.
///
/// Equality is coefficient-wise in this formal basis; it does not assert
/// algebraic independence of the corresponding zeta values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct CuspLaurent {
    terms: BTreeMap<(i64, Vec<u64>), BigRational>,
}

/// Invalid input or an unrepresentable result in the cusp Laurent algebra.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum GraphError {
    /// The unregularized lattice sum requires an integer weight of at least two.
    #[error("nonholomorphic Eisenstein weight {0} must be at least 2")]
    InvalidEisensteinWeight(u32),
    /// Only odd zeta values of index at least three are formal generators.
    #[error("zeta index {0} must be odd and at least 3")]
    InvalidZetaIndex(u64),
    /// A product term would have an exponent outside the `i64` range.
    #[error("adding Laurent powers {left} and {right} exceeds the i64 range")]
    PowerOverflow { left: i64, right: i64 },
}

/// Return the cusp Laurent part of `E_s(τ)`, normalized by the lattice sum
/// of `(Im(τ) / (π |m + nτ|²))^s` over all `(m,n) ≠ (0,0)`.
///
/// Its two powers of `y` are `s` and `1-s`. The leading coefficient uses
/// the scaled Bernoulli numbers and takes a quadratic number of rational
/// arithmetic operations in `s`.
///
/// # Errors
/// Returns [`GraphError::InvalidEisensteinWeight`] when `weight < 2`.
pub fn eisenstein_laurent(weight: u32) -> Result<CuspLaurent, GraphError> {
    if weight < 2 {
        return Err(GraphError::InvalidEisensteinWeight(weight));
    }
    Ok(eisenstein_series(weight))
}

/// Return the cusp Laurent part of `C_{1,1,1} = E_3 + ζ(3)`.
///
/// The [full lattice reduction](lattice::laplace_reduction) gives
/// `Δ C_{1,1,1} = 6 E_3`. Hence `C_{1,1,1} - E_3` is harmonic and modular
/// invariant. The known bounded cusp asymptotics make its cusp singularity
/// removable, so it is constant on the compactified modular curve. Its cusp
/// limit fixes that constant to `ζ(3)`.
pub fn c111_laurent() -> CuspLaurent {
    let mut cusp = eisenstein_series(3);
    cusp.add_term(0, vec![3], BigRational::one());
    cusp
}

/// Return the cusp Laurent part of `C_{2,1,1}`.
///
/// The `5 ζ(5) / (12 y)` term is part of the expansion in D’Hoker–Duke
/// equation (1.16); the inhomogeneous Laplace equation does not fix it.
pub fn c211_laurent() -> CuspLaurent {
    let terms: [(i64, &[u64], i64, i64); 5] = [
        (4, &[], 2, 14_175),
        (1, &[3], 1, 45),
        (-1, &[5], 5, 12),
        (-2, &[3, 3], -1, 4),
        (-3, &[7], 9, 16),
    ];
    let mut cusp = CuspLaurent::default();
    for (power, zetas, numerator, denominator) in terms {
        cusp.add_term(
            power,
            zetas.to_vec(),
            BigRational::new(numerator.into(), denominator.into()),
        );
    }
    cusp
}

impl CuspLaurent {
    /// Construct `coefficient · y^power` times the given zeta factors.
    /// Factor order is immaterial, and repetitions denote powers.
    ///
    /// # Errors
    /// Returns [`GraphError::InvalidZetaIndex`] for even indices or indices below three.
    pub fn monomial(
        power: i64,
        zeta_factors: &[u64],
        coefficient: BigRational,
    ) -> Result<Self, GraphError> {
        if let Some(&index) = zeta_factors
            .iter()
            .find(|&&index| index < 3 || index % 2 == 0)
        {
            return Err(GraphError::InvalidZetaIndex(index));
        }
        let mut factors = zeta_factors.to_vec();
        factors.sort_unstable();
        let mut cusp = Self::default();
        cusp.add_term(power, factors, coefficient);
        Ok(cusp)
    }

    /// Iterate over nonzero `(power of y, sorted zeta factors, coefficient)` terms
    /// in ascending order of power, then lexicographic order of zeta factors.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (i64, &[u64], &BigRational)> {
        self.terms
            .iter()
            .map(|((power, factors), coefficient)| (*power, factors.as_slice(), coefficient))
    }

    /// Apply `Δ = 4 Im(τ)^2 ∂_τ ∂_{τ̄}`, which reduces here to `y² d²/dy²`.
    pub fn laplacian(&self) -> Self {
        self.map_coefficients(|power, coefficient| {
            let power = BigInt::from(power);
            coefficient * (&power * (&power - 1))
        })
    }

    /// Add two Laurent polynomials.
    pub fn add(&self, rhs: &Self) -> Self {
        self.combine(rhs, BigRational::clone)
    }

    /// Subtract a Laurent polynomial from this one.
    pub fn subtract(&self, rhs: &Self) -> Self {
        self.combine(rhs, |coefficient| -coefficient)
    }

    /// Multiply every coefficient by an exact rational scalar.
    pub fn scale(&self, scalar: &BigRational) -> Self {
        self.map_coefficients(|_, coefficient| coefficient * scalar)
    }

    /// Multiply two Laurent polynomials, collecting like terms.
    ///
    /// # Errors
    /// Returns [`GraphError::PowerOverflow`] if a pairwise sum of powers
    /// is outside the `i64` range.
    pub fn multiply(&self, rhs: &Self) -> Result<Self, GraphError> {
        let mut product = Self::default();
        for (left, left_factors, a) in self.terms() {
            for (right, right_factors, b) in rhs.terms() {
                let power = left
                    .checked_add(right)
                    .ok_or(GraphError::PowerOverflow { left, right })?;
                let mut factors: Vec<_> =
                    left_factors.iter().chain(right_factors).copied().collect();
                factors.sort_unstable();
                product.add_term(power, factors, a * b);
            }
        }
        Ok(product)
    }

    fn map_coefficients(&self, map: impl Fn(i64, &BigRational) -> BigRational) -> Self {
        let mut cusp = Self::default();
        for (power, factors, coefficient) in self.terms() {
            let coefficient = map(power, coefficient);
            if !coefficient.is_zero() {
                cusp.terms.insert((power, factors.to_vec()), coefficient);
            }
        }
        cusp
    }

    fn combine(&self, rhs: &Self, map: impl Fn(&BigRational) -> BigRational) -> Self {
        let mut cusp = self.clone();
        for (power, factors, coefficient) in rhs.terms() {
            cusp.add_term(power, factors.to_vec(), map(coefficient));
        }
        cusp
    }

    fn add_term(&mut self, power: i64, zeta_factors: Vec<u64>, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.terms.entry((power, zeta_factors)) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }
}

fn eisenstein_series(weight: u32) -> CuspLaurent {
    let s = i64::from(weight);
    let weight = u64::from(weight);
    let mut cusp = CuspLaurent::default();
    cusp.add_term(s, Vec::new(), eisenstein_leading(weight));
    let subleading = (1..weight).fold(BigRational::from_integer(2.into()), |product, j| {
        product * BigRational::new((2 * j - 1).into(), (2 * j).into())
    });
    cusp.add_term(1 - s, vec![2 * weight - 1], subleading);
    cusp
}

fn eisenstein_leading(weight: u64) -> BigRational {
    // The leading coefficient is (-1)^(s+1) [x^(2s)] x coth(x).
    // Multiply by sinh(x)/x and equate coefficients with cosh(x).
    let mut coefficient = BigRational::one();
    let mut coefficients = vec![coefficient.clone()];
    let mut inverse_odd_factorials = Vec::new();
    let mut odd_factorial = BigInt::one();
    for n in 1..=weight {
        odd_factorial *= BigInt::from(2 * n) * BigInt::from(2 * n + 1);
        let inverse = BigRational::new(BigInt::one(), odd_factorial.clone());
        coefficient = &inverse * BigInt::from(2 * n + 1);
        inverse_odd_factorials.push(inverse);
        for (a, b) in coefficients.iter().rev().zip(&inverse_odd_factorials) {
            coefficient -= a * b;
        }
        coefficients.push(coefficient.clone());
    }
    if weight.is_multiple_of(2) {
        -coefficient
    } else {
        coefficient
    }
}

#[cfg(test)]
mod tests {
    use super::lattice::{LaplaceTerm, TwoLoopGraph, laplace_reduction};
    use super::*;

    #[test]
    fn full_lattice_c111_laplacian_is_six_e3() {
        assert_eq!(
            laplace_reduction(TwoLoopGraph::C111).collect::<Vec<_>>(),
            [(LaplaceTerm::Eisenstein(3), 6)],
        );
    }

    #[test]
    fn full_lattice_c211_laplacian_has_graph_and_eisenstein_terms() {
        assert_eq!(
            laplace_reduction(TwoLoopGraph::C211).collect::<Vec<_>>(),
            [
                (LaplaceTerm::Graph(TwoLoopGraph::C211), 2),
                (LaplaceTerm::Eisenstein(4), 9),
                (LaplaceTerm::EisensteinProduct(2, 2), -1),
            ],
        );
    }

    #[test]
    fn eisenstein_weights_two_three_and_four_have_exact_cusp_coefficients() -> Result<(), GraphError>
    {
        let cases: [(u32, &[FixtureTerm]); 3] = [
            (2, &[(-1, &[3], 1, 1), (2, &[], 1, 45)]),
            (3, &[(-2, &[5], 3, 4), (3, &[], 2, 945)]),
            (4, &[(-3, &[7], 5, 8), (4, &[], 1, 4_725)]),
        ];
        for (weight, terms) in cases {
            let eisenstein = eisenstein_laurent(weight)?;
            assert_terms(&eisenstein, terms);
            assert_eq!(
                eisenstein.laplacian(),
                eisenstein.scale(&rational(i64::from(weight * (weight - 1)), 1)),
            );
        }
        Ok(())
    }

    #[test]
    fn eisenstein_requires_a_convergent_weight_and_extends_beyond_weight_four()
    -> Result<(), GraphError> {
        assert_eq!(
            eisenstein_laurent(0),
            Err(GraphError::InvalidEisensteinWeight(0))
        );
        assert_eq!(
            eisenstein_laurent(1),
            Err(GraphError::InvalidEisensteinWeight(1))
        );
        assert_terms(
            &eisenstein_laurent(5)?,
            &[(-4, &[9], 35, 64), (5, &[], 2, 93_555)],
        );
        Ok(())
    }

    #[test]
    fn c111_contains_a_constant_term_and_laplacian_removes_it() -> Result<(), GraphError> {
        let c111 = c111_laurent();
        assert_terms(
            &c111,
            &[(-2, &[5], 3, 4), (0, &[3], 1, 1), (3, &[], 2, 945)],
        );
        assert_eq!(
            c111.laplacian(),
            eisenstein_laurent(3)?.scale(&rational(6, 1))
        );
        Ok(())
    }

    #[test]
    fn c211_has_the_published_cusp_coefficients_including_the_homogeneous_term() {
        assert_terms(
            &c211_laurent(),
            &[
                (-3, &[7], 9, 16),
                (-2, &[3, 3], -1, 4),
                (-1, &[5], 5, 12),
                (1, &[3], 1, 45),
                (4, &[], 2, 14_175),
            ],
        );
    }

    #[test]
    fn c211_shifted_laplacian_equals_nine_e4_minus_e2_squared() -> Result<(), GraphError> {
        let c211 = c211_laurent();
        let lhs = c211.laplacian().subtract(&c211.scale(&rational(2, 1)));
        let e2 = eisenstein_laurent(2)?;
        let rhs = eisenstein_laurent(4)?
            .scale(&rational(9, 1))
            .subtract(&e2.multiply(&e2)?);
        assert_eq!(lhs, rhs);
        assert_terms(
            &lhs,
            &[
                (-3, &[7], 45, 8),
                (-2, &[3, 3], -1, 1),
                (1, &[3], -2, 45),
                (4, &[], 4, 2_835),
            ],
        );
        Ok(())
    }

    #[test]
    fn algebra_collects_commuting_factors_and_erases_exact_cancellations() -> Result<(), GraphError>
    {
        let left = CuspLaurent::monomial(-3, &[7, 3], rational(2, 3))?;
        let same_left = CuspLaurent::monomial(-3, &[3, 7], rational(2, 3))?;
        let right = CuspLaurent::monomial(4, &[3], rational(3, 5))?;
        assert_eq!(left, same_left);
        assert_eq!(left.subtract(&same_left), CuspLaurent::default());
        assert_eq!(right.scale(&BigRational::zero()), CuspLaurent::default());
        let mixed = left.multiply(&right)?;
        assert_eq!(mixed, right.multiply(&left)?);
        assert_terms(&mixed.add(&mixed), &[(1, &[3, 3, 7], 4, 5)]);
        assert_eq!(mixed.laplacian(), CuspLaurent::default());
        let difference_product = left.add(&right).multiply(&left.subtract(&right))?;
        assert_terms(
            &difference_product,
            &[(-6, &[3, 3, 7, 7], 4, 9), (8, &[3, 3], -9, 25)],
        );
        Ok(())
    }

    #[test]
    fn invalid_zeta_generators_and_unrepresentable_products_return_errors() -> Result<(), GraphError>
    {
        for index in [0, 1, 2, 4] {
            assert_eq!(
                CuspLaurent::monomial(0, &[index], BigRational::one()),
                Err(GraphError::InvalidZetaIndex(index)),
            );
        }
        let high = CuspLaurent::monomial(i64::MAX, &[], BigRational::one())?;
        let y = CuspLaurent::monomial(1, &[], BigRational::one())?;
        assert_eq!(
            high.multiply(&y),
            Err(GraphError::PowerOverflow {
                left: i64::MAX,
                right: 1
            })
        );
        let low = CuspLaurent::monomial(i64::MIN, &[], BigRational::one())?;
        let laplacian = low.laplacian();
        let half_range = BigInt::one() << 63u32;
        let expected = BigRational::from_integer(&half_range * (&half_range + 1));
        assert_eq!(
            laplacian.terms().collect::<Vec<_>>(),
            vec![(i64::MIN, &[][..], &expected)]
        );
        Ok(())
    }

    type FixtureTerm = (i64, &'static [u64], i64, i64);

    fn assert_terms(cusp: &CuspLaurent, expected: &[FixtureTerm]) {
        let actual: Vec<_> = cusp
            .terms()
            .map(|(power, factors, coefficient)| (power, factors, coefficient.clone()))
            .collect();
        let expected: Vec<_> = expected
            .iter()
            .map(|&(power, factors, num, den)| (power, factors, rational(num, den)))
            .collect();
        assert_eq!(actual, expected);
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
