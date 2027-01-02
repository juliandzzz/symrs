//! Cartesian primitive Gaussian integrals and the Boys auxiliary function.
//!
//! The primitive is the unnormalized Cartesian monomial about its center times
//! `exp(-α |r − A|²)`. Use its normalization factor when forming normalized
//! primitives or contracted orbitals. Integrals use atomic units.

use std::f64::consts::PI;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{Assumptions, Predicate, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE};
use symrs_core::{DomainCondition, Expr, ExprError};
use thiserror::Error;

pub use self::boys::{
    MAX_BOYS_ORDER, boys_derivative, boys_expr, boys_f64, boys_recurrence_rhs, boys_table_f64,
};
pub use self::coulomb::{
    electron_repulsion, electron_repulsion_exact, nuclear_attraction, nuclear_attraction_exact,
};

mod boys;
mod coulomb;
mod pair;

use self::pair::{GaussianPair, difference, exact, overlap_radial, rational, square_root};

/// Maximum total Cartesian degree across the primitives of one integral.
pub const MAX_TOTAL_ANGULAR_MOMENTUM: u16 = 16;

/// Cartesian powers of the x, y and z displacements from a primitive center.
pub type CartesianPowers = [u8; 3];

/// A primitive Cartesian Gaussian with finite real center and positive exponent.
#[derive(Clone, Debug, PartialEq)]
pub struct CartesianGaussian<T = f64> {
    exponent: T,
    center: [T; 3],
    powers: CartesianPowers,
}

/// An unnormalized s Gaussian with a positive exact exponent and rational center.
#[derive(Clone, Debug, PartialEq)]
pub struct SymbolicSGaussian {
    exponent: Expr,
    center: [BigRational; 3],
}

/// Invalid parameters or unsupported evaluation range for a Gaussian integral.
#[derive(Debug, Error)]
pub enum IntegralError {
    /// A primitive exponent was not strictly positive and finite.
    #[error("Gaussian exponent must be strictly positive and finite")]
    InvalidExponent,
    /// The requested angular momentum requires rational exponents.
    #[error("symbolic Gaussian exponents currently require s primitives (powers=(0, 0, 0))")]
    SymbolicAngularMomentum,
    /// The requested integral currently requires rational exponents.
    #[error("this Gaussian integral requires rational exponents")]
    SymbolicIntegral,
    /// A coordinate, charge, or raw rational with denominator zero is invalid.
    #[error("Gaussian center, nuclear center and charge must be finite")]
    InvalidGeometry,
    /// Total angular degree exceeds the supported recurrence budget.
    #[error("total angular degree {degree} exceeds {MAX_TOTAL_ANGULAR_MOMENTUM}")]
    AngularDegree {
        /// Sum of the Cartesian powers of all primitives involved.
        degree: u16,
    },
    /// Boys order exceeds the supported evaluation range.
    #[error("Boys order {order} exceeds {MAX_BOYS_ORDER}")]
    BoysOrder {
        /// Requested order.
        order: u16,
    },
    /// The floating-point Boys function requires a finite nonnegative argument.
    #[error("numerical Boys argument must be finite and nonnegative")]
    InvalidBoysArgument,
    /// A floating-point intermediate or result was outside the supported range.
    #[error("Gaussian integral exceeds the supported floating-point range")]
    NumericRange,
    /// Failure constructing an exact scalar expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Failure constructing the symbolic Boys hypergeometric expression.
    #[error(transparent)]
    Hypergeometric(#[from] symrs::math::HypergeometricError),
    /// Failure evaluating the error function for the numerical Boys seed.
    #[error(transparent)]
    SpecialFunction(#[from] symrs::math::SpecialEvalError),
}

impl<T> CartesianGaussian<T> {
    /// The exponent α.
    pub fn exponent(&self) -> &T {
        &self.exponent
    }

    /// The center coordinates in bohr.
    pub fn center(&self) -> &[T; 3] {
        &self.center
    }

    /// The x, y and z monomial powers.
    pub fn powers(&self) -> CartesianPowers {
        self.powers
    }
}

impl CartesianGaussian {
    /// Constructs a primitive from floating-point parameters.
    ///
    /// # Errors
    /// Rejects a nonpositive/nonfinite exponent, nonfinite center, or excess angular degree.
    pub fn new(
        exponent: f64,
        center: [f64; 3],
        powers: CartesianPowers,
    ) -> Result<Self, IntegralError> {
        if !exponent.is_finite() || exponent <= 0.0 {
            return Err(IntegralError::InvalidExponent);
        }
        if !center.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(IntegralError::InvalidGeometry);
        }
        check_degree([powers])?;
        Ok(Self {
            exponent,
            center,
            powers,
        })
    }

    /// The factor multiplying this primitive to give unit L² norm.
    ///
    /// # Errors
    /// Returns [`IntegralError::NumericRange`] if the normalization overflows.
    pub fn normalization(&self) -> Result<f64, IntegralError> {
        let log_alpha = self.exponent.ln();
        let radial = 0.75 * (log_alpha + 2.0_f64.ln() - PI.ln());
        let angular = 0.5
            * (f64::from(degree(self.powers)) * (log_alpha + 4.0_f64.ln())
                - (odd_double_factorials(self.powers) as f64).ln());
        finite_result((radial + angular).exp())
    }
}

impl CartesianGaussian<BigRational> {
    /// Constructs a primitive from exact rational parameters.
    ///
    /// # Errors
    /// Rejects a nonpositive exponent, malformed ratio, or excess angular degree.
    pub fn new_exact(
        exponent: BigRational,
        center: [BigRational; 3],
        powers: CartesianPowers,
    ) -> Result<Self, IntegralError> {
        let exponent = canonical_rational(exponent).ok_or(IntegralError::InvalidExponent)?;
        if !exponent.is_positive() {
            return Err(IntegralError::InvalidExponent);
        }
        let center = canonical_center(&center)?;
        check_degree([powers])?;
        Ok(Self {
            exponent,
            center,
            powers,
        })
    }

    /// The exact factor multiplying this primitive to give unit L² norm.
    ///
    /// # Errors
    /// Propagates an exact expression construction error.
    pub fn normalization_exact(&self) -> Result<Expr, IntegralError> {
        let radial = normalization_radial(&exact(self.exponent.clone()))?;
        let angular = (&self.exponent * rational(4, 1)).pow(i32::from(degree(self.powers)))
            / num_bigint::BigInt::from(odd_double_factorials(self.powers));
        Ok(Expr::mul([radial, square_root(exact(angular))?]))
    }
}

impl SymbolicSGaussian {
    /// Constructs an s primitive on the domain where its exponent is positive.
    ///
    /// # Errors
    /// Rejects unproved or nonpositive exponents and malformed center ratios.
    pub fn new(
        exponent: Expr,
        center: [BigRational; 3],
        assumptions: &Assumptions,
    ) -> Result<Self, IntegralError> {
        let bare = exponent.without_conditions();
        if assumptions.decide(&Predicate::positive(bare.clone())) != PredicateDecision::True {
            return Err(IntegralError::InvalidExponent);
        }
        let exponent = exponent.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [bare],
        ));
        Ok(Self {
            exponent,
            center: canonical_center(&center)?,
        })
    }

    /// Borrows the positive exponent α.
    pub fn exponent(&self) -> &Expr {
        &self.exponent
    }

    /// Borrows the rational center in bohr.
    pub fn center(&self) -> &[BigRational; 3] {
        &self.center
    }

    /// Returns the factor multiplying this primitive to give unit L² norm.
    ///
    /// # Errors
    /// Propagates an exact expression construction error.
    pub fn normalization_exact(&self) -> Result<Expr, IntegralError> {
        normalization_radial(&self.exponent)
    }

    /// Computes the exact overlap with another unnormalized s primitive.
    ///
    /// # Errors
    /// Propagates an exact expression construction error.
    pub fn overlap_exact(&self, other: &Self) -> Result<Expr, IntegralError> {
        let exponent_sum = &self.exponent + &other.exponent;
        let radial = overlap_radial(symrs::pi().div(&exponent_sum)?)?;
        let distance_squared: BigRational = difference(&self.center, &other.center)
            .into_iter()
            .map(|component| component.pow(2))
            .sum();
        if distance_squared.is_zero() {
            return Ok(radial);
        }
        let decay =
            (&self.exponent * &other.exponent * exact(-distance_squared)).div(&exponent_sum)?;
        Ok(radial * symrs::exp(decay))
    }
}

impl TryFrom<&CartesianGaussian<BigRational>> for SymbolicSGaussian {
    type Error = IntegralError;

    fn try_from(primitive: &CartesianGaussian<BigRational>) -> Result<Self, Self::Error> {
        if primitive.powers != [0; 3] {
            return Err(IntegralError::SymbolicAngularMomentum);
        }
        Ok(Self {
            exponent: exact(primitive.exponent.clone()),
            center: primitive.center.clone(),
        })
    }
}

/// Evaluates the overlap ⟨a|b⟩ of two unnormalized Cartesian primitives.
///
/// # Errors
/// Rejects excess total angular degree or unsupported floating-point range.
pub fn overlap(a: &CartesianGaussian, b: &CartesianGaussian) -> Result<f64, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.with_overlap_prefactor(pair.overlap(a.powers, b.powers))
}

/// Constructs the exact overlap ⟨a|b⟩ of two unnormalized Cartesian primitives.
///
/// # Errors
/// Rejects excess total angular degree or an exact expression construction error.
pub fn overlap_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
) -> Result<Expr, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.overlap_expression(pair.overlap(a.powers, b.powers))
}

fn normalization_radial(exponent: &Expr) -> Result<Expr, IntegralError> {
    let pi_power = Expr::pow_rational(symrs::pi(), rational(-3, 4))?;
    let alpha_power = Expr::pow_rational(2 * exponent, rational(3, 4))?;
    Ok(pi_power * alpha_power)
}

/// Evaluates the kinetic integral ⟨a|−∇²/2|b⟩ of two unnormalized primitives.
///
/// # Errors
/// Rejects excess total angular degree or unsupported floating-point range.
pub fn kinetic(a: &CartesianGaussian, b: &CartesianGaussian) -> Result<f64, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.with_overlap_prefactor(pair.kinetic(a.powers, b))
}

/// Constructs the exact kinetic integral ⟨a|−∇²/2|b⟩ of unnormalized primitives.
///
/// # Errors
/// Rejects excess total angular degree or an exact expression construction error.
pub fn kinetic_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
) -> Result<Expr, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.overlap_expression(pair.kinetic(a.powers, b))
}

fn check_degree<const N: usize>(powers: [CartesianPowers; N]) -> Result<u16, IntegralError> {
    let degree: u16 = powers.into_iter().map(degree).sum();
    if degree > MAX_TOTAL_ANGULAR_MOMENTUM {
        return Err(IntegralError::AngularDegree { degree });
    }
    Ok(degree)
}

fn degree(powers: CartesianPowers) -> u16 {
    powers.into_iter().map(u16::from).sum()
}

fn odd_double_factorials(powers: CartesianPowers) -> u64 {
    powers
        .into_iter()
        .flat_map(|l| (0..u64::from(l)).map(|k| 2 * k + 1))
        .product()
}

fn finite_result(value: f64) -> Result<f64, IntegralError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IntegralError::NumericRange)
    }
}

fn canonical_rational(value: BigRational) -> Option<BigRational> {
    (!value.denom().is_zero())
        .then(|| BigRational::new(value.numer().clone(), value.denom().clone()))
}

fn canonical_center(center: &[BigRational; 3]) -> Result<[BigRational; 3], IntegralError> {
    let [x, y, z] = center.clone().map(canonical_rational);
    match (x, y, z) {
        (Some(x), Some(y), Some(z)) => Ok([x, y, z]),
        _ => Err(IntegralError::InvalidGeometry),
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    use symrs::pi;
    use symrs_core::{Expr, ExprView};

    use super::pair::{exact, rational, square_root};
    use super::*;

    #[test]
    fn boys_values_and_recurrences_are_exact_at_the_origin() {
        let zero = Expr::integer(0);
        assert_eq!(boys_expr(7, zero.clone()).unwrap(), exact(rational(1, 15)));
        assert_eq!(
            boys_derivative(7, zero.clone()).unwrap(),
            exact(rational(-1, 17))
        );
        assert_eq!(boys_recurrence_rhs(7, zero).unwrap(), Expr::integer(0));
        let t = Expr::integer(2);
        let recurrence = boys_recurrence_rhs(2, t.clone()).unwrap();
        close(
            evaluate(&recurrence),
            4.0 * boys_f64(3, 2.0).unwrap(),
            2e-14,
        );
        close(
            evaluate(&boys_derivative(2, t).unwrap()),
            -boys_f64(3, 2.0).unwrap(),
            2e-14,
        );
        let x = Expr::symbol("x");
        // The symbolic form has no excluded point at the origin: 1F1 is entire.
        let symbolic = boys_expr(2, x.clone()).unwrap();
        let expected = symrs::math::hypergeometric_pfq(
            &[exact(rational(5, 2))],
            &[exact(rational(7, 2))],
            Expr::mul([Expr::integer(-1), x]),
        )
        .unwrap();
        assert_eq!(symbolic, Expr::mul([exact(rational(1, 5)), expected]));
    }

    #[test]
    fn boys_numerics_agree_with_high_precision_values_across_both_recurrence_directions() {
        // 72-digit reference arithmetic on the positive series obtained by
        // expanding exp(t(1-u²)) in the defining integral.
        for (m, t, expected) in [
            (0, 1e-14, 0.999_999_999_999_996_7),
            (7, 0.001, 0.066_607_869_445_109_68),
            (0, 1.0001, 0.746_805_186_079_177_8),
            (20, 21.0, 1.214_096_117_332_676_3e-10),
            (20, 21.000_001, 1.214_095_112_681_186_4e-10),
            (256, 257.0, 9.926_766_149_930_887e-114),
            (256, 257.000_976_562_5, 9.917_557_622_220_71e-114),
            (256, 322.0, 1.455_362_792_359_476_2e-138),
            (64, 1e3, 2.502_929_931_597_133e-106),
        ] {
            close(boys_f64(m, t).unwrap(), expected, 3e-14);
        }
        let table = boys_table_f64(17, 7.0).unwrap();
        for (m, value) in table.into_iter().enumerate() {
            close(value, boys_f64(m as u16, 7.0).unwrap(), 3e-14);
        }
        let table = boys_table_f64(3, f64::MAX).unwrap();
        assert!(table[0] > 0.0 && table[0].is_finite());
        assert_eq!(table[1..], [0.0; 3]);
    }

    #[test]
    fn exact_centered_integrals_match_closed_forms() {
        let center = [rational(0, 1), rational(0, 1), rational(0, 1)];
        let s = CartesianGaussian::new_exact(rational(1, 2), center.clone(), [0; 3]).unwrap();
        let px = CartesianGaussian::new_exact(rational(1, 2), center.clone(), [1, 0, 0]).unwrap();
        let sqrt_pi = square_root(pi()).unwrap();
        let s_scale = Expr::mul([pi(), sqrt_pi]);
        assert_eq!(overlap_exact(&s, &s).unwrap(), s_scale);
        assert!(
            overlap_exact(&s, &px)
                .unwrap()
                .as_rational()
                .is_some_and(Zero::is_zero)
        );
        assert_eq!(
            overlap_exact(&px, &px).unwrap(),
            Expr::mul([exact(rational(1, 2)), s_scale.clone()])
        );
        assert_eq!(
            kinetic_exact(&s, &s).unwrap(),
            Expr::mul([exact(rational(3, 4)), s_scale.clone()])
        );
        assert_eq!(
            kinetic_exact(&px, &px).unwrap(),
            Expr::mul([exact(rational(5, 8)), s_scale])
        );
        assert_eq!(
            nuclear_attraction_exact(&s, &s, &center, rational(1, 1)).unwrap(),
            Expr::mul([Expr::integer(-2), pi()])
        );
        assert_eq!(
            nuclear_attraction_exact(&px, &px, &center, rational(1, 1)).unwrap(),
            Expr::mul([exact(rational(-2, 3)), pi()])
        );
        let sqrt_half_pi = square_root(Expr::mul([exact(rational(1, 2)), pi()])).unwrap();
        let eri_scale = Expr::mul([pi(), pi(), sqrt_half_pi]);
        assert_eq!(
            electron_repulsion_exact(&s, &s, &s, &s).unwrap(),
            Expr::mul([Expr::integer(2), eri_scale.clone()])
        );
        assert_eq!(
            electron_repulsion_exact(&px, &s, &s, &px).unwrap(),
            Expr::mul([exact(rational(1, 6)), eri_scale])
        );
        close(
            evaluate(&px.normalization_exact().unwrap()).powi(2)
                * evaluate(&overlap_exact(&px, &px).unwrap()),
            1.0,
            2e-14,
        );
    }

    #[test]
    fn positive_symbolic_s_overlap_matches_gaussian_product_formula() {
        let exponent = Expr::symbol("a");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(exponent.clone()), true)
            .unwrap();
        let at_origin = [0, 0, 0].map(|n| rational(n, 1));
        let displaced = [1, 0, 0].map(|n| rational(n, 1));
        assert!(matches!(
            SymbolicSGaussian::new(exponent.clone(), at_origin.clone(), &Assumptions::new()),
            Err(IntegralError::InvalidExponent)
        ));
        let a = SymbolicSGaussian::new(exponent, at_origin, &assumptions).unwrap();
        let ratio = pi().div(&(2 * a.exponent())).unwrap();
        let expected = &ratio * symrs::sqrt(&ratio);
        assert_eq!(a.overlap_exact(&a).unwrap(), expected);
        assert!(!expected.domain_conditions().is_empty());
        let b = SymbolicSGaussian::new(a.exponent().clone(), displaced, &assumptions).unwrap();
        assert_eq!(a.overlap_exact(&b).unwrap(), b.overlap_exact(&a).unwrap());
        let actual = a.overlap_exact(&b).unwrap();
        let reference_a =
            CartesianGaussian::new_exact(rational(3, 2), a.center().clone(), [0; 3]).unwrap();
        let reference_b =
            CartesianGaussian::new_exact(rational(3, 2), b.center().clone(), [0; 3]).unwrap();
        let actual = symrs_core::substitute(
            &actual,
            &std::collections::HashMap::from([(Expr::symbol("a"), exact(rational(3, 2)))]),
        )
        .unwrap();
        close(
            evaluate(&actual),
            evaluate(&overlap_exact(&reference_a, &reference_b).unwrap()),
            2e-14,
        );
    }

    #[test]
    fn displaced_cartesian_coulomb_integrals_match_center_derivatives_and_symmetries() {
        let exponents = [
            rational(5, 4),
            rational(3, 4),
            rational(3, 2),
            rational(1, 2),
        ];
        let centers = [
            [rational(1, 4), rational(-1, 8), rational(1, 2)],
            [rational(-3, 8), rational(1, 4), rational(0, 1)],
            [rational(1, 2), rational(1, 8), rational(-1, 4)],
            [rational(0, 1), rational(-1, 2), rational(3, 8)],
        ];
        let nucleus = [rational(1, 8), rational(3, 8), rational(-1, 2)];
        let angular = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0; 3]];
        let [a, b, c, d] = std::array::from_fn(|i| {
            CartesianGaussian::new_exact(exponents[i].clone(), centers[i].clone(), angular[i])
                .unwrap()
        });
        let [af, bf, cf, df] = [&a, &b, &c, &d].map(as_float);
        // Differentiate the independent closed ssss formula once in A_x, B_y
        // and C_x (72-digit decimal arithmetic, central differences at h=10^-12).
        let expected_eri = -0.031_230_163_611_282_27;
        close(
            evaluate(&electron_repulsion_exact(&a, &b, &c, &d).unwrap()),
            expected_eri,
            5e-14,
        );
        for (w, x, y, z) in [
            (&af, &bf, &cf, &df),
            (&bf, &af, &df, &cf),
            (&cf, &df, &af, &bf),
        ] {
            close(electron_repulsion(w, x, y, z).unwrap(), expected_eri, 3e-14);
        }
        let dxx = CartesianGaussian::new_exact(exponents[0].clone(), centers[0].clone(), [2, 0, 0])
            .unwrap();
        let px = CartesianGaussian::new_exact(exponents[1].clone(), centers[1].clone(), [1, 0, 0])
            .unwrap();
        let [dxx_f, px_f] = [&dxx, &px].map(as_float);
        // Apply (∂²_Ax + 2α)∂_Bx/(8α²β) to the independent s-s nuclear formula.
        let expected_v = -0.017_204_816_873_325_875;
        close(
            evaluate(&nuclear_attraction_exact(&dxx, &px, &nucleus, rational(1, 1)).unwrap()),
            expected_v,
            5e-14,
        );
        close(
            nuclear_attraction(&dxx_f, &px_f, &nucleus.map(|x| x.to_f64().unwrap()), 1.0).unwrap(),
            expected_v,
            3e-14,
        );
        close(
            kinetic(&dxx_f, &px_f).unwrap(),
            kinetic(&px_f, &dxx_f).unwrap(),
            3e-14,
        );
        close(
            evaluate(&kinetic_exact(&dxx, &px).unwrap()),
            kinetic(&dxx_f, &px_f).unwrap(),
            3e-14,
        );
    }

    #[test]
    fn h2_sto3g_at_one_point_four_bohr_matches_reference_contractions() {
        // Basis Set Exchange, STO-3G v1, element H, Gaussian09 revision (2018-06-19).
        // The finite published decimals below are stored exactly, not re-fitted
        // or renormalized as a contraction. Coefficients multiply normalized primitives.
        let exponents = [
            rational(34_252_509_140, 10_000_000_000),
            rational(6_239_137_298, 10_000_000_000),
            rational(1_688_554_040, 10_000_000_000),
        ];
        let coefficients =
            [1_543_289_673, 5_353_281_423, 4_446_345_422].map(|n| rational(n, 10_000_000_000));
        let centers = [
            [rational(0, 1), rational(0, 1), rational(0, 1)],
            [rational(7, 5), rational(0, 1), rational(0, 1)],
        ];
        let [a, b] = centers.clone().map(|center| {
            exponents.each_ref().map(|alpha| {
                as_float(
                    &CartesianGaussian::new_exact(alpha.clone(), center.clone(), [0; 3]).unwrap(),
                )
            })
        });
        let weights: [_; 3] = std::array::from_fn(|i| {
            coefficients[i].to_f64().unwrap() * a[i].normalization().unwrap()
        });
        let [ca, cb] = centers.map(|center| center.map(|point| point.to_f64().unwrap()));
        // Derived independently at 72 decimal digits from the closed s-Gaussian
        // product formulas and F_0. V includes both unit-charge nuclei.
        for (left, right, s, t, v) in [
            (
                &a,
                &a,
                1.000_000_000_069_991_3,
                0.760_031_879_975_584_1,
                -1.880_440_890_522_779,
            ),
            (
                &a,
                &b,
                0.659_318_205_850_889_5,
                0.236_454_658_290_792_77,
                -1.194_834_622_053_569_7,
            ),
        ] {
            let mut contracted = [0.0; 3];
            for (u, w) in left.iter().zip(weights) {
                for (v, x) in right.iter().zip(weights) {
                    contracted[0] += w * x * overlap(u, v).unwrap();
                    contracted[1] += w * x * kinetic(u, v).unwrap();
                    contracted[2] += w
                        * x
                        * (nuclear_attraction(u, v, &ca, 1.0).unwrap()
                            + nuclear_attraction(u, v, &cb, 1.0).unwrap());
                }
            }
            for (value, expected) in contracted.into_iter().zip([s, t, v]) {
                close(value, expected, 2e-14);
            }
        }
        for (j, k, l, expected) in [
            (&a, &a, &a, 0.774_605_944_319_918_9),
            (&a, &a, &b, 0.444_107_658_953_352_16),
            (&a, &b, &b, 0.569_675_926_551_623_1),
            (&b, &a, &b, 0.297_028_541_222_628),
        ] {
            let mut contracted = 0.0;
            for (a, wa) in a.iter().zip(weights) {
                for (b, wb) in j.iter().zip(weights) {
                    for (c, wc) in k.iter().zip(weights) {
                        for (d, wd) in l.iter().zip(weights) {
                            contracted +=
                                wa * wb * wc * wd * electron_repulsion(a, b, c, d).unwrap();
                        }
                    }
                }
            }
            close(contracted, expected, 2e-14);
        }
    }

    #[test]
    fn invalid_inputs_and_resource_limits_have_typed_errors() {
        assert!(matches!(
            CartesianGaussian::new(-1.0, [0.0; 3], [0; 3]),
            Err(IntegralError::InvalidExponent)
        ));
        assert!(matches!(
            CartesianGaussian::new(1.0, [0.0, f64::INFINITY, 0.0], [0; 3]),
            Err(IntegralError::InvalidGeometry)
        ));
        let a = CartesianGaussian::new(1.0, [0.0; 3], [16, 0, 0]).unwrap();
        assert!(matches!(
            overlap(&a, &a),
            Err(IntegralError::AngularDegree { degree: 32 })
        ));
        assert!(matches!(
            boys_f64(0, -0.1),
            Err(IntegralError::InvalidBoysArgument)
        ));
        assert!(matches!(
            boys_table_f64(257, 0.0),
            Err(IntegralError::BoysOrder { order: 257 })
        ));
        assert!(matches!(
            nuclear_attraction(
                &a,
                &CartesianGaussian::new(1.0, [0.0; 3], [0; 3]).unwrap(),
                &[0.0; 3],
                f64::NAN
            ),
            Err(IntegralError::InvalidGeometry)
        ));
    }

    fn as_float(primitive: &CartesianGaussian<BigRational>) -> CartesianGaussian {
        CartesianGaussian::new(
            primitive.exponent().to_f64().unwrap(),
            primitive.center().clone().map(|x| x.to_f64().unwrap()),
            primitive.powers(),
        )
        .unwrap()
    }

    // The general numeric evaluator does not handle non-integer rational powers
    // or prove that Pi is in the real sqrt domain. Evaluate only the closed forms
    // built from positive rational data and Pi in these tests.
    fn evaluate(expression: &Expr) -> f64 {
        match expression.view() {
            ExprView::Rational(r) => r.to_f64().unwrap(),
            ExprView::Add(terms) => terms.iter().map(evaluate).sum(),
            ExprView::Mul(factors) => factors.iter().map(evaluate).product(),
            ExprView::Pow { base, exponent } => evaluate(base).powi(exponent.to_i32().unwrap()),
            ExprView::RationalPow { base, exponent } => {
                evaluate(base).powf(exponent.to_f64().unwrap())
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi", []) => std::f64::consts::PI,
                ("sqrt", [x]) => evaluate(x).sqrt(),
                ("exp", [x]) => evaluate(x).exp(),
                ("erf", [x]) => symrs::math::eval_erf_f64(evaluate(x)).unwrap(),
                _ => panic!("unexpected exact integral function: {expression}"),
            },
            _ => panic!("unexpected exact integral expression: {expression}"),
        }
    }

    #[track_caller]
    fn close(value: f64, expected: f64, relative_tolerance: f64) {
        assert!(
            (value - expected).abs() <= expected.abs() * relative_tolerance,
            "{value:.17e} != {expected:.17e}"
        );
    }
}
