//! Exact scalar Kronecker–Eisenstein coefficients and Fay trisecant identities.
//!
//! The conventions are periods `1, τ`, `q = exp(2πiτ)`, and
//! `F(z, η) = θ₁′(0) θ₁(z + η) / (θ₁(z) θ₁(η))`. The auxiliary coefficient
//! API uses `a = 2πiη` and `Z = exp(2πiz)` to avoid transcendental scalars:
//! `F(z, a/(2πi))/(2πi) = Σ_{n≥0} a^(n−1) g_n(Z, q)`.
//! Thus `g_n` is the usual `g^(n)(z, τ)` divided by `(2πi)^n`.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionError, UniPolynomial};
use symrs_core::Symbol;
use thiserror::Error;

/// Errors in exact Fourier–Laurent coefficient extraction.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum FayError {
    /// The requested integer power of `q` exceeds the supported working range.
    #[error("q degree {degree} exceeds the limit of {MAX_Q_DEGREE}")]
    QDegreeTooLarge { degree: u16 },
    /// The requested Kronecker weight exceeds the supported working range.
    #[error("Kronecker weight {weight} exceeds the limit of {MAX_WEIGHT}")]
    WeightTooLarge { weight: u32 },
    /// The regularized relation starts at auxiliary total degree one.
    #[error("at least one auxiliary degree must be positive")]
    ZeroAuxiliaryDegree,
    /// An exact Laurent coefficient could not be converted to a rational function.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
}

/// A rational linear combination of the three products in Fay’s identity.
///
/// The products, in order, are `F(x,a)F(y,b)`, `F(x−y,a)F(y,a+b)`, and
/// `F(y−x,b)F(x,a+b)`. [`Default`] assigns the signed weights `(1, −1, −1)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FayRelation([BigRational; 3]);

impl Default for FayRelation {
    fn default() -> Self {
        Self([BigRational::one(), -BigRational::one(), -BigRational::one()])
    }
}

impl FayRelation {
    /// Forms a candidate identity by assigning signed weights to the three products.
    #[must_use]
    pub fn new(coefficients: [BigRational; 3]) -> Self {
        Self(coefficients)
    }

    /// Checks the meromorphic identity for generic arguments, without truncation.
    ///
    /// The proof treats `x` as variable. Each factor is 1-periodic in its first
    /// slot, has multiplier `exp(−2πiη)` under translation by `τ`, and has
    /// residue 1 at the origin. This checks the common nontrivial multiplier and
    /// adds the signed residues at the two possible pole classes `x=0,y`.
    /// An entire 1-periodic difference then has a Fourier expansion; no mode
    /// has the required `τ` multiplier unless `a` is in the period lattice.
    /// The resulting identity is meromorphic, not a pointwise test at poles.
    #[must_use]
    pub fn verify_trisecant(&self) -> bool {
        let mut residues = BTreeMap::<_, BigRational>::new();
        for ([left, right], coefficient) in FAY_PRODUCTS.into_iter().zip(&self.0) {
            if coefficient.is_zero() {
                continue;
            }
            let multiplier = linear_combination(
                left.spatial[0],
                left.auxiliary,
                right.spatial[0],
                right.auxiliary,
            );
            if multiplier != ALPHA {
                return false;
            }
            for (singular, regular) in [(left, right), (right, left)] {
                let [slope, shift] = singular.spatial;
                if slope != 0 {
                    let pole = -shift / slope;
                    let at_pole = regular.spatial[0] * pole + regular.spatial[1];
                    let residue = residues
                        .entry((pole, at_pole, regular.auxiliary))
                        .or_default();
                    *residue += coefficient * BigInt::from(slope);
                }
            }
        }
        residues.values().all(Zero::is_zero)
    }

    /// Checks a coefficient of the regularized Fay relation over `Q(X,Y)`.
    ///
    /// This extracts `[q^q_degree a^alpha_degree b^beta_degree]` after replacing
    /// `F` by its scaled generating function and multiplying the relation by
    /// `ab(a+b)`. The spatial variables `X=exp(2πix)` and `Y=exp(2πiy)` are
    /// independent indeterminates. This check is exact at the requested indices;
    /// for the whole identity use [`Self::verify_trisecant`].
    ///
    /// # Errors
    ///
    /// Returns an error if `q_degree > 64` or if `alpha_degree + beta_degree`
    /// is outside `1..=33` (the contributing Kronecker weights are at most 32).
    pub fn verify_coefficient(
        &self,
        q_degree: u16,
        alpha_degree: u16,
        beta_degree: u16,
    ) -> Result<bool, FayError> {
        let total = u32::from(alpha_degree) + u32::from(beta_degree);
        let weight = total.checked_sub(1).ok_or(FayError::ZeroAuxiliaryDegree)?;
        let weight = checked_weight(weight, q_degree)?;
        let expansion = KroneckerExpansion::new(weight);
        let coefficients: Vec<Vec<_>> = (0..=weight)
            .map(|w| (0..=q_degree).map(|q| expansion.cleared(w, q)).collect())
            .collect();
        let mut residual = BTreeMap::new();
        for (factors, scale) in FAY_PRODUCTS.into_iter().zip(&self.0) {
            if scale.is_zero() {
                continue;
            }
            let multiplier = spatial_multiplier(factors);
            for left_weight in 0..=weight {
                let right_weight = weight - left_weight;
                let auxiliary =
                    auxiliary_coefficient(factors, left_weight, right_weight, alpha_degree);
                if auxiliary.is_zero() {
                    continue;
                }
                let scale = scale * auxiliary;
                let left = &coefficients[usize::from(left_weight)];
                let right = &coefficients[usize::from(right_weight)];
                for (left, right) in left.iter().zip(right.iter().rev()) {
                    accumulate_product(&mut residual, factors, left, right, &scale, &multiplier);
                }
            }
        }
        Ok(residual.values().all(Zero::is_zero))
    }
}

/// Extracts `[q^q_degree] g_weight(Z,q)` as an exact rational function in `Z`.
///
/// Supply `exponential` as the symbol for `Z = exp(2πiz)`. The coefficient
/// is normalized by `(2πi)^weight` relative to the unscaled Kronecker function.
/// The `q` powers here are integer powers of `exp(2πiτ)`.
///
/// # Errors
///
/// Returns an error for `weight > 32`, `q_degree > 64`, or a failure to construct
/// the exact rational function.
pub fn kronecker_q_coefficient(
    weight: u16,
    q_degree: u16,
    exponential: &Symbol,
) -> Result<RationalFunction, FayError> {
    let weight = checked_weight(u32::from(weight), q_degree)?;
    let mut coefficient = KroneckerExpansion::new(weight).cleared(weight, q_degree);
    if coefficient.is_empty() {
        return Ok(RationalFunction::zero());
    }
    let extent = i64::from(q_degree);
    let numerator = UniPolynomial::from_coefficients(
        (-extent..=extent + 1).map(|power| coefficient.remove(&power).unwrap_or_default()),
    );
    let denominator = UniPolynomial::from_coefficients((-extent..=1).map(|power| match power {
        0 => -BigRational::one(),
        1 => BigRational::one(),
        _ => BigRational::zero(),
    }));
    Ok(numerator.to_rational_function(&denominator, exponential)?)
}

const MAX_Q_DEGREE: u16 = 64;
const MAX_WEIGHT: u16 = 32;

fn checked_weight(weight: u32, q_degree: u16) -> Result<u16, FayError> {
    if q_degree > MAX_Q_DEGREE {
        return Err(FayError::QDegreeTooLarge { degree: q_degree });
    }
    u16::try_from(weight)
        .ok()
        .filter(|&value| value <= MAX_WEIGHT)
        .ok_or(FayError::WeightTooLarge { weight })
}

#[derive(Clone, Copy)]
struct Factor {
    spatial: Powers,
    auxiliary: Powers,
}

impl Factor {
    const fn new(spatial: Powers, auxiliary: Powers) -> Self {
        Self { spatial, auxiliary }
    }
}

type Powers = [i64; 2];
const X: Powers = [1, 0];
const Y: Powers = [0, 1];
const X_OVER_Y: Powers = [1, -1];
const Y_OVER_X: Powers = [-1, 1];
const SPATIAL: [Powers; 4] = [X, Y, X_OVER_Y, Y_OVER_X];
const ALPHA: Powers = [1, 0];
const BETA: Powers = [0, 1];
const ALPHA_PLUS_BETA: Powers = [1, 1];
const AUXILIARY: [Powers; 3] = [ALPHA, BETA, ALPHA_PLUS_BETA];
const FAY_PRODUCTS: [[Factor; 2]; 3] = [
    [Factor::new(X, ALPHA), Factor::new(Y, BETA)],
    [
        Factor::new(X_OVER_Y, ALPHA),
        Factor::new(Y, ALPHA_PLUS_BETA),
    ],
    [Factor::new(Y_OVER_X, BETA), Factor::new(X, ALPHA_PLUS_BETA)],
];

fn linear_combination(a: i64, v: Powers, b: i64, w: Powers) -> Powers {
    [a * v[0] + b * w[0], a * v[1] + b * w[1]]
}

fn spatial_multiplier([left, right]: [Factor; 2]) -> Vec<(Powers, i8)> {
    // Every coefficient carries one Z−1 denominator per factor. Multiply by
    // the missing binomials in the common denominator over all spatial slots.
    let mut terms = vec![([0, 0], 1)];
    for powers in SPATIAL
        .into_iter()
        .filter(|p| *p != left.spatial && *p != right.spatial)
    {
        let shifted: Vec<_> = terms
            .iter()
            .map(|&(term, sign)| (linear_combination(1, term, 1, powers), sign))
            .collect();
        for (_, sign) in &mut terms {
            *sign = -*sign;
        }
        terms.extend(shifted);
    }
    terms
}

fn auxiliary_coefficient(
    [left, right]: [Factor; 2],
    left_weight: u16,
    right_weight: u16,
    alpha_degree: u16,
) -> BigInt {
    let mut coefficient = BigInt::zero();
    for missing in AUXILIARY
        .into_iter()
        .filter(|a| *a != left.auxiliary && *a != right.auxiliary)
    {
        for extra in 0..=alpha_degree.min(1) {
            let scale = power_coefficient(missing, 1, extra);
            let degree = alpha_degree - extra;
            for split in degree.saturating_sub(right_weight)..=degree.min(left_weight) {
                coefficient += &scale
                    * power_coefficient(left.auxiliary, left_weight, split)
                    * power_coefficient(right.auxiliary, right_weight, degree - split);
            }
        }
    }
    coefficient
}

fn power_coefficient(linear: Powers, weight: u16, index: u16) -> BigInt {
    match linear {
        ALPHA => u8::from(index == weight).into(),
        BETA => u8::from(index == 0).into(),
        _ => {
            let index = index.min(weight - index);
            (0..index).fold(BigInt::one(), |value, k| {
                value * BigInt::from(weight - k) / BigInt::from(k + 1)
            })
        }
    }
}

fn accumulate_product(
    residual: &mut BTreeMap<Powers, BigRational>,
    [left_factor, right_factor]: [Factor; 2],
    left: &LaurentNumerator,
    right: &LaurentNumerator,
    scale: &BigRational,
    multiplier: &[(Powers, i8)],
) {
    for (&l, a) in left {
        for (&r, b) in right {
            let powers = linear_combination(l, left_factor.spatial, r, right_factor.spatial);
            let value = scale * a * b;
            for &(shift, sign) in multiplier {
                let entry = residual
                    .entry(linear_combination(1, powers, 1, shift))
                    .or_default();
                if sign == 1 {
                    *entry += &value;
                } else {
                    *entry -= &value;
                }
            }
        }
    }
}

// Sparse numerator relative to the fixed denominator Z−1.
type LaurentNumerator = BTreeMap<i64, BigRational>;

struct KroneckerExpansion {
    bernoulli: Vec<BigRational>,
    inverse_factorials: Vec<BigRational>,
}

impl KroneckerExpansion {
    fn new(weight: u16) -> Self {
        let inverse_factorials: Vec<_> = std::iter::once(BigRational::one())
            .chain((1..=weight + 1).scan(BigInt::one(), |factorial, i| {
                *factorial *= BigInt::from(i);
                Some(BigRational::new(BigInt::one(), factorial.clone()))
            }))
            .collect();
        // Invert (exp(a)−1)/a; bernoulli[n] is B_n/n!.
        let mut bernoulli = vec![BigRational::one()];
        for n in 1..=usize::from(weight) {
            let coefficient = bernoulli
                .iter()
                .zip(inverse_factorials[2..=n + 1].iter().rev())
                .map(|(a, b)| a * b)
                .sum::<BigRational>();
            bernoulli.push(-coefficient);
        }
        Self {
            bernoulli,
            inverse_factorials,
        }
    }

    fn cleared(&self, weight: u16, q_degree: u16) -> LaurentNumerator {
        // The scaled Fourier formula is (Z+1)/(2(Z−1)) + 1/(exp(a)−1) + 1/2
        // − Σ_{m,n≥1} q^(mn) [Z^m exp(na) − Z^(−m) exp(−na)].
        if q_degree == 0 {
            if weight == 1 {
                let half = BigRational::new(1.into(), 2.into());
                return BTreeMap::from([(0, half.clone()), (1, half)]);
            }
            let constant = &self.bernoulli[usize::from(weight)];
            return if constant.is_zero() {
                BTreeMap::new()
            } else {
                BTreeMap::from([(0, -constant), (1, constant.clone())])
            };
        }
        let Some(degree) = weight.checked_sub(1) else {
            return BTreeMap::new();
        };
        let mut terms = BTreeMap::<_, BigRational>::new();
        for m in (1..=q_degree).filter(|m| q_degree.is_multiple_of(*m)) {
            let m_i64 = i64::from(m);
            let n = BigInt::from(q_degree / m);
            let value = &self.inverse_factorials[usize::from(degree)] * n.pow(u32::from(degree));
            let reflected = if degree.is_multiple_of(2) {
                value.clone()
            } else {
                -&value
            };
            for (power, coefficient) in [(m_i64, -value), (-m_i64, reflected)] {
                *terms.entry(power + 1).or_default() += &coefficient;
                *terms.entry(power).or_default() -= coefficient;
            }
        }
        terms.retain(|_, coefficient| !coefficient.is_zero());
        terms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_generic_poles_with_exact_candidate_weights() {
        assert!(FayRelation::default().verify_trisecant());

        let scale = BigRational::new(2.into(), 7.into());
        let scaled = FayRelation::new([scale.clone(), -&scale, -scale]);
        assert!(scaled.verify_trisecant());

        let wrong_sign =
            FayRelation::new([BigRational::one(), -BigRational::one(), BigRational::one()]);
        assert!(!wrong_sign.verify_trisecant());
    }

    #[test]
    fn extracts_trigonometric_and_positive_q_kronecker_coefficients() -> Result<(), FayError> {
        let symbol = Symbol::new("Z");
        let z = RationalFunction::variable(symbol.clone());
        let one = RationalFunction::one();
        let half = RationalFunction::from_rational(BigRational::new(1.into(), 2.into()));
        let trig = z.add(&one)?.mul(&half)?.div(&z.sub(&one)?)?;
        assert_eq!(kronecker_q_coefficient(0, 0, &symbol)?, one);
        assert_eq!(
            kronecker_q_coefficient(0, 1, &symbol)?,
            RationalFunction::zero()
        );
        assert_eq!(kronecker_q_coefficient(1, 0, &symbol)?, trig);
        assert_eq!(
            kronecker_q_coefficient(2, 0, &symbol)?.as_rational(),
            Some(BigRational::new(1.into(), 12.into())),
        );
        assert_eq!(
            kronecker_q_coefficient(4, 0, &symbol)?.as_rational(),
            Some(BigRational::new((-1).into(), 720.into())),
        );
        assert_eq!(
            kronecker_q_coefficient(3, 0, &symbol)?,
            RationalFunction::zero()
        );

        let inv_z = z.reciprocal()?;
        let q1_weight1 = inv_z.sub(&z)?;
        assert_eq!(kronecker_q_coefficient(1, 1, &symbol)?, q1_weight1);
        assert_eq!(
            kronecker_q_coefficient(3, 1, &symbol)?,
            q1_weight1.mul(&half)?
        );
        let q2_weight2 = z
            .add(&inv_z)?
            .add(&z)?
            .add(&inv_z)?
            .add(&z.pow(2)?)?
            .add(&inv_z.pow(2)?)?
            .neg();
        assert_eq!(kronecker_q_coefficient(2, 2, &symbol)?, q2_weight2);
        Ok(())
    }

    #[test]
    fn cancels_fixed_auxiliary_coefficients_at_several_q_orders() -> Result<(), FayError> {
        let relation = FayRelation::default();
        for q in 0..=6 {
            for degree in 1..=7 {
                for a in 0..=degree {
                    assert!(
                        relation.verify_coefficient(q, a, degree - a)?,
                        "q={q}, a={a}, total={degree}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_nonzero_residuals_at_trigonometric_and_positive_q_orders() -> Result<(), FayError> {
        let missing_term =
            FayRelation::new([BigRational::one(), -BigRational::one(), BigRational::zero()]);
        assert!(!missing_term.verify_trisecant());
        assert!(!missing_term.verify_coefficient(0, 2, 1)?);
        assert!(!missing_term.verify_coefficient(1, 2, 1)?);
        Ok(())
    }

    #[test]
    fn reports_unsupported_orders_without_truncating_the_request() {
        let relation = FayRelation::default();
        assert_eq!(
            relation.verify_coefficient(0, 0, 0),
            Err(FayError::ZeroAuxiliaryDegree)
        );
        assert_eq!(
            relation.verify_coefficient(65, 1, 1),
            Err(FayError::QDegreeTooLarge { degree: 65 })
        );
        assert_eq!(
            relation.verify_coefficient(0, u16::MAX, u16::MAX),
            Err(FayError::WeightTooLarge {
                weight: 2 * u32::from(u16::MAX) - 1
            })
        );
    }
}
