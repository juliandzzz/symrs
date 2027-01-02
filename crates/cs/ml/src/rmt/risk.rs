//! Exact ridge risk, Gaussian Stein coefficients, and centered random features.
//!
//! # Random-feature ensemble and covariance limit
//!
//! Let the rows `w_j` of `W` be independent uniform directions on the unit
//! sphere in `R^d`. Conditional on `W`, train and test covariates are fresh
//! `x ~ N(0,I_d)`, with responses `x^T β + ε` for a deterministic real teacher
//! `β` and independent centered noise of variance `ν`. For a fixed real
//! polynomial `f`, the nonlinear features are `z_j(x) = f(w_j^T x) - E f(G)`
//! (`G ~ N(0,1)`). The Gaussian surrogate uses `z(x) = a W x + sqrt(v) η`,
//! where `a = E f′(G)`, `v = E[(f(G) - E f(G) - aG)^2]`, and `η ~ N(0,I_p)`
//! is independent of `x`, the label noise, and the other rows’ draws.
//! Features are not divided by `sqrt(p)` in either train or test. With `n`
//! training rows the objective is `||y - Fθ||²/n + λ||θ||²`.
//! Neither design has an additional `1/sqrt(p)` scaling. The Gaussian lift
//! uses `z_G(x) = a W x + sqrt(v) η`, where `a = E f′(G)`, `v` is the
//! nonlinear residual variance, and a fresh `η ~ N(0,I_p)` is independent
//! of every covariate and label noise.
//!
//! In the Hermite expansion `f = Σ a_k He_k`, if `a_2 = 0`, the nonlinear
//! held-out covariance `C` and surrogate covariance `C_G` have equal diagonal.
//! For `j != k`, their difference is bounded in absolute value by
//! `v |w_j^T w_k|³`. The sixth moment of an inner product of independent
//! unit directions is `15/[d(d+2)(d+4)]` (the sixth moment of one spherical
//! coordinate, obtained from its squared beta law). Thus
//! `E ||C - C_G||_F² ≤ 15 p(p-1) v²/[d(d+2)(d+4)]`.
//!
//! If `p/d` and `n/d` converge to positive finite constants, `λ > 0` is
//! fixed, and `||β||` and `ν` are bounded, replacing only the held-out
//! covariance by `C_G` changes each term of the conditional nonlinear ridge
//! risk by `O(d^-1/2)` in mean absolute error. In fact the ridge map
//! `R = (F^T F + nλ I)^-1 F^T` satisfies `||R||² ≤ 1/(4nλ)`.
//! The respective errors are bounded by `||C - C_G|| ||R y₀||²` and
//! `ν ||C - C_G|| p/(4nλ)`, with `E[||y₀||² | W] = n||β||²`
//! for noiseless training labels `y₀`. This is a held-out covariance
//! approximation with the **original training design**, not a theorem
//! replacing the nonlinear training design or its whole risk by the Gaussian
//! surrogate. No such transfer is asserted, or covariance limit for `a_2 ≠ 0`.
//! A distinct ensemble below gives full risk equivalence with a matched Gaussian
//! surrogate: orthonormal directions in the teacher’s orthogonal complement.
//! See [`GaussianActivation::orthonormal_projection_ridge_limit`].

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::SymbolicMatrixError;
use symrs::{Expr, ExprError, Polynomial, SymbolicExprMatrix};
use thiserror::Error;

/// Maximum degree for the exact polynomial-to-Hermite conversion.
pub const MAX_ACTIVATION_DEGREE: u32 = 32;

/// An inadmissible exact input or a failure of the underlying symbolic operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RiskError {
    #[error("{0} must be strictly positive")]
    Nonpositive(&'static str),
    #[error("{0} must be nonnegative")]
    Negative(&'static str),
    #[error("activation must be a univariate polynomial")]
    MultivariateActivation,
    #[error("activation degree {0} exceeds {MAX_ACTIVATION_DEGREE}")]
    ActivationDegree(u32),
    #[error("correlation must be in [-1, 1]")]
    InvalidCorrelation,
    #[error("direction row {0} does not have unit norm")]
    NonUnitDirection(usize),
    #[error("incompatible or empty {0}")]
    Shape(&'static str),
    #[error(
        "the isotropic Gaussian surrogate requires a zero linear coefficient and positive residual variance"
    )]
    NonIsotropicSurrogate,
    #[error("orthonormal projection risk requires a nonconstant activation")]
    ConstantActivation,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Signal prediction error, excluding fresh test label noise.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RidgeRisk {
    /// Squared prediction error of the noise-averaged fit, integrated over the test draw.
    pub squared_bias: Expr,
    /// Prediction variance from the centered fluctuations of the training labels.
    pub variance: Expr,
}

impl RidgeRisk {
    /// Sum of squared bias and variance. Add test noise variance for noisy-label prediction.
    #[must_use]
    pub fn total(&self) -> Expr {
        &self.squared_bias + &self.variance
    }
}

/// Isotropic Gaussian ridge limit and the Stieltjes quantities used to construct it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IsotropicRidgeLimit {
    /// `m(-λ)` for `m(z) = ∫(t-z)^-1 dMP_γ(t)`.
    pub stieltjes: Expr,
    /// `m′(-λ) = ∫(t+λ)^-2 dMP_γ(t)`, the derivative in `z`, not in `λ`.
    pub stieltjes_derivative: Expr,
    /// Out-of-sample risk components for signal prediction.
    pub risk: RidgeRisk,
}

/// Exact Stein decomposition of a rational univariate polynomial on `G ~ N(0,1)`.
///
/// `f(G) = E f(G) + E f′(G) G + r(G)`, with `E r(G) = E[G r(G)] = 0`.
/// This follows from Gaussian integration by parts; it does not make `r(G)`
/// independent of `G` or Gaussian.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaussianActivation {
    mean: BigRational,
    linear_coefficient: BigRational,
    nonlinear_spectrum: Vec<BigRational>,
}

/// Which held-out law to use with a given training design.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FeatureTestLaw {
    /// Exactly centered polynomial features of a Gaussian test covariate.
    Nonlinear,
    /// Exact Gaussian surrogate test law, also usable for covariance replacement only.
    GaussianSurrogate,
}

/// Held-out second moments conditional on the feature directions and linear teacher.
#[derive(Clone, Debug)]
pub struct RandomFeaturePopulation<'a> {
    activation: &'a GaussianActivation,
    gram: SymbolicExprMatrix,
    projected_teacher: SymbolicExprMatrix,
    signal_power: Expr,
}

/// Limits for isotropic Gaussian ridge with `d/n → γ ∈ (0,∞)` and fixed `λ > 0`.
///
/// Training covariates have iid `N(0,1)` entries; fresh covariates have
/// covariance `I_d`. A deterministic teacher satisfies `||β||² → signal_power`.
/// The objective is `||y-Xβ̂||²/n + λ||β̂||²`, and the label noise is independent
/// and centered, with covariance `noise_variance I_n`. Conditional on `X`, the
/// squared bias and variance for predicting the signal converge almost surely
/// to the returned components. The law `MP_γ` is normalized by `d` (including
/// its zero eigenvalue atom for `γ > 1`). Writing `S = X^T X/n`, squared bias
/// uses the Gaussian orthogonal-invariance limit of `β^T(S+λI)^-2 β`; variance
/// uses `Tr[S(S+λI)^-2]/n`. Both are bounded resolvent statistics at fixed λ.
///
/// Nonrational inputs have the same real theorem domain: positive aspect ratio
/// and penalty, nonnegative signal power and noise variance. Signs of general
/// symbolic inputs are assumptions, not CAS proofs.
///
/// # Errors
/// Returns an error for an inadmissible rational parameter or an expression
/// construction rejected by the symbolic kernel.
pub fn isotropic_ridge_limit(
    aspect_ratio: &Expr,
    penalty: &Expr,
    signal_power: &Expr,
    noise_variance: &Expr,
) -> Result<IsotropicRidgeLimit, RiskError> {
    require_positive(aspect_ratio, "aspect ratio")?;
    require_positive(penalty, "penalty")?;
    require_nonnegative(signal_power, "signal power")?;
    require_nonnegative(noise_variance, "noise variance")?;

    // The positive root of γλm² + (λ + 1 - γ)m - 1 = 0, rationalized.
    let b = penalty + 1 - aspect_ratio;
    let discriminant = &b * &b + aspect_ratio * penalty * 4;
    let root = Expr::pow_rational(discriminant, BigRational::new(1.into(), 2.into()))?;
    let stieltjes = Expr::integer(2).div(&(b + &root))?;
    let stieltjes_derivative = (&stieltjes * (aspect_ratio * &stieltjes + 1)).div(&root)?;
    let risk = RidgeRisk {
        squared_bias: signal_power * penalty * penalty * &stieltjes_derivative,
        variance: noise_variance * aspect_ratio * (&stieltjes - penalty * &stieltjes_derivative),
    };
    Ok(IsotropicRidgeLimit {
        stieltjes,
        stieltjes_derivative,
        risk,
    })
}

impl GaussianActivation {
    /// Converts a rational polynomial to its exact Gaussian decomposition.
    ///
    /// The one polynomial variable, if any, is the standard normal argument.
    /// Use [`Polynomial::from_expr`] to accept exact symbolic input.
    ///
    /// # Errors
    /// Returns an error for a multivariate polynomial or degree above
    /// [`MAX_ACTIVATION_DEGREE`].
    pub fn from_polynomial(polynomial: &Polynomial) -> Result<Self, RiskError> {
        if polynomial.variables().len() > 1 {
            return Err(RiskError::MultivariateActivation);
        }
        let mut hermite = vec![BigRational::zero(); MAX_ACTIVATION_DEGREE as usize + 1];
        for (powers, coefficient) in polynomial.terms() {
            let degree = powers.first().copied().unwrap_or(0);
            if degree > MAX_ACTIVATION_DEGREE {
                return Err(RiskError::ActivationDegree(degree));
            }
            add_normal_monomial(&mut hermite, degree, coefficient);
        }
        let mut factorial = BigInt::one();
        let nonlinear_spectrum = hermite
            .iter()
            .enumerate()
            .skip(2)
            .map(|(degree, coefficient)| {
                factorial *= degree;
                coefficient * coefficient * &factorial
            })
            .collect::<Vec<_>>();
        let nonzero_end = nonlinear_spectrum
            .iter()
            .rposition(|weight| !weight.is_zero())
            .map_or(0, |index| index + 1);
        Ok(Self {
            mean: hermite[0].clone(),
            linear_coefficient: hermite[1].clone(),
            nonlinear_spectrum: nonlinear_spectrum[..nonzero_end].to_vec(),
        })
    }

    /// `E[f(G)]` for a standard normal argument.
    #[must_use]
    pub fn mean(&self) -> &BigRational {
        &self.mean
    }

    /// `E[G f(G)] = E[f′(G)]` for a standard normal argument.
    #[must_use]
    pub fn linear_coefficient(&self) -> &BigRational {
        &self.linear_coefficient
    }

    /// `E[r(G)^2]`, the variance of the nonlinear Stein residual.
    #[must_use]
    pub fn residual_variance(&self) -> BigRational {
        self.nonlinear_spectrum.iter().sum()
    }

    /// Whether this activation has no `He_2` term and so meets the held-out
    /// covariance limit’s activation hypothesis.
    #[must_use]
    pub fn has_no_quadratic_hermite_term(&self) -> bool {
        self.nonlinear_spectrum.first().is_none_or(Zero::is_zero)
    }

    /// Exact `Cov(f(G), f(H))` for a standard jointly Gaussian pair with
    /// real correlation `ρ`. The joint Hermite moment is
    /// `E[He_j(G) He_k(H)] = 1_{j=k} k! ρ^k`.
    ///
    /// # Errors
    /// Returns an error for a rational `ρ` outside `[-1,1]`; symbolic `ρ`
    /// is assumed to belong to that interval.
    pub fn centered_covariance(&self, correlation: &Expr) -> Result<Expr, RiskError> {
        if correlation
            .as_rational()
            .is_some_and(|value| value.abs() > BigRational::one())
        {
            return Err(RiskError::InvalidCorrelation);
        }
        Ok(self.covariance_at(correlation))
    }

    /// Limit of the **Gaussian surrogate** risk when `a = 0` and `v > 0`.
    ///
    /// This includes genuine nonlinear activations such as `He_3`. In the
    /// surrogate, `F = sqrt(v) Z` with iid standard Gaussian `Z`, and the
    /// training labels are independent of `F` with variance `||β||² + ν`.
    /// The fresh signal is unpredictable from the test features, leaving
    /// irreducible squared bias `||β||²` and the MP variance term at penalty
    /// `λ/v` and aspect ratio `p/n`. The limit conditions and real parameter
    /// domain are those of [`isotropic_ridge_limit`] (with `p` features).
    ///
    /// # Errors
    /// Returns an error for a nonzero linear coefficient, zero residual variance,
    /// an inadmissible rational parameter, or an expression-construction failure.
    pub fn isotropic_gaussian_surrogate_limit(
        &self,
        feature_aspect_ratio: &Expr,
        penalty: &Expr,
        signal_power: &Expr,
        noise_variance: &Expr,
    ) -> Result<RidgeRisk, RiskError> {
        let residual = self.residual_variance();
        if !self.linear_coefficient.is_zero() || residual.is_zero() {
            return Err(RiskError::NonIsotropicSurrogate);
        }
        independent_response_ridge_limit(
            feature_aspect_ratio,
            penalty,
            signal_power,
            noise_variance,
            &rational_expr(residual),
        )
    }

    /// Common full nonlinear and Gaussian-surrogate limit for an orthonormal frame
    /// with the teacher in its kernel. This is not the independent-sphere ensemble.
    ///
    /// Let `p ≤ d − 1` and sample a uniform `p`-row orthonormal frame `W` in
    /// `β`’s orthogonal complement (any fixed hyperplane if `β = 0`). With
    /// fresh Gaussian covariates as above, `Wx ~ N(0,I_p)` is independent of
    /// `x^T β`, even conditional on `W`. Therefore the centered polynomial
    /// entries of the training design are iid, independent of all training
    /// responses, of variance `s² = a² + v > 0`, and have finite moments of
    /// every order. The Gaussian surrogate `aWx + sqrt(v)η` has iid
    /// `N(0,s²)` entries and the same independence.
    ///
    /// When `p/n → γ ∈ (0,∞)` with fixed `λ > 0` and `||β||² → signal_power`,
    /// condition on the feature design and integrate out the full training
    /// responses, including the independent training signal. The fresh
    /// signal is unpredictable from the test features. Its squared bias is
    /// `||β||²`; the training-response variance `||β||² + ν` multiplies an MP
    /// trace at effective penalty `λ/s²`. The iid-entry MP theorem gives the
    /// same almost sure limit of that trace for both designs.
    ///
    /// # Errors
    /// Returns an error for a constant activation, an inadmissible rational
    /// parameter, or an expression-construction failure. Symbolic parameters
    /// have the domain of [`isotropic_ridge_limit`].
    pub fn orthonormal_projection_ridge_limit(
        &self,
        feature_aspect_ratio: &Expr,
        penalty: &Expr,
        signal_power: &Expr,
        noise_variance: &Expr,
    ) -> Result<RidgeRisk, RiskError> {
        let feature_variance = self.linear_variance() + rational_expr(self.residual_variance());
        if feature_variance.is_zero() {
            return Err(RiskError::ConstantActivation);
        }
        independent_response_ridge_limit(
            feature_aspect_ratio,
            penalty,
            signal_power,
            noise_variance,
            &feature_variance,
        )
    }

    fn linear_variance(&self) -> Expr {
        rational_expr(&self.linear_coefficient * &self.linear_coefficient)
    }

    fn covariance_at(&self, correlation: &Expr) -> Expr {
        let residual = self
            .nonlinear_spectrum
            .iter()
            .rev()
            .fold(Expr::integer(0), |tail, weight| {
                correlation * tail + rational_expr(weight.clone())
            });
        correlation * (self.linear_variance() + correlation * residual)
    }
}

impl<'a> RandomFeaturePopulation<'a> {
    /// Constructs the population moments from `p × d` directions and a `d × 1` teacher.
    ///
    /// Exact finite-sample formulas require real entries and unit direction
    /// rows, not independent or random directions. Symbolic entries are assumed
    /// to satisfy the real unit-row/teacher domain.
    ///
    /// # Errors
    /// Returns an error for incompatible shapes, empty directions, a rational
    /// squared direction norm other than one, or a symbolic matrix failure.
    pub fn new(
        activation: &'a GaussianActivation,
        directions: &SymbolicExprMatrix,
        teacher: &SymbolicExprMatrix,
    ) -> Result<Self, RiskError> {
        let (p, d) = directions.shape();
        if p == 0 || d == 0 || teacher.shape() != (d, 1) {
            return Err(RiskError::Shape("directions or teacher"));
        }
        let gram = directions.mul(&directions.transpose()?)?;
        for row in 0..p {
            if gram
                .entry(row, row)?
                .as_rational()
                .is_some_and(|value| !value.is_one())
            {
                return Err(RiskError::NonUnitDirection(row));
            }
        }
        Ok(Self {
            activation,
            gram,
            projected_teacher: directions.mul(teacher)?,
            signal_power: teacher.transpose()?.mul(teacher)?.trace()?,
        })
    }

    /// Returns the `p × p` held-out covariance of the centered feature vector.
    /// For the surrogate this is exactly `a² W W^T + v I_p`.
    ///
    /// # Errors
    /// Propagates symbolic matrix resource errors.
    pub fn test_covariance(&self, law: FeatureTestLaw) -> Result<SymbolicExprMatrix, RiskError> {
        let a2 = self.activation.linear_variance();
        let diagonal = (&a2 + rational_expr(self.activation.residual_variance()))
            .with_conditions(self.gram.domain_conditions().iter().cloned());
        let off_diagonal = self
            .gram
            .iter_stored()
            .filter(|(row, col, _)| row != col)
            .map(|(row, col, rho)| {
                let value = match law {
                    FeatureTestLaw::Nonlinear => self.activation.covariance_at(rho),
                    FeatureTestLaw::GaussianSurrogate => &a2 * rho,
                };
                (row, col, value)
            });
        let size = self.gram.rows();
        let diagonal = (0..size).map(|row| (row, row, diagonal.clone()));
        Ok(SymbolicExprMatrix::from_triplets(
            size,
            size,
            diagonal.chain(off_diagonal),
        )?)
    }

    /// Exact conditional risk for fixed centered training feature rows `F` and
    /// noiseless latent training labels `y₀` (`n × 1`). The only randomness
    /// averaged is the independent training label noise and the fresh test draw.
    /// The loss is prediction of the noiseless test signal, not the noisy label.
    ///
    /// With `R = (F^T F + nλI)^-1 F^T` and `θ₀ = Ry₀`, squared bias is
    /// `||β||² - 2 c^T θ₀ + θ₀^T C θ₀`, and variance is `ν Tr(C R R^T)`.
    /// Both test laws have `c = Cov(z, x^T β) = a Wβ` by Stein’s identity.
    /// The test law changes only `C`; it does not transform or resample `F`.
    ///
    /// # Errors
    /// Returns an error for incompatible/empty training data, inadmissible
    /// rational `λ` or `ν`, or failed symbolic matrix operations. Symbolic
    /// inputs must be real and satisfy `λ > 0`, `ν ≥ 0`.
    pub fn ridge_risk(
        &self,
        features: &SymbolicExprMatrix,
        noiseless_labels: &SymbolicExprMatrix,
        penalty: &Expr,
        noise_variance: &Expr,
        test_law: FeatureTestLaw,
    ) -> Result<RidgeRisk, RiskError> {
        let (n, p) = features.shape();
        if n == 0 || p != self.gram.rows() || noiseless_labels.shape() != (n, 1) {
            return Err(RiskError::Shape("training features or labels"));
        }
        require_positive(penalty, "penalty")?;
        require_nonnegative(noise_variance, "noise variance")?;

        let ridge = Expr::integer(n) * penalty;
        let regularizer = SymbolicExprMatrix::from_triplets(
            p,
            p,
            (0..p).map(|index| (index, index, ridge.clone())),
        )?;
        let transpose = features.transpose()?;
        let map = transpose
            .mul(features)?
            .add(&regularizer)?
            .inverse()?
            .mul(&transpose)?;
        let fit = map.mul(noiseless_labels)?;
        let covariance = self.test_covariance(test_law)?;
        let cross = self.projected_teacher.transpose()?.mul(&fit)?.trace()?
            * rational_expr(self.activation.linear_coefficient.clone());
        let fit_power = fit.transpose()?.mul(&covariance)?.mul(&fit)?.trace()?;
        let variance = covariance.mul(&map)?.mul(&map.transpose()?)?.trace()? * noise_variance;
        Ok(RidgeRisk {
            squared_bias: &self.signal_power - cross * 2 + fit_power,
            variance,
        })
    }
}

fn independent_response_ridge_limit(
    feature_aspect_ratio: &Expr,
    penalty: &Expr,
    signal_power: &Expr,
    noise_variance: &Expr,
    feature_variance: &Expr,
) -> Result<RidgeRisk, RiskError> {
    require_nonnegative(signal_power, "signal power")?;
    require_nonnegative(noise_variance, "noise variance")?;
    let limit = isotropic_ridge_limit(
        feature_aspect_ratio,
        &penalty.div(feature_variance)?,
        &Expr::integer(0),
        &(signal_power + noise_variance),
    )?;
    Ok(RidgeRisk {
        squared_bias: signal_power.clone(),
        variance: limit.risk.variance,
    })
}

fn add_normal_monomial(hermite: &mut [BigRational], degree: u32, coefficient: &BigRational) {
    // x^m = Σ_j m! He_(m-2j)(x) / (2^j j! (m-2j)!).
    let mut weight = coefficient.clone();
    hermite[degree as usize] += &weight;
    let mut order = degree;
    for j in 1..=degree / 2 {
        weight *= BigRational::new((order * (order - 1)).into(), (2 * j).into());
        order -= 2;
        hermite[order as usize] += &weight;
    }
}

fn require_positive(value: &Expr, parameter: &'static str) -> Result<(), RiskError> {
    if value
        .as_rational()
        .is_some_and(|rational| !rational.is_positive())
    {
        return Err(RiskError::Nonpositive(parameter));
    }
    Ok(())
}

fn require_nonnegative(value: &Expr, parameter: &'static str) -> Result<(), RiskError> {
    if value.as_rational().is_some_and(Signed::is_negative) {
        return Err(RiskError::Negative(parameter));
    }
    Ok(())
}

fn rational_expr(value: BigRational) -> Expr {
    Expr::from_rational(value).expect("computed rationals have nonzero denominators")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn activation(polynomial: &Expr) -> GaussianActivation {
        GaussianActivation::from_polynomial(&Polynomial::from_expr(polynomial).unwrap()).unwrap()
    }

    fn matrix(rows: Vec<Vec<Expr>>) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(rows).unwrap()
    }

    #[test]
    fn mp_limit_includes_zero_atom_and_uses_the_z_derivative() {
        let result = isotropic_ridge_limit(&q(2, 1), &q(3, 2), &q(14, 1), &q(7, 1)).unwrap();
        assert_eq!(result.stieltjes, q(1, 2));
        assert_eq!(result.stieltjes_derivative, q(2, 7));
        assert_eq!(result.risk.squared_bias, q(9, 1));
        assert_eq!(result.risk.variance, q(1, 1));
        assert_eq!(result.risk.total(), q(10, 1));
    }

    #[test]
    fn mp_limit_retains_exact_radicals_for_symbolic_parameters() {
        let gamma = Expr::symbol("gamma");
        let lambda = Expr::symbol("lambda");
        let result = isotropic_ridge_limit(&gamma, &lambda, &q(1, 1), &q(1, 1)).unwrap();
        let b = &lambda + 1 - &gamma;
        let root = Expr::pow_rational(
            &b * &b + &gamma * &lambda * 4,
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(result.stieltjes, q(2, 1).div(&(b + root)).unwrap());
    }

    #[test]
    fn mp_limit_rejects_invalid_exact_parameters() {
        let one = q(1, 1);
        assert!(matches!(
            isotropic_ridge_limit(&q(0, 1), &one, &one, &one),
            Err(RiskError::Nonpositive("aspect ratio"))
        ));
        assert!(matches!(
            isotropic_ridge_limit(&one, &q(-1, 1), &one, &one),
            Err(RiskError::Nonpositive("penalty"))
        ));
        assert!(matches!(
            isotropic_ridge_limit(&one, &one, &q(-1, 1), &one),
            Err(RiskError::Negative("signal power"))
        ));
        assert!(matches!(
            isotropic_ridge_limit(&one, &one, &one, &q(-1, 1)),
            Err(RiskError::Negative("noise variance"))
        ));
    }

    #[test]
    fn stein_decomposition_matches_gaussian_moments_and_nonlinear_covariance() {
        let t = Expr::symbol("t");
        // f = 3 + 2 He_1 + 3 He_2 + He_3.
        let f = activation(&(t.pow_i64(3).unwrap() + t.pow_i64(2).unwrap() * 3 - &t));
        assert_eq!(f.mean(), &BigRational::from_integer(3.into()));
        assert_eq!(f.linear_coefficient(), &BigRational::from_integer(2.into()));
        assert_eq!(f.residual_variance(), BigRational::from_integer(24.into()));
        assert!(!f.has_no_quadratic_hermite_term());
        assert_eq!(f.centered_covariance(&q(-1, 2)).unwrap(), q(7, 4));
        assert_eq!(f.centered_covariance(&q(1, 1)).unwrap(), q(28, 1));
        assert!(matches!(
            f.centered_covariance(&q(11, 10)),
            Err(RiskError::InvalidCorrelation)
        ));
    }

    #[test]
    fn stein_decomposition_handles_constants_and_rejects_unscoped_activations() {
        let f = activation(&q(5, 2));
        assert_eq!(f.mean(), &BigRational::new(5.into(), 2.into()));
        assert!(f.linear_coefficient().is_zero());
        assert!(f.residual_variance().is_zero());
        assert!(f.has_no_quadratic_hermite_term());
        assert_eq!(f.centered_covariance(&q(-1, 1)).unwrap(), q(0, 1));

        let t = Expr::symbol("t");
        let degree_33 = Polynomial::from_expr(&t.pow_i64(33).unwrap()).unwrap();
        assert!(matches!(
            GaussianActivation::from_polynomial(&degree_33),
            Err(RiskError::ActivationDegree(33))
        ));
        let bivariate = Polynomial::from_expr(&(&t + Expr::symbol("s"))).unwrap();
        assert!(matches!(
            GaussianActivation::from_polynomial(&bivariate),
            Err(RiskError::MultivariateActivation)
        ));
    }

    #[test]
    fn correlated_cubic_features_and_surrogate_are_distinct_at_finite_dimension() {
        let t = Expr::symbol("t");
        let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
        assert!(f.has_no_quadratic_hermite_term());
        let w = matrix(vec![vec![q(1, 1), q(0, 1)], vec![q(3, 5), q(4, 5)]]);
        let beta = matrix(vec![vec![q(1, 1)], vec![q(2, 1)]]);
        let population = RandomFeaturePopulation::new(&f, &w, &beta).unwrap();
        let actual = population
            .test_covariance(FeatureTestLaw::Nonlinear)
            .unwrap();
        let gaussian = population
            .test_covariance(FeatureTestLaw::GaussianSurrogate)
            .unwrap();
        assert_eq!(actual.entry(0, 0).unwrap(), q(7, 1));
        assert_eq!(gaussian.entry(0, 0).unwrap(), q(7, 1));
        assert_eq!(actual.entry(0, 1).unwrap(), q(237, 125));
        assert_eq!(gaussian.entry(0, 1).unwrap(), q(3, 5));

        // The single latent training point (-1, -1/2) gives F = [1 1], y₀ = -2.
        let features = matrix(vec![vec![q(1, 1), q(1, 1)]]);
        let labels = matrix(vec![vec![q(-2, 1)]]);
        let evaluate = |law| {
            population
                .ridge_risk(&features, &labels, &q(1, 1), &q(1, 1), law)
                .unwrap()
        };
        let actual_risk = evaluate(FeatureTestLaw::Nonlinear);
        let gaussian_risk = evaluate(FeatureTestLaw::GaussianSurrogate);
        assert_eq!(gaussian_risk.squared_bias, q(721, 45));
        assert_eq!(gaussian_risk.variance, q(76, 45));
        assert_eq!(
            actual_risk.squared_bias - gaussian_risk.squared_bias,
            q(144, 125)
        );
        assert_eq!(actual_risk.variance - gaussian_risk.variance, q(36, 125));
    }

    #[test]
    fn conditional_ridge_regularizes_by_n_lambda_and_excludes_test_noise() {
        let t = Expr::symbol("t");
        let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
        let w = SymbolicExprMatrix::identity(2).unwrap();
        let teacher = matrix(vec![vec![q(1, 1)], vec![q(2, 1)]]);
        let population = RandomFeaturePopulation::new(&f, &w, &teacher).unwrap();
        let labels = matrix(vec![vec![q(-1, 1)], vec![q(-2, 1)]]);
        let risk = population
            .ridge_risk(&w, &labels, &q(1, 1), &q(2, 1), FeatureTestLaw::Nonlinear)
            .unwrap();
        assert_eq!(risk.squared_bias, q(110, 9));
        assert_eq!(risk.variance, q(28, 9));
        assert_eq!(risk.total(), q(46, 3));
    }

    #[test]
    fn cubic_gaussian_surrogate_limit_counts_unlearnable_signal_as_training_noise() {
        let t = Expr::symbol("t");
        let cubic = activation(&(t.pow_i64(3).unwrap() - &t * 3));
        let risk = cubic
            .isotropic_gaussian_surrogate_limit(&q(1, 1), &q(3, 1), &q(4, 1), &q(2, 1))
            .unwrap();
        assert_eq!(risk.squared_bias, q(4, 1));
        assert_eq!(risk.variance, q(2, 1));
        assert_eq!(risk.total(), q(6, 1));
        let linear = activation(&t);
        assert!(matches!(
            linear.isotropic_gaussian_surrogate_limit(&q(1, 1), &q(3, 1), &q(4, 1), &q(2, 1)),
            Err(RiskError::NonIsotropicSurrogate)
        ));
    }

    #[test]
    fn orthonormal_projection_equivalence_includes_linear_and_nonlinear_energy() {
        let t = Expr::symbol("t");
        // f = He_1 + He_3, hence s² = 1 + 6 = 7 and λ/s² = 1/2.
        let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
        let risk = f
            .orthonormal_projection_ridge_limit(&q(1, 1), &q(7, 2), &q(4, 1), &q(2, 1))
            .unwrap();
        assert_eq!(risk.squared_bias, q(4, 1));
        assert_eq!(risk.variance, q(2, 1));
        let constant = activation(&q(5, 1));
        assert!(matches!(
            constant.orthonormal_projection_ridge_limit(&q(1, 1), &q(7, 2), &q(4, 1), &q(2, 1)),
            Err(RiskError::ConstantActivation)
        ));
    }

    #[test]
    fn random_feature_risk_enforces_input_shapes_and_theorem_domains() {
        let f = activation(&Expr::symbol("t"));
        let one = matrix(vec![vec![q(1, 1)]]);
        let two = matrix(vec![vec![q(2, 1)]]);
        assert!(matches!(
            RandomFeaturePopulation::new(&f, &two, &one),
            Err(RiskError::NonUnitDirection(0))
        ));
        let population = RandomFeaturePopulation::new(&f, &one, &one).unwrap();
        let wrong = matrix(vec![vec![q(1, 1), q(1, 1)]]);
        assert!(matches!(
            population.ridge_risk(&wrong, &one, &q(1, 1), &q(0, 1), FeatureTestLaw::Nonlinear),
            Err(RiskError::Shape(_))
        ));
        assert!(matches!(
            population.ridge_risk(&one, &one, &q(0, 1), &q(0, 1), FeatureTestLaw::Nonlinear),
            Err(RiskError::Nonpositive("penalty"))
        ));
    }
}
