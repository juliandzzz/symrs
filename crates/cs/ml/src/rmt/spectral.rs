//! Algebraic Stieltjes transforms of limiting random-matrix spectral laws.
//!
//! The convention is `G(z) = ∫ (z - x)⁻¹ dμ(x)`. In particular `Im G(z) < 0`
//! when `Im z > 0`. The physical branch is the analytic germ at infinity
//! with `z G(z) → 1`, continued off the support of the law. A residual may
//! vanish on other branches; this module does not solve for or select roots.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{PredicateDecision, REAL_NONNEGATIVE_DOMAIN_PREDICATE, is_exact_negative};
use symrs::{DomainCondition, Expr};
use thiserror::Error;

/// Largest product length, bounding the exponent in exact residual evaluation.
pub const MAX_GINIBRE_FACTORS: u32 = 64;

/// A limiting spectral probability law with validated exact parameters.
#[derive(Clone, Debug)]
pub struct SpectralLaw(Law);

/// Invalid parameters for an exact spectral law.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SpectralLawError {
    #[error("semicircle variance must be a nonnegative rational")]
    InvalidVariance,
    #[error("Marchenko–Pastur aspect ratio must be real and nonnegative")]
    InvalidAspectRatio,
    #[error("free-Poisson rate must be a nonnegative rational")]
    InvalidRate,
    #[error("free-Poisson jump size must be a nonnegative rational")]
    InvalidJump,
    #[error("Ginibre product has {requested} factors; limit is {MAX_GINIBRE_FACTORS}")]
    TooManyGinibreFactors { requested: u32 },
}

impl SpectralLaw {
    /// Centered Wigner semicircle of variance `variance`. It is the limiting
    /// eigenvalue law of the `n × n` Gaussian orthogonal ensemble with
    /// off-diagonal variance `variance/n` and diagonal variance `2*variance/n`.
    /// Zero variance gives a point mass at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidVariance`] for a negative or malformed rational.
    pub fn semicircle(variance: BigRational) -> Result<Self, SpectralLawError> {
        let variance = nonnegative(variance).ok_or(SpectralLawError::InvalidVariance)?;
        Ok(Self(Law::Semicircle { variance }))
    }

    /// Unit-mean Marchenko–Pastur law for `X Xᵀ / n`, where the `p × n` matrix
    /// `X` has independent standard real Gaussian entries and `p, n → ∞`
    /// with `p/n → aspect`. At aspect zero the law is a point mass at one.
    /// For `aspect > 1` there is an atom of mass `1 - 1/aspect` at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidAspectRatio`] for a negative or malformed rational.
    pub fn marchenko_pastur(aspect: BigRational) -> Result<Self, SpectralLawError> {
        let aspect = nonnegative(aspect).ok_or(SpectralLawError::InvalidAspectRatio)?;
        Self::marchenko_pastur_expr(Expr::from_normalized_rational(aspect))
    }

    /// Constructs the Marchenko–Pastur law with a symbolic aspect ratio.
    /// If its sign is undecidable, the residual carries the nonnegativity condition.
    pub fn marchenko_pastur_expr(aspect: Expr) -> Result<Self, SpectralLawError> {
        let jump = match is_exact_negative(&aspect) {
            PredicateDecision::True => return Err(SpectralLawError::InvalidAspectRatio),
            PredicateDecision::False => aspect,
            PredicateDecision::Unknown => aspect.with_domain_condition(DomainCondition::predicate(
                REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                [aspect.without_conditions()],
            )),
        };
        Ok(Self(Law::FreePoisson {
            mean: BigRational::one(),
            jump,
        }))
    }

    /// Free-Poisson law with free cumulants `κ_j = rate × jump^j` for `j ≥ 1`.
    /// The mean is `rate × jump`, not generally one. For a positive jump the
    /// atom at zero has mass `max(1 - rate, 0)`. Zero rate or jump gives
    /// a point mass at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidRate`] or [`SpectralLawError::InvalidJump`]
    /// for a negative or malformed rational.
    pub fn free_poisson(rate: BigRational, jump: BigRational) -> Result<Self, SpectralLawError> {
        let rate = nonnegative(rate).ok_or(SpectralLawError::InvalidRate)?;
        let jump = nonnegative(jump).ok_or(SpectralLawError::InvalidJump)?;
        let mean = &rate * &jump;
        let jump = if rate.is_zero() {
            BigRational::zero()
        } else {
            jump
        };
        Ok(Self(Law::FreePoisson {
            mean,
            jump: Expr::from_normalized_rational(jump),
        }))
    }

    /// Limiting law of squared singular values of a fixed number of independent
    /// square `n × n` complex Ginibre matrices as `n → ∞`, with centered
    /// circular Gaussian entries normalized by `E[|X_ij|²] = 1/n`.
    /// One factor gives aspect-one Marchenko–Pastur; the empty product is the
    /// identity, with all mass at one.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::TooManyGinibreFactors`] above [`MAX_GINIBRE_FACTORS`].
    pub fn ginibre_product(factors: u32) -> Result<Self, SpectralLawError> {
        if factors > MAX_GINIBRE_FACTORS {
            return Err(SpectralLawError::TooManyGinibreFactors { requested: factors });
        }
        Ok(Self(Law::GinibreProduct(factors)))
    }

    /// Constructs a residual `P(z, g)` that vanishes for `g = G(z)` off the
    /// support. Pass distinct symbols to construct the polynomial, or expressions
    /// to substitute their values. Conditions already
    /// on the provided expressions are preserved by the expression constructors.
    ///
    /// Writing `u = zg - 1`, the residuals are `u - variance*g²` for
    /// semicircle, `u - g(1 + aspect*u)` for Marchenko–Pastur,
    /// `u - jump*g(rate + u)` for nondegenerate free Poisson, and
    /// `u - g(zg)^k` for `k` Ginibre factors (the zeroth power is constant).
    ///
    /// For `t = 1/z` and `M(t) = z G(z)`, the residual has a unique analytic
    /// germ with `M(0) = 1`: at `t = 0` it reduces to `M - 1`. The residual
    /// itself does not impose that branch.
    pub fn stieltjes_residual(&self, z: &Expr, g: &Expr) -> Expr {
        let zg = Expr::mul([z.clone(), g.clone()]);
        let balance = Expr::add([zg.clone(), Expr::integer(-1)]);
        let correction = match &self.0 {
            Law::Semicircle { variance } => Expr::mul([
                Expr::from_normalized_rational(variance.clone()),
                g.clone(),
                g.clone(),
            ]),
            Law::FreePoisson { mean, jump } => Expr::mul([
                g.clone(),
                Expr::add([
                    Expr::from_normalized_rational(mean.clone()),
                    Expr::mul([jump.clone(), balance.clone()]),
                ]),
            ]),
            Law::GinibreProduct(0) => g.clone(),
            Law::GinibreProduct(factors) => Expr::mul([
                g.clone(),
                Expr::pow(zg, *factors).expect("a positive integer power is defined"),
            ]),
        };
        Expr::add([balance, Expr::mul([Expr::integer(-1), correction])])
    }
}

#[derive(Clone, Debug)]
enum Law {
    Semicircle { variance: BigRational },
    FreePoisson { mean: BigRational, jump: Expr },
    GinibreProduct(u32),
}

fn nonnegative(value: BigRational) -> Option<BigRational> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return None;
    }
    let value = BigRational::new(numerator, denominator);
    (!value.is_negative()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::{DomainCondition, Polynomial, Symbol, taylor_series};

    #[test]
    fn semicircle_reproduces_scaled_catalan_moments() {
        let law = SpectralLaw::semicircle(rat(3, 2)).unwrap();
        assert_moments(
            &law,
            &[(1, 1), (0, 1), (3, 2), (0, 1), (9, 2), (0, 1), (135, 8)],
        );
    }

    #[test]
    fn marchenko_pastur_reproduces_narayana_moments_for_p_over_n() {
        let wide = SpectralLaw::marchenko_pastur(rat(1, 2)).unwrap();
        assert_moments(&wide, &[(1, 1), (1, 1), (3, 2), (11, 4), (45, 8)]);
        let tall = SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap();
        assert_moments(&tall, &[(1, 1), (1, 1), (3, 1), (11, 1), (45, 1)]);
    }

    #[test]
    fn free_poisson_moments_use_rate_times_jump_powers_as_cumulants() {
        let law = SpectralLaw::free_poisson(rat(3, 2), rat(2, 1)).unwrap();
        assert_moments(&law, &[(1, 1), (3, 1), (15, 1), (93, 1), (645, 1)]);
    }

    #[test]
    fn ginibre_products_reproduce_fuss_catalan_moments() {
        let two = SpectralLaw::ginibre_product(2).unwrap();
        assert_moments(&two, &[(1, 1), (1, 1), (3, 1), (12, 1), (55, 1), (273, 1)]);
        let three = SpectralLaw::ginibre_product(3).unwrap();
        assert_moments(&three, &[(1, 1), (1, 1), (4, 1), (22, 1), (140, 1)]);
        assert_eq!(
            two.stieltjes_residual(&Expr::integer(0), &Expr::symbol("g")),
            Expr::integer(-1),
            "the polynomial must not have a spurious factor z"
        );
    }

    #[test]
    fn equivalent_law_parameterizations_yield_equal_polynomials() {
        let z = Expr::symbol("z");
        let g = Expr::symbol("g");
        let residual =
            |law: SpectralLaw| Polynomial::from_expr(&law.stieltjes_residual(&z, &g)).unwrap();
        assert_eq!(
            residual(SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap()),
            residual(SpectralLaw::free_poisson(rat(1, 2), rat(2, 1)).unwrap())
        );
        assert_eq!(
            residual(SpectralLaw::marchenko_pastur(rat(1, 1)).unwrap()),
            residual(SpectralLaw::ginibre_product(1).unwrap())
        );
    }

    #[test]
    fn degenerate_laws_reduce_to_linear_point_mass_equations() {
        let zero = BigRational::zero();
        let z = Expr::symbol("z");
        let g = Expr::symbol("g");
        let zg_minus_one = Expr::add([Expr::mul([z.clone(), g.clone()]), Expr::integer(-1)]);
        for law in [
            SpectralLaw::semicircle(zero.clone()).unwrap(),
            SpectralLaw::free_poisson(zero.clone(), rat(3, 2)).unwrap(),
            SpectralLaw::free_poisson(rat(3, 2), zero.clone()).unwrap(),
        ] {
            assert_eq!(law.stieltjes_residual(&z, &g), zg_minus_one);
        }
        let delta_one = Expr::add([zg_minus_one, Expr::mul([Expr::integer(-1), g.clone()])]);
        for law in [
            SpectralLaw::marchenko_pastur(zero).unwrap(),
            SpectralLaw::ginibre_product(0).unwrap(),
        ] {
            assert_eq!(law.stieltjes_residual(&z, &g), delta_one);
        }
    }

    #[test]
    fn raw_rationals_are_normalized_and_invalid_parameters_rejected() {
        let malformed = || BigRational::new_raw(1.into(), 0.into());
        let negative = || BigRational::new_raw(1.into(), (-2).into());
        for bad in [negative(), malformed()] {
            assert_eq!(
                SpectralLaw::semicircle(bad.clone()).unwrap_err(),
                SpectralLawError::InvalidVariance
            );
            assert_eq!(
                SpectralLaw::marchenko_pastur(bad.clone()).unwrap_err(),
                SpectralLawError::InvalidAspectRatio
            );
            assert_eq!(
                SpectralLaw::free_poisson(bad.clone(), BigRational::zero()).unwrap_err(),
                SpectralLawError::InvalidRate
            );
            assert_eq!(
                SpectralLaw::free_poisson(BigRational::zero(), bad).unwrap_err(),
                SpectralLawError::InvalidJump
            );
        }
        let raw = BigRational::new_raw((-6).into(), (-4).into());
        let law = SpectralLaw::semicircle(raw).unwrap();
        assert_moments(&law, &[(1, 1), (0, 1), (3, 2)]);
    }

    #[test]
    fn symbolic_marchenko_pastur_retains_parameter_and_domain() {
        let a = Expr::symbol("a");
        let z = Expr::symbol("z");
        let g = Expr::symbol("g");
        let balance = &z * &g - 1;
        let law = SpectralLaw::marchenko_pastur_expr(a.clone()).unwrap();
        let residual = law.stieltjes_residual(&z, &g);
        assert_eq!(
            residual.without_conditions(),
            &balance - &g * (1 + &a * &balance)
        );
        assert!(
            residual
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [a],
                ))
        );
        assert_eq!(
            SpectralLaw::marchenko_pastur_expr(Expr::integer(-1)).unwrap_err(),
            SpectralLawError::InvalidAspectRatio
        );
    }

    #[test]
    fn ginibre_factor_limit_bounds_exact_evaluation() {
        let law = SpectralLaw::ginibre_product(MAX_GINIBRE_FACTORS).unwrap();
        let expected = 1 - num_bigint::BigInt::from(2).pow(MAX_GINIBRE_FACTORS + 1);
        assert_eq!(
            law.stieltjes_residual(&Expr::integer(1), &Expr::integer(2)),
            Expr::integer(expected)
        );
        let requested = MAX_GINIBRE_FACTORS + 1;
        assert_eq!(
            SpectralLaw::ginibre_product(requested).unwrap_err(),
            SpectralLawError::TooManyGinibreFactors { requested }
        );
    }

    #[test]
    fn exact_inputs_evaluate_without_losing_attached_conditions() {
        let law = SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap();
        let z = Expr::rational(-3, 2).unwrap();
        let g = Expr::rational(-1, 2).unwrap();
        assert_eq!(law.stieltjes_residual(&z, &g), Expr::integer(0));
        let condition = DomainCondition::NonZero(Expr::symbol("x"));
        let guarded_g = g.with_domain_condition(condition.clone());
        assert_eq!(
            law.stieltjes_residual(&z, &guarded_g),
            Expr::integer(0).with_domain_condition(condition)
        );
    }

    fn assert_moments(law: &SpectralLaw, moments: &[(i64, i64)]) {
        assert_eq!(
            law.stieltjes_residual(&Expr::symbol("z"), &Expr::integer(0)),
            Expr::integer(-1),
            "the residual must not vanish identically"
        );
        let t = Expr::symbol("t");
        let z = Expr::pow(t.clone(), -1).unwrap();
        let g = Expr::mul([
            t.clone(),
            Expr::add(moments.iter().enumerate().map(|(degree, &(n, d))| {
                let coefficient = Expr::rational(n, d).unwrap();
                if degree == 0 {
                    coefficient
                } else {
                    Expr::mul([coefficient, Expr::pow(t.clone(), degree).unwrap()])
                }
            })),
        ]);
        let residual = law.stieltjes_residual(&z, &g);
        let series = taylor_series(&residual, &Symbol::new("t"), moments.len() - 1).unwrap();
        assert!(
            series.coefficients().iter().all(Zero::is_zero),
            "{law:?}: {:?}",
            series.coefficients()
        );
    }

    fn rat(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
