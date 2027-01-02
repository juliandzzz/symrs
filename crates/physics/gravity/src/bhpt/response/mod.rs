//! Exact static responses and low-frequency ingoing radial modes.
//!
//! Four-dimensional solutions use the negative Teukolsky weights `0, -1, -2`,
//! the phase convention `exp(-i ω t + i m φ)`, and subextremal Kerr. The
//! spin parameter is exact; static response also supports a real symbolic
//! `χ = a/M` with `-1 < χ < 1`.

mod mst;
#[cfg(test)]
mod mst_tests;
mod nu;
mod recurrence;
mod static_kerr;
mod tangherlini;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, Symbol};
use thiserror::Error;

pub use mst::{MstExpansion, mst_low_frequency};
pub use nu::{mst_nu_series, verify_mst_nu_series};
pub use static_kerr::{StaticRadial, static_response};
pub use tangherlini::{
    TangherliniResponse, tangherlini_scalar_response, tangherlini_tensor_response,
};

/// Massless bosonic perturbation; the Teukolsky weight is minus the spin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spin {
    Scalar = 0,
    Electromagnetic = 1,
    Gravitational = 2,
}

/// Validated harmonic and subextremal Kerr parameters for a radial mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KerrMode {
    spin: Spin,
    ell: u32,
    m: i32,
    chi: Expr,
    kappa: Expr,
}

/// Input, domain, and expression errors for radial responses.
#[derive(Debug, Error)]
pub enum ResponseError {
    #[error("multipole ell={ell} is smaller than spin {spin}")]
    SpinMultipole { ell: u32, spin: u32 },
    #[error("azimuthal index m={m} is outside -ell..=ell for ell={ell}")]
    AzimuthalIndex { ell: u32, m: i32 },
    #[error("Kerr spin must satisfy |a/M| < 1")]
    NotSubextremal,
    #[error("the MST frequency expansion requires an exact rational Kerr spin")]
    MstSymbolicSpin,
    #[error("spacetime dimension D={0} must be at least four")]
    SpacetimeDimension(u32),
    #[error("Kodama–Ishibashi tensor harmonics require D >= 5, got {0}")]
    TensorSpacetimeDimension(u32),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    SpecialFunction(#[from] symrs::math::SpecialFunctionError),
    #[error(transparent)]
    Spectrum(#[from] super::spectrum::SpectrumError),
    #[error(transparent)]
    Series(#[from] symrs_algebra::series::SeriesError<std::convert::Infallible>),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

impl KerrMode {
    /// Constructs a mode with `ell >= spin`, `|m| <= ell` and `|χ| < 1`.
    ///
    /// # Errors
    /// Returns an error for an inadmissible harmonic or spin parameter.
    pub fn new(spin: Spin, ell: u32, m: i32, chi: BigRational) -> Result<Self, ResponseError> {
        validate_harmonic(spin, ell, m)?;
        if chi.denom().is_zero() || chi.numer().magnitude() >= chi.denom().magnitude() {
            return Err(ResponseError::NotSubextremal);
        }
        let chi = exact(BigRational::new(chi.numer().clone(), chi.denom().clone()));
        Self::from_validated_spin(spin, ell, m, chi)
    }

    /// Constructs a mode for an exact, real spin variable restricted to `(-1, 1)`.
    /// Spin-dependent static outputs carry the domain restrictions.
    ///
    /// # Errors
    /// Returns an error when the harmonic labels are inadmissible.
    pub fn from_spin_symbol(
        spin: Spin,
        ell: u32,
        m: i32,
        chi: Symbol,
    ) -> Result<Self, ResponseError> {
        validate_harmonic(spin, ell, m)?;
        Self::from_validated_spin(spin, ell, m, Expr::from(chi))
    }

    fn from_validated_spin(spin: Spin, ell: u32, m: i32, chi: Expr) -> Result<Self, ResponseError> {
        let kappa = Expr::pow_rational(1 - &chi * &chi, BigRational::new(1.into(), 2.into()))?;
        Ok(Self {
            spin,
            ell,
            m,
            chi,
            kappa,
        })
    }

    /// A nonrotating mode; its radial solutions do not depend on `m`.
    ///
    /// # Errors
    /// Returns an error when `ell < spin`.
    pub fn schwarzschild(spin: Spin, ell: u32) -> Result<Self, ResponseError> {
        Self::new(spin, ell, 0, BigRational::zero())
    }

    /// Spin, multipole degree, and azimuthal index of the mode.
    pub const fn harmonic(&self) -> (Spin, u32, i32) {
        (self.spin, self.ell, self.m)
    }

    /// Dimensionless Kerr spin `χ = a/M`.
    pub const fn chi(&self) -> &Expr {
        &self.chi
    }

    fn guard(&self, value: Expr) -> Expr {
        if self.chi.as_symbol().is_none() || value.as_rational().is_some() {
            return value;
        }
        value.with_domain_condition(DomainCondition::predicate(
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
            [self.chi.clone()],
        ))
    }
}

fn validate_harmonic(spin: Spin, ell: u32, m: i32) -> Result<(), ResponseError> {
    if ell < spin as u32 {
        return Err(ResponseError::SpinMultipole {
            ell,
            spin: spin as u32,
        });
    }
    if m.unsigned_abs() > ell {
        return Err(ResponseError::AzimuthalIndex { ell, m });
    }
    Ok(())
}

fn q(value: impl Into<num_bigint::BigInt>) -> BigRational {
    BigRational::from_integer(value.into())
}

fn exact(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
/// Exact arithmetic in the basis `1, iκ`, with `κ > 0`.
struct Coefficient {
    re: BigRational,
    im_over_kappa: BigRational,
}

impl Coefficient {
    fn real(re: BigRational) -> Self {
        Self {
            re,
            im_over_kappa: BigRational::zero(),
        }
    }

    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im_over_kappa.is_zero()
    }

    fn add_assign(&mut self, rhs: &Self) {
        self.re += &rhs.re;
        self.im_over_kappa += &rhs.im_over_kappa;
    }

    fn scale(&self, factor: &BigRational) -> Self {
        Self {
            re: &self.re * factor,
            im_over_kappa: &self.im_over_kappa * factor,
        }
    }

    fn product(&self, rhs: &Self, kappa_squared: &BigRational) -> Self {
        Self {
            re: &self.re * &rhs.re - kappa_squared * &self.im_over_kappa * &rhs.im_over_kappa,
            im_over_kappa: &self.re * &rhs.im_over_kappa + &self.im_over_kappa * &rhs.re,
        }
    }

    fn reciprocal(&self, kappa_squared: &BigRational) -> Self {
        let norm = &self.re * &self.re + kappa_squared * &self.im_over_kappa * &self.im_over_kappa;
        Self {
            re: &self.re / &norm,
            im_over_kappa: -(&self.im_over_kappa / norm),
        }
    }

    fn to_expr(&self, kappa: &Expr) -> Expr {
        Expr::add([
            exact(self.re.clone()),
            Expr::mul([
                exact(self.im_over_kappa.clone()),
                kappa.clone(),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ]),
        ])
    }
}

#[cfg(test)]
mod tests {
    use symrs_core::{ExactConstant, Expr, ExprView, int};

    use super::*;

    #[test]
    fn schwarzschild_recovers_shifted_legendre_and_lowest_spin_modes() -> Result<(), ResponseError>
    {
        let scalar = static_response(&KerrMode::schwarzschild(Spin::Scalar, 4)?);
        assert_eq!(
            scalar.polynomial_coefficients().collect::<Vec<_>>(),
            [1, 20, 90, 140, 70].map(int)
        );
        for (spin, ell) in [
            (Spin::Scalar, 0),
            (Spin::Electromagnetic, 1),
            (Spin::Gravitational, 2),
        ] {
            let radial = static_response(&KerrMode::schwarzschild(spin, ell)?);
            assert!(radial.certifies_horizon_polynomial());
            assert_eq!(
                radial.polynomial_coefficients().collect::<Vec<_>>(),
                [int(1)]
            );
            assert_eq!(radial.connection_coefficient(), int(0));
        }
        assert!(scalar.certifies_horizon_polynomial());
        Ok(())
    }

    #[test]
    fn kerr_polynomial_does_not_remove_the_imaginary_connection() -> Result<(), ResponseError> {
        let direct = static_response(&KerrMode::new(Spin::Scalar, 1, 1, rat(3, 5))?);
        let reversed = static_response(&KerrMode::new(Spin::Scalar, 1, -1, rat(3, 5))?);
        assert_eq!(direct.horizon_drag(), exact(rat(3, 8)));
        assert_eq!(
            direct.polynomial_coefficients().collect::<Vec<_>>(),
            [int(1), complex(32, -24, 25)]
        );
        assert_eq!(direct.connection_coefficient(), complex(0, -25, 512));
        assert_eq!(reversed.connection_coefficient(), complex(0, 25, 512));
        assert!(direct.conservative_love().is_zero());
        assert!(direct.certifies_horizon_polynomial() && reversed.certifies_horizon_polynomial());
        for spin in [Spin::Electromagnetic, Spin::Gravitational] {
            let radial = static_response(&KerrMode::new(spin, 5, 3, rat(1, 2))?);
            assert!(radial.certifies_horizon_polynomial());
            assert!(radial.conservative_love().is_zero());
            assert_eq!(radial.polynomial_coefficients().len(), 6 - spin as usize);
            assert_ne!(radial.connection_coefficient(), int(0));
        }
        let axisymmetric = static_response(&KerrMode::new(Spin::Gravitational, 5, 0, rat(1, 2))?);
        assert!(axisymmetric.certifies_horizon_polynomial());
        assert_eq!(axisymmetric.connection_coefficient(), int(0));
        Ok(())
    }

    #[test]
    fn symbolic_static_dipole_has_subextremal_domain_and_correct_specialization()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::collections::{BTreeMap, HashMap};
        use symrs::math::{BinaryPrecision, NumericEvaluationError, evaluate_complex};
        use symrs_core::{expand, substitute};

        let chi = Symbol::new("chi");
        let mode = KerrMode::from_spin_symbol(Spin::Scalar, 1, 1, chi)?;
        let radial = static_response(&mode);
        assert!(radial.certifies_horizon_polynomial());
        let coefficients = radial.polynomial_coefficients().collect::<Vec<_>>();
        assert_eq!(coefficients[0], int(1));
        let chi = mode.chi();
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let expected = 2 * (1 - chi * chi) - 2 * &i * chi * &mode.kappa;
        assert_eq!(
            expand(&coefficients[1])?.without_conditions(),
            expand(&expected)?.without_conditions()
        );
        assert!(
            coefficients[1]
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                    [chi.clone()],
                ))
        );
        let specialize =
            |value: &Expr| substitute(value, &HashMap::from([(chi.clone(), exact(rat(3, 5)))]));
        assert_eq!(
            specialize(&coefficients[1])?.without_conditions(),
            complex(32, -24, 25)
        );
        assert_eq!(
            specialize(&radial.horizon_drag())?.without_conditions(),
            exact(rat(3, 8))
        );
        assert_eq!(
            specialize(&radial.connection_coefficient())?.without_conditions(),
            complex(0, -25, 512)
        );
        let extremal = substitute(&coefficients[1], &HashMap::from([(chi.clone(), int(1))]))?;
        assert!(matches!(
            evaluate_complex(&extremal, &BTreeMap::new(), BinaryPrecision::new(80)?),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        assert!(substitute(&coefficients[1], &HashMap::from([(chi.clone(), int(2))])).is_err());
        Ok(())
    }

    #[test]
    fn symbolic_static_multipoles_certify_without_enabling_symbolic_mst()
    -> Result<(), ResponseError> {
        use std::collections::HashMap;
        use symrs_core::substitute;

        let chi = Symbol::new("chi");
        let specialize = |value: &Expr| {
            substitute(
                value,
                &HashMap::from([(Expr::from(chi.clone()), exact(rat(-3, 5)))]),
            )
        };
        for (spin, ell, m) in [
            (Spin::Scalar, 5, -2),
            (Spin::Electromagnetic, 3, 1),
            (Spin::Gravitational, 4, 0),
        ] {
            let mode = KerrMode::from_spin_symbol(spin, ell, m, chi.clone())?;
            let radial = static_response(&mode);
            assert!(radial.certifies_horizon_polynomial());
            let sample = static_response(&KerrMode::new(spin, ell, m, rat(-3, 5))?);
            for (a, b) in radial
                .polynomial_coefficients()
                .zip(sample.polynomial_coefficients())
            {
                assert_eq!(specialize(&a)?.without_conditions(), b);
            }
            assert_eq!(
                specialize(&radial.connection_coefficient())?.without_conditions(),
                sample.connection_coefficient()
            );
            assert!(matches!(
                mst_low_frequency(&mode),
                Err(ResponseError::MstSymbolicSpin)
            ));
        }
        Ok(())
    }

    #[test]
    fn tangherlini_separates_termination_running_and_finite_response() -> Result<(), ResponseError>
    {
        assert_eq!(
            tangherlini_scalar_response(4, 3)?,
            TangherliniResponse::Vanishing
        );
        assert_eq!(
            tangherlini_scalar_response(7, 8)?,
            TangherliniResponse::Vanishing
        );
        assert_eq!(
            tangherlini_scalar_response(5, 1)?,
            TangherliniResponse::Logarithmic(rat(-1, 32))
        );
        assert_eq!(
            tangherlini_scalar_response(7, 6)?,
            TangherliniResponse::Logarithmic(rat(-9, 4096))
        );
        // For h=1/3 the Gauss connection on ₂F₁(-h,-h;1;1-X)
        // has A=Γ(5/3)/Γ(4/3)^2, B=Γ(-5/3)/Γ(-1/3)^2.
        // The following decimal comparison is an independent numeric spot check.
        let TangherliniResponse::Finite(coefficient) = tangherlini_scalar_response(6, 1)? else {
            panic!("h=1/3 is nonresonant");
        };
        let result = evaluate_finite(&coefficient);
        assert!((result - 0.129_052_826_992_023_2).abs() < 1e-14, "{result}");
        Ok(())
    }

    #[test]
    fn tangherlini_quarter_integer_uses_exact_half_integer_gamma_values()
    -> Result<(), ResponseError> {
        // h = 1/4: Γ(3/2)Γ(5/2) = 3π/8, tan(π/4) = 1.
        let TangherliniResponse::Finite(value) = tangherlini_scalar_response(7, 1)? else {
            panic!("expected a finite response");
        };
        let gamma = Expr::apply("gamma", [exact(rat(5, 4))]);
        let pi = symrs::pi();
        let phase = exact(rat(1, 4)) * &pi;
        let sqrt_pi = Expr::apply("sqrt", [pi.clone()]);
        let denominator = exact(rat(3, 4)) * Expr::pow(sqrt_pi, 2)? * pi * symrs::cos(&phase);
        let expected = symrs::sin(phase)
            * Expr::pow(gamma, 4)?
            * Expr::pow(denominator, -1)?.without_conditions();
        assert_eq!(value, expected);
        assert!(value.domain_conditions().is_empty());
        Ok(())
    }

    #[test]
    fn tensor_type_response_uses_the_metric_amplitude_falloffs() -> Result<(), ResponseError> {
        assert!(matches!(
            tangherlini_tensor_response(4, 2),
            Err(ResponseError::TensorSpacetimeDimension(4))
        ));
        assert!(matches!(
            tangherlini_tensor_response(6, 1),
            Err(ResponseError::SpinMultipole { .. })
        ));
        assert_eq!(
            tangherlini_tensor_response(5, 2)?,
            TangherliniResponse::Vanishing
        );
        assert_eq!(
            tangherlini_tensor_response(7, 2)?,
            TangherliniResponse::Logarithmic(rat(-1, 32))
        );
        let TangherliniResponse::Finite(coefficient) = tangherlini_tensor_response(6, 2)? else {
            panic!("the D=6 tensor quadrupole is nonresonant");
        };
        let result = evaluate_finite(&coefficient);
        assert!((result + 0.055_348_319_826_412_3).abs() < 1e-14, "{result}");
        Ok(())
    }

    #[test]
    fn mst_resonant_modes_solve_schwarzschild_horizon_equation() -> Result<(), ResponseError> {
        // Factoring exp(-iεx) x^(-s-iε) directly out of the radial ODE gives
        // x(x+1)p″ + [1-s+2x-2iε(x+1)²]p′ - [ℓ(ℓ+1)+2iε(1-s)(x+1)]p = 0.
        for (spin, ell, first) in [
            (Spin::Scalar, 0, -3),
            (Spin::Scalar, 1, -4),
            (Spin::Electromagnetic, 1, -4),
            (Spin::Scalar, 2, -2),
            (Spin::Electromagnetic, 2, -2),
            (Spin::Gravitational, 2, -2),
        ] {
            let mode = KerrMode::schwarzschild(spin, ell)?;
            let solution = mst_low_frequency(&mode)?;
            let weights: Vec<_> = solution.weights().collect();
            assert_eq!(weights[0].0, first);
            if ell == 0 {
                // At the reflected root β₋₁ + γ₋₁ L₋₂ ~ 27ε²/7 and α₋₁ ~ 6ε²/7.
                assert_eq!(weights[2].1[0], exact(rat(-2, 9)));
                assert_eq!(weights[1].1[1], complex(0, -1, 9));
                assert_eq!(weights[0].1[2], exact(rat(2, 81)));
            }
            assert_eq!(weights[(-first) as usize].1, [int(1), int(0), int(0)]);
            let p: Vec<_> = solution
                .horizon_series(7)
                .iter()
                .map(|jet| jet.each_ref().map(gaussian))
                .collect();
            assert!(!p[0][0].is_zero());
            let s = -(spin as i64);
            let l = i64::from(ell);
            for j in 0..7 {
                let k = j as i64;
                for d in 0..=2 {
                    let mut residual = p[j + 1][d].scale(&q((k + 1) * (k + 1 - s)));
                    residual.add_assign(&p[j][d].scale(&q(k * (k + 1) - l * (l + 1))));
                    if d > 0 {
                        let mut lower = p[j + 1][d - 1].scale(&q(k + 1));
                        lower.add_assign(&p[j][d - 1].scale(&q(2 * k + 1 - s)));
                        if j > 0 {
                            lower.add_assign(&p[j - 1][d - 1].scale(&q(k - s)));
                        }
                        residual.add_assign(&lower.product(&g(0, -2, 1), &q(1)));
                    }
                    assert!(
                        residual.is_zero(),
                        "{spin:?}, ℓ={l}, x^{j} ε^{d}: {residual:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mst_rotating_dipoles_include_the_reflected_branch() -> Result<(), ResponseError> {
        // At m=1, eliminating n=-1,-2 leaves a pivot -6ν₂ ε² at n=-3.
        // The forcing at ε³ is χ(1-s)²/(12ν₂); the next row is regular.
        for (spin, reflected, tail) in [
            (Spin::Scalar, rat(15, 722), complex(-3, 8, 1444)),
            (
                Spin::Electromagnetic,
                rat(120, 2209),
                complex(-27, 72, 2209),
            ),
        ] {
            let mode = KerrMode::new(spin, 1, 1, rat(3, 5))?;
            let solution = mst_low_frequency(&mode)?;
            let weights: Vec<_> = solution.weights().collect();
            assert_eq!(weights[1].1[1], exact(reflected), "{spin:?}");
            assert_eq!(weights[0], (-4, [int(0), int(0), tail]), "{spin:?}");
        }
        Ok(())
    }

    #[test]
    fn mst_rotating_quadrupoles_resolve_the_singular_minus_two_row() -> Result<(), ResponseError> {
        // In the scalar case a₋₂ ~ ε²(mχ+iκ)(mχ+2iκ)/180. A spin shift
        // kills one of the two links for each of the nonzero weights.
        for (spin, quadratic) in [
            (Spin::Scalar, complex(1, 18, 1125)),
            (Spin::Electromagnetic, int(0)),
            (Spin::Gravitational, int(0)),
        ] {
            let mode = KerrMode::new(spin, 2, 2, rat(3, 5))?;
            let solution = mst_low_frequency(&mode)?;
            assert_eq!(
                solution.weights().next(),
                Some((-2, [int(0), int(0), quadratic])),
                "{spin:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn mst_schwarzschild_quadrupole_matches_known_weights() -> Result<(), ResponseError> {
        let mst = mst_low_frequency(&KerrMode::schwarzschild(Spin::Gravitational, 2)?)?;
        assert_eq!(mst.nu2(), &rat(-107, 210));
        let weights: Vec<_> = mst.weights().collect();
        assert_eq!(
            weights,
            vec![
                (-2, [int(0), int(0), int(0)]),
                (-1, [int(0), int(0), int(0)]),
                (0, [int(1), int(0), int(0)]),
                (1, [int(0), complex(0, 5, 6), exact(rat(5, 18))]),
                (2, [int(0), int(0), exact(rat(-15, 49))]),
            ]
        );
        let static_terms: Vec<_> = mst
            .horizon_series(4)
            .into_iter()
            .map(|[value, _, _]| value)
            .collect();
        assert_eq!(static_terms, [1, 2, 1, 0, 0].map(int));
        Ok(())
    }

    #[test]
    fn mst_kerr_quadrupole_solves_independent_radial_ode_through_second_order()
    -> Result<(), ResponseError> {
        let mst = mst_low_frequency(&KerrMode::new(Spin::Gravitational, 2, 2, rat(3, 5))?)?;
        let p: Vec<_> = mst
            .horizon_series(9)
            .iter()
            .map(|jet| jet.each_ref().map(gaussian))
            .collect();
        // Factored radial Teukolsky equation at χ=3/5, m=2, w=-2:
        // x(1+x)pʺ + (c+b1*x+b2*x²)pʹ + (v0+v1*x)p = 0.
        // In this case κ=4/5 and λ=4-2ε+ε²/42. Constants result from
        // substituting the ingoing prefactor directly in the radial ODE.
        let c = [g(6, 3, 2), g(0, -9, 4), g(0, 0, 1)];
        let b1 = [g(2, 3, 1), g(0, -41, 10), g(0, 0, 1)];
        let b2 = [g(0, 0, 1), g(0, -8, 5), g(0, 0, 1)];
        let v0 = [g(-33, 6, 4), g(23, -21, 4), g(-197, 0, 336)];
        let v1 = [g(0, 0, 1), g(12, -24, 5), g(-2, 0, 5)];
        for (j, current) in p.iter().enumerate().take(9) {
            let plus = &p[j + 1];
            let j_q = q(j);
            let mut next = c.clone().map(|z| z.scale(&q(j + 1)));
            next[0].re += &j_q * q(j + 1);
            let mut diag = b1.clone().map(|z| z.scale(&j_q));
            diag[0].re += &j_q * (&j_q - q(1));
            for k in 0..3 {
                diag[k].add_assign(&v0[k]);
            }
            for k in 0..3 {
                let mut residual = product_order(&next, plus, k);
                residual.add_assign(&product_order(&diag, current, k));
                if j > 0 {
                    let mut prev = b2.clone().map(|z| z.scale(&q(j - 1)));
                    for k in 0..3 {
                        prev[k].add_assign(&v1[k]);
                    }
                    residual.add_assign(&product_order(&prev, &p[j - 1], k));
                }
                assert!(
                    residual.is_zero(),
                    "x^{j} ε^{k}: {residual:?}, p0={:?}, p1={:?}",
                    p[0],
                    p[1]
                );
            }
        }
        assert_eq!(mst.nu2(), &rat(-107, 210));
        Ok(())
    }

    #[test]
    fn mst_irrational_kappa_keeps_the_bare_imaginary_frequency_term() -> Result<(), ResponseError> {
        let mode = KerrMode::new(Spin::Scalar, 3, 2, rat(1, 2))?;
        let p = mst_low_frequency(&mode)?.horizon_series(1);
        let kappa = Expr::pow_rational(exact(rat(3, 4)), rat(1, 2))?;
        let imaginary = |factor| {
            Expr::mul([
                kappa.clone(),
                exact(factor),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])
        };
        // From (1-iε-iτ)p₁ + V₀ p₀ = 0 at the horizon, where
        // V₀ = -λ - iτ - τ² + ε² - iεκ, λ = 12 - ε + O(ε²).
        assert_eq!(
            p[1][0],
            Expr::add([exact(rat(36, 7)), imaginary(rat(-172, 21))])
        );
        assert_eq!(p[0][1], imaginary(rat(1, 2)));
        assert_eq!(
            p[1][1],
            Expr::add([
                exact(rat(877, 98)),
                imaginary(rat(577, 147)),
                Expr::mul([
                    kappa.clone(),
                    Expr::add([exact(rat(316, 49)), imaginary(rat(-256, 147))])
                ]),
            ])
        );
        Ok(())
    }

    #[test]
    fn invalid_inputs_are_rejected() -> Result<(), ResponseError> {
        assert!(matches!(
            KerrMode::schwarzschild(Spin::Gravitational, 1),
            Err(ResponseError::SpinMultipole { .. })
        ));
        assert!(matches!(
            KerrMode::new(Spin::Scalar, 2, 3, q(0)),
            Err(ResponseError::AzimuthalIndex { .. })
        ));
        assert!(matches!(
            KerrMode::new(Spin::Scalar, 2, 0, q(1)),
            Err(ResponseError::NotSubextremal)
        ));
        assert!(matches!(
            tangherlini_scalar_response(3, 2),
            Err(ResponseError::SpacetimeDimension(3))
        ));
        Ok(())
    }

    fn evaluate_finite(coefficient: &Expr) -> f64 {
        use std::collections::BTreeMap;
        use symrs::math::{BinaryPrecision, evaluate_real};
        let precision = BinaryPrecision::new(53).expect("valid precision");
        evaluate_real(coefficient, &BTreeMap::new(), precision)
            .expect("finite real connection coefficient")
            .to_f64()
            .expect("binary64 result")
    }

    fn complex(re: i64, im: i64, denom: i64) -> Expr {
        Expr::add([
            exact(rat(re, denom)),
            Expr::mul([
                exact(rat(im, denom)),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ]),
        ])
    }

    fn rat(num: i64, denom: i64) -> BigRational {
        BigRational::new(num.into(), denom.into())
    }

    fn g(re: i64, im: i64, denom: i64) -> Coefficient {
        Coefficient {
            re: rat(re, denom),
            im_over_kappa: rat(im, denom),
        }
    }

    fn gaussian(expr: &Expr) -> Coefficient {
        if expr == &Expr::exact_constant(ExactConstant::ImaginaryUnit) {
            return g(0, 1, 1);
        }
        match expr.view() {
            ExprView::Rational(r) => Coefficient::real(r.clone()),
            ExprView::Add(terms) => terms
                .iter()
                .map(gaussian)
                .fold(g(0, 0, 1), |mut acc, term| {
                    acc.add_assign(&term);
                    acc
                }),
            ExprView::Mul(factors) => factors
                .iter()
                .map(gaussian)
                .fold(g(1, 0, 1), |acc, term| acc.product(&term, &q(1))),
            _ => panic!("not a Gaussian rational: {expr:?}"),
        }
    }

    fn product_order(a: &[Coefficient; 3], b: &[Coefficient; 3], order: usize) -> Coefficient {
        (0..=order).fold(g(0, 0, 1), |mut acc, n| {
            acc.add_assign(&a[n].product(&b[order - n], &q(1)));
            acc
        })
    }
}
