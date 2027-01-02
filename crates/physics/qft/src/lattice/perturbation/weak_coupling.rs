use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::approximation::quadrature::numerical::adaptive_gauss_kronrod;
use symrs_core::Expr;

use super::{PerturbationError, positive_real, reject_rational, square};
use crate::lattice::constants::discharge_pi_guard;

/// Four-dimensional scalar Watson (lattice tadpole) integral of
/// 1/(mass_squared + 4 sum_mu sin^2(p_mu/2)) with measure d^4p/(2pi)^4.
/// The finite massless value is Z0 (not 8*Z0, another Watson normalization).
/// Returns a deterministic f64 approximation, not an error enclosure.
pub fn watson_integral(mass_squared: f64) -> Result<f64, PerturbationError> {
    if !mass_squared.is_finite() || mass_squared < 0.0 {
        return Err(PerturbationError::Parameter {
            name: "mass_squared",
            range: "finite and nonnegative",
        });
    }
    let scale = 1.0 + mass_squared;
    let decay = mass_squared / scale;
    // Schwinger parameter t = x / ((1-x) scale); the four angular integrals
    // give [exp(-2t) I_0(2t)]^4. The massless tail is integrable at x = 1.
    let integral = adaptive_gauss_kronrod(
        |x| {
            let complement = 1.0 - x;
            let u = x / complement;
            (-decay * u).exp() * scaled_bessel_i0(2.0 * u / scale).powi(4) / complement.powi(2)
        },
        0.0,
        1.0,
        0.0,
        5e-13,
        1024,
    )?;
    Ok(integral.value / scale)
}

/// Plaquette mean link u0 = P^(1/4) on the real nonnegative branch.
/// P is the normalized real plaquette expectation in [0, 1].
pub fn plaquette_u0(plaquette: &Expr) -> Result<Expr, PerturbationError> {
    reject_rational(
        plaquette,
        |p| p.is_negative() || p > &BigRational::one(),
        "plaquette",
        "in [0, 1]",
    )?;
    Ok(Expr::pow_rational(
        plaquette.clone(),
        BigRational::new(1.into(), 4.into()),
    )?)
}

/// Leading pure-gauge Wilson plaquette P = 1 - g^2 (N^2-1)/(8N) + O(g^4).
/// Uses beta = 2N/g^2, normalized Re Tr U_p/N, and an infinite 4D lattice.
pub fn wilson_plaquette_one_loop(
    colors: usize,
    coupling: &Expr,
) -> Result<Expr, PerturbationError> {
    Ok(1 - wilson_plaquette_coefficient(colors)? * square(coupling))
}

/// Strictly truncated Wilson mean link, 1 - g^2 (N^2-1)/(32N) + O(g^4).
/// Unlike taking the fourth root of a truncated plaquette, no higher powers are retained.
pub fn wilson_u0_one_loop(colors: usize, coupling: &Expr) -> Result<Expr, PerturbationError> {
    Ok(1 - Expr::rational(1, 4)? * wilson_plaquette_coefficient(colors)? * square(coupling))
}

/// One-loop multiplicative matching factor 1 + g^2/(16 pi^2) [gamma ln(L) + B].
/// Supply the signed log coefficient gamma, dimensionless positive argument L,
/// and finite part B in the desired action, gauge and renormalization scheme.
pub fn one_loop_matching(
    coupling: &Expr,
    log_coefficient: &Expr,
    log_argument: &Expr,
    finite_part: &Expr,
) -> Result<Expr, PerturbationError> {
    let argument = positive_real(log_argument, "log argument")?;
    let log = if argument.as_rational().is_some_and(One::is_one) {
        Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        symrs::ln(argument)
    };
    let correction = square(coupling) * (log_coefficient * log + finite_part);
    if correction.is_zero() {
        return Ok(1 + correction);
    }
    let pi = symrs::pi();
    let matched = 1 + Expr::mul([correction, Expr::rational(1, 16)?, pi.pow_i64(-2)?]);
    Ok(discharge_pi_guard(matched))
}

/// One-loop Λ_MSbar/Λ_lattice = exp(-l0/(2 b0)), with b0 > 0.
/// Here 1/g_MSbar²(μ) = 1/g_lattice² + 2 b0 log(a μ) + l0 + O(g_lattice²).
/// Supply the finite matching coefficient l0 in exactly that convention.
pub fn lambda_ms_over_lattice(l0: &Expr, b0: &Expr) -> Result<Expr, PerturbationError> {
    let b0 = positive_real(b0, "b0")?;
    let exponent = (-l0).div(&(2 * b0))?;
    if exponent.is_zero() {
        Ok(Expr::integer(1).with_conditions(exponent.domain_conditions().iter().cloned()))
    } else {
        Ok(symrs::exp(exponent))
    }
}

fn wilson_plaquette_coefficient(colors: usize) -> Result<Expr, PerturbationError> {
    if colors < 2 {
        return Err(PerturbationError::Parameter {
            name: "color count",
            range: "at least two",
        });
    }
    let n = BigInt::from(colors);
    Ok(Expr::rational(&n * &n - 1, 8 * n)?)
}

fn scaled_bessel_i0(z: f64) -> f64 {
    if z < 40.0 {
        return (-z).exp()
            * symrs::math::eval_bessel_i_f64(0, z).expect("I0 series converges for z in [0,40)");
    }
    // DLMF 10.40.1 at nu=0. Scaling first avoids the exp(z) overflow.
    let mut term = 1.0;
    let mut sum = term;
    for k in 1..=16 {
        let odd = f64::from(2 * k - 1);
        term *= (odd * odd) / (8.0 * f64::from(k) * z);
        sum += term;
    }
    sum / ((2.0 * std::f64::consts::PI).sqrt() * z.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watson_massless_and_large_mass_normalization() {
        let value = watson_integral(0.0).unwrap();
        assert!(
            (value - 0.154_933_390_231_060_2).abs() < 5e-14,
            "{value:.17}"
        );
        assert!(watson_integral(1.0).unwrap() < value);
        assert!((watson_integral(1e8).unwrap() * 1e8 - (1.0 - 8e-8)).abs() < 1e-13);
        assert!(watson_integral(f64::NAN).is_err());
        assert!(watson_integral(-0.1).is_err());
    }

    #[test]
    fn exact_tadpole_conventions() {
        let g = Expr::integer(1);
        assert_eq!(
            wilson_plaquette_one_loop(3, &g).unwrap(),
            Expr::rational(2, 3).unwrap()
        );
        assert_eq!(
            wilson_u0_one_loop(3, &g).unwrap(),
            Expr::rational(11, 12).unwrap()
        );
        assert_eq!(
            plaquette_u0(&Expr::rational(1, 16).unwrap()).unwrap(),
            Expr::rational(1, 2).unwrap()
        );
        assert!(one_loop_matching(&g, &g, &Expr::integer(0), &g).is_err());
    }

    #[test]
    fn convention_explicit_matching_uses_the_supplied_constants() {
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let two = Expr::integer(2);
        assert_eq!(
            lambda_ms_over_lattice(&two, &one).unwrap(),
            symrs::exp(Expr::integer(-1))
        );
        assert_eq!(lambda_ms_over_lattice(&zero, &one).unwrap(), one);
        assert!(lambda_ms_over_lattice(&one, &zero).is_err());
        assert_eq!(one_loop_matching(&one, &two, &one, &zero).unwrap(), one);
        for finite in [1, 16] {
            let matched = one_loop_matching(&one, &zero, &one, &Expr::integer(finite)).unwrap();
            let value =
                symrs::math::numeric::eval::evaluate_real_binary64(&matched, &Default::default())
                    .unwrap();
            let expected = 1.0 + f64::from(finite) / (16.0 * std::f64::consts::PI.powi(2));
            assert!((value - expected).abs() < 1e-14);
        }
    }
}
