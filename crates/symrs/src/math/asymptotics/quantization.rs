//! One-dimensional Bohr–Sommerfeld and second-order Dunham quantization.

use num_rational::BigRational;
use symrs_algebra::Polynomial;
use symrs_core::{ExactConstant, Expr, Symbol};

use crate::math::{
    DefiniteIntegralOutcome, PredicateDecision, RealAlgebraicLimits, SpecialFunctionRequest,
    count_real_roots_in_open_interval, definite_integral, is_exact_positive,
    normalize_special_function,
};

use super::{AsymptoticsError, Result, at, derivative, normalize, positive_parameter, rational};

/// Exact actions in a quantization condition `J0 + eps² J2 = pi eps (n + mu)`.
#[derive(Clone, Debug)]
pub struct QuantizationAction {
    leading: Expr,
    second: Expr,
    maslov: BigRational,
}

impl QuantizationAction {
    /// Exact leading action, integrated from one endpoint to the other.
    pub const fn leading(&self) -> &Expr {
        &self.leading
    }

    /// Coefficient of `eps²` in the quantum action.
    pub const fn second(&self) -> &Expr {
        &self.second
    }

    /// The truncated quantization equation, expressed as a residual equal to zero.
    /// Set `second_order` to false for Bohr–Sommerfeld and true for Dunham.
    pub fn residual(&self, n: u64, eps: &Expr, second_order: bool) -> Result<Expr> {
        let eps = positive_parameter(eps)?;
        let threshold = Expr::mul([
            Expr::integer(-1),
            pi(),
            eps.clone(),
            Expr::from_normalized_rational(BigRational::from_integer(n.into()) + &self.maslov),
        ]);
        let correction = if second_order {
            Expr::mul([self.second.clone(), Expr::pow(eps, 2)?])
        } else {
            Expr::integer(0)
        };
        Ok(normalize(&Expr::add([
            self.leading.clone(),
            correction,
            threshold,
        ])))
    }
}

/// The proper action and formal finite-part correction on a certified real well.
/// In `eps² y'' = Q y`, `Q` has two simple bounding zeros and is negative inside.
#[derive(Clone, Debug)]
pub struct DunhamIntegrals {
    variable: Symbol,
    bounds: [BigRational; 2],
    momentum: Expr,
    correction: Expr,
}

impl DunhamIntegrals {
    /// The integration variable, rational bounds and integrand of the proper action.
    pub fn proper_action(&self) -> (&Symbol, &[BigRational; 2], &Expr) {
        (&self.variable, &self.bounds, &self.momentum)
    }

    /// The second-order integrand with the same bounds, to be integrated as
    /// a Hadamard finite part, not as an ordinary improper integral. This is
    /// the real-well version of the contour action with two simple turning points.
    pub const fn finite_part_integrand(&self) -> &Expr {
        &self.correction
    }

    /// Evaluate the proper action through the certified definite integrator.
    pub fn evaluate_proper_action(&self) -> Result<Expr> {
        match definite_integral(
            &self.momentum,
            &self.variable,
            self.bounds[0].clone(),
            self.bounds[1].clone(),
        ) {
            DefiniteIntegralOutcome::Finite(value) => Ok(value.value().clone()),
            _ => Err(AsymptoticsError::IntegrationFailed),
        }
    }
}

/// Construct the exact action integrands for a rational polynomial well.
/// Checks the endpoints, nonvanishing slopes and absence of zeros in the interior.
pub fn dunham_integrals(
    q: &Expr,
    x: &Symbol,
    lower: BigRational,
    upper: BigRational,
) -> Result<DunhamIntegrals> {
    let bounds = [Expr::from_rational(lower)?, Expr::from_rational(upper)?]
        .map(|bound| bound.as_rational().expect("rational endpoint").clone());
    if bounds[0] >= bounds[1] {
        return Err(AsymptoticsError::InvalidInput(
            "turning points must be strictly ordered",
        ));
    }
    let q_prime = verify_polynomial_well(q, x, &bounds)?;
    let p_squared = Expr::mul([Expr::integer(-1), q.clone()]);
    let momentum = power(p_squared.clone(), 1, 2)?;
    let correction = Expr::mul([
        rational(-1, 32),
        Expr::pow(q_prime, 2)?,
        power(p_squared, -5, 2)?,
    ]);
    Ok(DunhamIntegrals {
        variable: x.clone(),
        bounds,
        momentum,
        correction,
    })
}

fn verify_polynomial_well(q: &Expr, x: &Symbol, bounds: &[BigRational; 2]) -> Result<Expr> {
    if !q.domain_conditions().is_empty() || q.free_symbols_iter().any(|symbol| symbol != x) {
        return Err(AsymptoticsError::Unsupported(
            "well must be a real rational univariate polynomial",
        ));
    }
    let polynomial = Polynomial::from_expr(q).map_err(|_| {
        AsymptoticsError::Unsupported("well must be a real rational univariate polynomial")
    })?;
    let prime = derivative(q, x)?;
    for (index, bound) in bounds.iter().enumerate() {
        let point = Expr::from_normalized_rational(bound.clone());
        if !at(q, x, &point)?.is_zero() {
            return Err(AsymptoticsError::Unverified(
                "supplied endpoint is not a turning point",
            ));
        }
        let slope = at(&prime, x, &point)?;
        if slope.is_zero() {
            return Err(AsymptoticsError::Degenerate(
                "supplied turning point is not simple",
            ));
        }
        let signed_slope = if index == 0 {
            Expr::mul([Expr::integer(-1), slope])
        } else {
            slope
        };
        if is_exact_positive(&signed_slope) != PredicateDecision::True {
            return Err(AsymptoticsError::InvalidInput(
                "Q must be negative immediately inside both turning points",
            ));
        }
    }
    let roots = count_real_roots_in_open_interval(
        &polynomial,
        &bounds[0],
        &bounds[1],
        RealAlgebraicLimits::default(),
    )
    .map_err(|_| AsymptoticsError::Unverified("interior root count could not be certified"))?;
    if roots != 0 {
        return Err(AsymptoticsError::InvalidInput(
            "Q contains additional interior turning points",
        ));
    }
    Ok(prime)
}

/// Evaluate both actions for `Q(x) = strength*x^degree - energy`, with a
/// positive strength and energy and even `degree >= 2`. The physical
/// Schrödinger convention is recovered by setting `Q = 2m(V - E)`.
/// Unknown parameter signs are carried as explicit positivity conditions.
pub fn homogeneous_well_quantization(
    degree: u32,
    strength: &Expr,
    energy: &Expr,
) -> Result<QuantizationAction> {
    if degree < 2 || !degree.is_multiple_of(2) {
        return Err(AsymptoticsError::InvalidInput(
            "smooth homogeneous well requires positive even degree",
        ));
    }
    let d = i64::from(degree);
    let energy = positive_parameter(energy)?;
    let strength = positive_parameter(strength)?;
    let leading_beta = if d == 2 {
        Expr::mul([rational(1, 2), pi()])
    } else {
        beta(rat(1, d), rat(3, 2))?
    };
    let leading = Expr::mul([
        rational(2, d),
        power(strength.clone(), -1, d)?,
        power(energy.clone(), d + 2, 2 * d)?,
        leading_beta,
    ]);
    // The energy derivative of ∫ Q''/sqrt(-Q) is -24 times J2.
    let second = if d == 2 {
        Expr::integer(0)
    } else {
        Expr::mul([
            rational(-(d - 1), 24 * d),
            Expr::integer(d - 2),
            power(strength, 1, d)?,
            power(energy, -(d + 2), 2 * d)?,
            beta(rat(d - 1, d), rat(1, 2))?,
        ])
    };
    Ok(QuantizationAction {
        leading: normalize(&leading),
        second: normalize(&second),
        maslov: rat(1, 2),
    })
}

/// The Airy action for a positive linear ramp `Q(x) = slope*x - energy` on
/// the half line `x >= 0` with a Dirichlet wall at the origin. Its second-order
/// term comes from the Airy zero expansion, not a two-turning-point contour.
pub fn linear_ramp_quantization(slope: &Expr, energy: &Expr) -> Result<QuantizationAction> {
    let leading = Expr::mul([
        rational(2, 3),
        power(positive_parameter(energy)?, 3, 2)?,
        Expr::pow(positive_parameter(slope)?, -1)?,
    ]);
    let second = Expr::mul([rational(-5, 72), Expr::pow(leading.clone(), -1)?]);
    Ok(QuantizationAction {
        leading,
        second,
        maslov: rat(3, 4),
    })
}

fn beta(a: BigRational, b: BigRational) -> Result<Expr> {
    let gamma = |value| {
        normalize_special_function(SpecialFunctionRequest::Gamma(
            Expr::from_normalized_rational(value),
        ))
        .map_err(|_| AsymptoticsError::Unsupported("beta function normalization"))
    };
    Ok(Expr::mul([
        gamma(a.clone() + &b).and_then(|g| Ok(Expr::pow(g, -1)?))?,
        gamma(a)?,
        gamma(b)?,
    ]))
}

fn power(base: Expr, numerator: i64, denominator: i64) -> Result<Expr> {
    Ok(Expr::pow_rational(base, rat(numerator, denominator))?)
}

fn rat(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator_has_exact_action_and_no_dunham_shift() -> Result<()> {
        // m=2, omega=3, hbar=1, n=2; Q(x)=36x²-30 gives E=15/2.
        let action = homogeneous_well_quantization(2, &Expr::integer(36), &Expr::integer(30))?;
        assert!(action.second().is_zero());
        assert!(action.residual(2, &Expr::integer(1), true)?.is_zero());
        Ok(())
    }

    #[test]
    fn quartic_well_integrands_and_scale() -> Result<()> {
        let x = Symbol::new("x");
        let q = Expr::add([Expr::pow(Expr::from(x.clone()), 4)?, Expr::integer(-1)]);
        let integrals = dunham_integrals(&q, &x, rat(-1, 1), rat(1, 1))?;
        assert_eq!(
            at(integrals.proper_action().2, &x, &Expr::integer(0))?.as_rational(),
            Expr::integer(1).as_rational()
        );
        assert!(at(integrals.finite_part_integrand(), &x, &Expr::integer(0))?.is_zero());
        let action = homogeneous_well_quantization(4, &Expr::integer(1), &Expr::integer(1))?;
        let scaled = homogeneous_well_quantization(4, &Expr::integer(1), &Expr::integer(16))?;
        for (scaled, original, factor) in [
            (scaled.leading(), action.leading(), Expr::integer(8)),
            (scaled.second(), action.second(), rational(1, 8)),
        ] {
            assert!(
                normalize(&Expr::add([
                    scaled.clone(),
                    Expr::mul([Expr::integer(-1), factor, original.clone()])
                ]))
                .is_zero()
            );
        }
        Ok(())
    }

    #[test]
    fn a_well_cannot_cross_additional_even_multiplicity_zeros() -> Result<()> {
        let x = Symbol::new("x");
        let x_squared = Expr::pow(Expr::from(&x), 2)?;
        let q = (x_squared.clone() - 1) * Expr::pow(x_squared - rational(1, 4), 2)?;
        assert!(matches!(
            dunham_integrals(&q, &x, rat(-1, 1), rat(1, 1)),
            Err(AsymptoticsError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn linear_ramp_uses_dirichlet_maslov_index_and_airy_shift() -> Result<()> {
        let action = linear_ramp_quantization(&Expr::integer(2), &Expr::integer(4))?;
        assert_eq!(action.leading().as_rational(), Some(&rat(8, 3)));
        assert_eq!(action.second().as_rational(), Some(&rat(-5, 192)));
        assert_eq!(action.maslov, rat(3, 4));
        Ok(())
    }
}
