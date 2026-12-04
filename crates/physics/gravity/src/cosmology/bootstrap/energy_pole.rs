//! Exact Laurent leading-pole extraction in total-energy coordinates.

use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprError, Symbol};

/// Leading Laurent term `coefficient / E^order` along `E = 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TotalEnergyPole {
    order: u32,
    coefficient: Expr,
}

impl TotalEnergyPole {
    /// Positive order of the pole, not necessarily one.
    #[must_use]
    pub const fn order(&self) -> u32 {
        self.order
    }

    /// Coefficient at the leading negative power of total energy.
    #[must_use]
    pub const fn coefficient(&self) -> &Expr {
        &self.coefficient
    }
}

/// Extracts the leading Laurent pole of a rational expression in an independent
/// coordinate `E`. Use e.g. `k_n = E − Σ_{i<n} k_i` **before** constructing a
/// diagram, and hold the other coordinates (including internal wavenumbers) fixed.
///
/// Writing the function as `P/Q`, the smallest exponents of `E` in the two
/// polynomials give the order and the ratio of their corresponding coefficients
/// gives the leading coefficient. This accounts for cancellations before deciding
/// the order, rather than counting denominators in individual terms. `None`
/// denotes regularity at a generic point of `E = 0`. Coincident partial-energy
/// poles can be approached by choosing a separate specialization before this call.
/// The algorithm uses rational-function (meromorphic) semantics, not pointwise
/// evaluation or retention of removable holes. It does not handle logarithmic
/// branch points, non-integer powers, or other non-rational terms.
///
/// # Errors
/// Fails if `expression` is outside the rational fragment or conversion to the
/// exact rational-function field fails (for example due to exponent overflow).
pub fn leading_total_energy_pole(
    expression: &Expr,
    energy: &Symbol,
) -> Result<Option<TotalEnergyPole>, RationalFunctionError> {
    let rational = RationalFunction::from_expr_algebraic(expression)?;
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let numerator_index = numerator.variables().binary_search(energy).ok();
    let denominator_index = denominator.variables().binary_search(energy).ok();
    let Some(n) = valuation(numerator, numerator_index) else {
        return Ok(None);
    };
    let d =
        valuation(denominator, denominator_index).ok_or(RationalFunctionError::ZeroDenominator)?;
    if d <= n {
        return Ok(None);
    }
    let leading_num = coefficient_at(numerator, numerator_index, n)?;
    let leading_den = coefficient_at(denominator, denominator_index, d)?;
    Ok(Some(TotalEnergyPole {
        order: d - n,
        coefficient: leading_num.div(&leading_den)?,
    }))
}

fn valuation(polynomial: &Polynomial, energy_index: Option<usize>) -> Option<u32> {
    polynomial
        .terms()
        .map(|(powers, _)| power_at(powers, energy_index))
        .min()
}

fn coefficient_at(
    polynomial: &Polynomial,
    energy_index: Option<usize>,
    degree: u32,
) -> Result<Expr, ExprError> {
    let mut terms = Vec::new();
    for (powers, rational) in polynomial {
        if power_at(powers, energy_index) != degree {
            continue;
        }
        let mut term = Expr::from_normalized_rational(rational.clone());
        for (index, (&power, symbol)) in powers.iter().zip(polynomial.variables()).enumerate() {
            if Some(index) != energy_index && power != 0 {
                term *= Expr::pow(Expr::symbol(symbol.name()), power)?;
            }
        }
        terms.push(term);
    }
    Ok(Expr::add(terms))
}

fn power_at(powers: &[u32], index: Option<usize>) -> u32 {
    index.map_or(0, |i| powers[i])
}
