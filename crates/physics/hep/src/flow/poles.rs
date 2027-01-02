//! Complex singular poles of the epsilon-expanded flow matrix.
//!
//! For an entry `M_ij(x, ε) = N(x, ε) / D(x, ε)` of the coefficient matrix,
//! write `D = ε^d (D_0(x) + ε D_1(x) + ...)`. Dividing the entry by its own
//! lowest regulator order and setting `ε = 0` leaves a rational function whose
//! denominator is `D_0`, so the `x`-singularities of the expansion are the
//! zeros of `D_0`. This strips regulator factors instead of substituting
//! `ε = 0` blindly: a denominator like `ε (x - 1)` has no meaningful value at
//! `ε = 0` as written, but its leading coefficient `x - 1` still locates the
//! pole.
//!
//! Shared factors are removed over Q before certified complex isolation.
//! Only the final pole coordinates are converted to binary64.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::ball::{ComplexBall, certify_polynomial_roots};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::{Symbol, UniPolynomial};

use super::{Complex64, DifferentialEquationSystem, FlowError};

impl DifferentialEquationSystem {
    /// Returns the complex poles of the `ε → 0` expansion of the flow matrix.
    ///
    /// Every matrix entry contributes the zeros of the lowest-regulator-order part
    /// of its denominator. Zeros are square-free reduced exactly over `Q` before
    /// numerical root finding, and the result is deduplicated and sorted by real
    /// then imaginary part.
    /// For an exact complex matrix, the real and imaginary parts are expanded
    /// separately. Their denominator roots give a conservative convergence
    /// radius and can include reflected non-real poles.
    ///
    /// # Errors
    ///
    /// Returns an error if isolation fails, a coordinate is outside the
    /// binary64 range, or distinct poles round to the same binary64 point.
    pub fn singular_poles(&self) -> Result<Vec<Complex64>, FlowError> {
        let mut poles = Vec::new();
        for root in self.certified_poles(BinaryPrecision::new(80)?)? {
            let (re, im) = root.midpoint();
            poles.push(Complex64::new(rational_to_f64(re)?, rational_to_f64(im)?));
        }
        poles.sort_by(|left, right| {
            left.re
                .total_cmp(&right.re)
                .then_with(|| left.im.total_cmp(&right.im))
        });
        if poles.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FlowError::Numerical(
                "distinct poles coincide at binary64 precision".into(),
            ));
        }
        Ok(poles)
    }

    pub(super) fn certified_poles(
        &self,
        precision: BinaryPrecision,
    ) -> Result<Vec<ComplexBall>, FlowError> {
        self.require_specialized()?;
        let parameter = self.parameter();
        let epsilon = self.epsilon();
        let mut denominators = Vec::new();
        for (real, imaginary) in self.entries_with_imaginary() {
            symrs_core::check_cancelled()?;
            for entry in std::iter::once(real).chain(imaginary) {
                if let Some(denominator) = entry_denominator(entry, &parameter, &epsilon)?
                    && !denominators.contains(&denominator)
                {
                    denominators.push(denominator);
                }
            }
        }
        // The radical of the LCM has exactly the union of the pole sets, even
        // when entries share only part of a denominator or differ in multiplicity.
        let mut denominators = denominators.into_iter();
        let Some(mut common) = denominators.next() else {
            return Ok(Vec::new());
        };
        for denominator in denominators {
            symrs_core::check_cancelled()?;
            let shared = common.gcd(&denominator);
            let new_factor = denominator.exact_quotient(&shared).ok_or_else(|| {
                FlowError::Numerical("exact pole denominator division failed".into())
            })?;
            let length = common
                .coefficients()
                .len()
                .checked_add(new_factor.coefficients().len() - 1)
                .filter(|&n| crate::fits_dense_buffer::<BigRational>(&[n]));
            if length.is_none() {
                return Err(FlowError::InvalidInput(
                    "common pole denominator exceeds dense coefficient storage".into(),
                ));
            }
            common = common.mul(&new_factor);
        }
        Ok(certify_polynomial_roots(&common, precision)?)
    }
}

/// Returns the normalized parameter denominator of one entry.
///
/// Specialization restricts entry variables to the flow parameter and the
/// regulator. The lowest regulator order is selected first, then the parameter
/// degree is bounded before the dense coefficient buffer is allocated.
fn entry_denominator(
    entry: &symrs_algebra::RationalFunction,
    parameter: &Symbol,
    epsilon: &Symbol,
) -> Result<Option<UniPolynomial>, FlowError> {
    let denominator = entry.denominator();
    let variables = denominator.variables();
    debug_assert!(
        variables
            .iter()
            .all(|symbol| symbol == parameter || symbol == epsilon)
    );
    let Some(parameter_index) = variables.iter().position(|symbol| symbol == parameter) else {
        return Ok(None);
    };
    let epsilon_index = variables.iter().position(|symbol| symbol == epsilon);
    let epsilon_power = |exponents: &[u32]| epsilon_index.map_or(0, |index| exponents[index]);

    let minimum = denominator
        .terms()
        .map(|(exponents, _)| epsilon_power(exponents))
        .min()
        .unwrap_or(0);
    let degree = denominator
        .terms()
        .filter(|(exponents, _)| epsilon_power(exponents) == minimum)
        .map(|(exponents, _)| exponents[parameter_index] as usize)
        .max()
        .unwrap_or(0);
    if degree == 0 {
        return Ok(None);
    }
    if !crate::fits_dense_buffer::<BigRational>(&[degree.saturating_add(1)]) {
        return Err(FlowError::InvalidInput(
            "leading denominator exceeds dense coefficient storage".into(),
        ));
    }

    let mut coefficients = vec![BigRational::zero(); degree + 1];
    for (exponents, coefficient) in denominator.terms() {
        if epsilon_power(exponents) == minimum {
            coefficients[exponents[parameter_index] as usize] += coefficient;
        }
    }
    let polynomial = UniPolynomial::from_coefficients(coefficients);
    let leading = polynomial
        .leading_coefficient()
        .expect("nonconstant denominator");
    Ok(Some(polynomial.scale(&(BigRational::one() / leading))))
}

fn rational_to_f64(value: &BigRational) -> Result<f64, FlowError> {
    let converted = value
        .to_f64()
        .filter(|number| number.is_finite() && (*number != 0.0 || value.is_zero()));
    converted.ok_or_else(|| FlowError::Numerical("pole coordinate is outside the f64 range".into()))
}

#[cfg(test)]
mod tests {
    use symrs_algebra::{Expr, Polynomial, RationalFunction};

    use super::*;

    fn entry(numerator: Expr, denominator: Expr) -> RationalFunction {
        RationalFunction::new(
            Polynomial::from_expr(&numerator).expect("polynomial numerator"),
            Polynomial::from_expr(&denominator).expect("polynomial denominator"),
        )
        .expect("rational function")
    }

    fn parameter() -> Symbol {
        Symbol::new("x")
    }

    fn epsilon() -> Symbol {
        Symbol::new("epsilon")
    }

    fn pole_values(entry: &RationalFunction) -> Vec<Complex64> {
        DifferentialEquationSystem::from_matrix(parameter(), epsilon(), vec![vec![entry.clone()]])
            .expect("flow system")
            .singular_poles()
            .expect("pole extraction")
    }

    fn assert_pole(actual: Complex64, expected_re: f64, expected_im: f64) {
        assert!(
            (actual.re - expected_re).abs() < 1.0e-10,
            "real part: {actual:?}"
        );
        assert!(
            (actual.im - expected_im).abs() < 1.0e-10,
            "imaginary part: {actual:?}"
        );
    }

    #[test]
    fn large_repeated_pole_is_reduced_before_root_finding() {
        let pole = RationalFunction::variable(parameter())
            .pow(513)
            .unwrap()
            .reciprocal()
            .unwrap();
        assert_eq!(pole_values(&pole), [Complex64::ZERO]);
    }

    #[test]
    fn extracts_a_simple_real_pole() {
        let expression = entry(
            Expr::integer(1),
            Expr::add([Expr::symbol("x"), Expr::integer(-1)]),
        );
        let poles = pole_values(&expression);
        assert_eq!(poles.len(), 1);
        assert_pole(poles[0], 1.0, 0.0);
    }

    #[test]
    fn strips_a_regulator_factor_from_the_denominator() {
        let expression = entry(
            Expr::integer(1),
            Expr::mul([
                Expr::symbol("epsilon"),
                Expr::add([Expr::symbol("x"), Expr::integer(-2)]),
            ]),
        );
        let poles = pole_values(&expression);
        assert_eq!(poles.len(), 1);
        assert_pole(poles[0], 2.0, 0.0);
    }

    #[test]
    fn keeps_only_the_lowest_regulator_order() {
        let denominator = Expr::add([
            Expr::add([Expr::symbol("x"), Expr::integer(-1)]),
            Expr::mul([
                Expr::symbol("epsilon"),
                Expr::add([Expr::symbol("x"), Expr::integer(-2)]),
            ]),
        ]);
        let expression = entry(Expr::integer(1), denominator);
        let poles = pole_values(&expression);
        assert_eq!(poles.len(), 1);
        assert_pole(poles[0], 1.0, 0.0);
    }

    #[test]
    fn collapses_a_repeated_pole_to_one_value() {
        let factor = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
        let expression = entry(Expr::integer(1), Expr::pow(factor, 2).expect("square"));
        let poles = pole_values(&expression);
        assert_eq!(poles.len(), 1);
        assert_pole(poles[0], 1.0, 0.0);
    }

    #[test]
    fn finds_complex_conjugate_poles() {
        let expression = entry(
            Expr::integer(1),
            Expr::add([
                Expr::pow(Expr::symbol("x"), 2).expect("square"),
                Expr::integer(1),
            ]),
        );
        let mut poles = pole_values(&expression);
        poles.sort_by(|left, right| left.im.total_cmp(&right.im));
        assert_eq!(poles.len(), 2);
        assert_pole(poles[0], 0.0, -1.0);
        assert_pole(poles[1], 0.0, 1.0);
    }

    #[test]
    fn skips_a_denominator_without_the_flow_parameter() {
        let expression = entry(Expr::integer(1), Expr::integer(3));
        assert!(pole_values(&expression).is_empty());
    }

    #[test]
    fn finds_real_poles_of_a_cubic_denominator() {
        let denominator = Expr::add([
            Expr::pow(Expr::symbol("x"), 3).expect("cube"),
            Expr::mul([Expr::integer(-1), Expr::symbol("x")]),
        ]);
        let expression = entry(Expr::integer(1), denominator);
        let poles = pole_values(&expression);
        assert_eq!(poles.len(), 3);
        assert_pole(poles[0], -1.0, 0.0);
        assert_pole(poles[1], 0.0, 0.0);
        assert_pole(poles[2], 1.0, 0.0);
    }

    #[test]
    fn collects_and_sorts_poles_from_the_matrix() {
        let pole_at = |offset: i32| {
            entry(
                Expr::integer(1),
                Expr::add([Expr::symbol("x"), Expr::integer(offset)]),
            )
        };
        let matrix = vec![vec![pole_at(-1), pole_at(1)], vec![pole_at(-1), pole_at(1)]];
        let system = DifferentialEquationSystem::from_matrix(parameter(), epsilon(), matrix)
            .expect("flow system");
        let poles = system.singular_poles().expect("poles");
        assert_eq!(poles.len(), 2);
        assert_pole(poles[0], -1.0, 0.0);
        assert_pole(poles[1], 1.0, 0.0);
    }

    fn close_poles(bits: u32) -> DifferentialEquationSystem {
        let x = Expr::symbol("x");
        let factor = Expr::add([x.clone(), Expr::integer(-1)]);
        let close = Expr::add([factor.clone(), Expr::rational(-1, 1_u64 << bits).unwrap()]);
        let a = entry(Expr::integer(1), factor.clone());
        let b = entry(Expr::integer(1), Expr::mul([factor, close]));
        DifferentialEquationSystem::from_matrix(
            parameter(),
            epsilon(),
            vec![vec![a.clone(), b.clone()], vec![b, a]],
        )
        .unwrap()
    }

    #[test]
    fn exact_common_factors_do_not_merge_distinct_poles_within_64_ulps() {
        let poles = close_poles(50).singular_poles().unwrap();
        assert_eq!(
            poles,
            [Complex64::ONE, Complex64::new(1.0 + 2.0_f64.powi(-50), 0.0)]
        );
    }

    #[test]
    fn binary64_collision_is_an_error_not_a_merge() {
        assert!(matches!(
            close_poles(60).singular_poles(),
            Err(FlowError::Numerical(_))
        ));
    }
}
