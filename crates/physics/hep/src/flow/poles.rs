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
//! `D_0` is reduced to its square-free part with exact rational derivative and
//! GCD arithmetic, then its roots are computed in complex double precision:
//! closed forms for degrees one and two, Durand-Kerner iteration otherwise.
//! Multiplicity is therefore irrelevant. Entries with identical leading
//! denominators are solved once, independently computed roots merge only at
//! binary64 roundoff, and the final list is sorted.
//!
//! # Numerical limits
//!
//! The system constructors restrict entry variables to the flow parameter and
//! regulator, so after epsilon is stripped the leading denominator is a
//! rational polynomial in the flow parameter. Coefficients outside the
//! binary64 exponent range, denominators above [`MAX_POLE_DEGREE`], root
//! iterations that cannot be certified, and distinct roots of one denominator
//! closer than binary64 roundoff are reported as [`FlowError::Numerical`]
//! rather than returned with silently lost accuracy.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::{Symbol, UniPolynomial};

use super::{Complex64, DifferentialEquationSystem, FlowError};

/// Largest leading-denominator degree accepted by the root finder.
const MAX_POLE_DEGREE: usize = 512;
/// Step threshold for the Durand-Kerner iteration.
const ROOT_TOLERANCE: f64 = 1.0e-12;
/// Relative residual accepted when certifying a computed pole.
const RESIDUAL_TOLERANCE: f64 = 1.0e-8;
/// Machine-precision relative distance for merging independent pole values.
const DEDUP_TOLERANCE: f64 = 64.0 * f64::EPSILON;
/// Iteration cap for the Durand-Kerner root finder.
const MAX_ROOT_ITERATIONS: usize = 512;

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
    /// Returns [`FlowError::Numerical`] when a coefficient is outside the binary64
    /// range, the denominator exceeds [`MAX_POLE_DEGREE`], or a root cannot be
    /// certified.
    pub fn singular_poles(&self) -> Result<Vec<Complex64>, FlowError> {
        singular_poles(self)
    }
}

fn singular_poles(system: &DifferentialEquationSystem) -> Result<Vec<Complex64>, FlowError> {
    let mut poles = Vec::new();
    for denominator in pole_denominators(system)? {
        for pole in roots_of_square_free(&denominator)? {
            push_unique(&mut poles, pole);
        }
    }
    poles.sort_by(|left, right| {
        left.re
            .total_cmp(&right.re)
            .then_with(|| left.im.total_cmp(&right.im))
    });
    Ok(poles)
}

pub(super) fn pole_denominators(
    system: &DifferentialEquationSystem,
) -> Result<Vec<UniPolynomial>, FlowError> {
    let parameter = system.parameter();
    let epsilon = system.epsilon();
    let mut denominators = Vec::new();
    for (real, imaginary) in system.entries_with_imaginary() {
        for entry in std::iter::once(real).chain(imaginary) {
            if let Some(denominator) = entry_denominator(entry, &parameter, &epsilon)?
                && !denominators.contains(&denominator)
            {
                denominators.push(denominator);
            }
        }
    }
    Ok(denominators)
}

/// Returns the normalized square-free parameter denominator of one entry.
///
/// The system invariant restricts entry variables to the flow parameter and the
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
    if degree > MAX_POLE_DEGREE {
        return Err(FlowError::Numerical(format!(
            "leading denominator degree {degree} exceeds the supported maximum {MAX_POLE_DEGREE}"
        )));
    }

    let mut coefficients = vec![BigRational::zero(); degree + 1];
    for (exponents, coefficient) in denominator.terms() {
        if epsilon_power(exponents) == minimum {
            coefficients[exponents[parameter_index] as usize] += coefficient;
        }
    }
    let polynomial = UniPolynomial::from_coefficients(coefficients);
    let square_free = square_free_part(&polynomial)?;
    Ok(Some(monic_polynomial(&square_free)))
}

/// Exact square-free part over `Q`.
fn square_free_part(polynomial: &UniPolynomial) -> Result<UniPolynomial, FlowError> {
    if polynomial.degree().is_none() {
        return Ok(polynomial.clone());
    }
    let derivative = polynomial.derivative();
    if derivative.is_zero() {
        return Ok(polynomial.clone());
    }
    let common = polynomial.gcd(&derivative);
    polynomial.exact_quotient(&common).ok_or_else(|| {
        FlowError::Numerical("exact square-free division failed in pole extraction".into())
    })
}

/// Divides a nonzero polynomial by its exact leading coefficient.
fn monic_polynomial(polynomial: &UniPolynomial) -> UniPolynomial {
    match polynomial.leading_coefficient() {
        Some(leading) => polynomial.scale(&(BigRational::one() / leading.clone())),
        None => UniPolynomial::zero(),
    }
}

/// Converts a monic exact polynomial into binary64 coefficients.
fn root_coefficients(polynomial: &UniPolynomial) -> Result<Vec<f64>, FlowError> {
    let Some(degree) = polynomial.degree() else {
        return Ok(Vec::new());
    };
    let mut coefficients = Vec::with_capacity(degree + 1);
    for power in 0..=degree {
        coefficients.push(rational_to_f64(&polynomial.coefficient(power))?);
    }
    coefficients[degree] = 1.0;
    Ok(coefficients)
}

/// Converts an exact rational coefficient into a finite binary64 value.
fn rational_to_f64(value: &BigRational) -> Result<f64, FlowError> {
    let converted = value
        .to_f64()
        .filter(|number| number.is_finite() && (*number != 0.0 || value.is_zero()));
    converted.ok_or_else(|| {
        FlowError::Numerical("rational pole coefficient is outside the f64 range".into())
    })
}

/// Returns the distinct roots of a square-free polynomial.
pub(super) fn roots_of_square_free(
    polynomial: &UniPolynomial,
) -> Result<Vec<Complex64>, FlowError> {
    let degree = polynomial.degree().unwrap_or(0);
    if degree == 0 {
        return Ok(Vec::new());
    }
    if degree > MAX_POLE_DEGREE {
        return Err(FlowError::Numerical(format!(
            "pole polynomial degree {degree} exceeds the supported maximum {MAX_POLE_DEGREE}"
        )));
    }

    let monic = root_coefficients(&monic_polynomial(polynomial))?;
    let roots = match degree {
        1 => vec![Complex64::from(-monic[0])],
        2 => quadratic_roots(&monic)?,
        _ => durand_kerner(&monic)?,
    };
    for root in &roots {
        certify_root(&monic, *root)?;
    }
    ensure_distinct(&roots, degree)?;

    let mut roots = roots;
    roots.sort_by(|left, right| {
        left.re
            .total_cmp(&right.re)
            .then_with(|| left.im.total_cmp(&right.im))
    });
    Ok(roots)
}

/// Rejects numerically indistinguishable roots of a square-free polynomial.
fn ensure_distinct(roots: &[Complex64], degree: usize) -> Result<(), FlowError> {
    for (index, left) in roots.iter().enumerate() {
        if roots[index + 1..]
            .iter()
            .any(|right| same_pole(*left, *right))
        {
            return Err(FlowError::Numerical(format!(
                "distinct pole roots are numerically indistinguishable for degree {degree}"
            )));
        }
    }
    Ok(())
}

/// Closed-form roots of a monic quadratic.
fn quadratic_roots(monic: &[f64]) -> Result<Vec<Complex64>, FlowError> {
    let linear = monic[1];
    let constant = monic[0];
    let discriminant = linear * linear - 4.0 * constant;
    if !discriminant.is_finite() {
        return Err(FlowError::Numerical(
            "quadratic pole discriminant is not finite".into(),
        ));
    }
    let root = if discriminant >= 0.0 {
        Complex64::from(discriminant.sqrt())
    } else {
        Complex64::new(0.0, (-discriminant).sqrt())
    };
    let center = Complex64::from(-0.5 * linear);
    Ok(vec![center + root * 0.5, center - root * 0.5])
}

/// Sequential Durand-Kerner root iteration for a monic polynomial.
fn durand_kerner(monic: &[f64]) -> Result<Vec<Complex64>, FlowError> {
    let degree = monic.len() - 1;
    let radius = 1.0
        + monic[..degree]
            .iter()
            .fold(0.0_f64, |largest, coefficient| {
                largest.max(coefficient.abs())
            });
    let mut roots = (0..degree)
        .map(|index| {
            let angle = std::f64::consts::TAU * (index as f64 + 0.25) / degree as f64;
            Complex64::new(radius * angle.cos(), radius * angle.sin())
        })
        .collect::<Vec<_>>();

    let mut converged = false;
    for _ in 0..MAX_ROOT_ITERATIONS {
        let scale = roots.iter().map(|root| root.norm()).fold(1.0_f64, f64::max);
        let mut max_step = 0.0_f64;
        for index in 0..degree {
            let current = roots[index];
            let mut denominator = Complex64::ONE;
            for (other, value) in roots.iter().enumerate() {
                if other != index {
                    denominator = denominator * (current - *value);
                }
            }
            if denominator.norm_sqr() == 0.0 {
                return Err(FlowError::Numerical(
                    "Durand-Kerner roots collided before convergence".into(),
                ));
            }
            let correction = evaluate_polynomial(monic, current) / denominator;
            roots[index] = current - correction;
            max_step = max_step.max(correction.norm());
        }
        if max_step <= ROOT_TOLERANCE * scale {
            converged = true;
            break;
        }
    }
    if !converged || roots.iter().any(|root| !root.is_finite()) {
        return Err(FlowError::Numerical(format!(
            "Durand-Kerner iteration did not converge for degree {degree}"
        )));
    }
    for root in &mut roots {
        polish_root(monic, root);
    }
    Ok(roots)
}

/// One Newton polish per root against the square-free polynomial.
fn polish_root(monic: &[f64], root: &mut Complex64) {
    let derivative = monic_derivative(monic);
    for _ in 0..3 {
        let value = evaluate_polynomial(monic, *root);
        let slope = evaluate_polynomial(&derivative, *root);
        if slope.norm_sqr() == 0.0 {
            return;
        }
        let correction = value / slope;
        *root -= correction;
        if correction.norm() <= ROOT_TOLERANCE {
            return;
        }
    }
}

/// Derivative of a monic coefficient vector.
fn monic_derivative(monic: &[f64]) -> Vec<f64> {
    monic
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, coefficient)| coefficient * power as f64)
        .collect()
}

/// Horner evaluation of a real-coefficient polynomial at a complex point.
fn evaluate_polynomial(coefficients: &[f64], point: Complex64) -> Complex64 {
    coefficients
        .iter()
        .rev()
        .fold(Complex64::ZERO, |value, coefficient| {
            value * point + Complex64::from(*coefficient)
        })
}

/// Checks that a computed root is finite and has a small relative residual.
fn certify_root(monic: &[f64], root: Complex64) -> Result<(), FlowError> {
    if !root.is_finite() {
        return Err(FlowError::Numerical("pole root is not finite".into()));
    }
    let magnitude = root.norm();
    let scale = monic
        .iter()
        .enumerate()
        .fold(0.0_f64, |total, (power, coefficient)| {
            total + coefficient.abs() * magnitude.powi(power as i32)
        });
    let residual = evaluate_polynomial(monic, root).norm();
    if !scale.is_finite() || residual > RESIDUAL_TOLERANCE * scale.max(1.0) {
        return Err(FlowError::Numerical(format!(
            "pole root certification failed with residual {residual:.3e}"
        )));
    }
    Ok(())
}

/// Inserts a pole unless an equal value is already present.
fn push_unique(poles: &mut Vec<Complex64>, candidate: Complex64) {
    if poles.iter().any(|existing| same_pole(*existing, candidate)) {
        return;
    }
    poles.push(candidate);
}

/// Relative comparison used to deduplicate numerically computed poles.
fn same_pole(left: Complex64, right: Complex64) -> bool {
    let scale = left.norm().max(right.norm()).max(1.0);
    (left - right).norm() <= DEDUP_TOLERANCE * scale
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

    fn entry_poles(
        entry: &RationalFunction,
        parameter: &Symbol,
        epsilon: &Symbol,
    ) -> Result<Vec<Complex64>, FlowError> {
        match entry_denominator(entry, parameter, epsilon)? {
            Some(denominator) => roots_of_square_free(&denominator),
            None => Ok(Vec::new()),
        }
    }

    fn parameter() -> Symbol {
        Symbol::new("x")
    }

    fn epsilon() -> Symbol {
        Symbol::new("epsilon")
    }

    fn pole_values(entry: &RationalFunction) -> Vec<Complex64> {
        entry_poles(entry, &parameter(), &epsilon()).expect("pole extraction")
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

    #[test]
    fn merges_roundoff_but_keeps_nearby_distinct_poles() {
        let mut poles = Vec::new();
        push_unique(&mut poles, Complex64::new(1.0, 0.0));
        push_unique(&mut poles, Complex64::new(1.0 + 1.0e-15, 0.0));
        push_unique(&mut poles, Complex64::new(1.0 + 1.0e-9, 0.0));
        push_unique(&mut poles, Complex64::new(0.0, 1.0));
        assert_eq!(poles.len(), 3);
    }
}
