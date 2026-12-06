//! Exact local contributions to large-positive-parameter exponential integrals.
//!
//! Inputs must be smooth (holomorphic on complex contours) to the required orders,
//! with all expression domain conditions satisfied. The caller must justify any
//! localization, tail estimate, and contour deformation, and sum contributions from
//! other relevant endpoints and saddles. No global dominance is inferred here.

use num_rational::BigRational;
use num_traits::Signed;
use symrs_core::{ExactConstant, Expr, Symbol};

use super::{AsymptoticsError, Result, check_order, jet, normalize, rational};
use crate::math::{
    PredicateDecision, complex_expand, complex_im, complex_re, exact_not_equal, is_exact_negative,
    is_exact_positive, sympy_simplify::gammasimp,
};

/// Maximum inclusive correction index for local expansions.
pub const MAX_INTEGRAL_ORDER: usize = 12;
/// Maximum certified leading phase degree at a real endpoint or saddle.
pub const MAX_LEADING_PHASE_ORDER: usize = 8;
/// Maximum polynomial amplitude degree in the cubic Airy normal form.
pub const MAX_AIRY_AMPLITUDE_DEGREE: usize = 64;

/// `exp(exponential_rate * λ) * prefactor * Σ_k coefficients[k] * λ^(leading_power + k*step_power)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegralExpansion {
    pub exponential_rate: Expr,
    pub leading_power: BigRational,
    pub step_power: BigRational,
    pub prefactor: Expr,
    pub coefficients: Vec<Expr>,
}

/// Endpoint of the integration interval, oriented from left to right.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndpointSide {
    Left,
    Right,
}

/// Local model for a real-valued phase on a real integration interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RealPhaseModel {
    /// Interior maximum of `exp(λ φ)`.
    LaplaceInterior,
    /// One-sided maximum of `exp(λ φ)`.
    LaplaceEndpoint(EndpointSide),
    /// Interior stationary point of `exp(i λ φ)`.
    StationaryInterior,
    /// Endpoint contribution to `exp(i λ φ)` on an oriented interval.
    StationaryEndpoint(EndpointSide),
}

/// Nondegenerate interior Laplace expansion for `exp(λ φ)` at a real maximum.
pub fn laplace_interior(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    order: usize,
) -> Result<IntegralExpansion> {
    real_phase(
        amplitude,
        phase,
        var,
        point,
        RealPhaseModel::LaplaceInterior,
        2,
        order,
    )
}

/// Laplace expansion for `exp(λ φ)` at an endpoint with nonzero inward derivative.
pub fn laplace_endpoint(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    side: EndpointSide,
    order: usize,
) -> Result<IntegralExpansion> {
    real_phase(
        amplitude,
        phase,
        var,
        point,
        RealPhaseModel::LaplaceEndpoint(side),
        1,
        order,
    )
}

/// Nondegenerate interior stationary phase expansion for `exp(i λ φ)`.
pub fn stationary_phase(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    order: usize,
) -> Result<IntegralExpansion> {
    real_phase(
        amplitude,
        phase,
        var,
        point,
        RealPhaseModel::StationaryInterior,
        2,
        order,
    )
}

/// Nonstationary endpoint contribution to `exp(i λ φ)`.
pub fn stationary_phase_endpoint(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    side: EndpointSide,
    order: usize,
) -> Result<IntegralExpansion> {
    real_phase(
        amplitude,
        phase,
        var,
        point,
        RealPhaseModel::StationaryEndpoint(side),
        1,
        order,
    )
}

/// Real Laplace or oscillatory expansion with first nonzero phase derivative
/// of degree `leading_order`. `order` is the inclusive correction index.
///
/// The point and phase must be real. Decay at a Laplace endpoint is tested in
/// the inward direction. A full even-degree model has step `-2/leading_order`
/// (odd powers cancel); other models have step `-1/leading_order`.
pub fn real_phase(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    model: RealPhaseModel,
    leading_order: usize,
    order: usize,
) -> Result<IntegralExpansion> {
    check_order(order, MAX_INTEGRAL_ORDER)?;
    check_order(leading_order, MAX_LEADING_PHASE_ORDER)?;
    let (side, oscillatory) = match model {
        RealPhaseModel::LaplaceInterior => (None, false),
        RealPhaseModel::LaplaceEndpoint(side) => (Some(side), false),
        RealPhaseModel::StationaryInterior => (None, true),
        RealPhaseModel::StationaryEndpoint(side) => (Some(side), true),
    };
    let full = side.is_none();
    if leading_order == 0 || (full && leading_order < 2) {
        return Err(AsymptoticsError::InvalidInput(
            "phase degree must be positive (at least two in the interior)",
        ));
    }
    if full && !oscillatory && !leading_order.is_multiple_of(2) {
        return Err(AsymptoticsError::InvalidInput(
            "an interior Laplace maximum requires even leading degree",
        ));
    }
    let tangent = Expr::integer(if side == Some(EndpointSide::Right) {
        -1
    } else {
        1
    });
    let stride = stride(full, leading_order);
    let mut phase = phase_jet(phase, var, point, &tangent, leading_order, order * stride)?;
    let model = Moments::new(leading_order, full, &phase[leading_order], oscillatory)?;
    if oscillatory {
        phase
            .iter_mut()
            .for_each(|c| *c = Expr::mul([i(), c.clone()]));
    }
    let amplitude = oriented_jet(amplitude, var, point, &tangent, order * stride)?;
    expand_local(&amplitude, &phase, Expr::integer(1), &model, order)
}

/// Watson expansion of `∫₀∞ t^alpha g(t) exp(-λ t) dt`.
/// The caller supplies the smooth factor `g`; `alpha` must exceed `-1`.
pub fn watson(
    amplitude: &Expr,
    var: &Symbol,
    alpha: &BigRational,
    order: usize,
) -> Result<IntegralExpansion> {
    check_order(order, MAX_INTEGRAL_ORDER)?;
    let alpha = Expr::from_rational(alpha.clone())?;
    let shape = alpha.as_rational().expect("validated rational alpha") + rat(1, 1);
    if !shape.is_positive() {
        return Err(AsymptoticsError::InvalidInput(
            "Watson exponent must exceed -1",
        ));
    }
    let coefficients = jet(amplitude, var, &Expr::integer(0), order)?
        .into_iter()
        .enumerate()
        .map(|(k, c)| Expr::mul([c, gamma(&shape + rat(k as i64, 1))]))
        .collect();
    Ok(IntegralExpansion {
        exponential_rate: Expr::integer(0),
        leading_power: -shape,
        step_power: rat(-1, 1),
        prefactor: Expr::integer(1),
        coefficients,
    })
}

/// One steepest-descent angle `-Arg(-φ''(point))/2`, modulo π, for `exp(λ φ)`.
/// `Arg` denotes the principal complex argument. The angle does not fix a contour orientation.
pub fn steepest_descent_angle(phase: &Expr, var: &Symbol, point: &Expr) -> Result<Expr> {
    let coefficients = phase_jet(phase, var, point, &Expr::integer(1), 2, 0)?;
    let curvature = Expr::mul([Expr::integer(-2), coefficients[2].clone()]);
    let nonzero_part =
        |part: Expr| exact_not_equal(&part, &Expr::integer(0)) == PredicateDecision::True;
    if !nonzero_part(complex_re(&curvature, None)) && !nonzero_part(complex_im(&curvature, None)) {
        return Err(AsymptoticsError::Unverified(
            "cannot certify nonzero complex curvature",
        ));
    }
    Ok(Expr::mul([
        rational(-1, 2),
        Expr::apply("Arg", [curvature]),
    ]))
}

/// Simple complex saddle contribution for `exp(λ φ)` along `point + tangent*t`,
/// with `t` increasing through zero. The oriented tangent need not be a unit vector.
/// The quadratic coefficient on this line must be provably negative real.
pub fn steepest_descent(
    amplitude: &Expr,
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    tangent: &Expr,
    order: usize,
) -> Result<IntegralExpansion> {
    check_order(order, MAX_INTEGRAL_ORDER)?;
    let phase = phase_jet(phase, var, point, tangent, 2, 2 * order)?;
    let quadratic = normalize(&complex_expand(&phase[2], None));
    let model = Moments::new(2, true, &quadratic, false)?;
    let amplitude = oriented_jet(amplitude, var, point, tangent, 2 * order)?;
    expand_local(&amplitude, &phase, tangent.clone(), &model, order)
}

/// Uniform Airy expansion for `φ = exponential_rate + t³/3 - separation*t`.
///
/// Multiply `exp(exponential_rate*λ) * 2πi` by
/// `λ^(-1/3) Ai(z) Σ a[k] λ^(-k) - λ^(-2/3) Ai'(z) Σ b[k] λ^(-k)`,
/// where `z = λ^(2/3) * separation`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UniformAiryExpansion {
    pub exponential_rate: Expr,
    pub separation: Expr,
    pub a: Vec<Expr>,
    pub b: Vec<Expr>,
}

/// Reduces a polynomial amplitude (ascending powers of `t`, including the
/// transformation Jacobian) on the cubic Airy contour from arg `-π/3` to `+π/3`.
/// The canonical form must already hold; the caller must establish any transformation
/// to it. Polynomial division by `t² - separation` stays regular at coalescence.
pub fn uniform_airy(
    amplitude: &[Expr],
    exponential_rate: &Expr,
    separation: &Expr,
    order: usize,
) -> Result<UniformAiryExpansion> {
    check_order(order, MAX_INTEGRAL_ORDER)?;
    check_order(amplitude.len().saturating_sub(1), MAX_AIRY_AMPLITUDE_DEGREE)?;
    let mut current = amplitude.to_vec();
    current.resize(current.len().max(2), Expr::integer(0));
    let mut a = Vec::with_capacity(order + 1);
    let mut b = Vec::with_capacity(order + 1);
    for k in 0..=order {
        let mut next = vec![Expr::integer(0); current.len().saturating_sub(3).max(2)];
        for n in (2..current.len()).rev() {
            let quotient = current[n].clone();
            current[n - 2] = Expr::add([
                current[n - 2].clone(),
                Expr::mul([separation.clone(), quotient.clone()]),
            ]);
            if k < order && n > 2 {
                next[n - 3] = Expr::mul([Expr::integer(2 - n as i64), quotient]);
            }
        }
        a.push(normalize(&current[0]));
        b.push(normalize(&current[1]));
        current = next;
    }
    Ok(UniformAiryExpansion {
        exponential_rate: exponential_rate.clone(),
        separation: separation.clone(),
        a,
        b,
    })
}

fn phase_jet(
    phase: &Expr,
    var: &Symbol,
    point: &Expr,
    tangent: &Expr,
    degree: usize,
    correction: usize,
) -> Result<Vec<Expr>> {
    if point.contains_symbol(var) || tangent.contains_symbol(var) {
        return Err(AsymptoticsError::InvalidInput(
            "point and tangent must be independent of integration variable",
        ));
    }
    let phase = oriented_jet(phase, var, point, tangent, degree + correction)?;
    if phase[1..degree].iter().any(|c| !c.is_zero()) {
        return Err(AsymptoticsError::Unverified(
            "lower phase derivatives must vanish at the expansion point",
        ));
    }
    if phase[degree].is_zero() {
        return Err(AsymptoticsError::Degenerate(
            "leading phase derivative vanishes",
        ));
    }
    Ok(phase)
}

fn oriented_jet(
    expr: &Expr,
    var: &Symbol,
    point: &Expr,
    tangent: &Expr,
    order: usize,
) -> Result<Vec<Expr>> {
    jet(expr, var, point, order)?
        .into_iter()
        .enumerate()
        .map(|(n, c)| {
            let power = if n == 0 {
                Expr::integer(1)
            } else {
                complex_expand(&Expr::pow(tangent.clone(), n)?, None)
            };
            Ok(normalize(&Expr::mul([c, power])))
        })
        .collect()
}

// Rescale t = λ^(-1/d) u. At each k, row[j] multiplies the moment
// of u^(j+dk) from amplitude * residual_phase^k / k! at correction j.
fn expand_local(
    amplitude: &[Expr],
    phase: &[Expr],
    jacobian: Expr,
    model: &Moments,
    order: usize,
) -> Result<IntegralExpansion> {
    let d = model.degree;
    let step = stride(model.full, d);
    let mut row = amplitude.to_vec();
    let mut coefficients = vec![Expr::integer(0); order + 1];
    for k in 0..=order * step {
        for (c, j) in coefficients.iter_mut().zip((0..row.len()).step_by(step)) {
            if !row[j].is_zero() {
                *c = Expr::add([
                    c.clone(),
                    Expr::mul([row[j].clone(), model.moment(j + d * k)?]),
                ]);
            }
        }
        if k + 1 < row.len() {
            for j in (k + 1..row.len()).rev() {
                row[j] = Expr::mul([
                    Expr::add(
                        (1..=j - k).map(|p| Expr::mul([row[j - p].clone(), phase[d + p].clone()])),
                    ),
                    rational(1, (k + 1) as i64),
                ]);
            }
            row[k] = Expr::integer(0);
        }
    }
    coefficients.iter_mut().for_each(|c| *c = normalize(c));
    let guards = amplitude
        .iter()
        .chain(phase)
        .flat_map(|c| c.domain_conditions().iter().cloned());
    Ok(IntegralExpansion {
        exponential_rate: phase[0].clone(),
        leading_power: rat(-1, d),
        step_power: rat(-(step as i64), d),
        prefactor: Expr::mul([jacobian, model.prefactor()?]).with_conditions(guards),
        coefficients,
    })
}

struct Moments {
    rate: Expr,
    /// 0 for decay; ±1 for the sign of the real oscillatory phase.
    sign: i64,
    degree: usize,
    full: bool,
}

impl Moments {
    fn new(degree: usize, full: bool, leading: &Expr, oscillatory: bool) -> Result<Self> {
        let (rate, sign) = if is_exact_negative(leading) == PredicateDecision::True {
            (
                Expr::mul([Expr::integer(-1), leading.clone()]),
                if oscillatory { -1 } else { 0 },
            )
        } else if is_exact_positive(leading) == PredicateDecision::True {
            if !oscillatory {
                return Err(AsymptoticsError::InvalidInput(
                    "Laplace or contour model must decay",
                ));
            }
            (leading.clone(), 1)
        } else {
            return Err(AsymptoticsError::Unverified(
                "leading phase coefficient needs a certified real sign",
            ));
        };
        Ok(Self {
            rate,
            sign,
            degree,
            full,
        })
    }

    fn prefactor(&self) -> Result<Expr> {
        if stride(self.full, self.degree) == self.degree {
            Ok(Expr::mul([
                Expr::integer(if self.full { 2 } else { 1 }),
                self.ray(0, self.sign)?,
            ]))
        } else {
            Ok(Expr::integer(1))
        }
    }

    fn moment(&self, n: usize) -> Result<Expr> {
        if n == 0 && stride(self.full, self.degree) == self.degree {
            return Ok(Expr::integer(1));
        }
        if stride(self.full, self.degree) == self.degree {
            let k = n / self.degree;
            let rising = Expr::from(
                (0..k)
                    .map(|j| rat((self.degree * j + 1) as i64, self.degree))
                    .product::<BigRational>(),
            );
            return Ok(Expr::mul([
                rising,
                Expr::pow(self.rate.clone(), -(k as i64))?,
                rotation(self.sign, rat(k as i64, 1)),
            ]));
        }
        let ray = self.ray(n, self.sign)?;
        if !self.full {
            return Ok(ray);
        }
        if self.degree.is_multiple_of(2) {
            return Ok(Expr::mul([Expr::integer(2), ray]));
        }
        let parity = if n.is_multiple_of(2) { 1 } else { -1 };
        Ok(Expr::add([
            ray,
            Expr::mul([Expr::integer(parity), self.ray(n, -self.sign)?]),
        ]))
    }

    // Abel limit of the oscillatory Gamma moment along a single ray.
    fn ray(&self, n: usize, sign: i64) -> Result<Expr> {
        let shape = rat((n + 1) as i64, self.degree);
        Ok(Expr::mul([
            rational(1, self.degree as i64),
            gamma(shape.clone()),
            Expr::pow_rational(self.rate.clone(), -&shape)?,
            rotation(sign, shape),
        ]))
    }
}

fn stride(full: bool, degree: usize) -> usize {
    if full && degree.is_multiple_of(2) {
        2
    } else {
        1
    }
}

fn rat(n: i64, d: usize) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn gamma(shape: BigRational) -> Expr {
    gammasimp(&Expr::apply("gamma", [Expr::from(shape)]))
}

fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn rotation(sign: i64, shape: BigRational) -> Expr {
    // exp(i πν/2), reducing the exact integer quarter-turns without branch assumptions.
    let turn = shape * rat(sign, 2);
    let period = BigRational::from_integer(2.into());
    match (&turn % &period + &period) % period {
        t if t == rat(0, 1) => Expr::integer(1),
        t if t == rat(1, 2) => i(),
        t if t == rat(1, 1) => Expr::integer(-1),
        t if t == rat(3, 2) => Expr::mul([Expr::integer(-1), i()]),
        _ => Expr::apply(
            "exp",
            [Expr::mul([
                i(),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::from(turn),
            ])],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;

    #[test]
    fn laplace_quartic_correction_and_degenerate_scale() {
        let x = Symbol::new("x");
        let point = Expr::integer(0);
        let one = Expr::integer(1);
        let phase = parse_expr("-x^2-x^4").unwrap();
        let result = laplace_interior(&one, &phase, &x, &point, 2).unwrap();
        assert_eq!(result.leading_power, rat(-1, 2));
        assert_eq!(
            result.coefficients,
            [one.clone(), rational(-3, 4), rational(105, 32)]
        );
        let phase = parse_expr("-x^4").unwrap();
        let result = real_phase(
            &one,
            &phase,
            &x,
            &point,
            RealPhaseModel::LaplaceInterior,
            4,
            1,
        )
        .unwrap();
        assert_eq!(result.leading_power, rat(-1, 4));
        assert_eq!(result.step_power, rat(-1, 2));
        assert_eq!(
            result.coefficients,
            [Expr::mul([rational(1, 2), gamma(rat(1, 4))]), point]
        );
    }

    #[test]
    fn watson_and_opposite_oscillatory_endpoint_signs() {
        let x = Symbol::new("x");
        let one = Expr::integer(1);
        let result = watson(&parse_expr("1+x+x^2").unwrap(), &x, &rat(0, 1), 2).unwrap();
        assert_eq!(result.leading_power, rat(-1, 1));
        assert_eq!(
            result.coefficients,
            [one.clone(), one.clone(), Expr::integer(2)]
        );
        for (side, orientation) in [(EndpointSide::Left, 1), (EndpointSide::Right, -1)] {
            let result =
                stationary_phase_endpoint(&one, &Expr::from(&x), &x, &Expr::integer(0), side, 1)
                    .unwrap();
            assert_eq!(
                result.prefactor,
                Expr::mul([Expr::integer(orientation), i()])
            );
            assert!(result.coefficients[1].is_zero());
        }
    }

    #[test]
    fn simple_saddles_validate_stationarity_and_orientation() {
        let x = Symbol::new("x");
        let point = Expr::integer(0);
        let one = Expr::integer(1);
        let phase = parse_expr("x^2+x^4").unwrap();
        let real = stationary_phase(&one, &phase, &x, &point, 1).unwrap();
        assert_eq!(real.coefficients[1], Expr::mul([rational(-3, 4), i()]));
        assert!(stationary_phase(&one, &phase, &x, &one, 0).is_err());
        let saddle = steepest_descent(&one, &phase, &x, &point, &i(), 1).unwrap();
        assert_eq!(saddle.coefficients[1], rational(3, 4));
        assert!(steepest_descent(&one, &phase, &x, &point, &one, 0).is_err());
        assert!(steepest_descent_angle(&phase, &x, &point).is_ok());
    }

    #[test]
    fn airy_division_remains_regular_at_coalescence() {
        let zero = Expr::integer(0);
        let zeta = Expr::symbol("zeta");
        let result = uniform_airy(
            &[zero.clone(), zero.clone(), zero.clone(), Expr::integer(1)],
            &zero,
            &zeta,
            1,
        )
        .unwrap();
        assert_eq!(result.a, [zero.clone(), Expr::integer(-1)]);
        assert_eq!(result.b, [zeta, zero]);
    }
}
