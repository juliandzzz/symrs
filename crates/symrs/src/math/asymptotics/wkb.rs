//! Liouville–Green expansions and connection at a simple real turning point.

use std::array;

use num_rational::BigRational;
use symrs_core::{DomainCondition, ExactConstant, Expr, Symbol};

use crate::math::{PredicateDecision, integrate_native, is_exact_positive, principal_sqrt};

use super::{
    AsymptoticsError, Result, at, check_order, derivative, normalize, positive_parameter, rational,
};

/// Selects the sign of the principal square root in the leading logarithmic derivative.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WkbBranch {
    Plus,
    Minus,
}

/// Optional order limit for the symbolic recurrence.
#[derive(Clone, Copy, Debug, Default)]
pub struct WkbLimits {
    max_order: Option<usize>,
}

impl WkbLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self { max_order: None }
    }

    /// Sets the largest permitted expansion order.
    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = Some(max_order);
        self
    }
}

/// The formal logarithmic derivative `eps * y'/y = sum eps^n S_n'`.
/// Integrating the coefficients gives the exponent, up to multiplicative normalization.
#[derive(Clone, Debug)]
pub struct WkbExpansion {
    variable: Symbol,
    potential: Expr,
    coefficients: Vec<Expr>,
}

impl WkbExpansion {
    /// Ordered coefficients `S_n'`, including the leading square root.
    pub fn logarithmic_derivative_coefficients(&self) -> &[Expr] {
        &self.coefficients
    }

    /// Obtain `S_n` when the exact native integrator can certify a primitive.
    /// At first order the real logarithm of the absolute value is used on either
    /// side of a real turning point; this only changes the branch-dependent constant.
    pub fn exponent_coefficient(&self, n: usize) -> Result<Expr> {
        let coefficient = self
            .coefficients
            .get(n)
            .ok_or(AsymptoticsError::InvalidInput(
                "coefficient index exceeds the truncation order",
            ))?;
        if n == 1 {
            return Ok(Expr::mul([
                rational(-1, 4),
                Expr::apply("log_abs", [self.potential.clone()])
                    .with_domain_condition(DomainCondition::NonZero(self.potential.clone())),
            ]));
        }
        if let Some(primitive) = self.affine_primitive(n, coefficient)? {
            return Ok(primitive);
        }
        integrate_native(coefficient, &self.variable)
            .into_outcome()
            .map(|certificate| certificate.into_expression())
            .map_err(|_| AsymptoticsError::IntegrationFailed)
    }

    /// Constructs the exponential of the truncated WKB phase on a real
    /// region where the selected branch is analytic. Returns an integration
    /// error if any required primitive cannot be obtained.
    pub fn approximation(&self, epsilon: &Expr) -> Result<Expr> {
        if epsilon.contains_symbol(&self.variable) {
            return Err(AsymptoticsError::InvalidInput(
                "epsilon must be independent of position",
            ));
        }
        let epsilon = positive_parameter(epsilon)?;
        let phase = (0..self.coefficients.len())
            .map(|n| {
                let power = i64::try_from(n).expect("allocated WKB coefficient index") - 1;
                Ok(Expr::mul([
                    self.exponent_coefficient(n)?,
                    Expr::pow(epsilon.clone(), power)?,
                ]))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Expr::apply("exp", [Expr::add(phase)]))
    }

    fn affine_primitive(&self, order: usize, integrand: &Expr) -> Result<Option<Expr>> {
        let slope = derivative(&self.potential, &self.variable)?;
        if slope.is_zero() {
            return Ok(Some(Expr::mul([
                integrand.clone(),
                Expr::from(&self.variable),
            ])));
        }
        if slope.without_conditions().contains_symbol(&self.variable)
            || !is_real_nonzero(&self.potential)
        {
            return Ok(None);
        }
        // For affine Q, S_n' is proportional to Q^((1 - 3n)/2) on each real side.
        // This is the unique antiderivative with the same power-law scaling (n != 1).
        let n = i64::try_from(order).expect("allocated WKB coefficient index");
        let primitive = normalize(&Expr::mul([
            rational(2, 3 * (1 - n)),
            self.potential.clone(),
            integrand.clone(),
            Expr::pow(slope, -1)?,
        ]));
        let residual = derivative(&primitive, &self.variable)? - integrand;
        if !normalize(&residual).is_zero() {
            return Err(AsymptoticsError::Unverified("affine WKB antiderivative"));
        }
        Ok(Some(primitive))
    }
}

/// Expand `eps^2 y'' = Q y` to order `n` off the zeros of `Q`.
///
/// On an analytic, zero-free branch the coefficients give a relative residual
/// of order `eps^(n+1)`. For real intervals the phase root is real for `Q > 0`
/// and uses the principal imaginary root for `Q < 0`.
pub fn wkb_expansion(
    potential: &Expr,
    variable: &Symbol,
    branch: WkbBranch,
    order: usize,
    limits: WkbLimits,
) -> Result<WkbExpansion> {
    if let Some(maximum) = limits.max_order {
        check_order(order, maximum)?;
    }
    symrs_core::check_cancelled()?;
    let q = normalize(potential);
    if q.is_zero() {
        return Err(AsymptoticsError::Degenerate("Q vanishes identically"));
    }
    let half = BigRational::new(1.into(), 2.into());
    let negative_q = Expr::mul([Expr::integer(-1), q.clone()]);
    let root = if is_exact_positive(&q) == PredicateDecision::True {
        Expr::pow_rational(q.clone(), half)?
    } else if is_exact_positive(&negative_q) == PredicateDecision::True {
        Expr::mul([
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            Expr::pow_rational(negative_q, half)?,
        ])
    } else {
        principal_sqrt(q.clone())
            .map_err(|_| AsymptoticsError::Unsupported("principal square root of Q"))?
    }
    .with_domain_condition(DomainCondition::NonZero(q.clone()));
    let p = match branch {
        WkbBranch::Plus => root,
        WkbBranch::Minus => Expr::mul([Expr::integer(-1), root]),
    };
    let c = reduced_riccati_coefficients(&q, variable, order)?;
    let coefficients = c
        .into_iter()
        .enumerate()
        .map(|(n, coefficient)| {
            symrs_core::check_cancelled()?;
            let exponent = -i64::try_from(n / 2).expect("allocated WKB coefficient index");
            let q_power = Expr::pow(q.clone(), exponent)?;
            let factor = if n % 2 == 0 {
                Expr::mul([p.clone(), q_power])
            } else {
                q_power
            };
            Ok(normalize(&Expr::mul([coefficient, factor])))
        })
        .collect::<Result<_>>()?;
    Ok(WkbExpansion {
        variable: variable.clone(),
        potential: q,
        coefficients,
    })
}

fn reduced_riccati_coefficients(q: &Expr, var: &Symbol, order: usize) -> Result<Vec<Expr>> {
    let mut c = vec![Expr::integer(1)];
    c.try_reserve_exact(order)
        .map_err(|_| AsymptoticsError::Unsupported("WKB coefficient allocation"))?;
    if order == 0 {
        return Ok(c);
    }
    let log_derivative = Expr::mul([
        rational(1, 2),
        derivative(q, var)?,
        Expr::pow(q.clone(), -1)?,
    ]);
    for n in 1..=order {
        symrs_core::check_cancelled()?;
        // S_n' = p^(1-n) c_n makes every coefficient equation rational in Q.
        let previous = &c[n - 1];
        let scale = 2 - i64::try_from(n).expect("allocated WKB coefficient index");
        let transport = Expr::mul([
            Expr::integer(scale),
            log_derivative.clone(),
            previous.clone(),
        ]);
        let square = (1..n).map(|k| Expr::mul([c[k].clone(), c[n - k].clone()]));
        let sum = Expr::add(square.chain([transport, derivative(previous, var)?]));
        c.push(normalize(&Expr::mul([rational(-1, 2), sum])));
    }
    Ok(c)
}

/// Linearized Airy model and connection coefficients at a simple zero of `Q`.
#[derive(Clone, Debug)]
pub struct AiryTurningPoint {
    point: BigRational,
    slope: Expr,
    forbidden_to_right: bool,
}

impl AiryTurningPoint {
    /// The forbidden (`Q > 0`) side is right of the turning point when true.
    pub const fn forbidden_to_right(&self) -> bool {
        self.forbidden_to_right
    }

    /// The two Airy modes for the linearized potential, in the order Ai, Bi.
    /// `epsilon` must represent a positive real parameter.
    pub fn local_modes(&self, x: &Expr, epsilon: &Expr) -> Result<[Expr; 2]> {
        let coordinate = Expr::add([
            x.clone(),
            Expr::from_normalized_rational(-self.point.clone()),
        ]);
        let z = Expr::mul([
            Expr::pow_rational(self.slope.clone(), BigRational::new(1.into(), 3.into()))?,
            coordinate,
            Expr::pow_rational(
                positive_parameter(epsilon)?,
                BigRational::new((-2).into(), 3.into()),
            )?,
        ]);
        Ok([
            Expr::apply("AiryAi", [z.clone()]),
            Expr::apply("AiryBi", [z]),
        ])
    }

    /// Ray directions modulo `2π`; the first array has real action (Stokes),
    /// the second has imaginary action (anti-Stokes, equal magnitudes).
    pub fn ray_angles(&self) -> ([Expr; 3], [Expr; 3]) {
        let sign_offset = i64::from(!self.forbidden_to_right);
        let rays = |offset: i64| {
            array::from_fn(|k| {
                let k = i64::try_from(k).expect("three ray directions");
                Expr::mul([
                    rational((2 * k + offset - sign_offset).rem_euclid(6), 3),
                    Expr::exact_constant(ExactConstant::Pi),
                ])
            })
        };
        (rays(0), rays(1))
    }

    /// Continue forbidden WKB amplitudes to the oscillatory side. `angle` is
    /// the positive action to the turning point divided by `eps`. The result
    /// multiplies the usual `(-Q)^(-1/4)` amplitude on that side. The input
    /// coefficients multiply `Q^(-1/4) exp(∓action/eps)`, respectively.
    pub fn continue_to_allowed(&self, decay: &Expr, growth: &Expr, angle: &Expr) -> Expr {
        let shifted = Expr::add([
            angle.clone(),
            Expr::mul([rational(1, 4), Expr::exact_constant(ExactConstant::Pi)]),
        ]);
        Expr::add([
            Expr::mul([
                Expr::integer(2),
                decay.clone(),
                Expr::apply("sin", [shifted.clone()]),
            ]),
            Expr::mul([growth.clone(), Expr::apply("cos", [shifted])]),
        ])
    }
}

/// Verify a simple real zero and construct its leading Airy connection.
pub fn airy_turning_point(
    potential: &Expr,
    variable: &Symbol,
    point: BigRational,
) -> Result<AiryTurningPoint> {
    let x0 = Expr::from_rational(point.clone())?;
    if !at(potential, variable, &x0)?.is_zero() {
        return Err(AsymptoticsError::Unverified(
            "Q does not vanish at the supplied turning point",
        ));
    }
    let slope = at(&derivative(potential, variable)?, variable, &x0)?;
    let forbidden_to_right = real_slope_sign(&slope)?;
    Ok(AiryTurningPoint {
        point: x0.as_rational().expect("rational turning point").clone(),
        slope,
        forbidden_to_right,
    })
}

fn is_real_nonzero(value: &Expr) -> bool {
    use crate::math::is_exact_negative;
    is_exact_positive(value) == PredicateDecision::True
        || is_exact_negative(value) == PredicateDecision::True
}

fn real_slope_sign(slope: &Expr) -> Result<bool> {
    if slope.is_zero() {
        return Err(AsymptoticsError::Degenerate("turning point is not simple"));
    }
    if is_exact_positive(slope) == PredicateDecision::True {
        return Ok(true);
    }
    if is_exact_positive(&Expr::mul([Expr::integer(-1), slope.clone()])) == PredicateDecision::True
    {
        return Ok(false);
    }
    Err(AsymptoticsError::Unverified(
        "turning point slope has unknown sign",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_controls_order_above_thirty_two() -> Result<()> {
        let x = Symbol::new("x");
        let q = Expr::integer(4);
        for order in [33, 65] {
            let limits = WkbLimits::unbounded().with_max_order(order);
            let series = wkb_expansion(&q, &x, WkbBranch::Plus, order, limits)?;
            let coefficients = series.logarithmic_derivative_coefficients();
            assert_eq!(coefficients.len(), order + 1);
            assert_eq!(coefficients[0], Expr::integer(2));
            assert!(coefficients[1..].iter().all(Expr::is_zero));
            assert!(
                matches!(wkb_expansion(&q, &x, WkbBranch::Plus, order+1, limits), Err(AsymptoticsError::OrderTooLarge {maximum, ..}) if maximum == order)
            );
        }
        Ok(())
    }

    #[test]
    fn airy_potential_wkb_through_third_order() -> Result<()> {
        let x = Symbol::new("x");
        let q = positive_parameter(&Expr::from(x.clone()))?;
        let series = wkb_expansion(&q, &x, WkbBranch::Plus, 3, WkbLimits::default())?;
        let expected = [
            Expr::integer(1),
            rational(-1, 4),
            rational(-5, 32),
            rational(-15, 64),
        ];
        for (coefficient, value) in series
            .logarithmic_derivative_coefficients()
            .iter()
            .zip(expected)
        {
            assert_eq!(
                at(coefficient, &x, &Expr::integer(1))?.as_rational(),
                value.as_rational()
            );
        }
        for (n, expected) in [
            (0, rational(2, 3)),
            (2, rational(5, 48)),
            (3, rational(5, 64)),
        ] {
            assert_eq!(
                at(&series.exponent_coefficient(n)?, &x, &Expr::integer(1))?.as_rational(),
                expected.as_rational()
            );
        }
        let s1 = series.exponent_coefficient(1)?;
        assert_eq!(
            at(&derivative(&s1, &x)?, &x, &Expr::integer(4))?.as_rational(),
            rational(-1, 16).as_rational()
        );
        Ok(())
    }

    #[test]
    fn airy_riccati_residual_vanishes_through_third_order() -> Result<()> {
        let x = Symbol::new("x");
        let q = positive_parameter(&Expr::from(x.clone()))?;
        let series = wkb_expansion(&q, &x, WkbBranch::Plus, 3, WkbLimits::default())?;
        let terms = series.logarithmic_derivative_coefficients();
        for n in 0..terms.len() {
            let product = (0..=n).map(|j| Expr::mul([terms[j].clone(), terms[n - j].clone()]));
            let remaining = if n == 0 {
                Expr::mul([Expr::integer(-1), q.clone()])
            } else {
                derivative(&terms[n - 1], &x)?
            };
            let residual = Expr::add(product.chain([remaining]));
            assert!(normalize(&residual).is_zero(), "order {n}: {residual}");
            for point in [1, 4, 9] {
                assert!(
                    at(&residual, &x, &Expr::integer(point))?.is_zero(),
                    "order {n}: {residual}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn airy_connection_rejects_multiple_roots() -> Result<()> {
        let x = Symbol::new("x");
        let zero = BigRational::from_integer(0.into());
        let positive = Expr::from(x.clone());
        let negative = Expr::mul([Expr::integer(-1), positive.clone()]);
        assert!(airy_turning_point(&positive, &x, zero.clone())?.forbidden_to_right());
        let left = airy_turning_point(&negative, &x, zero.clone())?;
        assert!(!left.forbidden_to_right());
        assert!(left.ray_angles().1[0].is_zero());
        assert!(matches!(
            airy_turning_point(&Expr::pow(positive, 2)?, &x, zero),
            Err(AsymptoticsError::Degenerate(_))
        ));
        Ok(())
    }
}
