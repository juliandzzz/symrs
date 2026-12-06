//! Leading formal matched expansions for scalar second-order Dirichlet problems.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, ExprView, Symbol};

use crate::Polynomial;
use crate::math::{
    DefiniteIntegralOutcome, FirstOrderOde, OdeSolveOutcome, PolynomialUtilityOutcome,
    RealAlgebraicLimits, coefficient_in_variable, count_real_roots_in_open_interval,
    definite_integral, polynomial_q_in_degree_at_most,
    solve_first_order_ode_with_initial_condition, special::erf,
};

use super::{AsymptoticsError, Result, at, derivative, normalize, positive_parameter, rational};

/// One endpoint and its prescribed value, both exact real rationals.
#[derive(Clone, Debug)]
pub struct DirichletBoundary {
    pub point: BigRational,
    pub value: BigRational,
}

/// The endpoint admitting an exponentially decaying leading inner mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundaryLayerSide {
    Left,
    Right,
}

/// Leading endpoint-layer formulas, not a bound for the full solution.
#[derive(Clone, Debug)]
pub struct BoundaryLayerExpansion {
    pub side: BoundaryLayerSide,
    /// Exact solution of the reduced equation, pinned at the opposite endpoint.
    pub outer: Expr,
    /// Distance from the layer endpoint into the interval, divided by `eps`.
    pub stretched_coordinate: Expr,
    /// Positive exponential rate in the stretched coordinate.
    pub decay_rate: Expr,
    /// Outer trace at the layer endpoint, also the inner limit at infinity.
    pub overlap: Expr,
    /// The inner solution expressed in the original coordinates.
    pub inner: Expr,
    /// `outer + inner - overlap`; the opposite boundary differs by an exponential tail.
    pub composite: Expr,
}

/// Match `eps*y'' + a*y' + b*y = f` with `eps > 0` and `[left, right]` data.
///
/// The coefficients must be unguarded rational polynomials in `x`. The drift
/// `a` must have no zeros on the closed interval. The integrating-factor solution
/// requires certified quadratures; unsupported quadratures are errors.
pub fn match_linear_boundary_layer(
    x: &Symbol,
    eps: &Symbol,
    a: &Expr,
    b: &Expr,
    f: &Expr,
    boundaries: &[DirichletBoundary; 2],
) -> Result<BoundaryLayerExpansion> {
    let interval = Interval::for_boundaries(x, eps, boundaries)?;
    require_polynomial(b, &[x])?;
    require_polynomial(f, &[x])?;
    let (side, rate) = interval.endpoint_layer(a)?;
    let (layer, anchor) = side.endpoints(boundaries);
    let outer = linear_outer(a, b, f, &interval, anchor)?;
    assemble_layer(x, eps, side, layer, rate, outer)
}

/// Match `eps*y'' + a*y' + remainder(x,y) = 0` with `eps > 0`.
///
/// The symbol `y` is a placeholder for the dependent variable. The exact
/// first-order IVP solver is used directly, or through `z = 1/y` when
/// `remainder/a = c*y^2` for rational `c`. The reciprocal branch is accepted
/// only when `z` has no zero on the closed interval. Other nonlinear models
/// return a typed error.
pub fn match_semilinear_boundary_layer(
    x: &Symbol,
    y: &Symbol,
    eps: &Symbol,
    a: &Expr,
    remainder: &Expr,
    boundaries: &[DirichletBoundary; 2],
) -> Result<BoundaryLayerExpansion> {
    let interval = Interval::for_boundaries(x, eps, boundaries)?;
    if y == x || y == eps {
        return Err(AsymptoticsError::InvalidInput(
            "x, y and eps must be distinct",
        ));
    }
    require_polynomial(remainder, &[x, y])?;
    let (side, rate) = interval.endpoint_layer(a)?;
    let (layer, anchor) = side.endpoints(boundaries);
    let outer = semilinear_outer(x, y, a, remainder, layer, anchor)?;
    assemble_layer(x, eps, side, layer, rate, outer)
}

/// Local direction of the fast drift `-a(x)` near the turning point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurningPointDirection {
    /// `a' > 0`: toward the point from both sides; no leading endpoint layers.
    TowardPoint,
    /// `a' < 0`: away from the point; both endpoints admit leading layers.
    AwayFromPoint,
}

/// Leading constant-overlap diagnostic for the inner equation on the full line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TurningPointOverlap {
    /// No reaction or forcing, and a decaying Gaussian derivative mode.
    ArbitraryConstants,
    /// No reaction or forcing, and no bounded nonconstant inner mode.
    EqualConstants,
    /// No reaction and nonzero forcing: no finite constant overlap.
    NoConstantOverlap,
    /// Nonzero reaction: a finite constant overlap on either side must equal
    /// `f(x*)/b(x*)`. This does not certify the existence of a matching layer.
    RequiredConstant(Expr),
}

/// Coefficients of `Y'' + slope*X*Y' + reaction*Y = forcing`, with
/// `X = (x - x*) / sqrt(eps)`.
#[derive(Clone, Debug)]
pub struct TurningPointDiagnostics {
    pub slope: BigRational,
    pub reaction: BigRational,
    pub forcing: BigRational,
    pub direction: TurningPointDirection,
    pub overlap: TurningPointOverlap,
}

/// Verify that `point` is the sole zero of `a` on `bounds` and is simple and interior.
///
/// For rational polynomial coefficients, reports the distinguished square-root
/// scale, fast drift direction and constant-overlap condition. Reaction or
/// forcing away from the turning point may still obstruct global matching.
pub fn analyze_simple_turning_point(
    x: &Symbol,
    a: &Expr,
    b: &Expr,
    f: &Expr,
    bounds: [&BigRational; 2],
    point: &BigRational,
) -> Result<TurningPointDiagnostics> {
    let interval = Interval::new(x, bounds)?;
    let slope = interval.turning_slope(a, point)?;
    require_polynomial(b, &[x])?;
    require_polynomial(f, &[x])?;
    let reaction = polynomial_value(b, x, point)?;
    let forcing = polynomial_value(f, x, point)?;
    let direction = if slope.is_positive() {
        TurningPointDirection::TowardPoint
    } else {
        TurningPointDirection::AwayFromPoint
    };
    let overlap = if !reaction.is_zero() {
        TurningPointOverlap::RequiredConstant(Expr::from_normalized_rational(&forcing / &reaction))
    } else if !forcing.is_zero() {
        TurningPointOverlap::NoConstantOverlap
    } else if slope.is_positive() {
        TurningPointOverlap::ArbitraryConstants
    } else {
        TurningPointOverlap::EqualConstants
    };
    Ok(TurningPointDiagnostics {
        slope,
        reaction,
        forcing,
        direction,
        overlap,
    })
}

/// Leading inner and composite for `eps*y'' + a*y' = 0` at an attracting
/// simple turning point. The left/right outer solutions are the endpoint
/// values; the Gaussian integral matches both as the stretched coordinate
/// tends to negative/positive infinity. No finite-`eps` error bound is claimed.
pub fn match_pure_drift_turning_layer(
    x: &Symbol,
    eps: &Symbol,
    a: &Expr,
    boundaries: &[DirichletBoundary; 2],
    point: &BigRational,
) -> Result<Expr> {
    let interval = Interval::for_boundaries(x, eps, boundaries)?;
    let slope = interval.turning_slope(a, point)?;
    if !slope.is_positive() {
        return Err(AsymptoticsError::Unsupported(
            "repelling turning point admits no pure-drift interior jump",
        ));
    }
    let scale_squared = Expr::from_normalized_rational(slope / BigRational::from_integer(2.into()));
    let gaussian_scale = Expr::pow_rational(scale_squared, BigRational::new(1.into(), 2.into()))?;
    let inv_sqrt_eps = Expr::pow_rational(
        positive_parameter(&Expr::from(eps))?,
        BigRational::new((-1).into(), 2.into()),
    )?;
    let z = gaussian_scale * (Expr::from(x) - rational_expr(point)) * inv_sqrt_eps;
    let [left, right] = boundaries;
    Ok(rational_expr(&left.value)
        + rational(1, 2)
            * Expr::from_normalized_rational(&right.value - &left.value)
            * (1 + erf(z)))
}

impl BoundaryLayerSide {
    fn endpoints(
        self,
        [left, right]: &[DirichletBoundary; 2],
    ) -> (&DirichletBoundary, &DirichletBoundary) {
        match self {
            Self::Left => (left, right),
            Self::Right => (right, left),
        }
    }
}

fn assemble_layer(
    x: &Symbol,
    eps: &Symbol,
    side: BoundaryLayerSide,
    layer: &DirichletBoundary,
    rate: BigRational,
    outer: Expr,
) -> Result<BoundaryLayerExpansion> {
    let point = rational_expr(&layer.point);
    let overlap = at(&outer, x, &point)?;
    let distance = match side {
        BoundaryLayerSide::Left => Expr::from(x) - point,
        BoundaryLayerSide::Right => point - Expr::from(x),
    };
    let stretched_coordinate = distance.div(&positive_parameter(&Expr::from(eps))?)?;
    let decay_rate = Expr::from_normalized_rational(rate);
    let correction =
        (rational_expr(&layer.value) - &overlap) * exp(-&decay_rate * &stretched_coordinate);
    Ok(BoundaryLayerExpansion {
        side,
        stretched_coordinate,
        decay_rate,
        inner: &overlap + &correction,
        composite: &outer + correction,
        outer,
        overlap,
    })
}

fn linear_outer(
    a: &Expr,
    b: &Expr,
    f: &Expr,
    interval: &Interval<'_>,
    anchor: &DirichletBoundary,
) -> Result<Expr> {
    let rate = normalize(&b.div(a)?);
    let forcing = normalize(&f.div(a)?);
    let point = rational_expr(&anchor.point);
    let initial = rational_expr(&anchor.value);
    if let (Some(q), Some(g)) = (rate.as_rational(), forcing.as_rational())
        && !q.is_zero()
    {
        let offset = Expr::from_normalized_rational(g / q);
        return Ok(&offset + (initial - &offset) * exp(-&rate * (Expr::from(interval.x) - point)));
    }
    let phase = interval.anchored_primitive(&rate, &point)?;
    let integral = interval.anchored_primitive(&(exp(phase.clone()) * forcing), &point)?;
    Ok(exp(-phase) * (initial + integral))
}

fn semilinear_outer(
    x: &Symbol,
    y: &Symbol,
    a: &Expr,
    remainder: &Expr,
    layer: &DirichletBoundary,
    anchor: &DirichletBoundary,
) -> Result<Expr> {
    let y_squared = Expr::from(y).pow_i64(2)?;
    if let PolynomialUtilityOutcome::Value(q) = coefficient_in_variable(remainder, y, 2)
        && !q.is_zero()
        && normalize(&(remainder - &q * y_squared)).is_zero()
    {
        if anchor.value.is_zero() {
            return Ok(Expr::integer(0));
        }
        let rate = normalize(&q.div(a)?);
        let rate = rate.as_rational().ok_or(AsymptoticsError::Unsupported(
            "quadratic reduced IVP requires a constant normalized coefficient",
        ))?;
        let inverse_value = anchor.value.recip();
        let reciprocal_ode = FirstOrderOde::new(
            x.clone(),
            y.clone(),
            Expr::integer(1),
            Expr::from_normalized_rational(-rate),
        );
        let reciprocal = reduced_ivp(&reciprocal_ode, &anchor.point, &inverse_value)?;
        // The inverse solution is affine, so like-signed nonzero endpoints exclude poles.
        let inverse_at_layer = polynomial_value(&reciprocal, x, &layer.point)?;
        if inverse_at_layer.is_zero()
            || inverse_at_layer.is_positive() != inverse_value.is_positive()
        {
            return Err(AsymptoticsError::Degenerate(
                "quadratic reduced solution has a pole on the interval",
            ));
        }
        return Ok(reciprocal.pow_i64(-1)?);
    }
    let (a, remainder) = if a.as_rational().is_some() {
        (Expr::integer(1), remainder.div(a)?)
    } else {
        (a.clone(), remainder.clone())
    };
    let ode = FirstOrderOde::new(x.clone(), y.clone(), a, remainder);
    reduced_ivp(&ode, &anchor.point, &anchor.value)
}

fn reduced_ivp(ode: &FirstOrderOde, point: &BigRational, value: &BigRational) -> Result<Expr> {
    let constant = ["C0", "C1", "C2"]
        .into_iter()
        .map(Symbol::new)
        .find(|candidate| {
            candidate != ode.independent_variable() && candidate != ode.dependent_variable()
        })
        .expect("only two names are reserved by the reduced equation");
    let outcome = solve_first_order_ode_with_initial_condition(
        ode,
        &constant,
        &rational_expr(point),
        &rational_expr(value),
    )
    .map_err(|_| AsymptoticsError::Unverified("reduced IVP solution"))?;
    match outcome {
        OdeSolveOutcome::Solved(solution) => Ok(solution.expression().clone()),
        _ => Err(AsymptoticsError::Unsupported("reduced first-order IVP")),
    }
}

struct Interval<'a> {
    x: &'a Symbol,
    lower: &'a BigRational,
    upper: &'a BigRational,
}

impl<'a> Interval<'a> {
    fn new(x: &'a Symbol, [lower, upper]: [&'a BigRational; 2]) -> Result<Self> {
        if lower >= upper {
            return Err(AsymptoticsError::InvalidInput(
                "Dirichlet endpoints must be increasing",
            ));
        }
        Ok(Self { x, lower, upper })
    }

    fn for_boundaries(
        x: &'a Symbol,
        eps: &Symbol,
        [left, right]: &'a [DirichletBoundary; 2],
    ) -> Result<Self> {
        if x == eps {
            return Err(AsymptoticsError::InvalidInput("x and eps must be distinct"));
        }
        Self::new(x, [&left.point, &right.point])
    }

    fn endpoint_layer(&self, a: &Expr) -> Result<(BoundaryLayerSide, BigRational)> {
        let (roots, left, right) = self.drift_geometry(a)?;
        if roots != 0 {
            return Err(AsymptoticsError::Unsupported(
                "interior turning point in the drift",
            ));
        }
        Ok(if left.is_positive() {
            (BoundaryLayerSide::Left, left)
        } else {
            (BoundaryLayerSide::Right, -right)
        })
    }

    fn turning_slope(&self, a: &Expr, point: &BigRational) -> Result<BigRational> {
        if point <= self.lower || point >= self.upper {
            return Err(AsymptoticsError::InvalidInput(
                "turning point must be strictly interior",
            ));
        }
        let (roots, _, _) = self.drift_geometry(a)?;
        if roots != 1 || !polynomial_value(a, self.x, point)?.is_zero() {
            return Err(AsymptoticsError::Unverified(
                "supplied point must be the sole drift zero",
            ));
        }
        let slope = polynomial_value(&derivative(a, self.x)?, self.x, point)?;
        if slope.is_zero() {
            return Err(AsymptoticsError::Degenerate("drift zero is not simple"));
        }
        Ok(slope)
    }

    fn drift_geometry(&self, a: &Expr) -> Result<(usize, BigRational, BigRational)> {
        require_polynomial(a, &[self.x])?;
        let limits = RealAlgebraicLimits::default();
        if !matches!(
            polynomial_q_in_degree_at_most(a, self.x, limits.max_degree as u32),
            PolynomialUtilityOutcome::Value(true)
        ) {
            return Err(AsymptoticsError::Unverified(
                "drift polynomial exceeds root-counting limits",
            ));
        }
        let polynomial = Polynomial::from_expr(a)
            .map_err(|_| AsymptoticsError::Unverified("could not convert drift to a polynomial"))?;
        let left = polynomial_value(a, self.x, self.lower)?;
        let right = polynomial_value(a, self.x, self.upper)?;
        if left.is_zero() || right.is_zero() {
            return Err(AsymptoticsError::Degenerate(
                "drift vanishes at an endpoint",
            ));
        }
        let roots = count_real_roots_in_open_interval(&polynomial, self.lower, self.upper, limits)
            .map_err(|_| {
                AsymptoticsError::Unverified("could not count drift zeros on the interval")
            })?;
        Ok((roots, left, right))
    }

    fn anchored_primitive(&self, integrand: &Expr, point: &Expr) -> Result<Expr> {
        if integrand.is_zero() {
            return Ok(integrand.clone());
        }
        let DefiniteIntegralOutcome::Finite(integral) =
            definite_integral(integrand, self.x, self.lower.clone(), self.upper.clone())
        else {
            return Err(AsymptoticsError::IntegrationFailed);
        };
        let certificate = integral.certificate();
        let primitive = certificate.antiderivative();
        Ok((primitive - at(primitive, self.x, point)?)
            .with_conditions(certificate.validity_conditions().iter().cloned()))
    }
}

fn require_polynomial(expr: &Expr, variables: &[&Symbol]) -> Result<()> {
    if !expr.domain_conditions().is_empty()
        || expr.free_symbols_iter().any(|s| !variables.contains(&s))
        || expr.subexprs().any(|node| match node.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Add(_) | ExprView::Mul(_) => {
                false
            }
            ExprView::Pow { exponent, .. } => exponent.is_negative(),
            _ => true,
        })
    {
        return Err(AsymptoticsError::Unsupported(
            "expected an unguarded rational polynomial",
        ));
    }
    Ok(())
}

fn polynomial_value(expr: &Expr, x: &Symbol, point: &BigRational) -> Result<BigRational> {
    at(expr, x, &rational_expr(point))?
        .as_rational()
        .cloned()
        .ok_or(AsymptoticsError::Unverified(
            "could not evaluate a polynomial exactly",
        ))
}

fn rational_expr(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn exp(argument: Expr) -> Expr {
    if argument.is_zero() {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [argument])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boundary(point: i64, value: i64) -> DirichletBoundary {
        DirichletBoundary {
            point: BigRational::from_integer(point.into()),
            value: BigRational::from_integer(value.into()),
        }
    }

    #[test]
    fn left_layer_matches_its_inner_data_and_opposite_outer_data() -> Result<()> {
        let x = Symbol::new("x");
        let eps = Symbol::new("eps");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let matching = match_linear_boundary_layer(
            &x,
            &eps,
            &one,
            &one,
            &zero,
            &[boundary(0, 0), boundary(1, 1)],
        )?;
        assert_eq!(matching.side, BoundaryLayerSide::Left);
        assert_eq!(matching.decay_rate, one);
        assert_eq!(matching.overlap, exp(one.clone()));
        assert_eq!(at(&matching.outer, &x, &one)?, one);
        assert!((derivative(&matching.outer, &x)? + &matching.outer).is_zero());
        assert!(at(&matching.inner, &x, &zero)?.is_zero());
        assert!(at(&matching.composite, &x, &zero)?.is_zero());
        Ok(())
    }

    #[test]
    fn right_layer_uses_certified_variable_drift_and_forced_outer() -> Result<()> {
        let x = Symbol::new("x");
        let eps = Symbol::new("eps");
        let a = -1 - Expr::from(&x);
        let data = [boundary(0, 1), boundary(1, 3)];
        let matching = match_linear_boundary_layer(&x, &eps, &a, &Expr::integer(0), &a, &data)?;
        assert_eq!(matching.side, BoundaryLayerSide::Right);
        assert_eq!(matching.decay_rate, Expr::integer(2));
        assert_eq!(
            matching.overlap.as_rational(),
            Expr::integer(2).as_rational()
        );
        assert_eq!(
            at(&matching.composite, &x, &Expr::integer(1))?.as_rational(),
            Some(&data[1].value)
        );
        Ok(())
    }

    #[test]
    fn geometry_checks_interior_zeros_and_gaussian_overlap() -> Result<()> {
        let x = Symbol::new("x");
        let eps = Symbol::new("eps");
        let data = [boundary(-1, 0), boundary(1, 2)];
        let bounds = [&data[0].point, &data[1].point];
        let zero = Expr::integer(0);
        let point = BigRational::zero();
        let a = 8 * Expr::from(&x);
        let positive = analyze_simple_turning_point(&x, &a, &zero, &zero, bounds, &point)?;
        assert_eq!(positive.direction, TurningPointDirection::TowardPoint);
        assert_eq!(positive.overlap, TurningPointOverlap::ArbitraryConstants);
        let composite = match_pure_drift_turning_layer(&x, &eps, &a, &data, &point)?;
        let inv_width = Expr::pow_rational(
            positive_parameter(&Expr::from(&eps))?,
            BigRational::new((-1).into(), 2.into()),
        )?;
        assert_eq!(composite, 1 + erf(2 * Expr::from(&x) * inv_width));
        let negative = analyze_simple_turning_point(&x, &-&a, &zero, &zero, bounds, &point)?;
        assert_eq!(negative.direction, TurningPointDirection::AwayFromPoint);
        assert_eq!(negative.overlap, TurningPointOverlap::EqualConstants);
        let two_zeros = a.pow_i64(2)? - rational(1, 4);
        assert!(matches!(
            match_linear_boundary_layer(&x, &eps, &two_zeros, &zero, &zero, &data),
            Err(AsymptoticsError::Unsupported(_))
        ));
        Ok(())
    }

    #[test]
    fn semilinear_quadratic_reduction_proves_absence_of_poles() -> Result<()> {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let eps = Symbol::new("eps");
        let data = [boundary(0, 0), boundary(1, 1)];
        let a = Expr::integer(2);
        let dependent = Expr::from(&y);
        let quadratic = dependent.pow_i64(2)?;
        let regular = match_semilinear_boundary_layer(&x, &y, &eps, &a, &quadratic, &data)?;
        assert_eq!(regular.overlap.as_rational(), a.as_rational());
        let residual = &a * derivative(&regular.outer, &x)? + regular.outer.pow_i64(2)?;
        assert!(normalize(&residual).is_zero());
        assert!(matches!(
            match_semilinear_boundary_layer(&x, &y, &eps, &a, &(&a * &quadratic), &data),
            Err(AsymptoticsError::Degenerate(_))
        ));
        assert!(matches!(
            match_semilinear_boundary_layer(&x, &y, &eps, &a, &dependent.pow_i64(3)?, &data),
            Err(AsymptoticsError::Unsupported(_))
        ));
        Ok(())
    }
}
