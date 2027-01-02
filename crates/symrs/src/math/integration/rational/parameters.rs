//! Generic real charts over Q(parameters). Only the pivots used to construct
//! this primitive are excluded; specialization starts again from the source.

use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::{ParametricPolynomial as Poly, ParametricPolynomialError as Error};

use crate::math::{PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE};
use crate::{
    Assumptions, DomainCondition, Expr, Predicate, RationalFunction, Symbol, check_cancelled,
};

/// Real chart to use when the sign of a symbolic quadratic discriminant is unknown.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QuadraticChart {
    /// Negative discriminant: the two poles form a complex conjugate pair.
    #[default]
    Conjugate,
    /// Positive discriminant: the two real poles split the line into three components.
    RealPoles,
}

/// `None` means the denominator requires a different coefficient-field algorithm.
pub(in crate::math::integration) fn primitive(
    function: &RationalFunction,
    variable: &Symbol,
    chart: QuadraticChart,
) -> Result<Option<Expr>, Error> {
    // Reject unsupported shapes before allocating a dense vector for a
    // sparse high-degree parameter polynomial.
    let divisor = function.denominator();
    if let Ok(axis) = divisor.variables().binary_search(variable) {
        for (powers, _) in divisor {
            check_cancelled()?;
            if powers[axis] > 2 {
                return Ok(None);
            }
        }
    }
    let denominator = Poly::from_polynomial(divisor, variable)?;
    let degree = denominator.degree().ok_or(Error::ZeroDivisor)?;
    let numerator = Poly::from_polynomial(function.numerator(), variable)?;
    let mut trace = Inversions::default();
    // Polynomial division and the final affine/quadratic normalization use
    // the same leading coefficient, even if it cancels in a later operation.
    let inverse = trace.invert(&denominator.content())?;
    let (quotient, remainder) = numerator.div_rem(&denominator)?;
    let mut result = polynomial_part(&quotient)?;
    let proper = remainder.scale_by(&inverse)?;
    if !proper.is_zero() {
        let monic = denominator.scale_by(&inverse)?;
        result += match degree {
            1 => proper.coefficient(0).to_expr()? * Expr::log_abs(monic.to_expr()?),
            2 => trace.quadratic(&monic, &proper, chart)?,
            _ => return Err(Error::Invariant("nonzero remainder modulo a constant")),
        };
    }
    Ok(Some(result.with_conditions(trace.guards)))
}

fn polynomial_part(polynomial: &Poly) -> Result<Expr, Error> {
    let mut terms = Vec::new();
    for (i, coefficient) in polynomial.coefficients().iter().enumerate() {
        check_cancelled()?;
        if !coefficient.is_zero() {
            let degree = i + 1;
            let power = Expr::pow(Expr::from(polynomial.variable()), degree)?;
            terms.push(coefficient.to_expr()? * power.div(&Expr::integer(degree))?);
        }
    }
    Ok(Expr::add(terms))
}

#[derive(Default)]
struct Inversions {
    guards: Vec<DomainCondition>,
}

impl Inversions {
    fn invert(&mut self, value: &RationalFunction) -> Result<RationalFunction, Error> {
        let inverse = value.reciprocal()?;
        for polynomial in [value.denominator(), inverse.denominator()] {
            let argument = polynomial.to_expr();
            if argument.as_rational().is_none() {
                self.guards.push(DomainCondition::NonZero(argument));
            }
        }
        Ok(inverse)
    }

    // For Q = (x+h)^2 + k, split N = u Q' + v. Only the v term needs
    // a discriminant pivot; taking it eagerly would exclude valid log derivatives.
    fn quadratic(
        &mut self,
        denominator: &Poly,
        numerator: &Poly,
        chart: QuadraticChart,
    ) -> Result<Expr, Error> {
        let half = RationalFunction::from_rational(BigRational::new(1.into(), 2.into()));
        let h = denominator.coefficient(1).mul(&half)?;
        let slope = numerator.coefficient(1);
        let v = numerator.coefficient(0).sub(&slope.mul(&h)?)?;
        let log_term = if slope.is_zero() {
            Expr::integer(0)
        } else {
            slope.mul(&half)?.to_expr()? * Expr::log_abs(denominator.to_expr()?)
        };
        if v.is_zero() {
            return Ok(log_term);
        }
        let t = Expr::from(denominator.variable()) + h.to_expr()?;
        let k = denominator.coefficient(0).sub(&h.mul(&h)?)?;
        if k.is_zero() {
            return Ok(log_term - v.to_expr()?.div(&t)?);
        }
        let real_poles = if let Some(value) = k.as_rational() {
            value.is_negative()
        } else {
            // The pivot excludes zero, so a weak sign is sufficient. In
            // particular x² − a² must not pick an empty conjugate chart.
            let facts = Assumptions::new();
            let value = k.to_expr()?;
            if facts.decide(&Predicate::nonpositive(value.clone())) == PredicateDecision::True {
                true
            } else if facts.decide(&Predicate::nonnegative(value)) == PredicateDecision::True {
                false
            } else {
                chart == QuadraticChart::RealPoles
            }
        };

        let radicand = if real_poles { k.neg() } else { k };
        let inverse = self.invert(&radicand)?;
        let positive = radicand.to_expr()?;
        if positive.as_rational().is_none() {
            self.guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [positive.clone()],
            ));
        }
        let radius = Expr::pow_rational(positive, BigRational::new(1.into(), 2.into()))?;
        let scale = v.mul(&inverse)?.to_expr()? * &radius;
        let integral = if real_poles {
            let ratio = (&t - &radius).div(&(t + radius))?;
            scale * Expr::log_abs(ratio) * Expr::rational(1, 2)?
        } else {
            scale * Expr::arctan(t.div(&radius)?)
        };
        Ok(log_term + integral)
    }
}
