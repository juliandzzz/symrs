//! Hermite reduction of `f dx/y` on the square-free model `y²=P(x)`.

use symrs_algebra::ParametricPolynomial as Poly;
use symrs_core::check_cancelled;

use crate::RationalFunction as Function;

use super::super::polynomial::{as_function, fraction, power, scalar, split};
use super::super::{Result, RischError, RischLimits, RischUnsupported};

pub(super) struct Reduced {
    /// The exact primitive is `exact * y`.
    pub exact: Function,
    pub polynomial: Poly,
    pub numerator: Poly,
    pub denominator: Poly,
}

pub(super) fn reduce(value: &Function, curve: &Poly, limits: RischLimits) -> Result<Reduced> {
    let x = curve.variable();
    let (mut n, mut d) = split(value, x)?;
    if [n.degree(), d.degree()]
        .into_iter()
        .flatten()
        .any(|k| k > limits.max_degree)
    {
        return Err(RischUnsupported::Limit("coordinate degree").into());
    }
    let half_derivative = curve.derivative()?.scale_by(&scalar(2).reciprocal()?)?;
    let mut exact = Function::zero();
    for component in d.square_free_factorization()?.factors {
        check_cancelled()?;
        let branch = component.factor.gcd(curve)?;
        let ordinary = component.factor.exact_quotient(&branch)?;
        for (q, ramified) in [(branch, true), (ordinary, false)] {
            if q.degree() == Some(0) {
                continue;
            }
            // At a branch point P supplies the q lost by differentiation.
            // Otherwise a pole of order k is lowered using order k-1.
            let first = if ramified { 1 } else { 2 };
            let k = component.multiplicity;
            if k < first {
                continue;
            }
            let mut divisor = power(&q, k)?;
            let complement = d.exact_quotient(&divisor)?;
            let step = if ramified {
                Poly::one(x.clone())
            } else {
                q.clone()
            };
            let p = if ramified {
                curve.exact_quotient(&q)?
            } else {
                curve.clone()
            };
            let dq = p.mul(&q.derivative()?)?;
            for order in (first..=k).rev() {
                check_cancelled()?;
                let exponent = order - (first - 1);
                let weight = step
                    .mul(&half_derivative)?
                    .sub(&dq.scale_by(&scalar(exponent))?)?;
                let inverse = complement
                    .mul(&weight)?
                    .inverse_mod(&q)?
                    .ok_or(RischError::Invariant("noninvertible local differential"))?;
                let a = n.mul(&inverse)?.div_rem(&q)?.1;
                let image = weight
                    .mul(&a)?
                    .add(&step.mul(curve)?.mul(&a.derivative()?)?)?;
                n = n.sub(&complement.mul(&image)?)?.exact_quotient(&q)?;
                let next = divisor.exact_quotient(&q)?;
                exact = exact.add(&fraction(&a, if ramified { &divisor } else { &next })?)?;
                divisor = next;
            }
            d = complement.mul(&divisor)?;
        }
    }

    let (mut polynomial, numerator) = n.div_rem(&d)?;
    let degree = curve.degree().expect("nonzero curve");
    let leading = curve.coefficient(degree);
    let mut infinity = Poly::zero(x.clone());
    // y D(x^m y) has leading coefficient (m + deg(P)/2) lc(P).
    while let Some(k) = polynomial.degree() {
        check_cancelled()?;
        let Some(m) = (k + 1).checked_sub(degree) else {
            break;
        };
        let scale = scalar(m).add(&scalar(degree).div(&scalar(2))?)?;
        let coefficient = polynomial.coefficient(k).div(&leading.mul(&scale)?)?;
        let mut terms = vec![Function::zero(); m];
        terms.push(coefficient);
        let term = Poly::from_coefficients(x.clone(), terms)?;
        let image = curve
            .mul(&term.derivative()?)?
            .add(&half_derivative.mul(&term)?)?;
        polynomial = polynomial.sub(&image)?;
        infinity = infinity.add(&term)?;
    }
    exact = exact.add(&as_function(&infinity)?)?;
    // Replay the *whole* derivative rather than trusting local cancellations.
    let (a, b) = split(&exact, x)?;
    let quotient_derivative = a.derivative()?.mul(&b)?.sub(&a.mul(&b.derivative()?)?)?;
    let derivative = fraction(&curve.mul(&quotient_derivative)?, &b.mul(&b)?)?
        .add(&as_function(&half_derivative)?.mul(&exact)?)?
        .add(&as_function(&polynomial)?)?
        .add(&fraction(&numerator, &d)?)?;
    if &derivative != value {
        return Err(RischError::Invariant(
            "quadratic differential reconstruction",
        ));
    }
    Ok(Reduced {
        exact,
        polynomial,
        numerator,
        denominator: d,
    })
}
