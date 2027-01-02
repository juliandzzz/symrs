//! Exact, zero-based Sturm–Liouville spectra with endpoint and ODE replay.

use std::collections::HashMap;

use num_bigint::BigInt;
use symrs_core::check_cancelled;

use super::{PdeAnalysisError, SturmLiouville, neg, reduce, zero};
use crate::math::PredicateDecision::True;
use crate::math::diffeq::greens::BoundaryCondition;
use crate::math::elementary_simplification::exact_trig_value;
use crate::math::numeric_predicates::is_real_expression;
use crate::rewrite::rewrite_bottom_up;
use crate::{
    Assumptions, Expr, ExprView, Predicate, RewriteRule, Symbol, cos, differentiate, exp, pi, sin,
    substitute,
};

/// Homogeneous endpoint conditions for a regular interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpectrumBoundary {
    /// Independent Dirichlet/Neumann endpoints or equal Robin slopes.
    Separated([BoundaryCondition; 2]),
    /// Equal values and equal derivatives at the endpoints.
    Periodic,
}

/// A nontrivial, not necessarily normalized, spatial mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Eigenmode {
    pub eigenvalue: Expr,
    pub eigenfunction: Expr,
}

impl SturmLiouville {
    /// Computes the mode at `index` for constant `p, q, weight`, replacing the
    /// row's trial eigenvalue. The interval length, p and weight must be provably
    /// positive. Indices start at zero and count multiplicity (cosine before sine
    /// in each positive periodic pair). Mixed endpoints give half-integer modes.
    pub fn interval_mode(
        &self,
        interval: [Expr; 2],
        boundary: &SpectrumBoundary,
        index: usize,
        assumptions: &Assumptions,
    ) -> Result<Eigenmode, PdeAnalysisError> {
        check_cancelled()?;
        let [a, b] = &interval;
        let length = Expr::add([b.clone(), neg(a.clone())]);
        for value in [a, b, &self.p, &self.weight, &self.q] {
            require_constant(value, &self.coordinate, assumptions)?;
        }
        for positive in [&length, &self.p, &self.weight] {
            if assumptions.decide(&Predicate::positive(positive.clone())) != True {
                return Err(PdeAnalysisError::Unsupported(
                    "expected positive interval length, p and weight",
                ));
            }
        }
        let offset = Expr::add([Expr::from(&self.coordinate), neg(a.clone())]);
        let (frequency_squared, eigenfunction) = match boundary {
            SpectrumBoundary::Periodic => {
                let multiple = Expr::integer(BigInt::from(index.div_ceil(2)) * 2);
                oscillation(
                    multiple,
                    &length,
                    &offset,
                    index > 0 && index.is_multiple_of(2),
                    None,
                )?
            }
            SpectrumBoundary::Separated([left, right]) => {
                let left = slope(left, &self.coordinate, assumptions)?;
                let right = slope(right, &self.coordinate, assumptions)?;
                separated_mode(left, right, index, &length, &offset)?
            }
        };
        let eigenvalue = reduce(Expr::mul([
            Expr::add([
                self.q.clone(),
                Expr::mul([self.p.clone(), frequency_squared]),
            ]),
            Expr::pow(self.weight.clone(), -1)?,
        ]))?;
        if !zero(&self.residual_at(&eigenfunction, &eigenvalue)?) {
            return Err(PdeAnalysisError::VerificationFailed(
                "interval eigenfunction",
            ));
        }
        verify_traces(&eigenfunction, &self.coordinate, &interval, boundary)?;
        Ok(Eigenmode {
            eigenvalue,
            eigenfunction: self.restrict_to_interior(eigenfunction),
        })
    }

    /// The bounded polar eigenfunctions for azimuthal order `m` on `0 < θ < π`.
    /// `index = ℓ − m`; the eigenvalue is `ℓ(ℓ+1)`. These solve the regular
    /// branch at both poles, excluding the logarithmic solution when m = 0.
    pub fn regular_polar_mode(
        &self,
        m: usize,
        index: usize,
    ) -> Result<Eigenmode, PdeAnalysisError> {
        use crate::math::OrthogonalPolynomialError;
        use crate::math::special::orthogonal_polynomials::gegenbauer_c;
        check_cancelled()?;
        let theta = Expr::from(&self.coordinate);
        let s = sin(&theta);
        let order = Expr::integer(m);
        if !zero(&reduce(Expr::add([self.p.clone(), neg(s.clone())]))?)
            || !zero(&reduce(Expr::add([self.weight.clone(), neg(s.clone())]))?)
            || !zero(&reduce(Expr::add([
                Expr::mul([self.q.clone(), s.clone()]),
                neg(Expr::pow(order.clone(), 2)?),
            ]))?)
        {
            return Err(PdeAnalysisError::Unsupported(
                "expected the polar equation of the specified azimuthal order",
            ));
        }
        let degree = BigInt::from(m) + index;
        let eigenvalue = Expr::integer(&degree * (&degree + 1));
        // With z=cos θ and X=sinᵐ θ F(z), the ODE reduces to a polynomial
        // identity. Check it before substitution to avoid high trigonometric powers.
        let z = Expr::from(&self.coordinate);
        let parameter = Expr::add([order, Expr::rational(1, 2)?]);
        let polynomial = gegenbauer_c(index, &parameter, &z).map_err(|error| match error {
            OrthogonalPolynomialError::Cancelled(e) => e.into(),
            OrthogonalPolynomialError::Expression(e) => e.into(),
            OrthogonalPolynomialError::Allocation
            | OrthogonalPolynomialError::DegreeLimitExceeded { .. } => {
                PdeAnalysisError::ResourceLimit
            }
            _ => PdeAnalysisError::Unsupported("polar polynomial degree"),
        })?;
        let first = differentiate(&polynomial, &self.coordinate)?;
        let second = differentiate(&first, &self.coordinate)?;
        let residual = Expr::add([
            Expr::mul([
                Expr::add([Expr::integer(1), neg(Expr::pow(z.clone(), 2)?)]),
                second,
            ]),
            neg(Expr::mul([
                Expr::integer((BigInt::from(m) + 1) * 2),
                z.clone(),
                first,
            ])),
            Expr::mul([
                Expr::add([
                    eigenvalue.clone(),
                    neg(Expr::integer(BigInt::from(m) * (BigInt::from(m) + 1))),
                ]),
                polynomial.clone(),
            ]),
        ]);
        if !zero(&reduce(residual)?) || zero(&polynomial) {
            return Err(PdeAnalysisError::VerificationFailed(
                "regular polar eigenfunction",
            ));
        }
        let angular = substitute(&polynomial, &HashMap::from([(z, cos(&theta))]))?;
        let eigenfunction = Expr::mul([Expr::pow(s, m)?, angular]);
        Ok(Eigenmode {
            eigenvalue,
            eigenfunction: self.restrict_to_interior(eigenfunction),
        })
    }

    /// Dirichlet spectrum for the spherically symmetric (ℓ=0) ball. The
    /// returned `sin(k r)/r` is on the punctured chart with removable value k
    /// at the center. Regularity and the wall are checked as `r X = 0` at
    /// both ends; a nonzero constant term of `r X` would give the singular branch.
    pub fn regular_ball_mode(
        &self,
        radius: Expr,
        index: usize,
        assumptions: &Assumptions,
    ) -> Result<Eigenmode, PdeAnalysisError> {
        check_cancelled()?;
        let r = Expr::from(&self.coordinate);
        let square = Expr::pow(r.clone(), 2)?;
        if !zero(&self.q)
            || !zero(&reduce(Expr::add([self.p.clone(), neg(square.clone())]))?)
            || !zero(&reduce(Expr::add([self.weight.clone(), neg(square)]))?)
        {
            return Err(PdeAnalysisError::Unsupported(
                "expected the spherical s-wave radial equation",
            ));
        }
        let reduced = SturmLiouville {
            coordinate: self.coordinate.clone(),
            p: Expr::integer(1),
            q: Expr::integer(0),
            weight: Expr::integer(1),
            eigenvalue: self.eigenvalue.clone(),
        };
        let pair = reduced.interval_mode(
            [Expr::integer(0), radius],
            &SpectrumBoundary::Separated([
                BoundaryCondition::Dirichlet,
                BoundaryCondition::Dirichlet,
            ]),
            index,
            assumptions,
        )?;
        let eigenfunction = Expr::mul([pair.eigenfunction, Expr::pow(r, -1)?]);
        if !zero(&self.residual_at(&eigenfunction, &pair.eigenvalue)?) {
            return Err(PdeAnalysisError::VerificationFailed(
                "regular radial eigenfunction",
            ));
        }
        Ok(Eigenmode {
            eigenvalue: pair.eigenvalue,
            eigenfunction: self.restrict_to_interior(eigenfunction),
        })
    }

    fn restrict_to_interior(&self, factor: Expr) -> Expr {
        factor.with_conditions(
            [&self.p, &self.q, &self.weight]
                .into_iter()
                .flat_map(Expr::domain_conditions)
                .cloned(),
        )
    }
}

fn require_constant(
    value: &Expr,
    x: &Symbol,
    assumptions: &Assumptions,
) -> Result<(), PdeAnalysisError> {
    if value.contains_symbol(x)
        || !is_real_expression(value)
        || value
            .domain_conditions()
            .iter()
            .any(|guard| assumptions.decide_domain_condition(guard) != True)
    {
        return Err(PdeAnalysisError::Unsupported(
            "expected a regular real constant",
        ));
    }
    Ok(())
}

// None means a Dirichlet condition. Otherwise X′ + slope X = 0.
fn slope(
    boundary: &BoundaryCondition,
    x: &Symbol,
    assumptions: &Assumptions,
) -> Result<Option<Expr>, PdeAnalysisError> {
    match boundary {
        BoundaryCondition::Dirichlet => Ok(None),
        BoundaryCondition::Neumann => Ok(Some(Expr::integer(0))),
        BoundaryCondition::Robin { value, derivative } => {
            require_constant(value, x, assumptions)?;
            require_constant(derivative, x, assumptions)?;
            if zero(derivative)
                && assumptions.decide(&Predicate::not_equal(value.clone(), Expr::integer(0)))
                    == True
            {
                return Ok(None);
            }
            if assumptions.decide(&Predicate::not_equal(derivative.clone(), Expr::integer(0)))
                != True
            {
                return Err(PdeAnalysisError::Unsupported(
                    "unproved nonzero Robin functional",
                ));
            }
            Ok(Some(Expr::mul([
                value.clone(),
                Expr::pow(derivative.clone(), -1)?,
            ])))
        }
    }
}

fn separated_mode(
    left: Option<Expr>,
    right: Option<Expr>,
    index: usize,
    length: &Expr,
    offset: &Expr,
) -> Result<(Expr, Expr), PdeAnalysisError> {
    let n = BigInt::from(index);
    let sine = left.is_none();
    match (left, right) {
        (None, None) => oscillation(Expr::integer(n + 1), length, offset, true, None),
        (Some(a), Some(b)) => {
            if !zero(&reduce(Expr::add([a.clone(), neg(b)]))?) {
                return Err(PdeAnalysisError::Unsupported("unequal Robin slopes"));
            }
            if index == 0 {
                let mode = if zero(&a) {
                    Expr::integer(1)
                } else {
                    exp(neg(Expr::mul([a.clone(), offset.clone()])))
                };
                return Ok((neg(Expr::pow(a, 2)?), mode));
            }
            oscillation(Expr::integer(n), length, offset, false, Some(a))
        }
        (Some(a), None) | (None, Some(a)) => {
            if !zero(&a) {
                return Err(PdeAnalysisError::Unsupported(
                    "mixed Robin and Dirichlet endpoints",
                ));
            }
            oscillation(Expr::rational(n * 2 + 1, 2)?, length, offset, sine, None)
        }
    }
}

fn oscillation(
    multiple: Expr,
    length: &Expr,
    offset: &Expr,
    sine: bool,
    slope: Option<Expr>,
) -> Result<(Expr, Expr), PdeAnalysisError> {
    if zero(&multiple) {
        return Ok((Expr::integer(0), Expr::integer(1)));
    }
    let k = reduce(Expr::mul([multiple, pi(), Expr::pow(length.clone(), -1)?]))?;
    let phase = Expr::mul([k.clone(), offset.clone()]);
    let mode = match slope {
        Some(a) if !zero(&a) => Expr::add([
            Expr::mul([k.clone(), cos(&phase)]),
            neg(Expr::mul([a, sin(&phase)])),
        ]),
        _ if sine => sin(&phase),
        _ => cos(&phase),
    };
    Ok((Expr::pow(k, 2)?, mode))
}

fn verify_traces(
    factor: &Expr,
    x: &Symbol,
    interval: &[Expr; 2],
    boundary: &SpectrumBoundary,
) -> Result<(), PdeAnalysisError> {
    let derivative = differentiate(factor, x)?;
    let at = |value: &Expr, i: usize| -> Result<Expr, PdeAnalysisError> {
        let trace = substitute(
            value,
            &HashMap::from([(Expr::from(x), interval[i].clone())]),
        )?;
        Ok(rewrite_bottom_up(&trace, &EndpointValues)?)
    };
    for i in 0..2 {
        check_cancelled()?;
        let residual = match boundary {
            SpectrumBoundary::Periodic => {
                let value = [factor, &derivative][i];
                Expr::add([at(value, 0)?, neg(at(value, 1)?)])
            }
            SpectrumBoundary::Separated(pair) => match &pair[i] {
                BoundaryCondition::Dirichlet => at(factor, i)?,
                BoundaryCondition::Neumann => at(&derivative, i)?,
                BoundaryCondition::Robin {
                    value,
                    derivative: d,
                } => Expr::add([
                    Expr::mul([value.clone(), at(factor, i)?]),
                    Expr::mul([d.clone(), at(&derivative, i)?]),
                ]),
            },
        };
        if !zero(&reduce(residual)?) {
            return Err(PdeAnalysisError::VerificationFailed("boundary trace"));
        }
    }
    Ok(())
}

struct EndpointValues;

impl RewriteRule for EndpointValues {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function {
            function,
            args: [argument],
        } = expression.view()
        else {
            return None;
        };
        exact_trig_value(function.name(), argument)
    }
}
