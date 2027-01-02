//! Exact subdifferentials and primal convex operations.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Expr, Symbol};

use super::elementary::separate;
use super::norms::{project_simplex, rational_vector};
use super::polynomial::{
    certified_hessian, gradient, invert_quadratic, sum_squares, validate_polynomial,
};
use super::{
    ConvexBranch, ConvexError, ConvexFunction, ConvexLimits, ConvexValue, ExtendedInfinity, Norm,
    dot, everywhere, fresh, replace, subtract, symbols,
};
use crate::math::solving::real_geometry::formula::RealFormula;
use crate::math::{simplify_full, vector_calculus::hessian};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Subdifferential {
    Empty,
    Singleton(Vec<Expr>),
    /// One interval per coordinate, with inclusive, potentially unbounded endpoints.
    Cartesian(Vec<[Option<Expr>; 2]>),
    /// A semialgebraic set in the supplied dual coordinates.
    Region(RealFormula),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProximalPoint {
    Explicit(Vec<Expr>),
    /// An exact real formula with a unique point in the supplied coordinates.
    Graph {
        coordinates: Vec<Symbol>,
        formula: RealFormula,
    },
}

/// Computes the convex subdifferential at an exact rational point.
pub fn subdifferential(
    function: ConvexFunction<'_>,
    primal: &[Symbol],
    point: &[BigRational],
    dual: &[Symbol],
    limits: ConvexLimits,
) -> Result<Subdifferential, ConvexError> {
    symrs_core::check_cancelled()?;
    if primal.len() != point.len() || primal.len() != dual.len() {
        return Err(ConvexError::Dimension);
    }
    limits.coordinates(primal.len(), primal.iter().chain(dual).cloned())?;
    limits.function(function, primal)?;
    for coordinate in point {
        symrs_core::check_cancelled()?;
        limits.rational(coordinate)?;
    }
    let ys = symbols(dual);
    let xs = rational_vector(point.iter().cloned());
    match function {
        ConvexFunction::Expression(expression) => {
            expression_subgradient(expression, primal, point, &xs, limits)
        }
        ConvexFunction::BoxIndicator { lower, upper } => {
            let mut guards = Vec::new();
            let zero = Expr::integer(0);
            for (((x, a), b), y) in point.iter().zip(lower).zip(upper).zip(&ys) {
                symrs_core::check_cancelled()?;
                if x < a || x > b {
                    return Ok(Subdifferential::Empty);
                }
                match (x == a, x == b) {
                    (true, true) => (),
                    (true, false) => guards.push(RealFormula::expr_le(y, &zero)?),
                    (false, true) => guards.push(RealFormula::expr_ge(y, &zero)?),
                    (false, false) => guards.push(RealFormula::expr_eq(y, &zero)?),
                }
            }
            Ok(Subdifferential::Region(RealFormula::and_all(guards)))
        }
        ConvexFunction::SimplexIndicator => {
            if point.iter().any(Signed::is_negative)
                || point.iter().cloned().sum::<BigRational>() != BigRational::one()
            {
                return Ok(Subdifferential::Empty);
            }
            let active = point
                .iter()
                .position(Signed::is_positive)
                .expect("simplex point has positive mass");
            let guards = ys
                .iter()
                .zip(point)
                .map(|(y, x)| {
                    if x.is_positive() {
                        RealFormula::expr_eq(y, &ys[active])
                    } else {
                        RealFormula::expr_le(y, &ys[active])
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Subdifferential::Region(RealFormula::and_all(guards)))
        }
        ConvexFunction::Norm(norm) => norm_subgradient(norm, point, &xs, &ys, dual),
        ConvexFunction::UnitBallIndicator(norm) => {
            let measure = match norm {
                Norm::L1 => point.iter().map(Signed::abs).sum(),
                Norm::L2 => point.iter().map(|x| x * x).sum(),
                Norm::LInf => point
                    .iter()
                    .map(Signed::abs)
                    .max()
                    .expect("dimension is nonzero"),
            };
            match measure.cmp(&BigRational::one()) {
                std::cmp::Ordering::Greater => Ok(Subdifferential::Empty),
                std::cmp::Ordering::Less => Ok(Subdifferential::Singleton(vec![
                    Expr::integer(0);
                    point.len()
                ])),
                std::cmp::Ordering::Equal => ball_boundary_normal(norm, &xs, &ys, dual),
            }
        }
    }
}

/// Computes the ordinary perspective `t f(x/t)` for `t > 0`. The zero-scale
/// recession extension is not part of this operation.
pub fn perspective(
    expression: &Expr,
    primal: &[Symbol],
    scale: &Symbol,
    limits: ConvexLimits,
) -> Result<ConvexBranch, ConvexError> {
    limits.coordinates(
        primal.len(),
        primal.iter().chain(std::iter::once(scale)).cloned(),
    )?;
    limits.expression(expression, primal)?;
    let t = Expr::symbol(scale.clone());
    let inverse = Expr::pow(t.clone(), -1)?;
    let coordinates: Vec<_> = symbols(primal)
        .into_iter()
        .map(|value| Expr::mul([value, inverse.clone()]))
        .collect();
    let value = simplify_full(
        &Expr::mul([t.clone(), replace(expression, primal, &coordinates)?]),
        None,
    );
    Ok(ConvexBranch {
        guard: RealFormula::expr_gt(&t, &Expr::integer(0))?,
        value,
    })
}

/// Computes `(left □ right)(z)` for total convex rational polynomials.
/// Positive-definite quadratic minimizations are explicit; other finite
/// values are described by an exact graph, with −∞ when no minimum exists.
pub fn infimal_convolution(
    left: &Expr,
    right: &Expr,
    primal: &[Symbol],
    limits: ConvexLimits,
) -> Result<ConvexValue, ConvexError> {
    limits.coordinates(primal.len(), primal.iter().cloned())?;
    let mut degree = 0;
    for expression in [left, right] {
        symrs_core::check_cancelled()?;
        limits.expression(expression, primal)?;
        degree = degree.max(validate_polynomial(expression, limits)?);
        if !certified_hessian(expression, primal, &BigRational::zero(), limits)? {
            return Err(ConvexError::NonConvex);
        }
    }
    let mut bound = fresh(primal.iter().cloned(), primal.len() + 1);
    let value = bound.pop().expect("fresh output symbol");
    let w = symbols(&bound);
    let delta: Vec<_> = symbols(primal)
        .into_iter()
        .zip(&w)
        .map(|(x, w)| subtract(x, w.clone()))
        .collect();
    let objective = Expr::add([replace(left, primal, &w)?, replace(right, primal, &delta)?]);
    let gradient = gradient(&objective, &bound)?;
    if degree <= 2 {
        let origin = vec![Expr::integer(0); bound.len()];
        let rhs = gradient
            .iter()
            .map(|derivative| {
                Ok(subtract(
                    Expr::integer(0),
                    replace(derivative, &bound, &origin)?,
                ))
            })
            .collect::<Result<Vec<_>, ConvexError>>()?;
        let (optimizer, domain) = invert_quadratic(&hessian(&objective, &bound)?, &rhs, limits)?;
        if domain == RealFormula::True {
            return Ok(everywhere(simplify_full(
                &replace(&objective, &bound, &optimizer)?,
                None,
            )));
        }
    }
    let mut constraints = stationarity(&gradient)?;
    constraints.push(RealFormula::expr_eq(
        &Expr::symbol(value.clone()),
        &objective,
    )?);
    let formula = bound
        .into_iter()
        .fold(RealFormula::and_all(constraints), |formula, variable| {
            RealFormula::exists(variable, formula)
        });
    Ok(ConvexValue::Graph {
        value,
        formula,
        otherwise: ExtendedInfinity::Negative,
    })
}

/// Computes `argmin_x f(x) + ||x-z||²/(2λ)` at a rational point with λ > 0.
/// Polynomial minimizers not expressible by the implemented formulas are
/// returned as exact stationary-point graphs.
pub fn proximal(
    function: ConvexFunction<'_>,
    primal: &[Symbol],
    point: &[BigRational],
    step: &BigRational,
    limits: ConvexLimits,
) -> Result<ProximalPoint, ConvexError> {
    symrs_core::check_cancelled()?;
    if point.len() != primal.len() {
        return Err(ConvexError::Dimension);
    }
    limits.coordinates(primal.len(), primal.iter().cloned())?;
    limits.function(function, primal)?;
    limits.rational(step)?;
    if !step.is_positive() {
        return Err(ConvexError::NonPositiveParameter);
    }
    for coordinate in point {
        symrs_core::check_cancelled()?;
        limits.rational(coordinate)?;
    }
    let values = match function {
        ConvexFunction::Expression(expression) => {
            return expression_proximal(expression, primal, point, step, limits);
        }
        ConvexFunction::BoxIndicator { lower, upper } => rational_vector(
            point
                .iter()
                .zip(lower)
                .zip(upper)
                .map(|((x, a), b)| x.clamp(a, b).clone()),
        ),
        ConvexFunction::SimplexIndicator => project_simplex(point),
        ConvexFunction::Norm(norm) => norm.proximal(point, step),
        ConvexFunction::UnitBallIndicator(norm) => norm.project_unit_ball(point),
    };
    Ok(ProximalPoint::Explicit(values))
}

fn expression_subgradient(
    expression: &Expr,
    primal: &[Symbol],
    point: &[BigRational],
    xs: &[Expr],
    limits: ConvexLimits,
) -> Result<Subdifferential, ConvexError> {
    if total_convex_polynomial(expression, primal, limits)?.is_some() {
        let derivatives = gradient(expression, primal)?
            .iter()
            .map(|gradient| Ok(simplify_full(&replace(gradient, primal, xs)?, None)))
            .collect::<Result<_, ConvexError>>()?;
        return Ok(Subdifferential::Singleton(derivatives));
    }
    let atoms = separate(expression, primal, limits)?.ok_or(ConvexError::UnsupportedExpression)?;
    let mut intervals = Vec::with_capacity(atoms.len());
    for (atom, coordinate) in atoms.iter().zip(point) {
        symrs_core::check_cancelled()?;
        let Some(interval) = atom.subgradient(coordinate)? else {
            return Ok(Subdifferential::Empty);
        };
        intervals.push(interval);
    }
    let singleton = intervals
        .iter()
        .map(|[a, b]| if a == b { a.clone() } else { None })
        .collect::<Option<_>>();
    Ok(match singleton {
        Some(values) => Subdifferential::Singleton(values),
        None => Subdifferential::Cartesian(intervals),
    })
}

fn expression_proximal(
    expression: &Expr,
    primal: &[Symbol],
    point: &[BigRational],
    step: &BigRational,
    limits: ConvexLimits,
) -> Result<ProximalPoint, ConvexError> {
    let degree = total_convex_polynomial(expression, primal, limits)?;
    if degree.is_none() {
        let atoms =
            separate(expression, primal, limits)?.ok_or(ConvexError::UnsupportedExpression)?;
        let solutions = atoms
            .iter()
            .zip(point)
            .map(|(atom, x)| atom.proximal(x, step))
            .collect::<Result<Vec<_>, _>>()?;
        let values = solutions
            .into_iter()
            .collect::<Option<_>>()
            .ok_or(ConvexError::UnsupportedExpression)?;
        return Ok(ProximalPoint::Explicit(values));
    }
    let multiplier = Expr::from_normalized_rational((step + step).recip());
    let variables = symbols(primal);
    let shifted = variables
        .into_iter()
        .zip(rational_vector(point.iter().cloned()))
        .map(|(x, p)| subtract(x, p))
        .collect::<Vec<_>>();
    let objective = Expr::add([
        expression.clone(),
        Expr::mul([multiplier, sum_squares(&shifted)]),
    ]);
    let gradient = gradient(&objective, primal)?;
    if degree.is_some_and(|degree| degree <= 2) {
        let origin = vec![Expr::integer(0); primal.len()];
        let rhs = gradient
            .iter()
            .map(|derivative| {
                Ok(subtract(
                    Expr::integer(0),
                    replace(derivative, primal, &origin)?,
                ))
            })
            .collect::<Result<Vec<_>, ConvexError>>()?;
        let (optimizer, _) = invert_quadratic(&hessian(&objective, primal)?, &rhs, limits)?;
        return Ok(ProximalPoint::Explicit(optimizer));
    }
    Ok(ProximalPoint::Graph {
        coordinates: primal.to_vec(),
        formula: RealFormula::and_all(stationarity(&gradient)?),
    })
}

fn norm_subgradient(
    norm: Norm,
    point: &[BigRational],
    xs: &[Expr],
    ys: &[Expr],
    dual: &[Symbol],
) -> Result<Subdifferential, ConvexError> {
    if point.iter().all(Zero::is_zero) {
        return Ok(Subdifferential::Region(
            norm.dual().ball(dual, &Expr::integer(1))?,
        ));
    }
    if norm == Norm::L2 {
        let inverse = Expr::pow(norm.value(xs), -1)?;
        return Ok(Subdifferential::Singleton(
            xs.iter()
                .map(|x| Expr::mul([x.clone(), inverse.clone()]))
                .collect(),
        ));
    }
    Ok(Subdifferential::Region(
        norm.dual().ball(dual, &Expr::integer(1))?
            & RealFormula::expr_eq(&dot(xs, ys), &norm.value(xs))?,
    ))
}

fn ball_boundary_normal(
    norm: Norm,
    xs: &[Expr],
    ys: &[Expr],
    dual: &[Symbol],
) -> Result<Subdifferential, ConvexError> {
    let radius = dot(xs, ys);
    let nonnegative = RealFormula::expr_ge(&radius, &Expr::integer(0))?;
    Ok(Subdifferential::Region(
        nonnegative & norm.dual().ball(dual, &radius)?,
    ))
}

fn stationarity(gradient: &[Expr]) -> Result<Vec<RealFormula>, ConvexError> {
    Ok(gradient
        .iter()
        .map(|g| RealFormula::expr_eq(g, &Expr::integer(0)))
        .collect::<Result<Vec<_>, _>>()?)
}

fn total_convex_polynomial(
    expression: &Expr,
    primal: &[Symbol],
    limits: ConvexLimits,
) -> Result<Option<usize>, ConvexError> {
    let degree = match validate_polynomial(expression, limits) {
        Ok(degree) => degree,
        Err(ConvexError::UnsupportedExpression) => return Ok(None),
        Err(error) => return Err(error),
    };
    if !certified_hessian(expression, primal, &BigRational::zero(), limits)? {
        return Err(ConvexError::NonConvex);
    }
    Ok(Some(degree))
}
