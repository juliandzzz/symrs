//! Fenchel conjugation by support functions and exact gradient inversion.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::{Expr, Symbol};

use super::elementary::separate;
use super::norms::{box_support, maximum};
use super::polynomial::{certified_hessian, gradient, invert_quadratic, validate_polynomial};
use super::{
    ConvexBranch, ConvexError, ConvexFunction, ConvexLimits, ConvexResource, ConvexValue, dot,
    everywhere, fresh, replace, subtract, symbols,
};
use crate::math::solving::real_geometry::formula::RealFormula;
use crate::math::{simplify_full, vector_calculus::hessian};

/// Computes the Fenchel conjugate over the real coordinates, with +∞ outside
/// its finite domain. The primal and dual symbols must be pairwise distinct.
///
/// Separable elementary atoms and rational quadratics are given explicitly;
/// other total convex rational polynomials are returned as exact inverse-
/// gradient graphs. No numerical optimization is used.
pub fn fenchel_conjugate(
    function: ConvexFunction<'_>,
    primal: &[Symbol],
    dual: &[Symbol],
    limits: ConvexLimits,
) -> Result<ConvexValue, ConvexError> {
    symrs_core::check_cancelled()?;
    if primal.len() != dual.len() {
        return Err(ConvexError::Dimension);
    }
    limits.coordinates(primal.len(), primal.iter().chain(dual).cloned())?;
    limits.function(function, primal)?;
    let value = match function {
        ConvexFunction::Expression(expression) => {
            conjugate_expression(expression, primal, dual, limits)?
        }
        ConvexFunction::BoxIndicator { lower, upper } => {
            everywhere(box_support(&symbols(dual), lower, upper))
        }
        ConvexFunction::SimplexIndicator => everywhere(maximum(symbols(dual))),
        ConvexFunction::Norm(norm) => ConvexValue::Explicit(vec![ConvexBranch {
            guard: norm.dual().ball(dual, &Expr::integer(1))?,
            value: Expr::integer(0),
        }]),
        ConvexFunction::UnitBallIndicator(norm) => everywhere(norm.dual().value(&symbols(dual))),
    };
    if let ConvexValue::Explicit(branches) = &value
        && branches.len() > limits.max_branches
    {
        return Err(ConvexError::ResourceLimit(ConvexResource::Branches));
    }
    Ok(value)
}

fn conjugate_expression(
    expression: &Expr,
    primal: &[Symbol],
    dual: &[Symbol],
    limits: ConvexLimits,
) -> Result<ConvexValue, ConvexError> {
    let polynomial = match validate_polynomial(expression, limits) {
        Ok(degree) => Some(degree),
        Err(ConvexError::UnsupportedExpression) => None,
        Err(error) => return Err(error),
    };
    if let Some(degree) = polynomial {
        if !certified_hessian(expression, primal, &BigRational::zero(), limits)? {
            return Err(ConvexError::NonConvex);
        }
        if degree <= 2 {
            return conjugate_quadratic(expression, primal, dual, limits);
        }
    }
    if let Some(atoms) = separate(expression, primal, limits)? {
        let mut branches = vec![ConvexBranch {
            guard: RealFormula::True,
            value: Expr::integer(0),
        }];
        for (atom, coordinate) in atoms.iter().zip(symbols(dual)) {
            symrs_core::check_cancelled()?;
            let next = atom.conjugate(coordinate)?;
            let too_many = || ConvexError::ResourceLimit(ConvexResource::Branches);
            let count = branches
                .len()
                .checked_mul(next.len())
                .filter(|&n| n <= limits.max_branches)
                .ok_or_else(too_many)?;
            let mut product = Vec::new();
            product.try_reserve_exact(count).map_err(|_| too_many())?;
            for branch in branches {
                symrs_core::check_cancelled()?;
                product.extend(next.iter().map(|next| ConvexBranch {
                    guard: branch.guard.clone() & next.guard.clone(),
                    value: Expr::add([branch.value.clone(), next.value.clone()]),
                }));
            }
            branches = product;
        }
        return Ok(ConvexValue::Explicit(branches));
    }
    if polynomial.is_none() {
        return Err(ConvexError::UnsupportedExpression);
    }
    conjugate_polynomial(expression, primal, dual)
}

fn conjugate_quadratic(
    expression: &Expr,
    primal: &[Symbol],
    dual: &[Symbol],
    limits: ConvexLimits,
) -> Result<ConvexValue, ConvexError> {
    let zero = vec![Expr::integer(0); primal.len()];
    let linear = gradient(expression, primal)?
        .iter()
        .map(|component| replace(component, primal, &zero))
        .collect::<Result<Vec<_>, _>>()?;
    let constant = replace(expression, primal, &zero)?;
    let rhs: Vec<_> = symbols(dual)
        .into_iter()
        .zip(linear)
        .map(|(dual, linear)| subtract(dual, linear))
        .collect();
    let (optimizer, guard) = invert_quadratic(&hessian(expression, primal)?, &rhs, limits)?;
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    let value = simplify_full(
        &subtract(Expr::mul([half, dot(&rhs, &optimizer)]), constant),
        None,
    );
    Ok(ConvexValue::Explicit(vec![ConvexBranch { guard, value }]))
}

fn conjugate_polynomial(
    expression: &Expr,
    primal: &[Symbol],
    dual: &[Symbol],
) -> Result<ConvexValue, ConvexError> {
    let value = fresh(primal.iter().chain(dual).cloned(), 1)
        .pop()
        .expect("one fresh symbol");
    let dual_values = symbols(dual);
    let mut equations = gradient(expression, primal)?
        .into_iter()
        .zip(&dual_values)
        .map(|(lhs, rhs)| RealFormula::expr_eq(&lhs, rhs))
        .collect::<Result<Vec<_>, _>>()?;
    equations.push(RealFormula::expr_eq(
        &Expr::symbol(value.clone()),
        &subtract(dot(&symbols(primal), &dual_values), expression.clone()),
    )?);
    // A convex polynomial bounded below on an affine space attains its minimum.
    let formula = primal
        .iter()
        .cloned()
        .fold(RealFormula::and_all(equations), |formula, variable| {
            RealFormula::exists(variable, formula)
        });
    Ok(ConvexValue::Graph {
        value,
        formula,
        otherwise: super::ExtendedInfinity::Positive,
    })
}
