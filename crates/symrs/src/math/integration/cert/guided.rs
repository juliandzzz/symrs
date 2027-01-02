//! User-directed transformations of local differential identities.

use std::collections::HashMap;

use super::super::structure::project_differential;
use crate::math::differentiate;
use crate::{Expr, Symbol, check_cancelled, substitute};

use super::{FormalPrimitive, ObstructionWitness, integrate_formal};

/// Integrate `u * dv` with respect to `var` as `u v - ∫v du`.
/// `dv` is the derivative of `v`, not a differential object. Both subintegrals
/// must be supported. The final certificate binds the original product.
pub fn integrate_by_parts(
    u: &Expr,
    dv: &Expr,
    var: &Symbol,
) -> Result<FormalPrimitive, ObstructionWitness> {
    let v = subprimitive(dv, var)?;
    let du = differentiate(u, var)?;
    let remainder = subprimitive(&(&v * du), var)?;
    FormalPrimitive::certify(&(u * dv), var, u * v - remainder)
}

/// Integrate by setting `u_sym = u_expr` and pulling the primitive back to `var`.
/// The symbol must be fresh. After cancelling the Jacobian, replacing the
/// chosen subexpression must eliminate `var`; no inverse branch is guessed.
pub fn substitute_integral(
    integrand: &Expr,
    var: &Symbol,
    u_expr: &Expr,
    u_sym: &Symbol,
) -> Result<FormalPrimitive, ObstructionWitness> {
    check_cancelled()?;
    if var == u_sym || integrand.contains_symbol(u_sym) || u_expr.contains_symbol(u_sym) {
        return Err(ObstructionWitness::Guidance(
            "substitution symbol must be fresh",
        ));
    }
    let du = differentiate(u_expr, var)?;
    if du.is_zero() {
        return Err(ObstructionWitness::Guidance(
            "substitution has zero derivative",
        ));
    }
    let Some(transformed) = project_differential(&integrand.div(&du)?, var, u_expr, u_sym)? else {
        return Err(ObstructionWitness::Guidance(
            "substitution leaves the original variable in the integrand",
        ));
    };
    let integral = subprimitive(&transformed, u_sym)?;
    let candidate = substitute(
        &integral,
        &HashMap::from([(Expr::from(u_sym), u_expr.clone())]),
    )?;
    FormalPrimitive::certify(
        integrand,
        var,
        candidate.with_conditions(du.domain_conditions().iter().cloned()),
    )
}

fn subprimitive(integrand: &Expr, var: &Symbol) -> Result<Expr, ObstructionWitness> {
    match integrate_formal(integrand, var) {
        Ok(value) => Ok(value.into_expression()),
        // A proof about a subintegral is not an obstruction for the original problem.
        Err(ObstructionWitness::NonElementary { .. }) => Err(ObstructionWitness::Guidance(
            "the chosen transformation requires a non-elementary subintegral",
        )),
        Err(error) => Err(error),
    }
}
