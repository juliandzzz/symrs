//! Exact constructors and symbolic identities for special functions.

pub mod bessel_hypergeometric;
pub(crate) mod derivatives;
pub mod elliptic;
pub mod erf;
pub mod gamma;
pub mod integrals;
pub mod log_integral;
pub mod orthogonal_polynomials;
pub mod polygamma;
pub mod polylog;
pub mod unified;
pub mod wigner;
pub mod zeta;

pub use crate::math::special_function_registry::{
    CustomFunctionSpec, FunctionError, FunctionRegistry, OreOperator,
};
pub use bessel_hypergeometric::{bessel_i, bessel_j, bessel_k, bessel_y, hypergeometric_pfq};
pub use erf::erf;
pub use gamma::gamma;
pub use orthogonal_polynomials::{gegenbauer_c, jacobi_p};
pub use polygamma::{
    PolyGammaError, REAL_POLYGAMMA_DOMAIN_PREDICATE, polygamma, polygamma_derivative,
};
pub use wigner::{WignerError, wigner_d};
pub use zeta::{hurwitz_zeta, zeta};

fn factorial(n: usize) -> Result<num_bigint::BigInt, crate::Cancelled> {
    let mut value = num_bigint::BigInt::from(1);
    for factor in 2..=n {
        crate::check_cancelled()?;
        value *= factor;
    }
    Ok(value)
}

fn contains_explicit_complex_value(expression: &crate::Expr) -> Result<bool, crate::Cancelled> {
    any_value_node(expression, |node| match node {
        crate::ExprView::Symbol(symbol) => symbol.name() == "I",
        crate::ExprView::Function { function, .. } => {
            matches!(function.name(), "I" | "Complex" | "complex")
        }
        _ => false,
    })
}

fn is_inexact_node(node: crate::ExprView<'_>) -> bool {
    match node {
        crate::ExprView::Symbol(symbol) => matches!(symbol.name(), "NaN" | "Infinity"),
        crate::ExprView::Function { function, .. } => {
            matches!(function.name(), "N" | "Float" | "Approx" | "Decimal")
        }
        _ => false,
    }
}

// Domain assumptions are not part of the argument value (e.g. a guard may mention I).
fn any_value_node(
    expression: &crate::Expr,
    predicate: impl Fn(crate::ExprView<'_>) -> bool,
) -> Result<bool, crate::Cancelled> {
    let mut pending = vec![expression];
    let mut visited = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        crate::check_cancelled()?;
        let children = node.children();
        if !children.is_empty() && !visited.insert(children.as_ptr()) {
            continue;
        }
        if predicate(node.view()) {
            return Ok(true);
        }
        pending.extend(children);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CancellationToken, Cancelled, Expr, Symbol, with_cancellation};

    #[test]
    fn cancelled_recurrences_propagate_the_reason_instead_of_returning_partial_values() {
        let token = CancellationToken::new();
        token.cancel();
        let stopped = Cancelled::requested();
        let x = Expr::symbol("x");
        with_cancellation(&token, || {
            assert_eq!(
                gamma(&Expr::integer(513)),
                Err(gamma::GammaError::Cancelled(stopped))
            );
            assert_eq!(
                polygamma(129, Expr::integer(1)),
                Err(PolyGammaError::Cancelled(stopped))
            );
            assert_eq!(zeta(-129), Err(zeta::ZetaError::Cancelled(stopped)));
            assert_eq!(
                polylog::polylog(i32::MIN, x.clone()),
                Err(polylog::PolylogError::Cancelled(stopped))
            );
            assert_eq!(
                unified::normalize_special_function(unified::SpecialFunctionRequest::Gamma(
                    Expr::rational(1027, 2).unwrap()
                )),
                Err(unified::SpecialFunctionError::Cancelled(stopped))
            );
            assert_eq!(
                orthogonal_polynomials::legendre_polynomial(1025, &Symbol::new("x")),
                Err(orthogonal_polynomials::OrthogonalPolynomialError::Cancelled(stopped))
            );
            assert_eq!(
                wigner_d(2050, 4, 4, &x),
                Err(WignerError::Cancelled(stopped))
            );
            assert_eq!(
                bessel_j(1025, x.clone()),
                Err(bessel_hypergeometric::BesselError::Cancelled(stopped))
            );
            assert_eq!(
                hypergeometric_pfq(&[], &[], x.clone()),
                Err(bessel_hypergeometric::HypergeometricError::Cancelled(
                    stopped
                ))
            );
            assert_eq!(
                integrals::product_log(Expr::rational(-9, 25).unwrap()),
                Err(integrals::ProductLogError::Cancelled(stopped))
            );
        });
        assert!(gamma(&Expr::integer(513)).is_ok());
    }
}
