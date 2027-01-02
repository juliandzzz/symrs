//! Recover cofactors of conjugate factors over Q(α) in the power basis.

use num_traits::Zero;
use symrs_algebra::extension::factor_expr_over_extension_with_limits;
use symrs_algebra::{AlgebraicExtension, FactorizationLimits, Polynomial};
use symrs_core::check_cancelled;

use super::super::*;
use super::darboux::{DarbouxPolynomial, VectorField, relations, total_degree};
use crate::ExprView;

pub(super) fn split_over(
    field: &VectorField<'_>,
    norm: &Expr,
    degree: usize,
    extension: &AlgebraicExtension,
) -> Result<Vec<DarbouxPolynomial>, LieOdeError> {
    // A formal generator avoids accidental simplification of the caller’s
    // radical or RootOf label before reduction modulo the minimal polynomial.
    let alpha = ["_a", "_b", "_c"]
        .into_iter()
        .map(Symbol::new)
        .find(|s| s != field.x && s != field.y)
        .ok_or(LieOdeError::InvalidSymbols)?;
    let k = AlgebraicExtension::new(extension.minimal_polynomial(), sym(&alpha))?;
    let product = factor_expr_over_extension_with_limits(
        norm,
        std::slice::from_ref(&k),
        FactorizationLimits::unbounded(),
    )?;
    let factors = match product.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(&product),
    };
    let mut curves = Vec::new();
    for f in factors {
        check_cancelled()?;
        let d = total_degree(&Polynomial::from_expr(f)?, field.x, field.y);
        if d == 0 || d > degree {
            continue;
        }
        let cofactor = solve_cofactor(field, f, &alpha, &k)?;
        curves.push(DarbouxPolynomial {
            polynomial: replace(f, [&alpha], [extension.generator_expr()])?,
            cofactor: replace(&cofactor, [&alpha], [extension.generator_expr()])?,
        });
    }
    Ok(curves)
}

fn solve_cofactor(
    field: &VectorField<'_>,
    f: &Expr,
    alpha: &Symbol,
    k: &AlgebraicExtension,
) -> Result<Expr, LieOdeError> {
    let df = field.apply(f)?;
    let mut basis = Vec::new();
    let mut columns = Vec::new();
    for monomial in field.cofactor_basis()? {
        check_cancelled()?;
        for i in 0..k.degree() {
            let term =
                Expr::mul([monomial.clone(), Expr::pow(sym(alpha), i)?]).without_conditions();
            columns.push(reduce(&(f * &term), alpha, k)?);
            basis.push(term);
        }
    }
    columns.push(reduce(&df, alpha, k)?);
    for relation in relations(&columns)? {
        let scale = &relation[basis.len()];
        if scale.is_zero() {
            continue;
        }
        let cofactor = Expr::add(
            basis
                .iter()
                .zip(&relation)
                .map(|(b, c)| b * Expr::from_normalized_rational(-c / scale)),
        );
        if reduce(&difference(df.clone(), f * &cofactor), alpha, k)?.is_zero() {
            return Ok(cofactor);
        }
    }
    Err(LieOdeError::VerificationFailed(
        "algebraic Darboux cofactor",
    ))
}

fn reduce(expr: &Expr, alpha: &Symbol, k: &AlgebraicExtension) -> Result<Polynomial, LieOdeError> {
    let polynomial = Polynomial::from_expr(expr)?;
    let Some(index) = polynomial.variables().iter().position(|v| v == alpha) else {
        return Ok(polynomial);
    };
    let mut terms = Vec::new();
    for (powers, c) in polynomial.terms() {
        check_cancelled()?;
        let coefficient = k
            .generator()
            .pow(i64::from(powers[index]))?
            .mul(&k.from_rational(c.clone()))?;
        let mut factors = vec![coefficient.to_expr()];
        for (s, &e) in polynomial.variables().iter().zip(powers) {
            if s != alpha && e != 0 {
                factors.push(Expr::pow(sym(s), e)?);
            }
        }
        terms.push(Expr::mul(factors));
    }
    Ok(Polynomial::from_expr(&Expr::add(terms))?)
}
