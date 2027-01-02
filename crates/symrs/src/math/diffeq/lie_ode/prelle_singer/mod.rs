//! Exact local Prelle–Singer search over the reduced polynomial vector field.

use num_traits::Zero;
use symrs_algebra::{AlgebraicExtension, Polynomial};
use symrs_core::check_cancelled;

use super::*;
use darboux::{VectorField, relations};

mod darboux;
mod extension;

pub use darboux::{DarbouxPolynomial, DarbouxSearch};

/// Optional stopping degree for the semidecision procedure.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrelleSingerLimits {
    max_degree: Option<usize>,
}

impl PrelleSingerLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self { max_degree: None }
    }

    #[must_use]
    pub const fn with_max_degree(mut self, degree: usize) -> Self {
        self.max_degree = Some(degree);
        self
    }
}

/// Try transverse affine Lie point symmetries first, then Darboux search.
/// As in [`prelle_singer`], a certified quadrature need not have an explicit
/// native primitive and the default search is open-ended on negative inputs.
///
/// # Errors
/// Reports invalid symbols, unsupported algebra, failed identities and cancellation.
pub fn solve_first_order_auto(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    limits: PrelleSingerLimits,
) -> Result<Option<LieFirstIntegral>, LieOdeError> {
    match solve_first_order_lie(omega, x, y, &LieAnsatz::Polynomial { degree: 1 }) {
        Ok(solution) => Ok(Some(solution)),
        Err(LieOdeError::NoTransverseSymmetry) => prelle_singer(omega, x, y, limits),
        Err(error) => Err(error),
    }
}

/// Search for a local first integral of `y′ = omega ∈ Q(x,y)`.
///
/// Solve `Σ nᵢ Kᵢ = -div D` for rational powers of irreducible Darboux
/// polynomials. Rational norms suffice: averaging any algebraic solution over
/// conjugates gives equal exponents on each orbit, preserving this identity.
/// A homogeneous cofactor relation instead yields a logarithmic first integral.
/// Singular solution curves on zeros or poles of the factor are not included.
///
/// Unbounded search is a semidecision procedure. Set an explicit degree or a
/// cancellation deadline for a finite probe; `None` is not a nonexistence proof.
/// A closed one-form remains usable if native integration cannot express it.
///
/// # Errors
/// Reports invalid input, cancellation, arithmetic and failed residual checks.
pub fn prelle_singer(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    limits: PrelleSingerLimits,
) -> Result<Option<LieFirstIntegral>, LieOdeError> {
    let field = VectorField::new(omega, x, y)?;
    let divergence = field.divergence()?;
    if divergence.is_zero() {
        return field.integrate(Expr::integer(1)).map(Some);
    }
    let mut degree = 1usize;
    while limits.max_degree.is_none_or(|bound| degree <= bound) {
        check_cancelled()?;
        if degree > 1
            && let Some(factor) = field.inverse_factor(degree, &divergence)?
        {
            return field.integrate(factor).map(Some);
        }
        match field.search(degree, false)? {
            DarbouxSearch::RationalFirstIntegral(h) => {
                return first_order::from_known_integral(omega, x, y, h).map(Some);
            }
            DarbouxSearch::Finite(curves) => {
                if let Some(result) = cofactor_solution(omega, &field, &curves, &divergence)? {
                    return Ok(Some(result));
                }
            }
        }
        degree = degree.checked_add(1).ok_or(LieOdeError::ResourceLimit)?;
    }
    Ok(None)
}

/// Find invariant curves through total degree `degree` of the reduced vector
/// field `D = N ∂x + M ∂y` of `omega = M/N ∈ Q(x,y)`. With `extension`,
/// split the rational norms and solve the cofactor equations over Q(α).
/// A rational first integral stands for the pencil of its level sets.
///
/// # Errors
/// Rejects invalid symbols, nonrational input, arithmetic or certification
/// failures and cancellation. The determinant has binomial(degree+2,2) rows.
pub fn darboux_polynomials(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    degree: usize,
    extension: Option<&AlgebraicExtension>,
) -> Result<DarbouxSearch, LieOdeError> {
    let field = VectorField::new(omega, x, y)?;
    if extension.is_some_and(|k| {
        k.generator_expr().contains_symbol(x) || k.generator_expr().contains_symbol(y)
    }) {
        return Err(LieOdeError::InvalidSymbols);
    }
    let candidates = field.search(degree, extension.is_some())?;
    if let (Some(k), DarbouxSearch::Finite(norms)) = (extension, &candidates) {
        let mut curves = Vec::new();
        for norm in norms {
            check_cancelled()?;
            curves.extend(extension::split_over(&field, &norm.polynomial, degree, k)?);
        }
        return Ok(DarbouxSearch::Finite(curves));
    }
    Ok(candidates)
}

fn cofactor_solution(
    omega: &Expr,
    field: &VectorField<'_>,
    curves: &[DarbouxPolynomial],
    divergence: &Polynomial,
) -> Result<Option<LieFirstIntegral>, LieOdeError> {
    let mut columns = curves
        .iter()
        .map(|curve| Polynomial::from_expr(&curve.cofactor))
        .collect::<Result<Vec<_>, _>>()?;
    columns.push(divergence.clone());
    let Some(relation) = relations(&columns)?.into_iter().next() else {
        return Ok(None);
    };
    let (x, y) = (field.x, field.y);
    let scale = &relation[curves.len()];
    if scale.is_zero() {
        let h = Expr::add(
            curves
                .iter()
                .zip(&relation)
                .filter(|(_, c)| !c.is_zero())
                .map(|(f, c)| {
                    Expr::from_normalized_rational(c.clone()) * Expr::log_abs(f.polynomial.clone())
                }),
        );
        return first_order::from_known_integral(omega, x, y, h).map(Some);
    }
    let mut factors = Vec::new();
    let mut residual = vec![divergence.to_expr()];
    for (f, c) in curves.iter().zip(&relation) {
        check_cancelled()?;
        if c.is_zero() {
            continue;
        }
        let exponent = c / scale;
        residual.push(&f.cofactor * Expr::from_normalized_rational(exponent.clone()));
        factors.push(Expr::pow_rational(f.polynomial.clone(), exponent)?);
    }
    // This logarithmic-derivative certificate also works for fractional
    // powers, without flattening nested radicals across branch cuts.
    certify_equal(
        Expr::add(residual),
        Expr::integer(0),
        "integrating factor divergence",
    )?;
    field.integrate(Expr::mul(factors)).map(Some)
}
