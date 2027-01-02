//! Exact complex-domain roots of polynomials over the rationals.

use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError,
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResourceLimit,
    UniPolynomial, factor_univariate_polynomial,
};
use thiserror::Error;

use crate::math::radical_roots;
use crate::{Expr, Polynomial, Symbol};

use crate::math::solving::real_algebraic::{RealAlgebraicError, real_roots};

/// The input is not a nonzero rational polynomial in the selected variable,
/// or a bounded exact factorization or isolation failed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicRootsError {
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("the zero polynomial has infinitely many roots")]
    ZeroPolynomial,
    #[error("expected a rational univariate polynomial in the selected variable")]
    NotUnivariate,
    #[error("factorization exceeded the {0:?} bound")]
    FactorizationLimit(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    RealIsolation(#[from] RealAlgebraicError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
}

/// Returns all distinct roots over C. Each element carries its irreducible
/// modulus for exact arithmetic, and uses radicals for its expression when available.
pub fn algebraic_roots(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<Vec<AlgExtElem>, AlgebraicRootsError> {
    roots_with_presentation(polynomial, variable, Presentation::Radicals)
}

#[derive(Clone, Copy)]
pub(in crate::math::solving) enum Presentation {
    Radicals,
    // A radical formula can be only a display label. Indexed roots always
    // carry certified embeddings for subsequent compositum comparisons.
    Indexed,
}

pub(super) fn roots_with_presentation(
    polynomial: &Polynomial,
    variable: &Symbol,
    presentation: Presentation,
) -> Result<Vec<AlgExtElem>, AlgebraicRootsError> {
    crate::check_cancelled()?;
    if polynomial.variables().iter().any(|name| name != variable) {
        return Err(AlgebraicRootsError::NotUnivariate);
    }
    let factorization = match factor_univariate_polynomial(polynomial)? {
        FactorizationOutcome::Complete(result) => result,
        FactorizationOutcome::Zero => return Err(AlgebraicRootsError::ZeroPolynomial),
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(AlgebraicRootsError::FactorizationLimit(limit));
        }
        FactorizationOutcome::Unsupported(_) => unreachable!("input is univariate"),
    };
    let mut roots = Vec::new();
    for factor in factorization.factors() {
        crate::check_cancelled()?;
        roots.extend(roots_of_factor(
            factor.polynomial(),
            variable,
            presentation,
        )?);
    }
    Ok(roots)
}

fn roots_of_factor(
    factor: &Polynomial,
    variable: &Symbol,
    presentation: Presentation,
) -> Result<Vec<AlgExtElem>, AlgebraicRootsError> {
    let dense =
        UniPolynomial::from_polynomial(factor, variable, FactorizationLimits::default().max_degree)
            .expect("a bounded factor has the input variable and does not increase degree");
    let coefficients = dense.coefficients();
    let degree = coefficients.len() - 1;
    if degree <= 4 && matches!(presentation, Presentation::Radicals) {
        let expressions: Vec<_> = coefficients
            .iter()
            .cloned()
            .map(Expr::from_normalized_rational)
            .collect();
        if let Some(radicals) = radical_roots(&expressions)
            && radicals
                .iter()
                .all(|(root, _)| root.domain_conditions().is_empty())
        {
            return radicals
                .into_iter()
                .map(|(root, multiplicity)| {
                    assert_eq!(multiplicity, 1, "irreducible factors over Q are separable");
                    Ok(AlgebraicExtension::new(coefficients.iter().cloned(), root)?.generator())
                })
                .collect();
        }
    }
    let real_count = real_roots(factor)?.len();
    let mut roots = Vec::with_capacity(degree);
    for index in 0..real_count {
        crate::check_cancelled()?;
        let root = AlgebraicRoot::new(coefficients.iter().cloned(), index)?;
        roots.push(AlgebraicExtension::from_root(&root).generator());
    }
    for index in 0..degree - real_count {
        crate::check_cancelled()?;
        let root = ComplexAlgebraicRoot::new(coefficients.iter().cloned(), index)?;
        roots.push(AlgebraicExtension::from_complex_root(&root).generator());
    }
    Ok(roots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irreducible_quintic_has_one_real_and_four_nonreal_certified_roots() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let p = Polynomial::from_expr(&Expr::add([
            Expr::pow(x.clone(), 5).unwrap(),
            Expr::mul([Expr::integer(-1), x]),
            Expr::integer(-1),
        ]))
        .unwrap();
        let roots = algebraic_roots(&p, &variable).unwrap();
        let labels: Vec<_> = roots.iter().map(AlgExtElem::to_expr).collect();
        assert_eq!(labels.len(), 5);
        assert_eq!(
            labels
                .iter()
                .filter(|label| matches!(label.view(), crate::ExprView::Function { function, .. } if function.name() == "Root"))
                .count(),
            1
        );
        assert_eq!(
            labels
                .iter()
                .filter(|label| matches!(label.view(), crate::ExprView::Function { function, .. } if function.name() == "ComplexRoot"))
                .count(),
            4
        );
        for (index, root) in roots.iter().enumerate() {
            assert!(!labels[..index].contains(&labels[index]));
            assert!(
                root.pow(5)
                    .unwrap()
                    .sub(root)
                    .unwrap()
                    .sub(&root.field().one())
                    .unwrap()
                    .is_zero()
            );
        }
    }

    #[test]
    fn reducible_quintic_returns_all_fifth_roots_of_unity() {
        let variable = Symbol::new("x");
        let p = Polynomial::from_expr(&Expr::add([
            Expr::pow(Expr::symbol("x"), 5).unwrap(),
            Expr::integer(-1),
        ]))
        .unwrap();
        let roots = algebraic_roots(&p, &variable).unwrap();
        let labels: Vec<_> = roots.iter().map(AlgExtElem::to_expr).collect();
        assert_eq!(labels.len(), 5);
        assert_eq!(
            labels
                .iter()
                .filter(|label| **label == Expr::integer(1))
                .count(),
            1
        );
        for (index, root) in roots.iter().enumerate() {
            assert!(!labels[..index].contains(&labels[index]));
            assert!(root.pow(5).unwrap().is_one());
        }
    }
}
