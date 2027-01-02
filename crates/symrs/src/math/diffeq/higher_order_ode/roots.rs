//! Characteristic roots and the corresponding real exponential basis.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::extension::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use symrs_algebra::{FactorizationOutcome, UniPolynomial, factor_univariate_polynomial};
use symrs_core::check_cancelled;

use super::{HigherOrderOdeError, elementary, polynomial_term, rational};
use crate::{Expr, Symbol};

/// A real characteristic root or the coordinates of the upper root of a conjugate pair.
pub(crate) enum CharacteristicRoot {
    Real(Expr),
    Pair { re: Expr, im: Expr },
}

/// Complete exact roots of a validated positive-order polynomial over Q.
pub(crate) fn characteristic_roots<'a>(
    coeffs: &[BigRational],
    occupied: impl IntoIterator<Item = &'a Symbol>,
) -> Result<Vec<(CharacteristicRoot, usize)>, HigherOrderOdeError> {
    check_cancelled()?;
    assert!(coeffs.len() >= 2 && !coeffs[coeffs.len() - 1].is_zero());
    let order = coeffs.len() - 1;
    // Indexed roots carry an ordinary polynomial expression; its symbol must not
    // be rewritten by substitutions for the caller’s parameters.
    let names: std::collections::BTreeSet<_> = occupied.into_iter().map(Symbol::name).collect();
    let mut name = String::from("__characteristic");
    while names.contains(name.as_str()) {
        name.push('_');
    }
    let dummy = Symbol::new(name);
    let operator = UniPolynomial::from_coefficients(coeffs.iter().cloned()).to_polynomial(&dummy);
    let factors = match factor_univariate_polynomial(&operator)? {
        FactorizationOutcome::Complete(factors) => factors,
        FactorizationOutcome::ResourceExhausted(_) => {
            return Err(HigherOrderOdeError::ResourceLimit(
                "characteristic factorization",
            ));
        }
        FactorizationOutcome::Zero | FactorizationOutcome::Unsupported(_) => {
            unreachable!("the validated characteristic polynomial is nonzero and univariate");
        }
    };
    let mut roots = Vec::new();
    for factor in factors.factors() {
        check_cancelled()?;
        let polynomial = UniPolynomial::from_polynomial(factor.polynomial(), &dummy, order)
            .expect("certified factor of a univariate polynomial");
        let multiplicity = usize::try_from(factor.multiplicity())
            .expect("a factor multiplicity is bounded by the validated degree");
        let degree = polynomial
            .degree()
            .expect("irreducible factors have positive degree");
        match degree {
            1 => roots.push((
                CharacteristicRoot::Real(rational(-polynomial.coefficient(0))),
                multiplicity,
            )),
            2 => {
                let center = -polynomial.coefficient(1) / BigRational::from_integer(2.into());
                let gap_squared = &center * &center - polynomial.coefficient(0);
                assert!(
                    !gap_squared.is_zero(),
                    "each certified irreducible factor is square-free"
                );
                let gap = square_root(gap_squared.abs());
                let center = rational(center);
                if gap_squared.is_positive() {
                    for sign in [-1, 1] {
                        let root = Expr::add([
                            center.clone(),
                            Expr::mul([Expr::integer(sign), gap.clone()]),
                        ]);
                        roots.push((CharacteristicRoot::Real(root), multiplicity));
                    }
                } else {
                    roots.push((
                        CharacteristicRoot::Pair {
                            re: center,
                            im: gap,
                        },
                        multiplicity,
                    ));
                }
            }
            4 if let Some(pairs) = biquadratic_pairs(&polynomial) => {
                roots.extend(pairs.into_iter().map(|root| (root, multiplicity)));
            }
            _ => roots.extend(
                indexed_roots(&polynomial, degree, &dummy)?
                    .into_iter()
                    .map(|root| (root, multiplicity)),
            ),
        }
    }
    Ok(roots)
}

pub(super) fn homogeneous_basis<'a>(
    coeffs: &[BigRational],
    occupied: impl IntoIterator<Item = &'a Symbol>,
    x: &Expr,
) -> Result<Vec<Expr>, HigherOrderOdeError> {
    let mut basis = Vec::with_capacity(coeffs.len() - 1);
    for (root, multiplicity) in super::characteristic_roots(coeffs, occupied)? {
        match root {
            super::CharacteristicRoot::Real(root) => {
                let exponential = elementary("exp", Expr::mul([root, x.clone()]), 1);
                for degree in 0..multiplicity {
                    check_cancelled()?;
                    basis.push(polynomial_term(exponential.clone(), x, degree));
                }
            }
            super::CharacteristicRoot::Pair { re, im } => {
                let exponential = elementary("exp", Expr::mul([re, x.clone()]), 1);
                let angle = Expr::mul([im, x.clone()]);
                let cosine = elementary("cos", angle.clone(), 1);
                let sine = elementary("sin", angle, 0);
                for degree in 0..multiplicity {
                    check_cancelled()?;
                    let envelope = polynomial_term(exponential.clone(), x, degree);
                    basis.push(Expr::mul([envelope.clone(), cosine.clone()]));
                    basis.push(Expr::mul([envelope, sine.clone()]));
                }
            }
        }
    }
    Ok(basis)
}

pub(in crate::math::diffeq) fn square_root(value: BigRational) -> Expr {
    Expr::pow_rational(rational(value), BigRational::new(1.into(), 2.into()))
        .expect("square root of a nonnegative rational is defined")
}

// For t^4 + p*t^2 + q with p^2 < 4q, t^2 has conjugate roots of
// real part -p/2 and modulus sqrt(q). Take their principal square roots.
fn biquadratic_pairs(polynomial: &UniPolynomial) -> Option<[CharacteristicRoot; 2]> {
    if !polynomial.coefficient(1).is_zero() || !polynomial.coefficient(3).is_zero() {
        return None;
    }
    let two = BigRational::from_integer(2.into());
    let center = -polynomial.coefficient(2) / &two;
    let modulus_squared = polynomial.coefficient(0);
    if modulus_squared <= &center * &center {
        return None;
    }
    let modulus = square_root(modulus_squared);
    let component = |center| {
        let squared = Expr::mul([
            rational(two.recip()),
            Expr::add([modulus.clone(), rational(center)]),
        ]);
        Expr::pow_rational(squared, two.recip()).expect("the squared component is positive")
    };
    let re = component(center.clone());
    let im = component(-center);
    Some([
        CharacteristicRoot::Pair {
            re: Expr::mul([Expr::integer(-1), re.clone()]),
            im: im.clone(),
        },
        CharacteristicRoot::Pair { re, im },
    ])
}

fn indexed_roots(
    polynomial: &UniPolynomial,
    degree: usize,
    dummy: &Symbol,
) -> Result<Vec<CharacteristicRoot>, ExtensionError> {
    let coefficients: Vec<_> = (0..=degree).map(|j| polynomial.coefficient(j)).collect();
    let polynomial = polynomial.to_polynomial(dummy).to_expr();
    let mut roots = Vec::new();
    let mut real_count = 0;
    // The certified index API exposes the real root count when the first
    // nonexistent index is reached. Nonreal indices alternate upper/lower.
    for index in 0..degree {
        check_cancelled()?;
        match AlgebraicRoot::new(coefficients.iter().cloned(), index) {
            Ok(root) => {
                let value = Expr::apply("Root", [polynomial.clone(), Expr::integer(root.index())]);
                roots.push(CharacteristicRoot::Real(value));
                real_count += 1;
            }
            Err(ExtensionError::RootIndexOutOfBounds { root_count, .. }) => {
                assert_eq!(root_count, real_count, "real root indices are contiguous");
                break;
            }
            Err(error) => return Err(error),
        }
    }
    assert_eq!(
        (degree - real_count) % 2,
        0,
        "nonreal roots form conjugate pairs"
    );
    for index in (0..degree - real_count).step_by(2) {
        check_cancelled()?;
        let root = ComplexAlgebraicRoot::new(coefficients.iter().cloned(), index)?;
        let value = Expr::apply(
            "ComplexRoot",
            [polynomial.clone(), Expr::integer(root.index())],
        );
        roots.push(CharacteristicRoot::Pair {
            re: Expr::apply("Re", [value.clone()]),
            im: Expr::apply("Im", [value]),
        });
    }
    Ok(roots)
}
