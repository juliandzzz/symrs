//! Local ODE first integrals and order reduction by Lie point symmetries.

use std::collections::{BTreeSet, HashMap};

use thiserror::Error;

use crate::math::{DifferentiationError, ReductionCheckError, differentiate};
use crate::{
    ElementarySimplifyError, Expr, ExprError, ExprView, PolynomialError, RationalFunction,
    RationalFunctionError, SparseMatrixError, Symbol, free_symbols, simplify_elementary,
    substitute,
};

mod determining;
mod first_order;
mod second_order;

pub use first_order::{
    LieFirstIntegral, LieQuadrature, first_integral_from_symmetry, solve_first_order_lie,
};
pub use second_order::{CanonicalCoordinates, LieReduction, reduce_second_order_lie};

/// A generator `xi ∂x + eta ∂y`. The infinitesimals may contain constant parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PointSymmetry {
    /// Coefficient of `∂x`.
    pub xi: Expr,
    /// Coefficient of `∂y`.
    pub eta: Expr,
}

/// Finite-dimensional spaces of candidate point generators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LieAnsatz {
    /// Polynomial infinitesimals of total degree at most `degree` (maximum 3).
    Polynomial { degree: u8 },
    /// Two polynomial numerators of total degree at most `degree` (maximum 3)
    /// over the same fixed, nonzero polynomial. Its zeros are excluded.
    /// The denominator is supplied, not inferred.
    Rational { degree: u8, denominator: Expr },
}

/// A Lie search, certification, or chart-construction failure.
#[derive(Debug, Error)]
pub enum LieOdeError {
    #[error("ODE symbols must be distinct and chart symbols must be fresh")]
    InvalidSymbols,
    #[error("Lie symmetry search exceeded its degree or expression-size limit")]
    ResourceLimit,
    #[error("the ansatz denominator must be a nonzero polynomial")]
    InvalidAnsatzDenominator,
    #[error("a point generator must not depend on the ODE slope symbol")]
    JetDependentInfinitesimal,
    #[error("no transverse point symmetry was found in the selected ansatz")]
    NoTransverseSymmetry,
    #[error("eta - xi * omega vanishes identically")]
    TangentSymmetry,
    #[error("canonical coordinates and their inverse are needed for a nontranslation generator")]
    CoordinatesRequired,
    #[error("could not certify {0}")]
    VerificationFailed(&'static str),
    #[error(transparent)]
    PrimitiveVerification(#[from] ReductionCheckError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
}

/// Computes a basis for point symmetries of `y′ = omega(x,y)` in `ansatz`.
///
/// The RHS must be a rational function. Other symbols are generic constant
/// parameters. Specializing them may enlarge the kernel or invalidate a basis
/// element at one of its poles. An empty basis does not rule out symmetries
/// outside the chosen ansatz.
/// Search accepts at most two parameters and bounds the input DAG and the
/// syntactic numerator and denominator degrees before polynomial expansion.
///
/// # Errors
/// Returns an error for invalid symbols, unsupported algebra, exhausted work
/// limits, or a failed determining-equation certificate.
pub fn first_order_point_symmetries(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    validate_symbols(&[x, y])?;
    determining::search(omega, x, y, None, ansatz)
}

/// Computes a basis for point symmetries of `y″ = rhs(x,y,p)`, `p = y′`.
///
/// The same rational and generic-parameter contract as in
/// [`first_order_point_symmetries`] applies. Both infinitesimals depend on
/// `x,y` and parameters only, not on `p`.
///
/// # Errors
/// Returns an error for invalid symbols, unsupported algebra, exhausted work
/// limits, or a failed second-prolongation certificate.
pub fn second_order_point_symmetries(
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: &Symbol,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    validate_symbols(&[x, y, p])?;
    determining::search(rhs, x, y, Some(p), ansatz)
}

fn validate_symbols(symbols: &[&Symbol]) -> Result<(), LieOdeError> {
    if symbols.iter().copied().collect::<BTreeSet<_>>().len() != symbols.len() {
        return Err(LieOdeError::InvalidSymbols);
    }
    Ok(())
}

fn certify_equal(left: Expr, right: Expr, identity: &'static str) -> Result<Expr, LieOdeError> {
    let residual = normal_value(difference(left, right))?;
    if !residual.is_zero() {
        return Err(LieOdeError::VerificationFailed(identity));
    }
    Ok(residual)
}

fn normal_value(value: Expr) -> Result<Expr, LieOdeError> {
    match RationalFunction::simplify_expr_preserving_domain(&value) {
        Ok(expr) => Ok(expr),
        Err(RationalFunctionError::UnsupportedExpression(_)) => {
            normalize_with_atoms(simplify_elementary(&value)?)
        }
        Err(error) => Err(error.into()),
    }
}

// Treat equal non-rational subexpressions as equal formal atoms; exact
// rational cancellation then needs no assumptions about relationships
// between distinct transcendental functions or radicals.
fn normalize_with_atoms(value: Expr) -> Result<Expr, LieOdeError> {
    let unguarded = value.without_conditions();
    let mut used = free_symbols(&value);
    let mut opaque = BTreeSet::new();
    unguarded.visit_unique(|node| {
        if matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) {
            opaque.insert(node.clone());
        }
    });
    let forward: HashMap<_, _> = opaque
        .into_iter()
        .map(|node| (node, sym(&fresh_symbol(&mut used, "atom"))))
        .collect();
    let inverse = forward
        .iter()
        .map(|(value, atom)| (atom.clone(), value.clone()))
        .collect();
    let skeleton = substitute(&unguarded, &forward)?;
    let normalized = RationalFunction::simplify_expr_preserving_domain(&skeleton)?;
    Ok(substitute(&normalized, &inverse)?
        .with_conditions(value.domain_conditions().iter().cloned()))
}

fn sym(symbol: &Symbol) -> Expr {
    Expr::symbol(symbol.name())
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, ExprError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn derivative<'a>(
    value: &Expr,
    directions: impl IntoIterator<Item = (Expr, &'a Symbol)>,
) -> Result<Expr, DifferentiationError> {
    let terms = directions
        .into_iter()
        .map(|(coefficient, variable)| {
            differentiate(value, variable).map(|partial| Expr::mul([coefficient, partial]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

fn replace<const N: usize>(
    value: &Expr,
    variables: [&Symbol; N],
    expressions: [&Expr; N],
) -> Result<Expr, ExprError> {
    let replacements = variables
        .into_iter()
        .zip(expressions)
        .map(|(variable, expression)| (sym(variable), expression.clone()))
        .collect();
    substitute(value, &replacements)
}

fn fresh_symbol(used: &mut BTreeSet<Symbol>, stem: &str) -> Symbol {
    for index in 0.. {
        let symbol = Symbol::new(format!("__lie_{stem}{index}"));
        if used.insert(symbol.clone()) {
            return symbol;
        }
    }
    unreachable!("an expression contains finitely many symbols")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn riccati_translation_yields_an_explicit_first_integral() {
        let [x, y] = variables();
        let z = difference(sym(&y), sym(&x));
        let omega = Expr::add([Expr::integer(1), Expr::pow(z.clone(), 2).unwrap()]);
        let result =
            solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 }).unwrap();
        let primitive = result.primitive().unwrap();
        assert_zero(difference(
            primitive.clone(),
            Expr::add([Expr::pow(z, -1).unwrap(), sym(&x)]),
        ));
        assert_first_integral(&omega, &result);
    }

    #[test]
    fn nonseparable_nonhomogeneous_equation_has_an_exact_first_integral() {
        let [x, y] = variables();
        let z = difference(sym(&y), sym(&x));
        let omega = Expr::add([
            Expr::integer(1),
            quotient(
                z.clone(),
                Expr::add([Expr::integer(1), Expr::pow(z, 2).unwrap()]),
            )
            .unwrap(),
        ]);
        let result =
            solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 }).unwrap();
        assert!(result.primitive().is_ok(), "{:?}", result.primitive());
        assert_first_integral(&omega, &result);
    }

    #[test]
    fn homogeneous_equation_is_certified_after_bounded_nullspace_search() {
        let [x, y] = variables();
        let omega = Expr::add([Expr::integer(1), quotient(sym(&y), sym(&x)).unwrap()]);
        let basis =
            first_order_point_symmetries(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 1 })
                .unwrap();
        assert_eq!(basis.len(), 2);
        assert!(basis.contains(&PointSymmetry {
            xi: sym(&x),
            eta: sym(&y)
        }));
        assert!(basis.contains(&PointSymmetry {
            xi: Expr::integer(0),
            eta: sym(&x)
        }));
        let result =
            solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 1 }).unwrap();
        assert!(result.primitive().is_ok());
        assert_first_integral(&omega, &result);
    }

    #[test]
    fn fixed_rational_denominator_recovers_a_symmetry_missing_from_constant_ansatz() {
        let [x, y] = variables();
        let omega = quotient(Expr::mul([Expr::integer(-1), sym(&x)]), sym(&y)).unwrap();
        assert!(
            first_order_point_symmetries(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 })
                .unwrap()
                .is_empty()
        );
        let ansatz = LieAnsatz::Rational {
            degree: 0,
            denominator: sym(&y),
        };
        let basis = first_order_point_symmetries(&omega, &x, &y, &ansatz).unwrap();
        assert_eq!(basis.len(), 1);
        assert_zero(basis[0].xi.clone());
        assert_zero(difference(
            basis[0].eta.clone(),
            Expr::pow(sym(&y), -1).unwrap(),
        ));
        let result = solve_first_order_lie(&omega, &x, &y, &ansatz).unwrap();
        let primitive = result.primitive().unwrap();
        assert!(
            primitive
                .domain_conditions()
                .contains(&crate::DomainCondition::NonZero(sym(&y)))
        );
        assert_first_integral(&omega, &result);
    }

    #[test]
    fn native_miss_retains_an_exact_closed_quadrature() {
        let [x, y] = variables();
        let z = difference(sym(&y), sym(&x));
        let omega = Expr::add([Expr::integer(2), Expr::pow(z.clone(), 5).unwrap(), z]);
        let symmetry = PointSymmetry {
            xi: Expr::integer(1),
            eta: Expr::integer(1),
        };
        let result = first_integral_from_symmetry(&omega, &x, &y, &symmetry).unwrap();
        assert!(result.primitive().is_err());
        assert_first_integral(&omega, &result);
    }

    #[test]
    fn tangent_generator_does_not_define_an_integrating_factor() {
        let [x, y] = variables();
        let generator = PointSymmetry {
            xi: Expr::integer(1),
            eta: sym(&y),
        };
        assert!(matches!(
            first_integral_from_symmetry(&sym(&y), &x, &y, &generator),
            Err(LieOdeError::TangentSymmetry)
        ));
    }

    #[test]
    fn searched_second_order_vertical_translation_gives_riccati_reduction() {
        let [x, y] = variables();
        let p = Symbol::new("p");
        let rhs = Expr::add([sym(&x), Expr::pow(sym(&p), 2).unwrap()]);
        let basis =
            second_order_point_symmetries(&rhs, &x, &y, &p, &LieAnsatz::Polynomial { degree: 0 })
                .unwrap();
        assert_eq!(
            basis,
            [PointSymmetry {
                xi: Expr::integer(0),
                eta: Expr::integer(1)
            }]
        );
        let result = reduce_second_order_lie(&rhs, &x, &y, &p, &basis[0], None).unwrap();
        let [r, _] = result.coordinates().variables();
        let expected = Expr::add([sym(r), Expr::pow(sym(result.velocity()), 2).unwrap()]);
        assert_zero(difference(result.right_hand_side().clone(), expected));
    }

    #[test]
    fn nontranslation_chart_has_zero_pullback_residual() {
        let [x, y] = variables();
        let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
        let x_sq = Expr::pow(sym(&x), 2).unwrap();
        let rhs = Expr::mul([
            Expr::integer(-1),
            Expr::add([
                quotient(Expr::mul([Expr::integer(2), sym(&p)]), sym(&x)).unwrap(),
                Expr::mul([x_sq.clone(), Expr::pow(sym(&p), 3).unwrap(), sym(&y)]),
            ]),
        ]);
        let generator = PointSymmetry {
            xi: x_sq.clone(),
            eta: Expr::integer(0),
        };
        let minus_inverse = |variable: &Symbol| quotient(Expr::integer(-1), sym(variable)).unwrap();
        let chart = CanonicalCoordinates::new(
            [r.clone(), s.clone()],
            [sym(&y), minus_inverse(&x)],
            [minus_inverse(&s), sym(&r)],
        );
        let result = reduce_second_order_lie(&rhs, &x, &y, &p, &generator, Some(&chart)).unwrap();
        assert_zero(difference(result.right_hand_side().clone(), sym(&r)));
        let velocity = Expr::pow(Expr::mul([x_sq, sym(&p)]), -1).unwrap();
        let original_jet = replace(
            result.right_hand_side(),
            [&r, result.velocity()],
            [&sym(&y), &velocity],
        )
        .unwrap();
        let derivative = derivative(
            &velocity,
            [(Expr::integer(1), &x), (sym(&p), &y), (rhs, &p)],
        )
        .unwrap();
        assert_zero(difference(derivative, Expr::mul([sym(&p), original_jet])));
        assert!(!result.domain_conditions().is_empty());
    }

    #[test]
    fn denominator_clearing_also_applies_to_second_prolongation() {
        let [x, y] = variables();
        let p = Symbol::new("p");
        let rhs = quotient(
            Expr::mul([
                Expr::integer(-1),
                Expr::add([Expr::pow(sym(&p), 2).unwrap(), sym(&x)]),
            ]),
            sym(&y),
        )
        .unwrap();
        let basis = second_order_point_symmetries(
            &rhs,
            &x,
            &y,
            &p,
            &LieAnsatz::Rational {
                degree: 0,
                denominator: sym(&y),
            },
        )
        .unwrap();
        assert_eq!(basis.len(), 1);
        assert_zero(basis[0].xi.clone());
        assert_zero(difference(
            basis[0].eta.clone(),
            Expr::pow(sym(&y), -1).unwrap(),
        ));
    }

    #[test]
    fn exponential_inverse_eliminates_s_and_preserves_chart_guards() {
        let [x, y] = variables();
        let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
        let rhs = difference(
            quotient(sym(&y), Expr::pow(sym(&x), 2).unwrap()).unwrap(),
            quotient(sym(&p), sym(&x)).unwrap(),
        );
        let generator = PointSymmetry {
            xi: sym(&x),
            eta: Expr::integer(0),
        };
        let exp_s = Expr::apply("exp", [sym(&s)]);
        let chart = CanonicalCoordinates::new(
            [r.clone(), s],
            [sym(&y), Expr::apply("log", [sym(&x)])],
            [exp_s.clone(), sym(&r)],
        );
        let result = reduce_second_order_lie(&rhs, &x, &y, &p, &generator, Some(&chart)).unwrap();
        let expected = Expr::mul([
            Expr::integer(-1),
            sym(&r),
            Expr::pow(sym(result.velocity()), 3).unwrap(),
        ]);
        assert_zero(difference(result.right_hand_side().clone(), expected));
        assert!(
            result
                .domain_conditions()
                .contains(&crate::DomainCondition::predicate(
                    crate::REAL_POSITIVE_DOMAIN_PREDICATE,
                    [exp_s]
                ))
        );
    }

    #[test]
    fn unverified_supplied_inverse_is_rejected() {
        let [x, y] = variables();
        let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
        let generator = PointSymmetry {
            xi: Expr::integer(0),
            eta: Expr::integer(1),
        };
        let chart = CanonicalCoordinates::new(
            [r.clone(), s.clone()],
            [sym(&x), sym(&y)],
            [sym(&s), sym(&r)],
        );
        assert!(matches!(
            reduce_second_order_lie(&sym(&p), &x, &y, &p, &generator, Some(&chart)),
            Err(LieOdeError::VerificationFailed("inverse point chart"))
        ));
    }

    fn variables() -> [Symbol; 2] {
        ["x", "y"].map(Symbol::new)
    }

    fn assert_first_integral(omega: &Expr, solution: &LieFirstIntegral) {
        let [x, y] = solution.quadrature().variables();
        let [a, b] = solution.quadrature().coefficients();
        assert_zero(difference(
            differentiate(a, y).unwrap(),
            differentiate(b, x).unwrap(),
        ));
        assert_zero(Expr::add([
            a.clone(),
            Expr::mul([omega.clone(), b.clone()]),
        ]));
        if let Ok(primitive) = solution.primitive() {
            let dx = differentiate(primitive, x).unwrap();
            let dy = differentiate(primitive, y).unwrap();
            assert_zero(Expr::add([dx, Expr::mul([omega.clone(), dy])]));
        }
    }

    fn assert_zero(residual: Expr) {
        assert!(
            RationalFunction::from_expr_algebraic(&residual)
                .unwrap()
                .is_zero(),
            "{residual}"
        );
    }
}
