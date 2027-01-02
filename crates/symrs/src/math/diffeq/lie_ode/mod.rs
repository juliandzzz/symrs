//! Local ODE first integrals and order reduction by Lie point symmetries.

use std::collections::BTreeSet;

use thiserror::Error;

use crate::math::simplify::field_bridge::{BridgeError, OpaquePolicy, normalize_opaque};
use crate::math::{
    DifferentiationError, ElementarySimplifyError, RationalFunctionError, SparseMatrixError,
    differentiate,
};
use crate::{
    Expr, ExprError, PolynomialError, RationalFunction, Symbol, free_symbols, simplify_elementary,
    substitute,
};

#[cfg(test)]
mod corpus;
mod determining;
mod first_order;
mod prelle_singer;
mod second_order;

pub use first_order::{
    LieFirstIntegral, LieQuadrature, first_integral_from_symmetry, solve_first_order_lie,
};
pub use prelle_singer::{
    DarbouxPolynomial, DarbouxSearch, PrelleSingerLimits, darboux_polynomials, prelle_singer,
    solve_first_order_auto,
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
    /// Polynomial infinitesimals of total degree at most `degree`.
    Polynomial { degree: u8 },
    /// Two polynomial numerators of total degree at most `degree`
    /// over the same fixed, nonzero polynomial. Its zeros are excluded.
    /// The denominator is supplied, not inferred.
    Rational { degree: u8, denominator: Expr },
}

/// A Lie search, certification, or chart-construction failure.
#[derive(Debug, Error)]
pub enum LieOdeError {
    #[error("ODE symbols must be distinct and chart symbols must be fresh")]
    InvalidSymbols,
    #[error("ODE search exhausted representable storage or an algebraic backend limit")]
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
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
    #[error(transparent)]
    Factorization(
        #[from] symrs_algebra::multivariate_factorization::MultivariateFactorizationError,
    ),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::ExtensionError),
    #[error(transparent)]
    DenseMatrix(#[from] symrs_algebra::RationalFunctionMatrixError),
    #[error(transparent)]
    Determinant(#[from] symrs_algebra::linear::exact_field::FieldError<RationalFunctionError>),
    #[error(transparent)]
    CoefficientSystem(
        #[from] symrs_algebra::linear::exact_field::FieldError<std::convert::Infallible>,
    ),
    #[error("Prelle–Singer search requires coefficients in Q(x,y)")]
    NonRationalCoefficients,
}

/// Computes a basis for point symmetries of `y′ = omega(x,y)` in `ansatz`.
///
/// The RHS must be a rational function. Other symbols are generic constant
/// parameters. Specializing them may enlarge the kernel or invalidate a basis
/// element at one of its poles. An empty basis does not rule out symmetries
/// outside the chosen ansatz.
/// The requested ansatz is searched without further degree or parameter caps.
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
        Err(RationalFunctionError::UnsupportedExpression(_)) => normalize_opaque(
            &simplify_elementary(&value)?,
            OpaquePolicy::Independent,
            None,
        )
        .map_err(|error| match error {
            BridgeError::Cancelled(e) => e.into(),
            BridgeError::Expression(e) => e.into(),
            BridgeError::Rational(e) => e.into(),
            BridgeError::Limit { .. } => LieOdeError::ResourceLimit,
            BridgeError::OpaqueAtom(_) => unreachable!("all opaque coefficients are allowed"),
        }),
        Err(error) => Err(error.into()),
    }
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
                    crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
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

    #[test]
    fn prelle_singer_recovers_rational_pencil_and_logarithmic_relations() {
        let [x, y] = variables();
        for power in [1, 2, 7] {
            let omega = quotient(Expr::integer(power) * sym(&y), sym(&x)).unwrap();
            let result = prelle_singer(
                &omega,
                &x,
                &y,
                PrelleSingerLimits::unbounded().with_max_degree(1),
            )
            .unwrap()
            .unwrap();
            assert!(result.primitive().is_ok());
            assert_first_integral(&omega, &result);
        }
    }

    #[test]
    fn prelle_singer_finds_an_inverse_factor_without_a_cofactor_dependency() {
        let [x, y] = variables();
        let omega = quotient(sym(&y) * (Expr::integer(1) + sym(&x)), sym(&x)).unwrap();
        let limits = PrelleSingerLimits::default().with_max_degree(1);
        let result = prelle_singer(&omega, &x, &y, limits).unwrap().unwrap();
        assert!(result.primitive().is_ok(), "{:?}", result.primitive());
        assert_first_integral(&omega, &result);
        assert_zero(result.quadrature().coefficients()[1] * sym(&y) - Expr::integer(1));
    }

    #[test]
    fn quadratic_invariant_curve_requires_a_second_degree_step() {
        let [x, y] = variables();
        let f = sym(&y) - Expr::pow(sym(&x), 2).unwrap();
        let omega = Expr::integer(2) * sym(&x) + &f;
        let limits = PrelleSingerLimits::default();
        assert!(
            prelle_singer(&omega, &x, &y, limits.with_max_degree(1))
                .unwrap()
                .is_none()
        );
        let result = solve_first_order_auto(&omega, &x, &y, limits.with_max_degree(2))
            .unwrap()
            .unwrap();
        assert_first_integral(&omega, &result);
        let curves = darboux_polynomials(&omega, &x, &y, 2, None).unwrap();
        let DarbouxSearch::Finite(curves) = curves else {
            panic!("expected a finite invariant set");
        };
        assert_eq!(curves.len(), 1);
        assert_zero(curves[0].cofactor.clone() - Expr::integer(1));
        assert_zero(curves[0].polynomial.clone() + f);
    }

    #[test]
    fn algebraic_darboux_curve_cofactors_split_a_rational_norm() {
        use num_rational::BigRational;
        use symrs_algebra::AlgebraicExtension;
        let [x, y] = variables();
        let a = Expr::symbol("a");
        let k = AlgebraicExtension::new(
            [-2, 0, 1].map(|i| BigRational::from_integer(i.into())),
            a.clone(),
        )
        .unwrap();
        let omega = Expr::pow(sym(&y), 2).unwrap() - Expr::integer(2);
        let DarbouxSearch::Finite(curves) =
            darboux_polynomials(&omega, &x, &y, 1, Some(&k)).unwrap()
        else {
            panic!("expected conjugate factors");
        };
        assert_eq!(curves.len(), 2);
        for sign in [-1, 1] {
            let expected = DarbouxPolynomial {
                polynomial: sym(&y) + Expr::integer(sign) * &a,
                cofactor: sym(&y) - Expr::integer(sign) * &a,
            };
            assert!(curves.contains(&expected), "{curves:?}");
        }
    }

    #[test]
    fn prelle_singer_respects_zero_budget_and_nonexistence_is_not_inferred() {
        let [x, y] = variables();
        let omega = sym(&x) + Expr::pow(sym(&y), 2).unwrap();
        for degree in [0, 1] {
            assert!(
                prelle_singer(
                    &omega,
                    &x,
                    &y,
                    PrelleSingerLimits::default().with_max_degree(degree)
                )
                .unwrap()
                .is_none()
            );
        }
        assert!(matches!(
            prelle_singer(&sym(&x), &x, &x, PrelleSingerLimits::default()),
            Err(LieOdeError::InvalidSymbols)
        ));
        assert!(matches!(
            prelle_singer(&Expr::symbol("z"), &x, &y, PrelleSingerLimits::default()),
            Err(LieOdeError::NonRationalCoefficients)
        ));
    }

    #[test]
    fn higher_degree_lie_space_accepts_large_rhs_and_multiple_parameters() {
        let [x, y] = variables();
        let omega = Expr::pow(sym(&x), 15).unwrap() + Expr::add(["a", "b", "c"].map(Expr::symbol));
        let basis =
            first_order_point_symmetries(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 4 })
                .unwrap();
        assert!(basis.contains(&PointSymmetry {
            xi: Expr::integer(0),
            eta: Expr::integer(1)
        }));
    }

    #[test]
    fn cancelled_and_unrepresentable_extactic_search_fail_cleanly() {
        use symrs_core::{CancellationToken, with_cancellation};
        let [x, y] = variables();
        let omega = sym(&x) + Expr::pow(sym(&y), 2).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        let interrupted = with_cancellation(&token, || {
            prelle_singer(&omega, &x, &y, PrelleSingerLimits::unbounded())
        });
        assert!(matches!(interrupted, Err(LieOdeError::Cancelled(_))));
        assert!(matches!(
            darboux_polynomials(&omega, &x, &y, usize::MAX, None),
            Err(LieOdeError::ResourceLimit)
        ));
    }

    #[test]
    fn fractional_integrating_factor_preserves_its_real_chart() {
        let [x, y] = variables();
        let omega = quotient(
            sym(&y) + Expr::integer(4) * Expr::pow(sym(&y), 3).unwrap(),
            Expr::integer(4) * sym(&x),
        )
        .unwrap();
        let solution = prelle_singer(
            &omega,
            &x,
            &y,
            PrelleSingerLimits::default().with_max_degree(1),
        )
        .unwrap()
        .unwrap();
        let [a, b] = solution.quadrature().coefficients();
        assert!(!b.domain_conditions().is_empty());
        // b = sqrt(x) / y³ on this chart; remove the radical before replay.
        let check = |value: Expr| {
            let residual = crate::math::simplify::together_expr(
                &value,
                crate::math::simplify::BridgeOptions {
                    quadratic_radicals: true,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(residual.is_zero(), "{residual}");
        };
        check(Expr::pow(b.clone(), 2).unwrap() * Expr::pow(sym(&y), 6).unwrap() - sym(&x));
        check(a + &omega * b);
        check(differentiate(a, &y).unwrap() - differentiate(b, &x).unwrap());
    }

    #[test]
    fn inverse_factor_recovers_nonlinear_invariant_curves() {
        let [x, y] = variables();
        for degree in [2, 3] {
            let f = sym(&y) - Expr::pow(sym(&x), degree).unwrap();
            let omega = Expr::integer(degree) * Expr::pow(sym(&x), degree - 1).unwrap() + &f;
            let solution = prelle_singer(
                &omega,
                &x,
                &y,
                PrelleSingerLimits::default().with_max_degree(degree),
            )
            .unwrap()
            .unwrap();
            assert_first_integral(&omega, &solution);
            let b = solution.quadrature().coefficients()[1];
            assert_zero(Expr::pow(b * f, 2).unwrap() - Expr::integer(1));
        }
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
