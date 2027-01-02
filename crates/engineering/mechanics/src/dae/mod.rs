//! Differential-algebraic equation (DAE) structural Pantelides index reduction and BLT tearing.

pub(crate) use symrs_sparse_ad::dae::affine;
pub use symrs_sparse_ad::dae::{
    BltBlock, BltDecomposition, DaeSystem, IncidenceGraph, IncidenceVertex, IndexOneDae, Matching,
    PantelidesError, PantelidesLimits, ReducedDae, StructuralError, StructuralLimits,
    pantelides_reduce,
};

#[cfg(test)]
mod caraxis;
#[cfg(test)]
mod chart_tests;

#[cfg(test)]
mod tests {
    use symrs::math::SymbolicMatrixLimits;
    use symrs::{Expr, Symbol};

    use super::*;

    #[test]
    fn matching_agrees_with_exhaustive_search_on_every_three_by_three_graph() {
        fn brute(mask: usize, row: usize, used: usize) -> usize {
            if row == 3 {
                return 0;
            }
            let mut best = brute(mask, row + 1, used);
            for variable in 0..3 {
                if mask & (1 << (3 * row + variable)) != 0 && used & (1 << variable) == 0 {
                    best = best.max(1 + brute(mask, row + 1, used | (1 << variable)));
                }
            }
            best
        }
        for mask in 0..(1 << 9) {
            let edges = (0..9)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i / 3, i % 3));
            let matched = IncidenceGraph::new(3, 3, edges, StructuralLimits::default())
                .unwrap()
                .maximum_matching();
            assert_eq!(matched.cardinality(), brute(mask, 0, 0), "mask {mask:09b}");
            for row in 0..3 {
                if let Some(column) = matched.variable_for(row) {
                    assert_eq!(matched.equation_for(column), Some(row));
                    assert_ne!(mask & (1 << (row * 3 + column)), 0);
                }
            }
        }
    }

    #[test]
    fn blt_orders_causal_blocks_and_tears_feedback() {
        let graph = IncidenceGraph::new(
            4,
            4,
            [
                (0, 0),
                (1, 0),
                (1, 1),
                (1, 2),
                (2, 1),
                (2, 2),
                (3, 2),
                (3, 3),
            ],
            StructuralLimits::default(),
        )
        .unwrap();
        let decomposition = graph.decompose();
        assert!(decomposition.underdetermined().is_empty());
        assert!(decomposition.overdetermined().is_empty());
        let blocks = decomposition.blocks();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0].evaluation_order(), &[(0, 0)]);
        assert_eq!(blocks[1].tear_residuals(), &[(1, 1)]);
        assert_eq!(blocks[1].evaluation_order(), &[(2, 2)]);
        assert_eq!(blocks[2].evaluation_order(), &[(3, 3)]);
    }

    #[test]
    fn dulmage_mendelsohn_distinguishes_all_three_components() {
        let graph = IncidenceGraph::new(
            4,
            4,
            [(0, 0), (0, 1), (1, 2), (2, 2), (3, 3)],
            StructuralLimits::default(),
        )
        .unwrap();
        let parts = graph.decompose();
        assert_eq!(
            parts.underdetermined(),
            &[
                IncidenceVertex::Equation(0),
                IncidenceVertex::Variable(0),
                IncidenceVertex::Variable(1)
            ]
        );
        assert_eq!(
            parts.overdetermined(),
            &[
                IncidenceVertex::Equation(1),
                IncidenceVertex::Equation(2),
                IncidenceVertex::Variable(2)
            ]
        );
        assert_eq!(parts.blocks()[0].evaluation_order(), &[(3, 3)]);
    }

    #[test]
    fn pendulum_two_prolongations_leave_an_index_one_system() {
        let system = pendulum();
        let reduced = pantelides_reduce(&system, PantelidesLimits::default()).unwrap();
        assert_eq!(reduced.structural_index(), 3);
        assert_eq!(reduced.reduced_index(), 1);
        assert!(reduced.consistency_residuals(0).unwrap().is_empty());
        assert!(reduced.consistency_residuals(1).unwrap().is_empty());
        let history = reduced.consistency_residuals(2).unwrap();
        assert_eq!(history.len(), 2);
        let twice_product = |x, y| Expr::mul([Expr::integer(2), e(x), e(y)]);
        assert_eq!(
            history[1],
            Expr::add([twice_product("x", "dx"), twice_product("y", "dy")])
        );
        assert_eq!(
            reduced.residuals()[2],
            Expr::add([
                twice_product("x", "ddx"),
                twice_product("y", "ddy"),
                twice_product("dx", "dx"),
                twice_product("dy", "dy"),
            ])
        );
        let jets: Vec<_> = reduced.highest_jets().map(Symbol::name).collect();
        assert_eq!(jets, ["ddx", "ddy", "lambda"]);
        assert_eq!(reduced.state_derivatives().count(), 4);
        let solved = reduced
            .solve_affine(SymbolicMatrixLimits::default())
            .unwrap();
        assert_eq!(solved.shape(), (3, 1));
        assert!(!solved.domain_conditions().is_empty());
    }

    #[test]
    fn prolongation_closes_over_displaced_kinematic_equations() {
        let minus = |a, b| Expr::add([e(a), Expr::mul([Expr::integer(-1), e(b)])]);
        let base = pendulum();
        let reduced_base = pantelides_reduce(&base, PantelidesLimits::default()).unwrap();
        let system = DaeSystem::new(
            vec![
                minus("dx", "u"),
                minus("dy", "v"),
                Expr::add([e("du"), Expr::mul([e("lambda"), e("x")])]),
                Expr::add([e("dv"), Expr::mul([e("lambda"), e("y")]), e("g")]),
                reduced_base.consistency_residuals(2).unwrap()[0].clone(),
            ],
            vec![
                chain(&["x", "dx", "ddx"]),
                chain(&["y", "dy", "ddy"]),
                chain(&["u", "du"]),
                chain(&["v", "dv"]),
                chain(&["lambda"]),
            ],
            Symbol::new("t"),
        )
        .unwrap();
        let reduced = pantelides_reduce(&system, PantelidesLimits::default()).unwrap();
        assert_eq!(reduced.structural_index(), 3);
        assert_eq!(reduced.reduced_index(), 1);
        assert_eq!(reduced.consistency_residuals(0).unwrap().len(), 1);
        assert_eq!(reduced.consistency_residuals(1).unwrap().len(), 1);
        assert_eq!(reduced.consistency_residuals(4).unwrap().len(), 2);
    }

    #[test]
    fn exhaustion_and_nonlinear_solve_are_typed() {
        let tight = PantelidesLimits::new(StructuralLimits::default(), 1, 1024);
        assert_eq!(
            pantelides_reduce(&pendulum(), tight).unwrap_err(),
            PantelidesError::StepLimit(1)
        );
        let ode = DaeSystem::new(
            vec![Expr::add([square("dx"), e("x")])],
            vec![chain(&["x", "dx"])],
            Symbol::new("t"),
        )
        .unwrap();
        let reduced = pantelides_reduce(&ode, PantelidesLimits::default()).unwrap();
        assert_eq!(reduced.structural_index(), 0);
        assert_eq!(
            reduced
                .solve_affine(SymbolicMatrixLimits::default())
                .unwrap_err(),
            PantelidesError::NonAffine(0)
        );
    }

    #[test]
    fn slider_crank_keeps_trigonometric_coefficients_in_an_explicit_index_one_system() {
        let t = Symbol::new("t");
        let sine = Expr::apply("sin", [e("angle")]);
        let cosine = Expr::apply("cos", [e("angle")]);
        let horizontal = Expr::add([e("x"), Expr::mul([Expr::integer(-1), e("r"), cosine])]);
        let phi = Expr::add([
            Expr::pow(horizontal, 2).unwrap(),
            Expr::pow(Expr::mul([e("r"), sine]), 2).unwrap(),
            Expr::mul([Expr::integer(-1), square("l")]),
        ]);
        let constrained = |inertia, acceleration, state| {
            Expr::add([
                Expr::mul([e(inertia), e(acceleration)]),
                Expr::mul([
                    e("lambda"),
                    symrs::differentiate(&phi, &Symbol::new(state)).unwrap(),
                ]),
            ])
        };
        let system = DaeSystem::new(
            vec![
                constrained("m", "ddx", "x"),
                constrained("I", "ddangle", "angle"),
                phi.clone(),
            ],
            vec![
                chain(&["x", "dx", "ddx"]),
                chain(&["angle", "dangle", "ddangle"]),
                chain(&["lambda"]),
            ],
            t,
        )
        .unwrap();
        let reduced = pantelides_reduce(&system, PantelidesLimits::default()).unwrap();
        assert_eq!(
            (reduced.structural_index(), reduced.reduced_index()),
            (3, 1)
        );
        assert_eq!(reduced.consistency_residuals(2).unwrap().len(), 2);
        assert_eq!(reduced.consistency_residuals(2).unwrap()[0], phi);
        let rates = reduced
            .solve_affine(SymbolicMatrixLimits::default())
            .unwrap();
        assert_eq!(rates.shape(), (3, 1));
        assert!(!rates.domain_conditions().is_empty());
        assert!((0..3).any(|i| {
            rates
                .entry(i, 0)
                .unwrap()
                .to_string()
                .contains("sin(angle)")
        }));
    }

    #[test]
    fn scalar_reduced_dae_returns_exact_regular_rates_only() {
        use symrs::math::RationalInequalityLimits;
        use symrs::{DomainCondition, PolynomialError, RealAlgebraic};

        let solve = |residual, limits| {
            let dae = DaeSystem::new(vec![residual], vec![chain(&["x", "dx"])], Symbol::new("t"))
                .unwrap();
            pantelides_reduce(&dae, PantelidesLimits::default())
                .unwrap()
                .solve_regular_scalar(limits)
        };
        let limits = RationalInequalityLimits::default();
        let residual = Expr::add([square("dx"), Expr::integer(-4)]);
        let exact = solve(residual.clone(), limits).unwrap();
        assert_eq!(exact.len(), 2);
        for (root, expected) in exact.iter().zip([-2, 2]) {
            assert!(
                root.equals(
                    &RealAlgebraic::from_rational(num_rational::BigRational::from_integer(
                        expected.into()
                    ))
                    .unwrap()
                )
                .unwrap()
            );
        }
        let singular_and_regular =
            Expr::mul([square("dx"), Expr::add([e("dx"), Expr::integer(-1)])]);
        let rates = solve(singular_and_regular, limits).unwrap();
        assert_eq!(rates.len(), 1);
        let one = RealAlgebraic::from_rational(num_rational::BigRational::from_integer(1.into()))
            .unwrap();
        assert!(rates[0].equals(&one).unwrap());
        assert!(
            solve(Expr::add([square("dx"), Expr::integer(4)]), limits)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            solve(Expr::add([square("dx"), e("x")]), limits),
            Err(PantelidesError::NotSpecialized)
        ));
        let guarded = residual
            .clone()
            .with_domain_condition(DomainCondition::NonZero(e("dx")));
        assert!(matches!(
            solve(guarded, limits),
            Err(PantelidesError::Polynomial(
                PolynomialError::DomainRestricted
            ))
        ));
        assert!(matches!(
            solve(
                residual,
                RationalInequalityLimits {
                    max_degree: 1,
                    ..limits
                }
            ),
            Err(PantelidesError::RationalInequality(_))
        ));
    }

    fn pendulum() -> DaeSystem {
        DaeSystem::new(
            vec![
                Expr::add([e("ddx"), Expr::mul([e("lambda"), e("x")])]),
                Expr::add([e("ddy"), Expr::mul([e("lambda"), e("y")]), e("g")]),
                Expr::add([
                    square("x"),
                    square("y"),
                    Expr::mul([Expr::integer(-1), square("l")]),
                ]),
            ],
            vec![
                chain(&["x", "dx", "ddx"]),
                chain(&["y", "dy", "ddy"]),
                chain(&["lambda"]),
            ],
            Symbol::new("t"),
        )
        .unwrap()
    }

    fn e(name: &str) -> Expr {
        Expr::symbol(name)
    }
    fn square(name: &str) -> Expr {
        Expr::pow(e(name), 2).unwrap()
    }
    fn chain(names: &[&str]) -> Vec<Symbol> {
        names.iter().map(Symbol::new).collect()
    }
}
