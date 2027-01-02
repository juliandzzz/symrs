//! Exact linear and nonlinear control, robust state feedback, local bifurcations, and Jacobian singularities.

pub mod dynamics;
mod exact;
pub mod hinf;
pub mod hopf;
pub mod nonlinear;
pub mod prelude;
pub mod riccati;
pub mod routh;
pub mod singularity;
pub mod state_space;

use symrs::math::{
    ExtensionError, FactorizationError, FactorizationResourceLimit, RationalFunctionError,
    RealAlgebraicError, SymbolicMatrixError,
    multivariate_factorization::{
        MultivariateFactorizationError, MultivariateFactorizationResourceLimit,
    },
};
use symrs::{ExprError, PolynomialError, real_geometry::GeometryError};
use thiserror::Error;

/// Result of a control computation.
pub type Result<T> = std::result::Result<T, ControlError>;

/// Maximum dense control order, SOS state dimension or Routh polynomial degree.
pub const MAX_CONTROL_ORDER: usize = 12;

/// Errors from exact symbolic control operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ControlError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    Trigonometry(#[from] symrs::math::TrigIdentityError),
    #[error(transparent)]
    Groebner(#[from] symrs::math::GroebnerBasisError),
    #[error(transparent)]
    MultivariateFactorization(#[from] MultivariateFactorizationError),
    #[error("Jacobian minor factorization exhausted {0:?}")]
    MinorFactorizationLimit(MultivariateFactorizationResourceLimit),
    #[error("revolute coordinate {0} collides with another coordinate or a model symbol")]
    JointSymbolConflict(symrs::Symbol),
    #[error(transparent)]
    SparseAd(#[from] symrs_sparse_ad::ad::SparseAdError),
    #[error(transparent)]
    Batch(#[from] symrs_sparse_ad::ad::SparseBatchError),
    #[error(transparent)]
    Kernel(#[from] symrs_sparse_ad::kernel::KernelError),
    #[error(transparent)]
    Sos(#[from] symrs_verify::sos::SosError),
    #[error("state coordinate {0} occurs more than once")]
    DuplicateState(String),
    #[error(transparent)]
    Differentiation(#[from] symrs::math::DifferentiationError),
    #[error("{0} matrix dimensions do not match the control problem")]
    Shape(&'static str),
    #[error("{0} must be a nonzero polynomial with descending coefficients")]
    InvalidPolynomial(&'static str),
    #[error("control {resource} exceeds limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("the spectral variable {0} occurs in the realization")]
    SpectralVariableConflict(String),
    #[error("Ackermann feedback requires a single input and full controllability")]
    AckermannUncontrollable,
    #[error("the closed-loop characteristic polynomial does not match the requested poles")]
    PolePlacementCertificate,
    #[error(
        "right-half-plane root counting requires a Routh table built from specialized coefficients"
    )]
    ParameterizedRouthCount,
    #[error("right-half-plane root counting requires the Routh coefficient domain to hold")]
    OutsideRouthDomain,
    #[error("the real algebraic certificate cannot represent predicate {0}")]
    UnsupportedPredicate(String),
    #[error("control algebra requires rational functions of real symbols")]
    UnsupportedScalar,
    #[error(
        "closed-form CARE requires one or two states; use a supplied-candidate certificate at higher order"
    )]
    ClosedFormOrder,
    #[error("closed-form CARE requires specialized rational input coefficients")]
    ParameterizedCare,
    #[error("no stabilizing LQR solution satisfies the exact weight, residual, and Hurwitz tests")]
    NoStabilizingLqr,
    #[error("Riccati spectral factorization hit its bound: {0:?}")]
    RiccatiFactorizationLimit(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Field(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs::real_geometry::{CadLimits, formula::RealFormula};
    use symrs::{
        DomainCondition, Expr, RationalFunction, RealAlgebraic, Symbol, SymbolicExprMatrix,
    };

    use super::ControlError;
    use super::riccati::{lqr_family, solve_lqr, solve_lyapunov, verify_lqr_candidate};
    use super::routh::RouthTable;
    use super::state_space::StateSpace;

    #[test]
    fn state_space_delegates_to_exact_stability_and_regulator_solvers() {
        let q = ints([[1]]);
        let r = ints([[1]]);
        let system = StateSpace::new(ints([[-1]]), ints([[1]]), ints([[1]]), ints([[0]])).unwrap();
        assert!(system.routh().unwrap().is_hurwitz().unwrap());
        assert_eq!(system.routh().unwrap().rhp_root_count().unwrap(), 0);
        assert_eq!(
            system.solve_lyapunov(&q).unwrap(),
            matrix([[Expr::rational(1, 2).unwrap()]])
        );
        let lqr = system.solve_lqr(&q, &r).unwrap();
        assert_eq!(lqr.feedback_gain(), lqr.riccati_matrix());
        let parameter = Expr::symbol("__routh_s_0");
        let inverse = Expr::pow(parameter, -1).unwrap();
        let symbolic =
            StateSpace::new(matrix([[inverse]]), ints([[1]]), ints([[1]]), ints([[0]])).unwrap();
        let table = symbolic.routh().unwrap();
        for (value, stable) in [(-1, true), (0, false), (1, false)] {
            assert_eq!(
                table
                    .is_stable_at(&assignments([("__routh_s_0", value)]), CadLimits::default())
                    .unwrap(),
                stable
            );
        }
    }

    #[test]
    fn routh_counts_open_half_plane_roots_including_infinitesimal_pivots() {
        let mixed = RouthTable::new(&[n(1), n(-1), n(-2)]).unwrap();
        assert_eq!(mixed.rhp_root_count().unwrap(), 1);
        assert!(!mixed.is_hurwitz().unwrap());
        let marginal = RouthTable::new(&[n(1), n(0), n(2), n(0), n(1)]).unwrap();
        assert_eq!(marginal.rhp_root_count().unwrap(), 0);
        assert!(!marginal.is_hurwitz().unwrap());
        let zero_pivot = RouthTable::new(&[n(1), n(0), n(2), n(1), n(1)]).unwrap();
        assert_eq!(zero_pivot.rhp_root_count().unwrap(), 2);
        let parametric = RouthTable::new(&[n(1), Expr::symbol("p")]).unwrap();
        assert!(matches!(
            parametric.rhp_root_count(),
            Err(ControlError::ParameterizedRouthCount)
        ));
    }

    #[test]
    fn double_integrator_transfer_and_ackermann_are_exact() {
        let system = StateSpace::new(
            ints([[0, 1], [0, 0]]),
            ints([[0], [1]]),
            ints([[1, 0]]),
            ints([[0]]),
        )
        .unwrap();
        let s = Symbol::new("s");
        assert_eq!(system.dimensions(), (2, 1, 1));
        assert_eq!(
            system.controllability_matrix().unwrap(),
            ints([[0, 1], [1, 0]])
        );
        assert_eq!(
            system.observability_matrix().unwrap(),
            ints([[1, 0], [0, 1]])
        );
        assert!(system.is_controllable().unwrap() && system.is_observable().unwrap());
        let transfer = system.transfer_matrix(&s).unwrap();
        assert_expr(
            transfer.entry(0, 0).unwrap(),
            Expr::pow(Expr::symbol("s"), -2).unwrap(),
        );
        assert!(!transfer.domain_conditions().is_empty());
        assert_expr(
            system.characteristic_polynomial(&s).unwrap(),
            Expr::pow(Expr::symbol("s"), 2).unwrap(),
        );
        let gain = system.ackermann_gain(&[n(1), n(3), n(2)]).unwrap();
        assert_eq!(gain, ints([[2, 3]]));
        assert_eq!(
            system.closed_loop_matrix(&gain).unwrap(),
            ints([[0, 1], [-2, -3]])
        );
    }

    #[test]
    fn parametric_pendulum_keeps_kalman_pivot_and_certifies_target() {
        let g = Expr::symbol("g");
        let b = Expr::symbol("b");
        let a = matrix([[n(0), n(1)], [g.clone(), n(0)]]);
        let input = matrix([[n(0)], [b.clone()]]);
        let pendulum = StateSpace::new(a, input.clone(), ints([[1, 0]]), ints([[0]])).unwrap();
        assert!(pendulum.is_controllable().unwrap() && pendulum.is_observable().unwrap());
        let s = Symbol::new("s");
        let denominator = Expr::add([
            Expr::pow(Expr::symbol("s"), 2).unwrap(),
            Expr::mul([n(-1), g.clone()]),
        ]);
        assert_expr(
            pendulum.characteristic_polynomial(&s).unwrap(),
            denominator.clone(),
        );
        assert_expr(
            pendulum.transfer_matrix(&s).unwrap().entry(0, 0).unwrap(),
            Expr::mul([b.clone(), Expr::pow(denominator, -1).unwrap()]),
        );
        let gain = pendulum.ackermann_gain(&[n(1), n(3), n(2)]).unwrap();
        assert!(!gain.domain_conditions().is_empty());
        let inverse_b = Expr::pow(b.clone(), -1).unwrap();
        assert_expr(
            gain.entry(0, 0).unwrap(),
            Expr::mul([Expr::add([g, n(2)]), inverse_b.clone()]),
        );
        assert_expr(gain.entry(0, 1).unwrap(), Expr::mul([n(3), inverse_b]));
        let closed = StateSpace::new(
            pendulum.closed_loop_matrix(&gain).unwrap(),
            input,
            ints([[1, 0]]),
            ints([[0]]),
        )
        .unwrap();
        assert_expr(
            closed.characteristic_polynomial(&s).unwrap(),
            Expr::mul([
                Expr::add([Expr::symbol("s"), n(1)]),
                Expr::add([Expr::symbol("s"), n(2)]),
            ]),
        );
        assert!(matches!(
            pendulum.transfer_matrix(&Symbol::new("b")),
            Err(ControlError::SpectralVariableConflict(_))
        ));
    }

    #[test]
    fn multivariable_transfer_has_feedthrough_and_rank_deficiencies() {
        let system = StateSpace::new(
            ints([[-1, 0], [0, -2]]),
            ints([[1, 0], [0, 0]]),
            ints([[1, 0], [0, 0]]),
            ints([[0, 3], [4, 0]]),
        )
        .unwrap();
        assert_eq!(system.controllability_rank().unwrap(), 1);
        assert_eq!(system.observability_rank().unwrap(), 1);
        assert!(matches!(
            system.ackermann_gain(&[n(1), n(3), n(2)]),
            Err(ControlError::AckermannUncontrollable)
        ));
        let transfer = system.transfer_matrix(&Symbol::new("s")).unwrap();
        assert_eq!(transfer.shape(), (2, 2));
        assert_expr(
            transfer.entry(0, 0).unwrap(),
            Expr::pow(Expr::add([Expr::symbol("s"), n(1)]), -1).unwrap(),
        );
        assert_eq!(transfer.entry(0, 1).unwrap(), n(3));
        assert_eq!(transfer.entry(1, 0).unwrap(), n(4));
        assert_eq!(transfer.entry(1, 1).unwrap(), n(0));
    }

    #[test]
    fn hurwitz_inequalities_match_symbolic_degrees_two_through_four() {
        let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
        let second = RouthTable::new(&[n(1), a.clone(), b.clone()]).unwrap();
        assert_eq!(
            second.stability_inequalities().cloned().collect::<Vec<_>>(),
            [a.clone(), b.clone()]
        );

        let third = RouthTable::new(&[n(1), a.clone(), b.clone(), c.clone()]).unwrap();
        let third_conditions = third.stability_inequalities().cloned().collect::<Vec<_>>();
        let delta2 = Expr::add([
            Expr::mul([a.clone(), b.clone()]),
            Expr::mul([n(-1), c.clone()]),
        ]);
        assert_eq!(third_conditions, [a.clone(), delta2.clone(), c.clone()]);

        let fourth = RouthTable::new(&[n(1), a.clone(), b.clone(), c.clone(), d.clone()]).unwrap();
        let fourth_conditions = fourth.stability_inequalities().cloned().collect::<Vec<_>>();
        assert_expr(
            fourth_conditions[2].clone(),
            Expr::add([
                Expr::mul([delta2, c]),
                Expr::mul([n(-1), Expr::pow(a, 2).unwrap(), d]),
            ]),
        );
        assert!(
            fourth
                .is_stable_at(
                    &assignments([("a", 4), ("b", 6), ("c", 4), ("d", 1)]),
                    CadLimits::default()
                )
                .unwrap()
        );
        assert!(
            !fourth
                .is_stable_at(
                    &assignments([("a", 1), ("b", 1), ("c", 1), ("d", 1)]),
                    CadLimits::default()
                )
                .unwrap()
        );
    }

    #[test]
    fn routh_handles_singular_rows_and_projects_exact_region() {
        let limits = CadLimits::default();
        let auxiliary = RouthTable::new(&[n(1), n(0), n(2), n(0), n(1)]).unwrap();
        assert_eq!(auxiliary.rows().nth(1).unwrap(), [n(4), n(4), n(0)]);
        assert!(!auxiliary.is_stable_at(&[], limits).unwrap());
        let zero_pivot = RouthTable::new(&[n(1), n(0), n(2), n(1), n(1)]).unwrap();
        let epsilon = &zero_pivot.infinitesimal_pivots()[0];
        assert_eq!(
            zero_pivot.rows().nth(1).unwrap()[0],
            Expr::symbol(epsilon.name())
        );
        assert!(!zero_pivot.is_stable_at(&[], limits).unwrap());

        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let conditional = RouthTable::new(&[a.clone(), a.clone(), a.clone()]).unwrap();
        assert!(
            !conditional
                .is_stable_at(&assignments([("a", 0)]), limits)
                .unwrap()
        );
        assert!(
            conditional
                .is_stable_at(&assignments([("a", -1)]), limits)
                .unwrap()
        );
        let rational = RouthTable::new(&[n(1), n(1), Expr::pow(a.clone(), -1).unwrap()]).unwrap();
        assert!(
            rational
                .is_stable_at(&assignments([("a", 2)]), limits)
                .unwrap()
        );
        assert!(
            !rational
                .is_stable_at(&assignments([("a", -2)]), limits)
                .unwrap()
        );
        assert!(
            !rational
                .is_stable_at(&assignments([("a", 0)]), limits)
                .unwrap()
        );

        let guarded_one = n(1).with_domain_condition(DomainCondition::NonZero(a.clone()));
        let nested_guard = n(1).with_domain_condition(DomainCondition::NonZero(guarded_one));
        let guarded = RouthTable::new(&[n(1), nested_guard]).unwrap();
        assert!(
            guarded
                .is_stable_at(&assignments([("a", 1)]), limits)
                .unwrap()
        );
        assert!(
            !guarded
                .is_stable_at(&assignments([("a", 0)]), limits)
                .unwrap()
        );

        let projected = RouthTable::new(&[n(1), a, b])
            .unwrap()
            .project_stability(&[Symbol::new("a")], limits)
            .unwrap();
        assert!(projected.evaluate(&sample([("b", 1)]), limits).unwrap());
        assert!(!projected.evaluate(&sample([("b", 0)]), limits).unwrap());
    }

    #[test]
    fn lyapunov_solves_a_nonsymmetric_kronecker_system() {
        let a = ints([[-1, 1], [0, -2]]);
        let q = ints([[1, 0], [0, 1]]);
        let p = solve_lyapunov(&a, &q).unwrap();
        let sixth = Expr::rational(1, 6).unwrap();
        assert_eq!(
            p,
            matrix([
                [Expr::rational(1, 2).unwrap(), sixth.clone()],
                [sixth, Expr::rational(1, 3).unwrap()]
            ])
        );
        let residual = a
            .transpose()
            .unwrap()
            .mul(&p)
            .unwrap()
            .add(&p.mul(&a).unwrap())
            .unwrap()
            .add(&q)
            .unwrap();
        assert_eq!(residual.stored_entries(), 0);
        assert!(solve_lyapunov(&ints([[0]]), &ints([[1]])).is_err());
    }

    #[test]
    fn scalar_lqr_selects_stable_root_and_checks_weights() {
        let a = ints([[1]]);
        let b = ints([[1]]);
        let q = ints([[3]]);
        let r = ints([[1]]);
        let solution = solve_lqr(&a, &b, &q, &r).unwrap();
        assert_expr(solution.riccati_matrix().entry(0, 0).unwrap(), n(3));
        assert_expr(solution.feedback_gain().entry(0, 0).unwrap(), n(3));
        assert_eq!(
            verify_lqr_candidate(&a, &b, &q, &r, &ints([[-1]])).unwrap(),
            RealFormula::False
        );
        assert!(matches!(
            solve_lqr(&a, &b, &q, &ints([[-1]])),
            Err(ControlError::NoStabilizingLqr)
        ));
        assert!(matches!(
            solve_lqr(&a, &ints([[0]]), &q, &r),
            Err(ControlError::NoStabilizingLqr)
        ));
    }

    #[test]
    fn two_state_lqr_certifies_rational_and_irrational_hamiltonian_factors() {
        let a = ints([[0, 1], [0, 0]]);
        let b = ints([[0], [1]]);
        let q = ints([[1, 0], [0, 2]]);
        let r = ints([[1]]);
        let solution = solve_lqr(&a, &b, &q, &r).unwrap();
        let expected = ints([[2, 1], [1, 2]]);
        for i in 0..2 {
            for j in 0..2 {
                assert_expr(
                    solution.riccati_matrix().entry(i, j).unwrap(),
                    expected.entry(i, j).unwrap(),
                );
            }
        }
        assert_eq!(
            verify_lqr_candidate(&a, &b, &q, &r, &expected).unwrap(),
            RealFormula::True
        );
        // The irrational case exercises both the quartic root and its radical embedding.
        let irrational = solve_lqr(&a, &b, &ints([[2, 0], [0, 1]]), &r).unwrap();
        let value =
            symrs::math::optimize_for_evaluation(&irrational.riccati_matrix().entry(1, 1).unwrap())
                .unwrap()
                .eval_point_f64(&[])
                .unwrap();
        assert!((value - (1.0 + 2.0 * 2.0_f64.sqrt()).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn parameterized_and_higher_order_lqr_domains_are_explicit() {
        let t = Expr::symbol("t");
        let family = lqr_family(&ints([[-1]]), &ints([[0]]), &matrix([[t]]), &ints([[1]])).unwrap();
        let limits = CadLimits::default();
        let region = family.stability_region(limits).unwrap();
        assert!(region.evaluate(&sample([("t", 0)]), limits).unwrap());
        assert!(region.evaluate(&sample([("t", 4)]), limits).unwrap());
        assert!(!region.evaluate(&sample([("t", -1)]), limits).unwrap());
        assert_expr(
            family
                .candidate()
                .unwrap()
                .riccati_matrix()
                .entry(0, 0)
                .unwrap(),
            Expr::mul([Expr::rational(1, 2).unwrap(), Expr::symbol("t")]),
        );

        let a = ints([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
        let b = ints([[0], [0], [0]]);
        let q = ints([[2, 0, 0], [0, 2, 0], [0, 0, 2]]);
        assert_eq!(
            verify_lqr_candidate(
                &a,
                &b,
                &q,
                &ints([[1]]),
                &SymbolicExprMatrix::identity(3).unwrap()
            )
            .unwrap(),
            RealFormula::True
        );
    }

    fn n(value: i32) -> Expr {
        Expr::integer(value)
    }

    fn ints<const M: usize, const N: usize>(entries: [[i32; N]; M]) -> SymbolicExprMatrix {
        matrix(entries.map(|row| row.map(n)))
    }

    fn matrix<const M: usize, const N: usize>(entries: [[Expr; N]; M]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn assert_expr(left: Expr, right: Expr) {
        let l = RationalFunction::from_expr_algebraic(&left).unwrap();
        let r = RationalFunction::from_expr_algebraic(&right).unwrap();
        assert!(l.sub(&r).unwrap().is_zero(), "{left} != {right}");
    }

    fn assignments<const N: usize>(pairs: [(&str, i32); N]) -> [(Symbol, BigRational); N] {
        pairs.map(|(symbol, value)| (Symbol::new(symbol), BigRational::from_integer(value.into())))
    }

    fn sample<const N: usize>(pairs: [(&str, i32); N]) -> [(Symbol, RealAlgebraic); N] {
        assignments(pairs)
            .map(|(symbol, value)| (symbol, RealAlgebraic::from_rational(value).unwrap()))
    }
}
