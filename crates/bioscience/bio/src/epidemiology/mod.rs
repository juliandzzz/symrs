//! Exact local analysis of abstract compartmental and ecological dynamics.
//!
//! A net ODE determines the full Jacobian, not how infected flows split into
//! new infections and other transitions. The caller supplies that split; it
//! determines `F`, `V`, and the value of `R₀`. Sign and domain checks
//! certify the threshold theorem for a supplied split, not its biological meaning.
//! `R₀` governs the infected block only; full stability also requires the other
//! modes to be stable. None of these local certificates decides global dynamics.

pub mod compartmental;
mod dynamics;
pub mod ecology;
mod reproduction;

pub use dynamics::{Equilibrium, InteriorEquilibriumFamily};
pub use reproduction::{
    BackwardBifurcation, CompartmentalModel, DiseaseFreeLinearization, PerronRoot,
};

use symrs::real_geometry::GeometryError;
use symrs::{
    CertifiedRealAlgebraicError, DifferentiationError, ExprError, PolynomialConversionError,
    PolynomialError, RationalFunctionError, RationalFunctionMatrixError, RealAlgebraicError,
    Symbol, SymbolicMatrixError,
};
use symrs_control::ControlError;
use thiserror::Error;

/// Failures to construct or evaluate an exact local-dynamics certificate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DynamicsError {
    /// A coordinate occurs more than once.
    #[error("duplicate coordinate {}", .0.name())]
    DuplicateCoordinate(Symbol),
    /// A coordinate meant to be independent occurs in a supplied expression.
    #[error("coordinate {} occurs in a value that must be independent of it", .0.name())]
    CoordinateDependency(Symbol),
    /// Empty or inconsistent dimensions.
    #[error("inconsistent dimensions for {0}")]
    Shape(&'static str),
    /// The sampled disease-free point fails the next-generation hypotheses.
    #[error("the sample is outside the admissible next-generation domain")]
    InvalidNextGenerationPoint,
    /// A persistent disease-free family is required for the local branch theorem.
    #[error("the supplied disease-free family is not identically an equilibrium")]
    NonpersistentEquilibrium,
    /// An ecological invasion function did not vanish identically on the diagonal.
    #[error("invasion fitness must vanish when candidate and resident coincide")]
    NonzeroInvasionDiagonal,
    /// A guard has no rational semialgebraic interpretation in this module.
    #[error("unsupported domain predicate {0}")]
    UnsupportedPredicate(String),
    /// The linear interior-equilibrium system has no solution.
    #[error("the interior equilibrium equations are inconsistent")]
    InconsistentEquilibrium,
    /// A validated nonnegative matrix unexpectedly has no real root.
    #[error("no real Perron root was isolated")]
    MissingPerronRoot,
    /// Expression construction or substitution failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Differentiation failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// Exact rational-function conversion or arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Exact matrix arithmetic over the rational-function field failed.
    #[error(transparent)]
    FieldMatrix(#[from] RationalFunctionMatrixError),
    /// Polynomial arithmetic failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The spectral polynomial could not be represented as univariate.
    #[error("spectral polynomial cannot be represented as univariate: {0:?}")]
    Univariate(PolynomialConversionError),
    /// Exact matrix arithmetic failed.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    /// Routh or characteristic polynomial analysis failed.
    #[error(transparent)]
    Control(#[from] ControlError),
    /// Semialgebraic formula analysis failed.
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    /// Exact real algebraic arithmetic failed.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    /// Exact real-root counting failed.
    #[error(transparent)]
    RootCount(#[from] CertifiedRealAlgebraicError),
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use num_rational::BigRational;
    use symrs::real_geometry::{CadLimits, formula::RealFormula};
    use symrs::{Expr, ExprExt, RationalFunction, RealAlgebraic, Symbol, SymbolicExprMatrix};

    use super::compartmental::{SeirRates, seir, sir, sis};
    use super::dynamics::{subtract, symbol};
    use super::ecology::{
        AdaptiveDerivatives, LotkaVolterra, PriceDecomposition, ReplicatorMutator,
    };
    use super::{CompartmentalModel, DynamicsError};

    #[test]
    fn seir_exact_jacobians_and_threshold_crossing() {
        let r = Symbol::new("r");
        let e = Symbol::new("e");
        let i = Symbol::new("i");
        let b = Symbol::new("b");
        let rates = SeirRates {
            contact: symbol(&b),
            progression: n(3),
            recovery: n(2),
            turnover: n(1),
        };
        let dfe = seir(&r, &e, &i, &rates)
            .unwrap()
            .disease_free(&[n(0)])
            .unwrap();
        equal(&dfe.infection_jacobian().entry(0, 1).unwrap(), &symbol(&b));
        equal(&dfe.transition_jacobian().entry(1, 0).unwrap(), &n(-3));
        equal(
            &dfe.next_generation_matrix().entry(0, 0).unwrap(),
            &Expr::mul([q(1, 4), symbol(&b)]),
        );
        equal(
            &dfe.next_generation_matrix().entry(0, 1).unwrap(),
            &Expr::mul([q(1, 3), symbol(&b)]),
        );
        let lambda = Symbol::new("lambda");
        let expected = Expr::mul([
            symbol(&lambda),
            subtract(symbol(&lambda), Expr::mul([q(1, 4), symbol(&b)])),
        ]);
        equal(&dfe.characteristic_polynomial(&lambda).unwrap(), &expected);
        let region = dfe.equilibrium().strict_stability_region().unwrap();
        for sample in [2, 4, 8] {
            let value = dfe
                .reproduction_number_at(&BTreeMap::from([(b.clone(), rational(sample, 1))]))
                .unwrap();
            assert!(value.value().equals(&algebraic(sample, 4)).unwrap());
            assert!(holds(
                &dfe.admissibility().clone(),
                &[(b.clone(), algebraic(sample, 1))]
            ));
            assert_eq!(
                holds(&region, &[(b.clone(), algebraic(sample, 1))]),
                sample < 4
            );
        }
        assert!(matches!(
            dfe.reproduction_number_at(&BTreeMap::from([(b, rational(-1, 1))])),
            Err(DynamicsError::InvalidNextGenerationPoint)
        ));
    }

    #[test]
    fn repeated_irrational_and_defective_zero_perron_roots_are_exact() {
        let repeated = linear_dfe(&[&[0, 2, 0, 0], &[1, 0, 0, 0], &[0, 0, 0, 2], &[0, 0, 1, 0]]);
        let root = repeated
            .disease_free(&[])
            .unwrap()
            .reproduction_number_at(&BTreeMap::new())
            .unwrap();
        assert_eq!(root.multiplicity(), 2);
        root.value().verify_certificate().unwrap();
        assert_eq!(
            root.value().compare(&algebraic(1, 1)).unwrap(),
            Ordering::Greater
        );
        assert!(
            root.value()
                .multiply(root.value())
                .unwrap()
                .equals(&algebraic(2, 1))
                .unwrap()
        );

        let nilpotent = linear_dfe(&[&[0, 1], &[0, 0]]);
        let zero = nilpotent
            .disease_free(&[])
            .unwrap()
            .reproduction_number_at(&BTreeMap::new())
            .unwrap();
        assert!(zero.value().is_zero());
        assert_eq!(zero.multiplicity(), 2);
    }

    #[test]
    fn the_net_ode_does_not_determine_the_split_or_uninfected_stability() {
        let uninfected = [Symbol::new("u")];
        let infected = [Symbol::new("i")];
        let i = symbol(&infected[0]);
        // Both models have u′ = u − 1 and i′ = −i, but different labelled splits.
        let force = [subtract(symbol(&uninfected[0]), n(1))];
        for split in [1, 2] {
            let model = CompartmentalModel::new(
                &uninfected,
                &infected,
                &force,
                &[Expr::mul([n(split), i.clone()])],
                &[Expr::mul([n(split + 1), i.clone()])],
            )
            .unwrap();
            let dfe = model.disease_free(&[n(1)]).unwrap();
            let root = dfe.reproduction_number_at(&BTreeMap::new()).unwrap();
            assert!(root.value().equals(&algebraic(split, split + 1)).unwrap());
            assert_eq!(
                dfe.equilibrium().routh().unwrap().rhp_root_count().unwrap(),
                1
            );
        }
    }

    #[test]
    fn next_generation_rejects_inverse_with_wrong_sign_and_removable_hole() {
        let infected = Symbol::new("i");
        let p = Symbol::new("p");
        let hole = Expr::pow(subtract(symbol(&p), n(1)), -1).unwrap();
        let guarded_zero = subtract(hole.clone(), hole);
        let i = symbol(&infected);
        let f = Expr::mul([Expr::add([n(1), guarded_zero]), i.clone()]);
        let good = CompartmentalModel::new(
            &[],
            std::slice::from_ref(&infected),
            &[],
            std::slice::from_ref(&f),
            std::slice::from_ref(&i),
        )
        .unwrap()
        .disease_free(&[])
        .unwrap();
        assert!(holds(good.admissibility(), &[(p.clone(), algebraic(2, 1))]));
        assert!(matches!(
            good.reproduction_number_at(&BTreeMap::from([(p, rational(1, 1))])),
            Err(DynamicsError::InvalidNextGenerationPoint)
        ));
        let bad = CompartmentalModel::new(&[], &[infected], &[], &[f], &[Expr::mul([n(-1), i])])
            .unwrap()
            .disease_free(&[])
            .unwrap();
        assert!(!holds(bad.admissibility(), &[]));
    }

    #[test]
    fn sis_and_sir_endemic_certificates_use_reduced_state_space() {
        let i = Symbol::new("i");
        let r = Symbol::new("r");
        let sis = sis(&i, &n(2), &n(1)).unwrap();
        assert!(holds(
            &sis.endemic(&[q(1, 2)])
                .unwrap()
                .strict_stability_region()
                .unwrap(),
            &[]
        ));
        assert!(!holds(sis.endemic(&[q(3, 5)]).unwrap().feasibility(), &[]));
        let sir = sir(&r, &i, &n(4), &n(1), &n(1)).unwrap();
        let dfe = sir.disease_free(&[n(0)]).unwrap();
        assert!(!dfe.equilibrium().routh().unwrap().is_hurwitz().unwrap());
        let endemic = sir.endemic(&[q(1, 4), q(1, 4)]).unwrap();
        assert!(holds(&endemic.strict_stability_region().unwrap(), &[]));
    }

    #[test]
    fn subthreshold_coexistence_excludes_the_unstable_endemic_point() {
        let i = Symbol::new("i");
        let x = symbol(&i);
        let f = Expr::mul([
            x.clone(),
            Expr::add([
                q(13, 16),
                x.clone(),
                Expr::mul([n(-1), Expr::pow(x.clone(), 2).unwrap()]),
            ]),
        ]);
        let model = CompartmentalModel::new(&[], &[i], &[], &[f], &[x]).unwrap();
        let dfe = model.disease_free(&[]).unwrap();
        let root = dfe.reproduction_number_at(&BTreeMap::new()).unwrap();
        assert!(root.value().equals(&algebraic(13, 16)).unwrap());
        assert!(holds(
            &model
                .subthreshold_coexistence_region(&[], &[q(3, 4)])
                .unwrap(),
            &[]
        ));
        assert!(!holds(
            &model
                .subthreshold_coexistence_region(&[], &[q(1, 4)])
                .unwrap(),
            &[]
        ));
    }

    #[test]
    fn backward_branch_uses_moving_dfe_and_checks_transverse_modes() {
        let u = Symbol::new("u");
        let infected = Symbol::new("i");
        let parameter = Symbol::new("p");
        let i = symbol(&infected);
        let p = symbol(&parameter);
        let x = symbol(&u);
        let f = Expr::mul([i.clone(), Expr::add([x.clone(), i.clone()])]);
        let model = |relaxation| {
            CompartmentalModel::new(
                std::slice::from_ref(&u),
                std::slice::from_ref(&infected),
                &[Expr::add([
                    Expr::mul([n(relaxation), subtract(x.clone(), p.clone())]),
                    Expr::mul([n(2), i.clone()]),
                ])],
                std::slice::from_ref(&f),
                std::slice::from_ref(&i),
            )
            .unwrap()
        };
        let stable = model(-1);
        let branch = stable
            .backward_bifurcation(
                std::slice::from_ref(&p),
                &parameter,
                &n(1),
                &[n(2), n(1)],
                &[n(0), n(1)],
            )
            .unwrap();
        equal(branch.crossing(), &n(1));
        equal(branch.curvature(), &n(3));
        assert!(holds(branch.region(), &[]));
        // Independent exact equilibrium on the backward branch at p = 4/5.
        let point = stable.endemic(&[q(14, 15), q(1, 15)]).unwrap();
        let sample = [(parameter.clone(), algebraic(4, 5))];
        assert!(holds(point.feasibility(), &sample));
        assert!(!holds(&point.strict_stability_region().unwrap(), &sample));
        let dfe = stable.disease_free(std::slice::from_ref(&p)).unwrap();
        assert!(holds(
            &dfe.equilibrium().strict_stability_region().unwrap(),
            &sample
        ));
        let wrong = stable
            .backward_bifurcation(
                std::slice::from_ref(&p),
                &parameter,
                &n(1),
                &[n(1), n(1)],
                &[n(0), n(1)],
            )
            .unwrap();
        assert!(!holds(wrong.region(), &[]));
        let unstable = model(1)
            .backward_bifurcation(&[p], &parameter, &n(1), &[n(-2), n(1)], &[n(0), n(1)])
            .unwrap();
        assert!(!holds(unstable.region(), &[]));
        assert!(matches!(
            stable.backward_bifurcation(&[n(1)], &parameter, &n(1), &[n(2), n(1)], &[n(0), n(1)]),
            Err(DynamicsError::NonpersistentEquilibrium)
        ));
    }

    #[test]
    fn lotka_volterra_solves_coupled_interior_point_and_jacobian() {
        let model = LotkaVolterra::new(
            &[Symbol::new("x"), Symbol::new("y")],
            &[n(4), n(5)],
            matrix(&[&[-2, -1], &[-1, -3]]),
        )
        .unwrap();
        let equilibrium = model.interior_equilibrium().unwrap();
        equal(&equilibrium.point()[0], &q(7, 5));
        equal(&equilibrium.point()[1], &q(6, 5));
        equal(&equilibrium.jacobian().entry(0, 1).unwrap(), &q(-7, 5));
        equal(&equilibrium.jacobian().entry(1, 0).unwrap(), &q(-6, 5));
        assert!(holds(&equilibrium.strict_stability_region().unwrap(), &[]));
    }

    #[test]
    fn affine_perron_relation_is_quantifier_free_and_evaluates_scalar_threshold() {
        let infected = Symbol::new("i");
        let model = sis(&infected, &Expr::symbol("b"), &Expr::symbol("g")).unwrap();
        let dfe = model.disease_free(&[]).unwrap();
        let relation = dfe.perron_root_relation(&Symbol::new("r")).unwrap();
        assert!(!relation.to_string().contains("exists"));
        let sample = |r| {
            [
                (Symbol::new("b"), algebraic(2, 1)),
                (Symbol::new("g"), algebraic(1, 1)),
                (Symbol::new("r"), algebraic(r, 1)),
            ]
        };
        assert!(holds(&relation, &sample(2)));
        assert!(!holds(&relation, &sample(3)));
    }

    #[test]
    fn singular_lotka_volterra_exposes_the_interior_equilibrium_family() {
        let model = LotkaVolterra::new(
            &[Symbol::new("x"), Symbol::new("y")],
            &[n(1), n(1)],
            matrix(&[&[-1, -1], &[-1, -1]]),
        )
        .unwrap();
        assert!(model.interior_equilibrium().is_err());
        let family = model.interior_equilibrium_family().unwrap();
        equal(&family.point()[0], &(n(1) - Expr::symbol("y")));
        equal(&family.point()[1], &Expr::symbol("y"));
        assert_eq!(family.parameters(), &[Symbol::new("y")]);
        let feasible =
            |numerator, denominator| [(Symbol::new("y"), algebraic(numerator, denominator))];
        assert!(holds(family.feasibility(), &feasible(1, 2)));
        assert!(!holds(family.feasibility(), &feasible(0, 1)));
        assert!(!holds(family.feasibility(), &feasible(1, 1)));
        assert!(!holds(family.feasibility(), &feasible(2, 1)));
    }

    #[test]
    fn regular_lotka_volterra_family_is_the_unique_point() {
        let model = LotkaVolterra::new(
            &[Symbol::new("x"), Symbol::new("y")],
            &[n(4), n(5)],
            matrix(&[&[-2, -1], &[-1, -3]]),
        )
        .unwrap();
        let family = model.interior_equilibrium_family().unwrap();
        equal(&family.point()[0], &q(7, 5));
        equal(&family.point()[1], &q(6, 5));
        assert!(family.parameters().is_empty());
        assert!(holds(family.feasibility(), &[]));
    }

    #[test]
    fn replicator_mutator_uses_parent_rows_and_conserves_frequency() {
        let transition =
            SymbolicExprMatrix::from_rows(vec![vec![q(3, 4), q(1, 4)], vec![q(1, 2), q(1, 2)]])
                .unwrap();
        let field =
            ReplicatorMutator::new(&[q(1, 3), q(2, 3)], &[n(3), n(1)], &transition).unwrap();
        assert!(holds(field.admissibility(), &[]));
        equal(&field.field()[0], &q(19, 36));
        equal(&field.field()[1], &q(-19, 36));
        let wrong_orientation = ReplicatorMutator::new(
            &[q(1, 3), q(2, 3)],
            &[n(3), n(1)],
            &transition.transpose().unwrap(),
        )
        .unwrap();
        assert!(!holds(wrong_orientation.admissibility(), &[]));
    }

    #[test]
    fn price_partition_matches_independent_weighted_means_and_covariance() {
        let p = PriceDecomposition::new(
            &[n(1), n(2), n(3)],
            &[n(2), n(1), n(3)],
            &[n(1), n(2), n(4)],
            &[n(2), n(0), n(5)],
        )
        .unwrap();
        assert!(holds(p.admissibility(), &[]));
        equal(p.change(), &q(73, 78));
        equal(p.between(), &q(31, 78));
        equal(p.within(), &q(7, 13));
    }

    #[test]
    fn adaptive_convergence_includes_the_mixed_partial() {
        let resident = Symbol::new("r");
        let candidate = Symbol::new("m");
        let difference = subtract(symbol(&candidate), symbol(&resident));
        let invasion = Expr::add([
            Expr::mul([
                difference.clone(),
                subtract(n(3), Expr::mul([n(2), symbol(&resident)])),
            ]),
            Expr::mul([n(-3), Expr::pow(difference, 2).unwrap()]),
        ]);
        let adaptive = AdaptiveDerivatives::new(&invasion, &resident, &candidate).unwrap();
        equal(adaptive.convergence_slope(), &n(-2));
        equal(adaptive.invasion_curvature(), &n(-6));
        equal(
            &adaptive
                .gradient()
                .subs([(symbol(&resident), q(3, 2))])
                .unwrap(),
            &n(0),
        );
        let region = adaptive.attracting_noninvasion_region().unwrap();
        assert!(holds(&region, &[(resident.clone(), algebraic(3, 2))]));
        assert!(!holds(&region, &[(resident, algebraic(1, 1))]));
    }

    #[test]
    fn attraction_and_local_noninvasion_are_independent() {
        let r = Symbol::new("r");
        let m = Symbol::new("m");
        let delta = subtract(symbol(&m), symbol(&r));
        let centered = subtract(symbol(&r), q(3, 2));
        let sample = [(r.clone(), algebraic(3, 2))];
        for (slope, curvature, attracts, noninvasion) in [
            (-1, 1, true, false),
            (1, -1, false, true),
            (0, 0, false, false),
        ] {
            let fitness = Expr::add([
                Expr::mul([n(slope), delta.clone(), centered.clone()]),
                Expr::mul([n(curvature), Expr::pow(delta.clone(), 2).unwrap()]),
            ]);
            let derivatives = AdaptiveDerivatives::new(&fitness, &r, &m).unwrap();
            assert_eq!(
                holds(
                    &derivatives.convergence_stability_region().unwrap(),
                    &sample
                ),
                attracts
            );
            assert_eq!(
                holds(&derivatives.local_noninvasion_region().unwrap(), &sample),
                noninvasion
            );
            assert!(!holds(
                &derivatives.attracting_noninvasion_region().unwrap(),
                &sample
            ));
        }
    }

    #[test]
    fn sveir_generic_constructor_handles_nonzero_protected_dfe() {
        let uninfected = [Symbol::new("v"), Symbol::new("r")];
        let infected = [Symbol::new("e"), Symbol::new("i")];
        let [v, r] = uninfected.each_ref().map(symbol);
        let [e, i] = infected.each_ref().map(symbol);
        let s = subtract(
            n(1),
            Expr::add([v.clone(), r.clone(), e.clone(), i.clone()]),
        );
        // Unitless, abstract fixture with complete protection in V.
        let model = CompartmentalModel::new(
            &uninfected,
            &infected,
            &[subtract(s.clone(), v), subtract(i.clone(), r)],
            &[Expr::mul([n(3), s.clone(), i.clone()]), n(0)],
            &[
                Expr::mul([n(2), e.clone()]),
                subtract(Expr::mul([n(2), i]), e),
            ],
        )
        .unwrap()
        .with_nonnegative_constraints([s]);
        let dfe = model.disease_free(&[q(1, 2), n(0)]).unwrap();
        equal(&dfe.infection_jacobian().entry(0, 1).unwrap(), &q(3, 2));
        let rho = dfe.reproduction_number_at(&BTreeMap::new()).unwrap();
        assert!(rho.value().equals(&algebraic(3, 8)).unwrap());
        assert!(holds(
            &dfe.equilibrium().strict_stability_region().unwrap(),
            &[]
        ));
    }

    #[test]
    fn abstract_host_vector_cycle_has_geometric_mean_threshold() {
        let infected = [Symbol::new("h"), Symbol::new("v")];
        let [h, v] = infected.each_ref().map(symbol);
        let sh = subtract(n(1), h.clone());
        let sv = subtract(n(1), v.clone());
        let model = CompartmentalModel::new(
            &[],
            &infected,
            &[],
            &[
                Expr::mul([n(2), sh.clone(), v.clone()]),
                Expr::mul([sv.clone(), h.clone()]),
            ],
            &[h, v],
        )
        .unwrap()
        .with_nonnegative_constraints([sh, sv]);
        let dfe = model.disease_free(&[]).unwrap();
        let lambda = Symbol::new("lambda");
        equal(
            &dfe.characteristic_polynomial(&lambda).unwrap(),
            &subtract(Expr::pow(symbol(&lambda), 2).unwrap(), n(2)),
        );
        let rho = dfe.reproduction_number_at(&BTreeMap::new()).unwrap();
        assert!(
            rho.value()
                .multiply(rho.value())
                .unwrap()
                .equals(&algebraic(2, 1))
                .unwrap()
        );
        assert_eq!(
            dfe.equilibrium().routh().unwrap().rhp_root_count().unwrap(),
            1
        );
    }

    #[test]
    fn two_abstract_age_classes_use_target_rows_in_the_next_generation_matrix() {
        let classes = [Symbol::new("i0"), Symbol::new("i1")];
        let [a, b] = classes.each_ref().map(symbol);
        let s0 = subtract(n(1), a.clone());
        let s1 = subtract(n(1), b.clone());
        let model = CompartmentalModel::new(
            &[],
            &classes,
            &[],
            &[
                Expr::mul([
                    s0.clone(),
                    Expr::add([a.clone(), Expr::mul([n(2), b.clone()])]),
                ]),
                Expr::mul([
                    s1.clone(),
                    Expr::add([Expr::mul([n(3), a.clone()]), b.clone()]),
                ]),
            ],
            &[Expr::mul([n(2), a]), Expr::mul([n(3), b])],
        )
        .unwrap()
        .with_nonnegative_constraints([s0, s1]);
        let dfe = model.disease_free(&[]).unwrap();
        equal(&dfe.next_generation_matrix().entry(0, 1).unwrap(), &q(2, 3));
        equal(&dfe.next_generation_matrix().entry(1, 0).unwrap(), &q(3, 2));
        let lambda = Symbol::new("lambda");
        let expected = Expr::add([
            Expr::pow(symbol(&lambda), 2).unwrap(),
            Expr::mul([q(-5, 6), symbol(&lambda)]),
            q(-5, 6),
        ]);
        equal(&dfe.characteristic_polynomial(&lambda).unwrap(), &expected);
    }

    #[test]
    fn quantified_perron_certificate_excludes_smaller_positive_eigenvalue() {
        let dfe = linear_dfe(&[&[1, 0], &[0, 2]]).disease_free(&[]).unwrap();
        let lambda = Symbol::new("lambda");
        let cert = dfe.perron_root_relation(&lambda).unwrap();
        let has_root = |value| {
            RealFormula::exists(
                lambda.clone(),
                cert.clone() & RealFormula::expr_eq(&symbol(&lambda), &n(value)).unwrap(),
            )
            .decide()
            .unwrap()
            .is_true()
        };
        assert!(has_root(2));
        assert!(!has_root(1));
    }

    #[test]
    fn reduced_examples_do_not_treat_negative_hidden_compartments_as_feasible() {
        let infected = Symbol::new("i");
        let model = sis(&infected, &n(2), &n(-1)).unwrap();
        // I = 3/2 is a stationary point of the polynomial but outside the simplex.
        assert!(!holds(
            model.endemic(&[q(3, 2)]).unwrap().feasibility(),
            &[]
        ));
    }

    #[test]
    fn endemic_locus_recovers_unique_nonzero_sis_equilibrium() {
        let i = Symbol::new("i");
        let model = sis(&i, &n(2), &n(1)).unwrap();
        let locus = model.endemic_locus().unwrap();
        let solution = RealFormula::exists(i.clone(), locus.clone())
            .decide()
            .unwrap();
        assert!(solution.is_true());
        let observed = &solution.evidence().unwrap()[0].1;
        assert!(observed.equals(&algebraic(1, 2)).unwrap());
        let different = RealFormula::expr_ne(&symbol(&i), &q(1, 2)).unwrap();
        assert!(
            RealFormula::exists(i, locus & different)
                .decide()
                .unwrap()
                .is_false()
        );
    }

    fn n(value: i64) -> Expr {
        Expr::integer(value)
    }
    fn q(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }
    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
    fn algebraic(numerator: i64, denominator: i64) -> RealAlgebraic {
        RealAlgebraic::from_rational(rational(numerator, denominator)).unwrap()
    }
    fn holds(formula: &RealFormula, sample: &[(Symbol, RealAlgebraic)]) -> bool {
        formula.evaluate(sample, CadLimits::default()).unwrap()
    }
    fn equal(left: &Expr, right: &Expr) {
        assert!(
            RationalFunction::from_expr_algebraic(&subtract(left.clone(), right.clone()))
                .unwrap()
                .is_zero(),
            "{left} != {right}"
        );
    }
    fn matrix(rows: &[&[i64]]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            rows.iter()
                .map(|r| r.iter().copied().map(n).collect())
                .collect(),
        )
        .unwrap()
    }
    fn linear_dfe(rows: &[&[i64]]) -> CompartmentalModel {
        let states: Vec<_> = (0..rows.len())
            .map(|i| Symbol::new(format!("x{i}")))
            .collect();
        let x: Vec<_> = states.iter().map(symbol).collect();
        let f: Vec<_> = rows
            .iter()
            .map(|row| {
                Expr::add(
                    row.iter()
                        .zip(&x)
                        .map(|(&coefficient, state)| Expr::mul([n(coefficient), state.clone()])),
                )
            })
            .collect();
        CompartmentalModel::new(&[], &states, &[], &f, &x).unwrap()
    }
}
