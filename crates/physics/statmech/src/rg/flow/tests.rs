use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::{Expr, Symbol};

use super::*;

#[test]
fn coupled_flow_lifts_and_satisfies_both_beta_equations_through_cubic_order() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let eps = Expr::symbol("eps");
    let flow = RgFlow::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        &[
            Expr::mul([
                x.clone(),
                Expr::add([
                    Expr::mul([Expr::integer(-1), eps.clone()]),
                    Expr::mul([Expr::integer(2), x.clone()]),
                    y.clone(),
                    Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
                    Expr::mul([Expr::integer(7), Expr::pow(x.clone(), 3).unwrap()]),
                ]),
            ]),
            Expr::mul([
                y.clone(),
                Expr::add([
                    Expr::mul([Expr::integer(-1), eps]),
                    Expr::mul([Expr::integer(3), y.clone()]),
                    Expr::mul([Expr::integer(-1), x]),
                    Expr::mul([Expr::integer(-2), Expr::pow(y, 2).unwrap()]),
                ]),
            ]),
        ],
    )
    .unwrap();
    let epsilon = Symbol::new("eps");
    let point = flow
        .perturbative_fixed_point(&epsilon, &[q(2, 7), q(3, 7)])
        .unwrap();
    assert_eq!(
        point.coordinates()[0].coefficients(),
        &[q(0, 1), q(2, 7), q(-6, 343)]
    );
    assert_eq!(
        point.coordinates()[1].coefficients(),
        &[q(0, 1), q(3, 7), q(40, 343)]
    );
    assert_eq!(point.leading_determinant(), &q(6, 7));

    let coordinates = point
        .coordinates()
        .iter()
        .map(|coordinate| {
            RationalFunction::from_expr_algebraic(&coordinate.to_expr(&epsilon).unwrap()).unwrap()
        })
        .collect::<Vec<_>>();
    for beta in flow.beta_at(&coordinates).unwrap() {
        let polynomial = beta.to_polynomial().unwrap();
        assert_eq!(polynomial.variables(), std::slice::from_ref(&epsilon));
        assert!(polynomial.terms().all(|(powers, _)| powers[0] >= 4));
    }
}

#[test]
fn exact_fixed_points_and_symbolic_jacobian_keep_declared_coupling_order() {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let n = Symbol::new("n");
    let flow = RgFlow::new(
        vec![y.clone(), x.clone()],
        &[
            Expr::add([
                Expr::symbol("x"),
                Expr::mul([Expr::integer(-1), Expr::symbol("y")]),
            ]),
            Expr::add([
                Expr::pow(Expr::symbol("x"), 2).unwrap(),
                Expr::mul([Expr::integer(-1), Expr::symbol("n")]),
            ]),
        ],
    )
    .unwrap();
    let at = flow.stability_matrix_at(&[q(4, 1), q(3, 1)]).unwrap();
    assert_eq!(at.entries(), &[q(-1, 1), q(1, 1), q(0, 1), q(6, 1)]);
    assert_eq!(
        flow.stability_matrix().unwrap().get(1, 1),
        Some(&q(2, 1).mul(&RationalFunction::variable(x)).unwrap())
    );
    let parameters = HashMap::from([(n, ratio(2, 1))]);
    let roots = flow.fixed_points(&parameters, Default::default()).unwrap();
    assert_eq!(roots.variables(), flow.couplings());
    assert_eq!(roots.solutions().len(), 2);
    let two = symrs::math::RealAlgebraic::from_rational(ratio(2, 1)).unwrap();
    for root in roots.solutions() {
        assert!(root[0].equals(&root[1]).unwrap());
        assert!(root[0].multiply(&root[0]).unwrap().equals(&two).unwrap());
    }
}

#[test]
fn perturbative_solver_rejects_bad_seeds_and_resonance() {
    let x = Expr::symbol("x");
    let eps = Symbol::new("eps");
    let flow = RgFlow::new(vec![Symbol::new("x")], &[Expr::pow(x.clone(), 2).unwrap()]).unwrap();
    assert!(matches!(
        flow.perturbative_fixed_point(&eps, &[q(1, 1)]),
        Err(RgError::InvalidLeadingPoint)
    ));
    assert!(matches!(
        flow.perturbative_fixed_point(&eps, &[q(0, 1)]),
        Err(RgError::SingularLeadingPoint)
    ));
    assert!(matches!(
        flow.perturbative_fixed_point(&eps, &[RationalFunction::variable(eps.clone())]),
        Err(RgError::CoordinateDependency { .. })
    ));
    let linear = RgFlow::new(vec![Symbol::new("x")], &[x]).unwrap();
    assert!(matches!(
        linear.perturbative_fixed_point(&eps, &[q(0, 1)]),
        Err(RgError::LowPerturbativeDegree(_))
    ));
}

#[test]
fn wilson_fisher_coefficients_and_scaling_are_identities_in_n() -> Result<(), RgError> {
    let ex = wilson_fisher_exponents()?;
    let n = RationalFunction::variable(Symbol::new("n"));
    let a = n.add(&q(2, 1))?;
    let b = n.add(&q(8, 1))?;
    let eta2 = a.div(&q(2, 1).mul(&b.pow(2)?)?)?;
    let inverse2 = a
        .mul(&q(13, 1).mul(&n)?.add(&q(44, 1))?)?
        .div(&q(2, 1).mul(&b.pow(3)?)?)?
        .neg();
    let nu2 = a
        .mul(&n.pow(2)?.add(&q(23, 1).mul(&n)?)?.add(&q(60, 1))?)?
        .div(&q(8, 1).mul(&b.pow(3)?)?)?;
    assert_eq!(ex.eta.coefficients(), &[q(0, 1), q(0, 1), eta2]);
    assert_eq!(
        ex.nu_inverse.coefficients(),
        &[q(2, 1), a.div(&b)?.neg(), inverse2]
    );
    assert_eq!(
        ex.nu.coefficients(),
        &[q(1, 2), a.div(&q(4, 1).mul(&b)?)?, nu2]
    );
    let one = EpsilonExpansion::constant(q(1, 1));
    let two = EpsilonExpansion::constant(q(2, 1));
    let d = EpsilonExpansion::constant(q(4, 1)).sub(&EpsilonExpansion::indeterminate())?;
    assert_eq!(ex.alpha.add(&two.mul(&ex.beta)?)?.add(&ex.gamma)?, two);
    assert_eq!(ex.beta.mul(&ex.delta.sub(&one)?)?, ex.gamma);
    assert_eq!(ex.nu.mul(&two.sub(&ex.eta)?)?, ex.gamma);
    assert_eq!(ex.alpha.add(&d.mul(&ex.nu)?)?, two);
    Ok(())
}

#[test]
fn ising_wilson_fisher_recovers_two_loop_exponents_and_scaling() {
    let point = wilson_fisher().unwrap();
    assert_at_n(&point.coordinates()[0], 1, [(0, 1), (1, 3), (17, 81)]);
    let exponents = wilson_fisher_exponents().unwrap();
    assert_at_n(&exponents.nu_inverse, 1, [(2, 1), (-1, 3), (-19, 162)]);
    assert_at_n(&exponents.nu, 1, [(1, 2), (1, 12), (7, 162)]);
    assert_at_n(&exponents.eta, 1, [(0, 1), (0, 1), (1, 54)]);
    assert_at_n(&exponents.alpha, 1, [(0, 1), (1, 6), (-29, 324)]);
    assert_at_n(&exponents.beta, 1, [(1, 2), (-1, 6), (1, 162)]);
    assert_at_n(&exponents.gamma, 1, [(1, 1), (1, 6), (25, 324)]);
    assert_at_n(&exponents.delta, 1, [(3, 1), (1, 1), (25, 54)]);
    assert_at_n(
        &wilson_fisher_omega().unwrap(),
        1,
        [(0, 1), (1, 1), (-17, 27)],
    );
}

#[test]
fn cubic_beta_reduces_to_single_ising_beta_at_one_component() {
    let u = RationalFunction::variable(Symbol::new("left"));
    let v = RationalFunction::variable(Symbol::new("right"));
    let parts = cubic_beta()
        .unwrap()
        .beta_at(&[u.clone(), v.clone()])
        .unwrap();
    let isotropic = on_beta().unwrap().beta_at(&[u.add(&v).unwrap()]).unwrap();
    let n_is_one = HashMap::from([(Symbol::new("n"), q(1, 1))]);
    assert_eq!(
        parts[0]
            .add(&parts[1])
            .unwrap()
            .substitute(&n_is_one)
            .unwrap(),
        isotropic[0].substitute(&n_is_one).unwrap()
    );
}

#[test]
fn mixed_three_component_exponents_match_adzhemyan_et_al() {
    let point = cubic_fixed_point(CubicBranch::Mixed).unwrap();
    assert_at_n(&point.coordinates()[0], 3, [(0, 1), (1, 3), (98, 729)]);
    let exponents = cubic_exponents(CubicBranch::Mixed).unwrap();
    // arXiv:1901.02754, Eqs. (26)–(28).
    assert_at_n(&exponents.eta, 3, [(0, 1), (0, 1), (5, 243)]);
    assert_at_n(&exponents.nu_inverse, 3, [(2, 1), (-4, 9), (-383, 2187)]);
    assert_at_n(&exponents.gamma, 3, [(1, 1), (2, 9), (277, 2187)]);
}

#[test]
fn mixed_and_decoupled_branches_are_dual_at_two_components() {
    let n_two = HashMap::from([(Symbol::new("n"), ratio(2, 1))]);
    let decoupled = cubic_exponents(CubicBranch::DecoupledIsing).unwrap();
    let mixed = cubic_exponents(CubicBranch::Mixed).unwrap();
    for (a, b) in [(&mixed.eta, &decoupled.eta), (&mixed.nu, &decoupled.nu)] {
        for (a, b) in a.coefficients().iter().zip(b.coefficients()) {
            assert_eq!(a.evaluate(&n_two).unwrap(), b.evaluate(&n_two).unwrap());
        }
    }
    let [radial, other] = cubic_stability_exponents(CubicBranch::Mixed).unwrap();
    let [u, v] = cubic_stability_exponents(CubicBranch::DecoupledIsing).unwrap();
    for (a, b) in [(&radial, &v), (&other, &u)] {
        for (a, b) in a.coefficients().iter().zip(b.coefficients()) {
            assert_eq!(a.evaluate(&n_two).unwrap(), b.evaluate(&n_two).unwrap());
        }
    }
}

#[test]
fn isotropic_anisotropy_is_marginal_on_the_perturbed_threshold() {
    let [radial, anisotropy] = cubic_stability_exponents(CubicBranch::Isotropic).unwrap();
    assert_eq!(radial, wilson_fisher_omega().unwrap());
    assert_at_n(&anisotropy, 4, [(0, 1), (0, 1), (-1, 6)]);
    let [_, mixed_anisotropy] = cubic_stability_exponents(CubicBranch::Mixed).unwrap();
    for (n, isotropic, mixed) in [
        (3, ratio(1, 11), ratio(-1, 9)),
        (5, ratio(-1, 13), ratio(1, 15)),
    ] {
        let point = HashMap::from([(Symbol::new("n"), ratio(n, 1))]);
        assert_eq!(
            anisotropy.coefficients()[1].evaluate(&point).unwrap(),
            isotropic
        );
        assert_eq!(
            mixed_anisotropy.coefficients()[1].evaluate(&point).unwrap(),
            mixed
        );
    }
    let threshold = cubic_crossover_threshold().unwrap();
    assert_eq!(
        threshold,
        Expr::add([
            Expr::integer(4),
            Expr::mul([Expr::integer(-2), Expr::symbol("epsilon")])
        ])
    );
}

#[test]
fn raw_three_loop_profile_retains_exact_zeta_and_scalar_coefficients() {
    let one = Expr::integer(1);
    let zero = Expr::integer(0);
    let profile = on_profile(&one, &one, &zero);
    let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
    let expected = Expr::add([
        Expr::from_normalized_rational(ratio(371, 24)),
        Expr::mul([Expr::integer(12), zeta_three]),
    ]);
    assert_eq!(profile.beta[0], expected);
    assert_eq!(profile.gamma_phi.as_rational(), Some(&ratio(1, 48)));
    assert_eq!(
        profile.gamma_mass_squared.as_rational(),
        Some(&ratio(11, 3))
    );
}

#[test]
fn raw_three_loop_profile_respects_n_two_coupling_symmetry() {
    let u = Expr::symbol("u");
    let v = Expr::symbol("v");
    let eps = Expr::symbol("epsilon");
    let two = Expr::integer(2);
    let scale = Expr::from_normalized_rational(ratio(3, 2));
    let negate = Expr::integer(-1);
    let raw = cubic_profile(&two, &u, &v, &eps);
    let mix = cubic_profile(
        &two,
        &Expr::add([u.clone(), Expr::mul([scale.clone(), v.clone()])]),
        &Expr::mul([negate.clone(), v]),
        &eps,
    );
    let transformed_beta_u =
        Expr::add([raw.beta[0].clone(), Expr::mul([scale, raw.beta[1].clone()])]);
    let transformed_beta_v = Expr::mul([negate, raw.beta[1].clone()]);
    for (a, b) in [
        (mix.beta[0].clone(), transformed_beta_u),
        (mix.beta[1].clone(), transformed_beta_v),
        (mix.gamma_phi, raw.gamma_phi),
        (mix.gamma_mass_squared, raw.gamma_mass_squared),
    ] {
        let difference = Expr::add([a, Expr::mul([Expr::integer(-1), b])]);
        // Treat zeta(3) as an independent algebraic indeterminate, not a numerical approximation.
        #[allow(clippy::mutable_key_type)]
        let replacements = HashMap::from([(
            Expr::apply("zeta", [Expr::integer(3)]),
            Expr::symbol("zeta3"),
        )]);
        let polynomial = symrs_core::substitute(&difference, &replacements).unwrap();
        assert!(
            symrs_algebra::Polynomial::from_expr(&polynomial)
                .unwrap()
                .is_zero()
        );
    }
}

fn assert_at_n(expansion: &EpsilonExpansion, n: i64, expected: [(i64, i64); 3]) {
    let point = HashMap::from([(Symbol::new("n"), ratio(n, 1))]);
    for (coefficient, (num, den)) in expansion.coefficients().iter().zip(expected) {
        assert_eq!(coefficient.evaluate(&point).unwrap(), ratio(num, den));
    }
}

fn q(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(ratio(numerator, denominator))
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
