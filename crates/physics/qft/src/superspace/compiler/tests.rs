use super::*;
use ChiralComponent::{Antifermion, Antiscalar, Auxiliary, Fermion, Scalar};
use KahlerFactor::{Antichiral, CovariantChiral};
use SpinorIndex::{One, Two};

#[test]
fn wess_zumino_compiles_complex_yukawa_and_f_potential() {
    let field = matter("z", 0);
    let action = compile_action(
        std::slice::from_ref(&field),
        &[canonical_kahler(0)],
        &[
            term(1, [(0, 2)]),
            PolynomialTerm::new(Gaussian::imaginary_unit(), [(0, 3)]),
        ],
        None,
    )
    .expect("valid action");
    let on_shell = action.eliminate_auxiliaries().expect("canonical metric");
    let z = component(field.jet(Scalar));
    let zbar = component(field.jet(Antiscalar));
    let three_i = Gaussian::imaginary_unit() * Gaussian::from_integer(3);
    let w_prime = &z.scale(&Gaussian::from_integer(2)) + &z.pow(2).scale(&three_i);
    let wbar_prime =
        &zbar.scale(&Gaussian::from_integer(2)) + &zbar.pow(2).scale(&three_i.conjugate());

    let fermions = [field.jet(Fermion(One)), field.jet(Fermion(Two))];
    let antifermions = [field.jet(Antifermion(One)), field.jet(Antifermion(Two))];
    let kept: BTreeSet<_> = fermions
        .iter()
        .chain(&antifermions)
        .cloned()
        .chain([field.jet(Scalar), field.jet(Antiscalar)])
        .collect();
    // ε^12 = +1 and ψ_input = √2 ψ_phys give ψ_phys^α ψ_phys,α = -ψ_input,1 ψ_input,2.
    let psi_phys_squared = -&(&component(fermions[0].clone()) * &component(fermions[1].clone()));
    let psi_bar_phys_squared =
        &component(antifermions[0].clone()) * &component(antifermions[1].clone());
    let w_second = w_prime.jet_derivative(&field.jet(Scalar));
    let wbar_second = wbar_prime.jet_derivative(&field.jet(Antiscalar));
    let chiral_yukawa = &(&w_second * &psi_phys_squared).scale(&rational(-1, 2));
    let antichiral_yukawa = &(&wbar_second * &psi_bar_phys_squared).scale(&rational(-1, 2));
    let potential = &w_prime * &wbar_prime;
    let expected = &(chiral_yukawa + antichiral_yukawa) - &potential;
    assert_eq!(
        keep_only(on_shell.lagrangian().numerator(), &kept),
        expected
    );
    assert_eq!(
        on_shell.scalar_potential().denominator(),
        &ComponentPolynomial::one()
    );
    assert_eq!(on_shell.scalar_potential().numerator(), &potential);
    assert_eq!(
        on_shell
            .solution(&field.jet(Auxiliary))
            .expect("F solution")
            .numerator(),
        &-&wbar_prime
    );
    assert_stationarity(&action, &on_shell);
}

#[test]
fn sqed_compiles_charge_signed_d_potential_and_minimal_vector_coupling() {
    let fields = [matter("plus", 1), matter("minus", -1)];
    let gauge = AbelianGauge::new("em", integer(2))
        .with_kinetic_coefficient(Gaussian::from_integer(3))
        .with_fayet_iliopoulos(BigRational::new(7.into(), 5.into()));
    let action = compile_action(
        &fields,
        &[canonical_kahler(0), canonical_kahler(1)],
        &[],
        Some(&gauge),
    )
    .expect("valid action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("nonsingular auxiliary Hessian");
    let plus = scalar_norm(&fields[0]);
    let minus = scalar_norm(&fields[1]);
    let moment = &(&plus - &minus).scale(&Gaussian::from_integer(2))
        + &ComponentPolynomial::constant(rational(7, 5));
    let expected = moment.pow(2).scale(&rational(1, 6));
    assert_eq!(
        on_shell.scalar_potential().denominator(),
        &ComponentPolynomial::one()
    );
    assert_eq!(on_shell.scalar_potential().numerator(), &expected);
    assert_eq!(
        on_shell
            .solution(&gauge.jet(VectorComponent::Auxiliary))
            .expect("D solution")
            .numerator(),
        &moment.scale(&rational(-1, 3)),
    );
    let v0 = gauge.jet(VectorComponent::Potential(LorentzIndex::Time));
    let phi = fields[0].jet(Scalar);
    let bar = fields[0].jet(Antiscalar);
    let dt_phi = phi.derivative(LorentzIndex::Time);
    let keep = BTreeSet::from([v0.clone(), phi, bar.clone(), dt_phi.clone()]);
    let quadratic = &component(v0.clone()).pow(2) * &plus.scale(&Gaussian::from_integer(4));
    let linear = (&component(v0) * &(&component(bar) * &component(dt_phi)))
        .scale(&(Gaussian::from_integer(-2) * Gaussian::imaginary_unit()));
    assert_eq!(keep_only(action.lagrangian(), &keep), &quadratic + &linear);
    assert_stationarity(&action, &on_shell);
}

#[test]
fn vector_kinetic_action_projects_the_minkowski_maxwell_norm() {
    let gauge = AbelianGauge::new("pure", integer(1));
    let action = compile_action(&[], &[], &[], Some(&gauge)).expect("valid pure gauge action");
    let mut keep = BTreeSet::new();
    let mut maxwell = ComponentPolynomial::zero();
    for (i, mu) in LorentzIndex::ALL.into_iter().enumerate() {
        for nu in LorentzIndex::ALL.into_iter().skip(i + 1) {
            let d_mu_v_nu = gauge.jet(VectorComponent::Potential(nu)).derivative(mu);
            let d_nu_v_mu = gauge.jet(VectorComponent::Potential(mu)).derivative(nu);
            keep.extend([d_mu_v_nu.clone(), d_nu_v_mu.clone()]);
            let f = &component(d_mu_v_nu) - &component(d_nu_v_mu);
            maxwell += &f
                .pow(2)
                .scale(&rational(if mu == LorentzIndex::Time { 1 } else { -1 }, 2));
        }
    }
    assert_eq!(keep_only(action.lagrangian(), &keep), maxwell);
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("nonzero D kinetic term");
    assert!(on_shell.scalar_potential().numerator().is_zero());
}

#[test]
fn nonconstant_kahler_metric_retains_domain_and_fermionic_auxiliary_sources() {
    let field = matter("curved", 0);
    let action = compile_action(
        std::slice::from_ref(&field),
        &[
            canonical_kahler(0),
            term(1, [(Antichiral(0), 2), (CovariantChiral(0), 2)]),
        ],
        &[term(1, [(0, 1)])],
        None,
    )
    .expect("valid action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("generically nonzero metric");
    let metric =
        &ComponentPolynomial::one() + &scalar_norm(&field).scale(&Gaussian::from_integer(4));
    let potential = on_shell.scalar_potential();
    assert_ne!(potential.denominator(), &ComponentPolynomial::one());
    assert_eq!(&(potential.numerator() * &metric), potential.denominator());

    let f_solution = on_shell
        .solution(&field.jet(Auxiliary))
        .expect("F solution");
    let fermion_pair = &component(field.jet(Fermion(One))) * &component(field.jet(Fermion(Two)));
    let source = &ComponentPolynomial::one()
        + &(&component(field.jet(Antiscalar)) * &fermion_pair).scale(&Gaussian::from_integer(2));
    assert_eq!(
        &(f_solution.numerator() * &metric),
        &-&(f_solution.denominator() * &source)
    );
    assert_stationarity(&action, &on_shell);
}

#[test]
fn mixed_quartic_kahler_potential_inverts_the_coupled_field_dependent_metric() {
    let fields = [matter("x", 0), matter("y", 0)];
    let quartic = term(
        1,
        [
            (Antichiral(0), 1),
            (CovariantChiral(0), 1),
            (Antichiral(1), 1),
            (CovariantChiral(1), 1),
        ],
    );
    let action = compile_action(
        &fields,
        &[canonical_kahler(0), canonical_kahler(1), quartic],
        &[term(2, [(0, 1)]), term(3, [(1, 1)])],
        None,
    )
    .expect("valid action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("generically invertible mixed metric");
    let rx = scalar_norm(&fields[0]);
    let ry = scalar_norm(&fields[1]);
    let one = ComponentPolynomial::one();
    let metric_det = &(&one + &rx) + &ry;
    let xbar_y = &component(fields[0].jet(Antiscalar)) * &component(fields[1].jet(Scalar));
    let ybar_x = &component(fields[1].jet(Antiscalar)) * &component(fields[0].jet(Scalar));
    let diagonal = &(&one + &rx).scale(&Gaussian::from_integer(4))
        + &(&one + &ry).scale(&Gaussian::from_integer(9));
    let expected_numerator = &diagonal - &(&xbar_y + &ybar_x).scale(&Gaussian::from_integer(6));
    let potential = on_shell.scalar_potential();
    assert_eq!(
        potential.numerator() * &metric_det,
        potential.denominator() * &expected_numerator
    );
    assert_stationarity(&action, &on_shell);
}

#[test]
fn coupled_auxiliaries_solve_without_requiring_diagonal_metric_entries() {
    let fields = [matter("x", 0), matter("y", 0)];
    let action = compile_action(
        &fields,
        &[
            term(1, [(Antichiral(0), 1), (CovariantChiral(1), 1)]),
            term(1, [(Antichiral(1), 1), (CovariantChiral(0), 1)]),
        ],
        &[term(2, [(0, 1)]), term(3, [(1, 1)])],
        None,
    )
    .expect("valid action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("invertible antidiagonal metric");
    assert_eq!(
        on_shell.scalar_potential().numerator(),
        &ComponentPolynomial::constant(Gaussian::from_integer(12))
    );
    assert_eq!(
        on_shell.scalar_potential().denominator(),
        &ComponentPolynomial::one()
    );
    assert_stationarity(&action, &on_shell);
}

#[test]
fn identically_singular_metrics_do_not_produce_an_on_shell_action() {
    let field = matter("nondynamical", 0);
    let action =
        compile_action(&[field], &[], &[term(1, [(0, 1)])], None).expect("valid off-shell action");
    assert!(matches!(
        action.eliminate_auxiliaries(),
        Err(CompilerError::SingularAuxiliaryHessian)
    ));
}

#[test]
fn unregistered_component_labels_are_rejected() {
    let field = matter("same", 0);
    assert!(matches!(
        compile_action(&[field.clone(), field.clone()], &[], &[], None),
        Err(CompilerError::DuplicateMultiplet(name)) if name == "same",
    ));
    assert!(matches!(
        compile_action(&[field], &[canonical_kahler(1)], &[], None),
        Err(CompilerError::UnknownMultiplet(1)),
    ));
}

#[test]
fn empty_action_needs_no_auxiliary_localization() {
    let action = compile_action(&[], &[], &[], None).expect("empty action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("no equations to solve");
    assert!(on_shell.lagrangian().numerator().is_zero());
    assert_eq!(
        on_shell.lagrangian().denominator(),
        &ComponentPolynomial::one()
    );
}

#[test]
fn vanishing_scalar_potential_does_not_restore_singular_metrics_to_the_domain() {
    let action = compile_action(
        &[matter("curved", 0)],
        &[term(1, [(Antichiral(0), 2), (CovariantChiral(0), 2)])],
        &[],
        None,
    )
    .expect("valid action");
    let on_shell = action
        .eliminate_auxiliaries()
        .expect("metric invertible away from zero");
    let potential = on_shell.scalar_potential();
    assert!(potential.numerator().is_zero());
    assert_ne!(potential.denominator(), &ComponentPolynomial::one());
    assert_stationarity(&action, &on_shell);
}

fn assert_stationarity(action: &OffShellAction, on_shell: &OnShellAction) {
    assert_reinsertion(action, on_shell);

    for auxiliary in &action.auxiliaries {
        let gradient = action.lagrangian().jet_derivative(auxiliary);
        let mut source = gradient.clone();
        let mut substituted = ComponentPolynomial::zero();
        for other in &action.auxiliaries {
            let hessian = gradient.jet_derivative(other);
            source = &source - &(&hessian * &component(other.clone()));
            let solution = on_shell
                .solution(other)
                .expect("each auxiliary has a solution");
            substituted += &(&hessian * solution.numerator());
        }
        substituted += &(&source * on_shell.lagrangian().denominator());
        assert!(
            substituted.is_zero(),
            "nonzero substituted gradient for {auxiliary:?}: {substituted:?}"
        );
    }
}

fn assert_reinsertion(action: &OffShellAction, on_shell: &OnShellAction) {
    let localized = on_shell.lagrangian();
    let mut substituted = ComponentPolynomial::zero();
    for (m, coefficient) in action.lagrangian().terms() {
        let mut numerator = ComponentPolynomial::constant(coefficient.clone());
        let mut auxiliary_degree = 0;
        for (jet, power) in m.factors() {
            let power = usize::try_from(power).expect("small test exponent");
            if let Some(solution) = on_shell.solution(jet) {
                assert_eq!(solution.denominator(), localized.denominator());
                numerator = &numerator * &solution.numerator().pow(power);
                auxiliary_degree += power;
            } else {
                numerator = &numerator * &component(jet.clone()).pow(power);
            }
        }
        substituted += &(&numerator * &localized.denominator().pow(2 - auxiliary_degree));
    }
    assert_eq!(substituted, localized.denominator() * localized.numerator());
}

fn keep_only(polynomial: &ComponentPolynomial, kept: &BTreeSet<Jet>) -> ComponentPolynomial {
    let mut result = ComponentPolynomial::zero();
    for (monomial, coefficient) in polynomial.terms() {
        if monomial.factors().all(|(jet, _)| kept.contains(jet)) {
            result += &ComponentPolynomial::from_term(coefficient.clone(), monomial.clone());
        }
    }
    result
}

fn scalar_norm(field: &ChiralMultiplet) -> ComponentPolynomial {
    &component(field.jet(Scalar)) * &component(field.jet(Antiscalar))
}

fn component(jet: Jet) -> ComponentPolynomial {
    ComponentPolynomial::jet(jet)
}

fn canonical_kahler(index: usize) -> PolynomialTerm<KahlerFactor> {
    term(1, [(Antichiral(index), 1), (CovariantChiral(index), 1)])
}

fn term<V, const N: usize>(coefficient: i64, factors: [(V, usize); N]) -> PolynomialTerm<V> {
    PolynomialTerm::new(Gaussian::from_integer(coefficient), factors)
}

fn matter(name: &str, charge: i64) -> ChiralMultiplet {
    ChiralMultiplet::new(name, integer(charge))
}

fn integer(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
