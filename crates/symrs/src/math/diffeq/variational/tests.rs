use crate::{DomainCondition, Expr, Symbol, differentiate, sin};

use super::{JetSpace, NoetherIdentity, VariationalError, VariationalProblem, neg, sum};

#[test]
fn temporal_euler_lagrange_couples_fields_through_fourth_jets() {
    let jet = space(&["t"], &["u", "v"], &[]);
    let [u, ut, uttt, utttt] = [0, 1, 3, 4].map(|n| q(&jet, "u", &[n]));
    let [vt, vtt, vtttt] = [1, 2, 4].map(|n| q(&jet, "v", &[n]));
    let density = Expr::add([
        Expr::mul([uttt, vt]),
        half_square(vtt),
        Expr::mul([Expr::symbol("t"), ut]),
        square(u.clone()),
    ]);
    let problem = VariationalProblem::new(&jet, 3, density).unwrap();
    assert_eq!(
        problem.euler_lagrange().unwrap(),
        [
            Expr::add([
                Expr::mul([Expr::integer(2), u]),
                Expr::integer(-1),
                neg(vtttt.clone())
            ]),
            Expr::add([neg(utttt), vtttt]),
        ]
    );
}

#[test]
fn symmetric_spatial_jets_are_counted_once_in_three_dimensions() {
    let jet = space(&["x", "y", "z"], &["u", "v"], &["a"]);
    let uxy = q(&jet, "u", &[1, 1, 0]);
    let vz = q(&jet, "v", &[0, 0, 1]);
    let uxxz = q(&jet, "u", &[2, 0, 1]);
    let density = Expr::add([Expr::mul([uxy, vz]), half_square(uxxz)]);
    let problem = VariationalProblem::new(&jet, 3, density).unwrap();
    assert_eq!(
        problem.euler_lagrange().unwrap(),
        [
            Expr::add([q(&jet, "v", &[1, 1, 1]), neg(q(&jet, "u", &[4, 0, 2]))]),
            neg(q(&jet, "u", &[1, 1, 1])),
        ]
    );
    let uy = q(&jet, "u", &[0, 1, 0]);
    let total = jet.total_derivative(&uy, &[2, 0, 1]).unwrap();
    let z_first = jet.total_derivative(&uy, &[0, 0, 1]).unwrap();
    assert_eq!(total, q(&jet, "u", &[2, 1, 1]));
    assert_eq!(total, jet.total_derivative(&z_first, &[2, 0, 0]).unwrap());
    assert_eq!(
        jet.total_derivative(&Expr::symbol("a"), &[1, 0, 0])
            .unwrap(),
        Expr::integer(0)
    );
    assert!(matches!(
        problem.endpoint_terms(),
        Err(VariationalError::NotTemporal)
    ));
}

#[test]
fn natural_and_moving_endpoint_terms_are_actual_endpoint_covectors() {
    let jet = space(&["t"], &["u", "v"], &[]);
    let [ut, utt] = [1, 2].map(|n| q(&jet, "u", &[n]));
    let [vt, vtt, vttt] = [1, 2, 3].map(|n| q(&jet, "v", &[n]));
    let density = Expr::add([
        Expr::mul([utt.clone(), vt.clone()]),
        half_square(vtt.clone()),
        half_square(ut.clone()),
    ]);
    let problem = VariationalProblem::new(&jet, 2, density.clone()).unwrap();
    let endpoint = problem.endpoint_terms().unwrap();
    let pu = Expr::add([ut.clone(), neg(vtt.clone())]);
    let pv = Expr::add([utt.clone(), neg(vttt)]);
    assert_eq!(
        endpoint.momenta(),
        &[vec![pu.clone(), vt.clone()], vec![pv, vtt.clone()]]
    );
    let fixed_time = endpoint
        .transversality(
            &Expr::integer(0),
            &[
                vec![Expr::integer(1), Expr::integer(0)],
                vec![Expr::integer(0), Expr::integer(0)],
            ],
        )
        .unwrap();
    assert_eq!(fixed_time, pu);
    let fixed_jets = endpoint
        .transversality(
            &Expr::integer(1),
            &[vec![Expr::integer(0); 2], vec![Expr::integer(0); 2]],
        )
        .unwrap();
    assert_eq!(&fixed_jets, endpoint.time_coefficient());
    let along_curve = endpoint
        .transversality(&Expr::integer(1), &[vec![ut, utt], vec![vt, vtt]])
        .unwrap();
    assert_eq!(along_curve, density);
}

#[test]
fn zero_order_density_has_no_endpoint_momenta_and_declared_order_controls_legendre() {
    let jet = space(&["t"], &["q"], &[]);
    let field = q(&jet, "q", &[0]);
    let density = half_square(field.clone());
    let problem = VariationalProblem::new(&jet, 0, density.clone()).unwrap();
    assert_eq!(problem.euler_lagrange().unwrap(), [field]);
    let endpoint = problem.endpoint_terms().unwrap();
    assert!(endpoint.momenta()[0].is_empty());
    assert_eq!(endpoint.time_coefficient(), &density);
    assert_eq!(
        problem.legendre_matrix(&[Expr::integer(1)]).unwrap()[(0, 0)],
        Expr::integer(1)
    );
    let degenerate = VariationalProblem::new(&jet, 1, density).unwrap();
    assert_eq!(
        degenerate.legendre_matrix(&[Expr::integer(1)]).unwrap()[(0, 0)],
        Expr::integer(0)
    );
}

#[test]
fn isoperimetric_augmentation_keeps_multipliers_constant() {
    let jet = space(&["t"], &["q"], &["lambda", "mu"]);
    let field = q(&jet, "q", &[0]);
    let problem = VariationalProblem::new(&jet, 1, half_square(q(&jet, "q", &[1]))).unwrap();
    let lambda = Symbol::new("lambda");
    let mu = Symbol::new("mu");
    let augmented = problem
        .isoperimetric_augmentation(&[
            (lambda.clone(), field.clone()),
            (mu, half_square(field.clone())),
        ])
        .unwrap();
    assert_eq!(
        augmented.euler_lagrange().unwrap(),
        [Expr::add([
            neg(q(&jet, "q", &[2])),
            Expr::symbol("lambda"),
            Expr::mul([Expr::symbol("mu"), field.clone()])
        ])]
    );
    assert!(matches!(
        problem.isoperimetric_augmentation(&[
            (lambda.clone(), field.clone()),
            (lambda.clone(), field)
        ]),
        Err(VariationalError::InvalidMultiplier(_))
    ));
    assert!(matches!(
        problem.isoperimetric_augmentation(&[(lambda, Expr::symbol("lambda"))]),
        Err(VariationalError::InvalidMultiplier(_))
    ));
}

#[test]
fn noether_certifies_higher_order_time_translation() {
    let jet = space(&["t"], &["q"], &[]);
    let [q1, q2, q3, q4] = [1, 2, 3, 4].map(|order| q(&jet, "q", &[order]));
    let density = Expr::add([half_square(q2.clone()), half_square(q1.clone())]);
    let problem = VariationalProblem::new(&jet, 2, density).unwrap();
    let current = problem
        .noether_current(&[Expr::integer(1)], &[Expr::integer(0)], None)
        .unwrap();
    assert_eq!(current.characteristic(), &[neg(q1.clone())]);
    assert_eq!(
        current.components(),
        &[Expr::add([
            Expr::mul([q1.clone(), q3]),
            neg(half_square(q1.clone())),
            neg(half_square(q2.clone()))
        ])]
    );
    let derivative = jet
        .total_derivative(&current.components()[0], &[1])
        .unwrap();
    let expected = Expr::add([Expr::mul([q1.clone(), q4]), neg(Expr::mul([q1, q2]))]);
    assert_eq!(crate::transformer::expand(&derivative).unwrap(), expected);
}

#[test]
fn noether_certifies_mixed_jets_off_shell_in_both_axes() {
    let jet = space(&["x", "y"], &["u"], &[]);
    let ux = q(&jet, "u", &[1, 0]);
    let uxy = q(&jet, "u", &[1, 1]);
    let uxxy = q(&jet, "u", &[2, 1]);
    let uxxyy = q(&jet, "u", &[2, 2]);
    let problem = VariationalProblem::new(&jet, 2, half_square(uxy.clone())).unwrap();
    let current = problem
        .noether_current(
            &[Expr::integer(1), Expr::integer(0)],
            &[Expr::integer(0)],
            None,
        )
        .unwrap();
    assert_eq!(
        current.components(),
        &[neg(half_square(uxy)), Expr::mul([ux.clone(), uxxy])]
    );
    assert_eq!(
        sum([
            jet.total_derivative(&current.components()[0], &[1, 0])
                .unwrap(),
            jet.total_derivative(&current.components()[1], &[0, 1])
                .unwrap(),
        ]),
        Expr::mul([ux, uxxyy])
    );
}

#[test]
fn noether_requires_the_supplied_divergence_and_preserves_partial_domains() {
    let jet = space(&["t"], &["q"], &["m"]);
    let q0 = q(&jet, "q", &[0]);
    let q1 = q(&jet, "q", &[1]);
    let m = Expr::symbol("m");
    let inverse = Expr::pow(m.clone(), -1).unwrap();
    let density = Expr::mul([half_square(q1.clone()), inverse.clone()]);
    let problem = VariationalProblem::new(&jet, 1, density).unwrap();
    let vertical = [Expr::symbol("t")];
    let base = [Expr::integer(0)];
    assert!(matches!(
        problem.noether_current(&base, &vertical, None),
        Err(VariationalError::UncertifiedNoether {
            identity: NoetherIdentity::Infinitesimal,
            ..
        })
    ));
    let boundary = [Expr::mul([q0.clone(), inverse.clone()])];
    let current = problem
        .noether_current(&base, &vertical, Some(&boundary))
        .unwrap();
    assert!(
        current
            .domain_conditions()
            .contains(&DomainCondition::NonZero(m))
    );
    assert_eq!(
        current.components(),
        &[Expr::add([
            Expr::mul([vertical[0].clone(), q1, inverse]),
            neg(boundary[0].clone())
        ])]
    );
}

#[test]
fn noether_handles_direct_elementary_cancellation() {
    let jet = space(&["t"], &["q"], &[]);
    let density = sin(q(&jet, "q", &[0]));
    let problem = VariationalProblem::new(&jet, 0, density.clone()).unwrap();
    let current = problem
        .noether_current(&[Expr::integer(1)], &[Expr::integer(0)], None)
        .unwrap();
    assert_eq!(current.components(), &[density]);
}

#[test]
fn bilinear_second_variation_and_jacobi_include_variable_coefficients() {
    let jet = space(&["t"], &["u", "v", "eta", "zeta"], &[]);
    let eta = |n| q(&jet, "eta", &[n]);
    let zeta = |n| q(&jet, "zeta", &[n]);
    let zero = Expr::integer(0);
    let t = Expr::symbol("t");
    let density = Expr::add([
        Expr::mul([t.clone(), half_square(q(&jet, "u", &[2]))]),
        Expr::mul([q(&jet, "u", &[1]), q(&jet, "v", &[1])]),
        half_square(q(&jet, "u", &[0])),
    ]);
    let problem = VariationalProblem::new(&jet, 2, density).unwrap();
    let left = [eta(0), zero.clone(), zero.clone(), zero.clone()];
    let right = [zero.clone(), zeta(0), zero.clone(), zero.clone()];
    let cross = Expr::mul([eta(1), zeta(1)]);
    assert_eq!(problem.second_variation(&left, &right).unwrap(), cross);
    assert_eq!(problem.second_variation(&right, &left).unwrap(), cross);
    assert_eq!(
        problem.second_variation(&left, &left).unwrap(),
        Expr::add([square(eta(0)), Expr::mul([t.clone(), square(eta(2))])])
    );
    let both = [eta(0), zeta(0), zero.clone(), zero.clone()];
    assert_eq!(
        problem.jacobi(&both).unwrap(),
        [
            Expr::add([
                eta(0),
                neg(zeta(2)),
                Expr::mul([t, eta(4)]),
                Expr::mul([Expr::integer(2), eta(3)])
            ]),
            neg(eta(2)),
            zero.clone(),
            zero,
        ]
    );
}

#[test]
fn spatial_legendre_matrix_retains_mixed_field_and_covector_factors() {
    let jet = space(&["x", "y"], &["u", "v"], &["a", "b"]);
    let density = Expr::add([
        Expr::mul([q(&jet, "u", &[1, 1]), q(&jet, "v", &[1, 1])]),
        square(q(&jet, "u", &[2, 0])),
    ]);
    let problem = VariationalProblem::new(&jet, 2, density).unwrap();
    let [a, b] = [Expr::symbol("a"), Expr::symbol("b")];
    let matrix = problem.legendre_matrix(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(matrix.shape(), (2, 2));
    assert_eq!(
        matrix[(0, 0)],
        Expr::mul([Expr::integer(2), Expr::pow(a.clone(), 4).unwrap()])
    );
    assert_eq!(matrix[(0, 1)], Expr::mul([square(a), square(b)]));
    assert_eq!(matrix[(0, 1)], matrix[(1, 0)]);
    assert_eq!(matrix[(1, 1)], Expr::integer(0));
}

#[test]
fn legendre_nonnegativity_gives_pointwise_three_valued_decisions() {
    use crate::{Assumptions, Predicate, PredicateDecision};
    let jet = space(&["t"], &["q"], &["k"]);
    let k = Expr::symbol("k");
    let density = Expr::mul([k.clone(), half_square(q(&jet, "q", &[1]))]);
    let problem = VariationalProblem::new(&jet, 1, density).unwrap();
    let one = [Expr::integer(1)];
    let decide = |facts: &Assumptions| problem.legendre_nonnegativity(&one, &one, facts).unwrap();
    let mut positive = Assumptions::new();
    assert_eq!(decide(&positive), PredicateDecision::Unknown);
    positive
        .assume(Predicate::positive(k.clone()), true)
        .unwrap();
    assert_eq!(decide(&positive), PredicateDecision::True);
    let mut negative = Assumptions::new();
    negative.assume(Predicate::negative(k), true).unwrap();
    assert_eq!(decide(&negative), PredicateDecision::False);
}

#[test]
fn public_boundaries_reject_malformed_or_undeclared_coordinates() {
    assert!(matches!(
        JetSpace::new(vec![], vec![Symbol::new("q")], vec![]),
        Err(VariationalError::EmptyJetLayout)
    ));
    assert!(matches!(
        JetSpace::new(vec![Symbol::new("t")], vec![Symbol::new("t")], vec![]),
        Err(VariationalError::InvalidLayoutSymbol(_))
    ));
    assert!(matches!(
        JetSpace::new(
            vec![Symbol::new("t")],
            vec![Symbol::new("u")],
            vec![Symbol::new("u__jet_1")]
        ),
        Err(VariationalError::InvalidLayoutSymbol(_))
    ));
    let jet = space(&["t"], &["q"], &[]);
    assert!(matches!(
        jet.coordinate(&Symbol::new("oops"), &[1]),
        Err(VariationalError::UnknownField(_))
    ));
    assert!(matches!(
        jet.total_derivative(&Expr::symbol("q"), &[1, 1]),
        Err(VariationalError::Dimension { .. })
    ));
    assert!(matches!(
        VariationalProblem::new(&jet, 1, q(&jet, "q", &[2])),
        Err(VariationalError::JetOrder {
            order: 2,
            maximum: 1,
            ..
        })
    ));
    let guarded =
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol("unknown")));
    assert!(matches!(
        VariationalProblem::new(&jet, 0, guarded),
        Err(VariationalError::UnknownVariable(_))
    ));
    assert!(matches!(
        VariationalProblem::new(&jet, 1, Expr::symbol("q__jet_01")),
        Err(VariationalError::UnknownVariable(_))
    ));
    assert!(matches!(
        jet.total_derivative(&q(&jet, "q", &[usize::MAX]), &[1]),
        Err(VariationalError::OrderOverflow)
    ));
    let problem = VariationalProblem::new(&jet, 1, q(&jet, "q", &[0])).unwrap();
    assert!(matches!(
        problem.jacobi(&[]),
        Err(VariationalError::Dimension { .. })
    ));
    assert!(matches!(
        problem.noether_current(&[q(&jet, "q", &[1])], &[Expr::integer(0)], None),
        Err(VariationalError::JetOrder { .. })
    ));
}

#[test]
fn jets_in_domain_only_are_validated_without_spurious_derivatives() {
    let jet = space(&["t"], &["q"], &[]);
    let q0 = q(&jet, "q", &[0]);
    let q1 = q(&jet, "q", &[1]);
    let guard = DomainCondition::NonZero(q1.clone());
    let density = q0.clone().with_domain_condition(guard.clone());
    let problem = VariationalProblem::new(&jet, 1, density.clone()).unwrap();
    assert_eq!(
        jet.total_derivative(&density, &[1]).unwrap(),
        q1.with_domain_condition(guard.clone())
    );
    assert_eq!(
        problem.euler_lagrange().unwrap(),
        [differentiate(&density, q0.as_symbol().unwrap()).unwrap()]
    );
}

fn space(axes: &[&str], fields: &[&str], parameters: &[&str]) -> JetSpace {
    let symbols = |names: &[&str]| names.iter().map(|name| Symbol::new(*name)).collect();
    JetSpace::new(symbols(axes), symbols(fields), symbols(parameters)).unwrap()
}

fn q(jet: &JetSpace, field: &str, orders: &[usize]) -> Expr {
    jet.coordinate(&Symbol::new(field), orders).unwrap()
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).unwrap()
}

fn half_square(value: Expr) -> Expr {
    Expr::mul([Expr::rational(1, 2).unwrap(), square(value)])
}
