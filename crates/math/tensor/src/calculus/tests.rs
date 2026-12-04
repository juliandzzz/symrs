use super::*;
use crate::SignedPermutation;
use Variance::{Contravariant as Up, Covariant as Down};

#[test]
fn graded_leibniz_moves_past_odd_factors_with_the_koszul_sign() {
    let psi = scalar("psi").with_grading(Grading::Fermionic);
    let chi = scalar("chi").with_grading(Grading::Fermionic);
    let p = tensor(&psi, []);
    let q = tensor(&chi, []);
    let input = expression([(1, vec![p.clone().into(), q.clone().into()])]);
    for (grading, sign) in [(Grading::Bosonic, 1), (Grading::Fermionic, -1)] {
        let d = CovariantDerivative::new(Index::covariant("a")).with_grading(grading);
        let dp = CovariantFactor::new(p.clone(), vec![d.clone()]);
        let dq = CovariantFactor::new(q.clone(), vec![d.clone()]);
        assert_eq!(dp.grading(), Grading::Fermionic.combine(grading));
        let expected = expression([
            (1, vec![dp, q.clone().into()]),
            (sign, vec![p.clone().into(), dq]),
        ]);
        let actual = input.differentiate(d).unwrap();
        assert_eq!(canonical(&actual), canonical(&expected));
    }
}

#[test]
fn differentiation_preserves_free_signatures_without_capturing_bound_names() {
    let connection = levi_civita();
    let metric = connection.metric().covariant("b", "c");
    let result = expression([(1, vec![metric.into()])])
        .differentiate(CovariantDerivative::new(Index::covariant("a")))
        .unwrap();
    assert!(result.is_zero());
    assert_eq!(
        result.free_indices(),
        &[
            Index::covariant("a"),
            Index::covariant("b"),
            Index::covariant("c")
        ]
    );
    let vector = TensorHead::unsymmetric("V", vec![Up]);
    let div = expression([(
        1,
        vec![derived(tensor(&vector, [("a", Up)]), [("a", Down)])],
    )]);
    let differentiated = div
        .differentiate(CovariantDerivative::new(Index::covariant("a")))
        .unwrap();
    assert_eq!(differentiated.free_indices(), &[Index::covariant("a")]);
    assert!(!differentiated.is_zero());
}

#[test]
fn torsionful_ricci_identity_acts_with_opposite_signs_on_mixed_slots() {
    let connection = torsionful();
    let x = TensorHead::unsymmetric("X", vec![Up, Down]);
    let q = tensor(&x, [("c", Up), ("d", Down)]);
    let input = expression([(1, vec![q.clone().into()])]);
    let actual = connection
        .commutator(Index::covariant("a"), Index::covariant("b"), &input)
        .unwrap();
    let r = connection.curvature();
    let t = connection.torsion().unwrap();
    let g = connection.metric();
    let expected = expression([
        (
            1,
            vec![
                curvature(r, ["i", "j", "a", "b"]),
                g.contravariant("c", "i").into(),
                tensor(&x, [("j", Up), ("d", Down)]).into(),
            ],
        ),
        (
            -1,
            vec![
                curvature(r, ["i", "d", "a", "b"]),
                g.contravariant("j", "i").into(),
                tensor(&x, [("c", Up), ("j", Down)]).into(),
            ],
        ),
        (
            -1,
            vec![
                tensor(t, [("i", Up), ("a", Down), ("b", Down)]).into(),
                derived(q, [("i", Down)]),
            ],
        ),
    ]);
    assert_eq!(actual, canonical(&expected));
}

#[test]
fn torsionful_ricci_identity_acts_positively_on_both_upper_slots() {
    let connection = torsionful();
    let x = TensorHead::unsymmetric("X", vec![Up, Up]);
    let q = tensor(&x, [("c", Up), ("d", Up)]);
    let actual = connection
        .commutator(
            Index::covariant("a"),
            Index::covariant("b"),
            &expression([(1, vec![q.clone().into()])]),
        )
        .unwrap();
    let r = connection.curvature();
    let g = connection.metric();
    let expected = expression([
        (
            1,
            vec![
                curvature(r, ["i", "j", "a", "b"]),
                g.contravariant("c", "i").into(),
                tensor(&x, [("j", Up), ("d", Up)]).into(),
            ],
        ),
        (
            1,
            vec![
                curvature(r, ["i", "j", "a", "b"]),
                g.contravariant("d", "i").into(),
                tensor(&x, [("c", Up), ("j", Up)]).into(),
            ],
        ),
        (
            -1,
            vec![
                tensor(
                    connection.torsion().unwrap(),
                    [("i", Up), ("a", Down), ("b", Down)],
                )
                .into(),
                derived(q, [("i", Down)]),
            ],
        ),
    ]);
    assert_eq!(actual, canonical(&expected));
}

#[test]
fn ricci_identity_counts_inner_derivative_slots_and_expands_outer_prefixes() {
    let connection = levi_civita();
    let phi = tensor(&scalar("phi"), []);
    let dphi = expression([(1, vec![derived(phi.clone(), [("c", Down)])])]);
    let correction = connection
        .commutator(Index::covariant("b"), Index::covariant("a"), &dphi)
        .unwrap();
    let explicit = expression([(
        -1,
        vec![
            curvature(connection.curvature(), ["i", "c", "b", "a"]),
            connection.metric().contravariant("e", "i").into(),
            derived(phi.clone(), [("e", Down)]),
        ],
    )]);
    assert_eq!(correction, canonical(&explicit));
    let differentiated = correction
        .differentiate(CovariantDerivative::new(Index::covariant("z")))
        .unwrap();
    let difference = expression([
        (
            1,
            vec![derived(
                phi.clone(),
                [("z", Down), ("b", Down), ("a", Down), ("c", Down)],
            )],
        ),
        (
            -1,
            vec![derived(
                phi,
                [("z", Down), ("a", Down), ("b", Down), ("c", Down)],
            )],
        ),
    ]);
    let normal = connection.sort_derivatives(&difference).unwrap();
    assert_eq!(
        normal,
        connection.sort_derivatives(&differentiated).unwrap()
    );
    assert_eq!(normal, connection.sort_derivatives(&normal).unwrap());
}

#[test]
fn derivative_sorting_uses_signed_dummy_stabilizers() {
    let phi = tensor(&scalar("phi"), []);
    let f = TensorHead::new(
        "F",
        vec![Up, Up],
        vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
    )
    .unwrap();
    let fab = tensor(&f, [("a", Up), ("b", Up)]);
    let input = expression([(
        1,
        vec![
            fab.clone().into(),
            derived(phi.clone(), [("a", Down), ("b", Down)]),
        ],
    )]);
    assert!(levi_civita().sort_derivatives(&input).unwrap().is_zero());
    let connection = torsionful();
    let expected = CovariantExpr::new([(
        BigRational::new((-1).into(), 2.into()),
        CovariantTerm::new(vec![
            fab.into(),
            tensor(
                connection.torsion().unwrap(),
                [("e", Up), ("a", Down), ("b", Down)],
            )
            .into(),
            derived(phi, [("e", Down)]),
        ])
        .unwrap(),
    )])
    .unwrap();
    assert_eq!(
        connection.sort_derivatives(&input).unwrap(),
        canonical(&expected)
    );
}

#[test]
fn bianchi_straightens_differentiated_levi_civita_curvature_only() {
    let cyclic = |connection: &CovariantConnection| {
        let r = connection.curvature();
        expression([
            (
                1,
                vec![derived(
                    curvature(r, ["d", "a", "b", "c"]).tensor(),
                    [("e", Down)],
                )],
            ),
            (
                1,
                vec![derived(
                    curvature(r, ["d", "b", "c", "a"]).tensor(),
                    [("e", Down)],
                )],
            ),
            (
                1,
                vec![derived(
                    curvature(r, ["d", "c", "a", "b"]).tensor(),
                    [("e", Down)],
                )],
            ),
        ])
    };
    assert!(canonical(&cyclic(&levi_civita())).is_zero());
    assert!(!canonical(&cyclic(&torsionful())).is_zero());

    let differential = |r: &TensorHead| {
        expression([
            (
                1,
                vec![derived(
                    curvature(r, ["d", "e", "b", "c"]).tensor(),
                    [("a", Down)],
                )],
            ),
            (
                1,
                vec![derived(
                    curvature(r, ["d", "e", "c", "a"]).tensor(),
                    [("b", Down)],
                )],
            ),
            (
                1,
                vec![derived(
                    curvature(r, ["d", "e", "a", "b"]).tensor(),
                    [("c", Down)],
                )],
            ),
        ])
    };
    assert!(canonical(&differential(levi_civita().curvature())).is_zero());
    assert!(!canonical(&differential(&TensorHead::riemann("R"))).is_zero());
}

#[test]
fn ibp_normalizes_the_scalar_kinetic_identity_and_keeps_nonzero_actions() {
    let connection = levi_civita();
    let phi = tensor(&scalar("phi"), []);
    let g = connection.metric().contravariant("a", "b");
    let laplacian = vec![
        phi.clone().into(),
        derived(phi.clone(), [("a", Down), ("b", Down)]),
        g.clone().into(),
    ];
    let kinetic = vec![
        derived(phi.clone(), [("a", Down)]),
        derived(phi, [("b", Down)]),
        g.into(),
    ];
    let zero = expression([(1, laplacian.clone()), (1, kinetic.clone())]);
    assert!(connection.normalize_ibp(&zero).unwrap().is_zero());
    let reduced = connection
        .normalize_ibp(&expression([(1, kinetic.clone())]))
        .unwrap();
    assert!(!reduced.is_zero());
    assert_eq!(reduced, connection.normalize_ibp(&reduced).unwrap());
    let moved = connection
        .integrate_by_parts(&expression([(1, laplacian)]), 0, 1)
        .unwrap();
    assert_eq!(moved, canonical(&expression([(-1, kinetic)])));
}

#[test]
fn ibp_uses_the_metric_volume_torsion_trace_with_ricci_sign_convention() {
    let connection = torsionful();
    let j = TensorHead::unsymmetric("J", vec![Up]);
    let div = expression([(1, vec![derived(tensor(&j, [("a", Up)]), [("a", Down)])])]);
    let expected = canonical(&expression([(
        -1,
        vec![
            tensor(
                connection.torsion().unwrap(),
                [("b", Up), ("a", Down), ("b", Down)],
            )
            .into(),
            tensor(&j, [("a", Up)]).into(),
        ],
    )]));
    assert_eq!(connection.integrate_by_parts(&div, 0, 0).unwrap(), expected);
    assert_eq!(connection.normalize_ibp(&div).unwrap(), expected);
    assert!(levi_civita().normalize_ibp(&div).unwrap().is_zero());
}

#[test]
fn ibp_normalizes_crossed_two_form_derivative_contractions() {
    let connection = levi_civita();
    let f = TensorHead::new(
        "F",
        vec![Down, Down],
        vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
    )
    .unwrap();
    let g = connection.metric();
    // (∇_a F_bc)(∇^b F^ac)
    let crossed = expression([(
        1,
        vec![
            derived(tensor(&f, [("b", Down), ("c", Down)]), [("a", Down)]),
            derived(tensor(&f, [("e", Down), ("f", Down)]), [("d", Down)]),
            g.contravariant("b", "d").into(),
            g.contravariant("a", "e").into(),
            g.contravariant("c", "f").into(),
        ],
    )]);
    let moved = connection.integrate_by_parts(&crossed, 0, 0).unwrap();
    let normal = connection.normalize_ibp(&crossed).unwrap();
    assert!(!normal.is_zero());
    assert_eq!(normal, connection.normalize_ibp(&moved).unwrap());
    assert_eq!(normal, connection.normalize_ibp(&normal).unwrap());

    // Integration by parts and the Ricci identity give div(F)^2 − F[∇,∇]F.
    let divergence_squared = CovariantTerm::new(vec![
        derived(tensor(&f, [("v", Down), ("c", Down)]), [("u", Down)]),
        derived(tensor(&f, [("x", Down), ("f", Down)]), [("w", Down)]),
        g.contravariant("u", "v").into(),
        g.contravariant("w", "x").into(),
        g.contravariant("c", "f").into(),
    ])
    .unwrap();
    let target = expression([(1, vec![tensor(&f, [("e", Down), ("f", Down)]).into()])]);
    let commutator = connection
        .commutator(Index::covariant("a"), Index::covariant("d"), &target)
        .unwrap();
    let mut expected = vec![(BigRational::from_integer(1.into()), divergence_squared)];
    for (coefficient, term) in commutator.terms() {
        let factors = term
            .factors()
            .chain([
                tensor(&f, [("b", Down), ("c", Down)]).into(),
                g.contravariant("b", "d").into(),
                g.contravariant("a", "e").into(),
                g.contravariant("c", "f").into(),
            ])
            .collect();
        expected.push((-coefficient, CovariantTerm::new(factors).unwrap()));
    }
    let expected = CovariantExpr::new(expected).unwrap();
    assert_eq!(normal, connection.normalize_ibp(&expected).unwrap());
}

#[test]
fn invalid_selections_and_exhausted_budgets_are_reported() {
    let connection = levi_civita();
    let phi = tensor(&scalar("phi"), []);
    let nonscalar = expression([(1, vec![derived(phi.clone(), [("a", Down)])])]);
    assert_eq!(
        connection.normalize_ibp(&nonscalar),
        Err(TensorError::NonScalarIntegrand)
    );
    let scalar = expression([(1, vec![phi.clone().into()])]);
    assert_eq!(
        connection.integrate_by_parts(&scalar, 0, 0),
        Err(TensorError::MissingDerivative { term: 0, factor: 0 })
    );
    let odd = CovariantDerivative::new(Index::covariant("a")).with_grading(Grading::Fermionic);
    let j = tensor(&TensorHead::unsymmetric("J", vec![Up]), [("a", Up)]);
    let odd_div = expression([(1, vec![CovariantFactor::new(j, vec![odd])])]);
    assert_eq!(
        connection.integrate_by_parts(&odd_div, 0, 0),
        Err(TensorError::OddManifoldDerivative)
    );
    let hessian = expression([(1, vec![derived(phi, [("b", Down), ("a", Down)])])]);
    let limited = connection.with_limits(TensorLimits::new(32, 500, 0));
    assert!(matches!(
        limited.sort_derivatives(&hessian),
        Err(TensorError::LimitExceeded { .. })
    ));
}

fn canonical(expr: &CovariantExpr) -> CovariantExpr {
    expr.canonicalize().unwrap()
}

fn levi_civita() -> CovariantConnection {
    CovariantConnection::torsion_free(TensorMetric::new("g"), "R")
}

fn torsionful() -> CovariantConnection {
    CovariantConnection::torsionful(TensorMetric::new("g"), "R", "T")
}

fn scalar(name: &str) -> TensorHead {
    TensorHead::unsymmetric(name, Vec::new())
}

fn curvature(head: &TensorHead, axes: [&str; 4]) -> CovariantFactor {
    tensor(head, axes.map(|axis| (axis, Down))).into()
}

fn tensor<const N: usize>(head: &TensorHead, axes: [(&str, Variance); N]) -> TensorFactor {
    TensorFactor::new(
        head.clone(),
        axes.into_iter()
            .map(|(name, variance)| Index::new(name, variance))
            .collect(),
    )
    .unwrap()
}

fn derived<const N: usize>(tensor: TensorFactor, prefix: [(&str, Variance); N]) -> CovariantFactor {
    CovariantFactor::new(
        tensor,
        prefix
            .into_iter()
            .map(|(name, variance)| CovariantDerivative::new(Index::new(name, variance)))
            .collect(),
    )
}

fn expression<const N: usize>(terms: [(i64, Vec<CovariantFactor>); N]) -> CovariantExpr {
    CovariantExpr::new(terms.into_iter().map(|(n, factors)| {
        (
            BigRational::from_integer(n.into()),
            CovariantTerm::new(factors).unwrap(),
        )
    }))
    .unwrap()
}
