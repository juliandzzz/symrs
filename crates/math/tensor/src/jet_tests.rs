//! Integration by parts and canonical forms of covariant jets.

use super::*;
use num_rational::BigRational;
use num_traits::One;

fn levi_civita() -> CovariantConnection {
    CovariantConnection::torsion_free(TensorMetric::new("g"), "R")
}

fn kinetic(pairs: usize, undifferentiated: usize, ricci: bool) -> CovariantExpr {
    let phi = TensorFactor::new(TensorHead::unsymmetric("phi", vec![]), vec![]).unwrap();
    let metric = TensorMetric::new("g");
    let mut factors = vec![CovariantFactor::from(phi.clone()); undifferentiated];
    for i in 0..pairs {
        let (a, b) = (format!("a{i}"), format!("b{i}"));
        for name in [&a, &b] {
            factors.push(CovariantFactor::new(
                phi.clone(),
                vec![CovariantDerivative::new(Index::covariant(name.as_str()))],
            ));
        }
        factors.push(metric.contravariant(&a, &b).into());
    }
    if ricci {
        let scalar = curvature_graph("0101", &[], None);
        factors.extend(scalar.terms().next().unwrap().1.factors());
    }
    CovariantExpr::new([(BigRational::one(), CovariantTerm::new(factors).unwrap())]).unwrap()
}

#[test]
fn ibp_resolves_mixed_divergences_before_expanding_ricci_orbits() {
    let connection = levi_civita();
    let factor = |name: &str, indices: Vec<Index>, derivatives: &[&str]| {
        let head = TensorHead::unsymmetric(name, indices.iter().map(Index::variance).collect());
        let base = TensorFactor::new(head, indices).unwrap();
        let prefix = derivatives
            .iter()
            .map(|&x| CovariantDerivative::new(Index::covariant(x)))
            .collect();
        CovariantFactor::new(base, prefix)
    };
    let upper = |name: &str, x: &str| factor(name, vec![Index::contravariant(x)], &[]);
    let lower = |prefix: &[&str]| factor("W", vec![Index::covariant("b")], prefix);
    let term = |n: i64, factors| {
        (
            symrs::Expr::integer(n),
            CovariantTerm::new(factors).unwrap(),
        )
    };
    let prefix = ["p3", "p2", "p1", "p0"];
    let vector = lower(&prefix);
    let mut factors = vec![
        upper("V", "mu"),
        factor("S", vec![], &[]),
        vector.clone(),
        upper("Y", "b"),
    ];
    for (i, label) in prefix.iter().enumerate() {
        factors.push(upper(&format!("X{i}"), label));
    }
    let mut crossed = factors.clone();
    crossed[2] = lower(&["p1", "p2", "p0", "p3"]);
    crossed.reverse();
    let limited = connection
        .clone()
        .with_limits(TensorLimits::unbounded().with_relation_steps(4096));
    for current in [
        CovariantExpr::new([term(1, factors.clone())]).unwrap(),
        CovariantExpr::new([term(2, factors), term(-3, crossed)]).unwrap(),
    ] {
        let divergence = current
            .differentiate(CovariantDerivative::new(Index::covariant("mu")))
            .unwrap();
        assert!(!divergence.is_zero() && divergence.free_indices().is_empty());
        assert!(limited.normalize_ibp(&divergence).unwrap().is_zero());
    }

    let jet = CovariantExpr::new([term(1, vec![vector])]).unwrap();
    let commutator = |a: &str, b: &str| {
        connection
            .commutator(Index::covariant(a), Index::covariant(b), &jet)
            .unwrap()
    };
    let ab = commutator("r", "s");
    let ba = commutator("s", "r");
    assert!(!ab.is_zero());
    assert_eq!(ab.free_indices().len(), prefix.len() + 3);
    let sum =
        CovariantExpr::new(ab.terms().chain(ba.terms()).map(|(q, t)| (q.clone(), t))).unwrap();
    assert!(sum.canonicalize().unwrap().is_zero());
    let sorted = connection.sort_derivatives(&jet).unwrap();
    assert_eq!(
        connection
            .sort_derivatives(&sorted)
            .unwrap()
            .canonicalize()
            .unwrap(),
        sorted.canonicalize().unwrap()
    );
}

#[test]
fn ibp_pairing_certificate_respects_the_quadratic_boundary_and_head_order() {
    // With only two factors, conservation forces the two momenta to be
    // opposite: a trace-free symbol no longer witnesses independence.
    let quadratic = curvature_graph("0123012344", &[1, 1], None);
    let normal = levi_civita().normalize_ibp(&quadratic).unwrap();
    assert_eq!(normal.terms().len(), 4);
    assert_ne!(normal, quadratic.canonicalize().unwrap());

    // g precedes phi, whereas it follows R in the curvature examples.
    let connection = levi_civita().with_limits(TensorLimits::unbounded().with_relation_steps(0));
    let square = kinetic(2, 0, false);
    assert_eq!(connection.normalize_ibp(&square).unwrap().terms().len(), 1);
}

fn check_graded_sum(jet: &CovariantExpr, other: &CovariantExpr, steps: usize) {
    let limits = TensorLimits::unbounded();
    let top = levi_civita()
        .with_limits(limits.with_relation_steps(0))
        .normalize_ibp(jet)
        .unwrap();
    let connection = levi_civita().with_limits(limits.with_relation_steps(steps));
    let lower = connection.normalize_ibp(other).unwrap();
    assert!(!lower.is_zero());
    let sum = CovariantExpr::new(
        other
            .terms()
            .chain(jet.terms())
            .map(|(q, t)| (q.clone(), t)),
    )
    .unwrap();
    let result = connection.normalize_ibp(&sum).unwrap();
    assert_eq!(
        result.terms().len(),
        top.terms().len() + lower.terms().len()
    );
    for term in top.terms().chain(lower.terms()) {
        assert!(result.terms().any(|entry| entry == term));
    }
}

#[test]
fn ibp_distinguishes_field_multiplicities_at_equal_weight_and_order() {
    // The odd jet has no even divergence or commutator. It shares the
    // field name and grade of (∇φ·∇φ)², but contains φ once, not four times.
    let phi = TensorFactor::new(TensorHead::unsymmetric("phi", vec![]), vec![]).unwrap();
    let prefix = ["a", "b", "c", "d"].map(|name| {
        CovariantDerivative::new(Index::covariant(name)).with_grading(Grading::Fermionic)
    });
    let metric = TensorMetric::new("g");
    let term = CovariantTerm::new(vec![
        CovariantFactor::new(phi, prefix.into()),
        metric.contravariant("a", "b").into(),
        metric.contravariant("c", "d").into(),
    ])
    .unwrap();
    let odd = CovariantExpr::new([(BigRational::one(), term)]).unwrap();
    check_graded_sum(&kinetic(2, 0, false), &odd, 0);
}

#[test]
fn ibp_ordinary_fields_do_not_expand_paired_curvature_jets() {
    for (word, orders) in [
        ("01230123456745678899", &[1; 4][..]),
        ("012301234567456789ab89abcdefcdefgghhiijj", &[1; 8][..]),
    ] {
        let jet = curvature_graph(word, orders, None);
        check_graded_sum(&jet, &kinetic(1, 0, false), 32);
        check_graded_sum(&jet, &kinetic(1, 1, false), 32);
        check_graded_sum(&jet, &kinetic(1, 0, true), 4096);
        check_graded_sum(&jet, &kinetic(2, 1, false), 512);
    }
}

#[test]
fn ibp_peels_leading_pairs_inside_a_single_weight_sector() {
    // Same weight 2 #R + #∇. Only the algebraic Bianchi row of each
    // scalar curvature is affordable, not a single differentiated jet.
    let quartic = curvature_graph("01230123456745678899", &[1; 4], None);
    let sextic = curvature_graph("01012323454567678989abab", &[], None);
    check_graded_sum(&quartic, &sextic, 6 * 3);

    // Three successive grades at weight 24, including partially
    // differentiated curvature products in the middle grade.
    let octic = curvature_graph("012301234567456789ab89abcdefcdefgghhiijj", &[1; 8], None);
    let middle = curvature_graph(
        "012301234567456789ab89abcdefcdefghijghijkkll",
        &[1; 4],
        None,
    );
    let leading = CovariantExpr::new(
        middle
            .terms()
            .chain(octic.terms())
            .map(|(q, t)| (q.clone(), t)),
    )
    .unwrap();
    let algebraic = curvature_graph(
        "01012323454567678989ababcdcdefefghghijijklklmnmn",
        &[],
        None,
    );
    check_graded_sum(&leading, &algebraic, 12 * 3);

    // Four scalar fields at weight four; the lower jet is differentiated
    // and still needs its own IBP currents.
    check_graded_sum(&kinetic(2, 0, false), &kinetic(1, 2, true), 16_384);
}

#[test]
fn ibp_powers_of_curvature_gradient_are_balanced_normal_forms() {
    let connection = levi_civita().with_limits(TensorLimits::unbounded().with_relation_steps(0));
    for (word, orders) in [
        ("01230123456745678899", &[1; 4][..]),
        ("012301234567456789ab89abccddee", &[1; 6][..]),
        ("012301234567456789ab89abcdefcdefgghhiijj", &[1; 8][..]),
    ] {
        let jet = curvature_graph(word, orders, None);
        let normal = connection.normalize_ibp(&jet).unwrap();
        assert_eq!(normal.terms().len(), 1, "{word}");
        assert_eq!(connection.normalize_ibp(&normal).unwrap(), normal);
    }
}

#[test]
fn crossed_curvature_jets_are_local_normal_forms() {
    let connection =
        levi_civita().with_limits(TensorLimits::default().with_relation_steps(524_288));
    for (word, orders) in [
        ("01230123456745678899", &[1; 4][..]),
        ("01230123456745678989", &[1; 4][..]),
        ("01230132457645678989", &[1; 4][..]),
        ("01230124456735678989", &[1; 4][..]),
        ("01230123456745678989", &[2, 1, 1, 0][..]),
        ("18542796903645082371", &[1; 4][..]),
        ("01230123456745896789aa", &[1, 1, 0, 0, 0][..]),
        ("34521692975a3807186a04", &[1, 1, 0, 0, 0][..]),
        ("021345670814265873", &[1, 1][..]),
    ] {
        let jet = curvature_graph(word, orders, None);
        let normal = connection.normalize_ibp(&jet).unwrap();
        assert!(!normal.is_zero(), "{word}");
        assert_eq!(
            normal.canonicalize().unwrap(),
            jet.canonicalize().unwrap(),
            "{word}"
        );
        assert_eq!(connection.normalize_ibp(&normal).unwrap(), normal);
    }
}

#[test]
fn loopless_second_jets_retain_the_ricci_commutator() {
    let connection =
        levi_civita().with_limits(TensorLimits::default().with_relation_steps(262_144));
    let jet = curvature_graph("01230145236546", &[2], None);
    let normal = connection.normalize_ibp(&jet).unwrap();
    assert!(
        normal
            .terms()
            .any(|(_, t)| t.factors().all(|f| f.derivatives().len() == 0))
    );
    assert_eq!(connection.sort_derivatives(&jet).unwrap(), normal);
    // The undifferentiated part is supplied explicitly as well as being
    // generated by the commutator. Both copies must enter the same basis.
    let residual = CovariantExpr::new(
        jet.terms()
            .map(|(q, t)| (q.clone(), t))
            .chain(normal.terms().map(|(q, t)| (-q, t))),
    )
    .unwrap();
    assert!(connection.normalize_ibp(&residual).unwrap().is_zero());
    assert_eq!(connection.normalize_ibp(&normal).unwrap(), normal);
}

#[test]
fn crossed_pairing_certificate_does_not_commute_derivatives_or_change_connections() {
    let metric = TensorMetric::new("g");
    let other = CovariantConnection::torsion_free(metric, "S");
    let limits = TensorLimits::default().with_relation_steps(0);
    for (connection, word, orders) in [
        (levi_civita(), "01230123456745678998", [2, 2, 0, 0]),
        (other, "01230123456745678989", [1, 1, 1, 1]),
    ] {
        let jet = curvature_graph(word, &orders, None);
        assert_eq!(
            connection.with_limits(limits).normalize_ibp(&jet),
            Err(TensorError::LimitExceeded {
                resource: TensorLimit::RelationSteps,
                limit: 0
            })
        );
    }
}

#[test]
fn split_jet_and_its_divergence_have_the_same_integral() {
    let connection =
        levi_civita().with_limits(TensorLimits::default().with_relation_steps(500_000));
    let jet = curvature_graph("021345670814265873", &[1, 1], None);
    let normal = connection.normalize_ibp(&jet).unwrap();
    assert_eq!(normal.terms().len(), 1);
    let moved = connection.integrate_by_parts(&jet, 0, 0).unwrap();
    let divergence = CovariantExpr::new(
        normal
            .terms()
            .map(|(q, t)| (q.clone(), t))
            .chain(moved.terms().map(|(q, t)| (-q, t))),
    )
    .unwrap();
    assert!(connection.normalize_ibp(&divergence).unwrap().is_zero());
}

#[test]
fn crossed_pairings_need_no_relation_expansion() {
    let connection = levi_civita().with_limits(TensorLimits::default().with_relation_steps(0));
    for (word, orders) in [
        ("01230123456745678989", [1, 1, 1, 1]),
        ("01230123456745678989", [2, 2, 0, 0]),
        ("01230123456745678989aa", [2, 2, 1, 1]),
        ("012301234567456789ab89ab", [2, 2, 2, 2]),
    ] {
        let jet = curvature_graph(word, &orders, None);
        let normal = connection.normalize_ibp(&jet).unwrap();
        assert_eq!(normal.terms().len(), 1);
        assert_eq!(connection.normalize_ibp(&normal).unwrap(), normal);
    }
}

// Equal edge labels join lower slots by an inverse metric. Derivative slots
// follow all rank-four blocks, in factor order and outermost first.
pub(super) fn curvature_graph(
    labels: &str,
    orders: &[usize],
    volume: Option<&TensorHead>,
) -> CovariantExpr {
    let connection = levi_civita();
    let axes: Vec<_> = (0..labels.len()).map(|i| format!("s{i}")).collect();
    let (blocks, derivatives) = axes.split_at(axes.len() - orders.iter().sum::<usize>());
    let mut derivatives = derivatives.iter();
    let mut factors = Vec::new();
    for (i, slots) in blocks.as_chunks::<4>().0.iter().enumerate() {
        let head = if i + 1 == blocks.len() / 4 {
            volume.unwrap_or(connection.curvature())
        } else {
            connection.curvature()
        };
        let base = TensorFactor::new(
            head.clone(),
            slots
                .iter()
                .map(|name| Index::covariant(name.as_str()))
                .collect(),
        )
        .unwrap();
        let prefix = derivatives
            .by_ref()
            .take(orders.get(i).copied().unwrap_or_default())
            .map(|name| CovariantDerivative::new(Index::covariant(name.as_str())))
            .collect();
        factors.push(CovariantFactor::new(base, prefix));
    }
    let mut edges = std::collections::BTreeMap::new();
    for (edge, name) in labels.bytes().zip(&axes) {
        if let Some(first) = edges.remove(&edge) {
            factors.push(connection.metric().contravariant(first, name).into());
        } else {
            edges.insert(edge, name.as_str());
        }
    }
    assert!(edges.is_empty());
    CovariantExpr::new([(BigRational::one(), CovariantTerm::new(factors).unwrap())]).unwrap()
}
