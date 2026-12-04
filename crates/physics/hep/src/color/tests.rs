use crate::index::{Index, IndexSpace};

use super::{ColorExpr, ColorFactor, GaugeGroup};
use symrs_core::Expr;

#[test]
fn invalid_concrete_group_dimensions_are_rejected() {
    for group in [
        GaugeGroup::Su(Expr::integer(0)),
        GaugeGroup::So(Expr::integer(-2)),
        GaugeGroup::Sp(Expr::integer(3)),
        GaugeGroup::Sp(ratio(3, 2)),
    ] {
        assert_eq!(
            ColorExpr::zero().contract_with_group(&group).unwrap_err().0,
            group
        );
    }
    assert!(
        ColorExpr::zero()
            .contract_with_group(&GaugeGroup::Sp(Expr::symbol("N")))
            .is_ok()
    );
}

#[test]
fn open_fierz_coefficients_and_symplectic_orientation() {
    let pair = generator("a", "i", "j").mul(&generator("a", "k", "l"));
    let direct = Expr::mul([tensor("delta", "i", "l"), tensor("delta", "j", "k")]);
    let cases = [
        (
            GaugeGroup::Su(Expr::integer(3)),
            ratio(1, 2),
            ratio(-1, 6),
            "delta",
            ["i", "j", "k", "l"],
        ),
        (
            GaugeGroup::So(Expr::integer(5)),
            ratio(1, 4),
            ratio(-1, 4),
            "delta",
            ["i", "k", "j", "l"],
        ),
        (
            GaugeGroup::Sp(Expr::integer(4)),
            ratio(1, 4),
            ratio(-1, 4),
            "Omega",
            ["i", "k", "j", "l"],
        ),
    ];
    for (group, direct_coeff, other_coeff, tensor_name, [i, j, k, l]) in cases {
        let expected = Expr::add([
            Expr::mul([direct_coeff, direct.clone()]),
            Expr::mul([
                other_coeff,
                tensor(tensor_name, i, j),
                tensor(tensor_name, k, l),
            ]),
        ]);
        assert_eq!(
            pair.contract_with_group(&group).unwrap().to_expr(),
            expected,
            "{group:?}"
        );
    }
}

#[test]
fn symplectic_fierz_at_dimension_two_equals_pauli_completeness() {
    let pair = generator("a", "i", "j").mul(&generator("a", "k", "l"));
    let su = pair
        .contract_with_group(&GaugeGroup::Su(Expr::integer(2)))
        .unwrap();
    let sp = pair
        .contract_with_group(&GaugeGroup::Sp(Expr::integer(2)))
        .unwrap();
    for bits in 0..16 {
        let component = |label: &Index| {
            let axis = ["i", "j", "k", "l"]
                .into_iter()
                .position(|axis| label.label().name() == axis)
                .unwrap();
            (bits >> axis) & 1
        };
        let evaluate = |expr: &ColorExpr| {
            Expr::add(expr.terms.iter().map(|term| {
                let entries = term.factors.iter().map(|factor| match factor {
                    ColorFactor::Delta { left, right } => {
                        i64::from(component(left) == component(right))
                    }
                    ColorFactor::Omega { left, right } => component(right) - component(left),
                    _ => panic!("Fierz left a non-invariant tensor"),
                });
                Expr::mul([
                    term.coefficient.clone(),
                    Expr::integer(entries.product::<i64>()),
                ])
            }))
        };
        assert_eq!(evaluate(&sp), evaluate(&su), "basis component {bits:04b}");
    }
}

#[test]
fn connected_generator_and_trace_sandwiches_agree() {
    let sandwich = generator("a", "i", "j")
        .mul(&generator("b", "j", "k"))
        .mul(&generator("a", "k", "l"));
    let traced = trace(&["a", "b", "a", "c"]);
    for (group, coefficient) in [
        (GaugeGroup::Su(Expr::integer(3)), ratio(-1, 6)),
        (GaugeGroup::So(Expr::integer(5)), ratio(1, 4)),
        (GaugeGroup::Sp(Expr::integer(4)), ratio(-1, 4)),
    ] {
        let open = generator("b", "i", "l").scale(coefficient.clone());
        assert_eq!(
            sandwich.contract_with_group(&group).unwrap(),
            open,
            "{group:?}"
        );
        let expected = delta("b", "c").scale(Expr::mul([group.t_f(), coefficient]));
        assert_eq!(
            traced.contract_with_group(&group).unwrap(),
            expected,
            "{group:?}"
        );
    }
}

#[test]
fn connected_trace_pair_closes_with_the_group_normalization() {
    let pair = trace(&["a", "b", "c"]).mul(&trace(&["a", "c", "b"]));
    for (group, expected) in [
        (GaugeGroup::Su(Expr::integer(3)), ratio(7, 3)),
        (GaugeGroup::So(Expr::integer(5)), ratio(15, 16)),
        (GaugeGroup::Sp(Expr::integer(4)), ratio(15, 8)),
    ] {
        assert_eq!(
            pair.contract_with_group(&group).unwrap().scalar_value(),
            Some(expected),
            "{group:?}"
        );
    }
}

#[test]
fn contracted_commutators_verify_low_rank_algebra_normalizations() {
    let commutator = trace(&["a", "a", "b", "c"])
        .add(&trace(&["b", "a", "a", "c"]))
        .add(&trace(&["a", "b", "a", "c"]).scale(Expr::integer(-2)));
    let structure_pair = structure(["b", "x", "y"]).mul(&structure(["c", "x", "y"]));
    let contracted = |group: &GaugeGroup| {
        let actual = commutator.contract_with_group(group).unwrap();
        let from_structure = structure_pair
            .contract_with_group(group)
            .unwrap()
            .scale(group.t_f());
        let expected = delta("b", "c").scale(Expr::mul([group.t_f(), group.c_a()]));
        assert_eq!(actual, from_structure, "{group:?}");
        assert_eq!(actual, expected, "{group:?}");
        actual
    };
    let su2 = GaugeGroup::Su(Expr::integer(2));
    for (unitary, other, scale) in [
        (su2.clone(), GaugeGroup::So(Expr::integer(3)), ratio(1, 4)),
        (
            GaugeGroup::Su(Expr::integer(4)),
            GaugeGroup::So(Expr::integer(6)),
            ratio(1, 2),
        ),
        (su2, GaugeGroup::Sp(Expr::integer(2)), Expr::integer(1)),
    ] {
        assert_eq!(unitary.dim_adj(), other.dim_adj());
        assert_eq!(contracted(&other), contracted(&unitary).scale(scale));
    }
}

fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn tensor(name: &str, a: &str, b: &str) -> Expr {
    Expr::apply(name, [Expr::symbol(a), Expr::symbol(b)])
}

fn generator(a: &str, i: &str, j: &str) -> ColorExpr {
    ColorExpr::generator(
        Index::color_adj(a),
        Index::color_fund(i),
        Index::color_fund(j),
    )
    .unwrap()
}

fn trace(word: &[&str]) -> ColorExpr {
    ColorExpr::trace(word.iter().map(Index::color_adj).collect()).unwrap()
}

fn delta(a: &str, b: &str) -> ColorExpr {
    ColorExpr::delta(
        IndexSpace::ColorAdj,
        Index::color_adj(a),
        Index::color_adj(b),
    )
    .unwrap()
}

fn structure([a, b, c]: [&str; 3]) -> ColorExpr {
    ColorExpr::structure_constant(
        Index::color_adj(a),
        Index::color_adj(b),
        Index::color_adj(c),
    )
    .unwrap()
}
