use std::collections::HashMap;

use symrs_core::{ExactConstant, Expr, substitute};
use symrs_hep::{ColorExpr, Index, IndexSpace, c_a, c_f, t_f};

use super::support::*;

#[test]
fn structure_constant_closes_an_oriented_three_generator_trace() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Index::color_adj);
    let f = ColorExpr::structure_constant(a.clone(), b.clone(), c.clone()).unwrap();
    let trace = |word| ColorExpr::trace(word).unwrap();
    let dim = symbolic_dimensions();
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let nc = HashMap::from([(Expr::symbol("Nc"), Expr::integer(2))]);
    for (word, sign) in [
        (vec![a.clone(), b.clone(), c.clone()], 1),
        (vec![b.clone(), c.clone(), a.clone()], 1),
        (vec![c.clone(), b.clone(), a.clone()], -1),
    ] {
        let value = f
            .mul(&trace(word))
            .contract(&dim)
            .unwrap()
            .scalar_value()
            .unwrap();
        assert_eq!(
            substitute(&value, &nc).unwrap(),
            Expr::mul([Expr::rational(3 * sign, 2).unwrap(), imaginary.clone()]),
        );
    }
    let open = f.mul(&trace(vec![a, b, d])).contract(&dim).unwrap();
    assert!(open.scalar_value().is_none());
}

#[test]
fn color_generator_traces() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let b = Index::color_adj("b");
    let i = Index::color_fund("i");
    let j = Index::color_fund("j");
    let k = Index::color_fund("k");

    let single = ColorExpr::trace(vec![a.clone()])
        .expect("trace")
        .contract(&dimensions)
        .expect("color contraction");
    assert_eq!(
        single.scalar_value().expect("scalar trace"),
        Expr::integer(0)
    );

    let double = ColorExpr::trace(vec![a.clone(), b.clone()])
        .expect("trace")
        .contract(&dimensions)
        .expect("color contraction");
    let expected = ColorExpr::delta(IndexSpace::ColorAdj, a.clone(), b)
        .expect("delta")
        .scale(t_f())
        .contract(&dimensions)
        .expect("expected trace");
    assert_eq!(double, expected);

    let casimir = ColorExpr::generator(a.clone(), i.clone(), j.clone())
        .expect("generator")
        .mul(&ColorExpr::generator(a, j, k.clone()).expect("generator"))
        .contract(&dimensions)
        .expect("generator product");
    let expected = ColorExpr::delta(IndexSpace::ColorFund, i, k)
        .expect("delta")
        .scale(c_f())
        .contract(&dimensions)
        .expect("expected casimir");
    assert_eq!(casimir, expected);
}

#[test]
fn color_fierz_completeness() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let i = Index::color_fund("i");
    let j = Index::color_fund("j");
    let k = Index::color_fund("k");
    let l = Index::color_fund("l");
    let left = ColorExpr::generator(a.clone(), i.clone(), j.clone())
        .expect("generator")
        .mul(&ColorExpr::generator(a, k.clone(), l.clone()).expect("generator"))
        .contract(&dimensions)
        .expect("fierz contraction");
    let delta = |left: Index, right: Index| {
        ColorExpr::delta(IndexSpace::ColorFund, left, right)
            .expect("delta")
            .contract(&dimensions)
            .expect("delta")
    };
    let first = delta(i.clone(), l.clone()).mul(&delta(k.clone(), j.clone()));
    let second = delta(i.clone(), j.clone()).mul(&delta(k.clone(), l.clone()));
    let expected = first
        .add(&second.scale(Expr::mul([
            Expr::integer(-1),
            Expr::pow(Expr::symbol("Nc"), -1).expect("symbolic Nc"),
        ])))
        .scale(t_f())
        .contract(&dimensions)
        .expect("expected Fierz expansion");
    assert_eq!(left, expected);
}

#[test]
fn color_structure_constant_contractions() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let b = Index::color_adj("b");
    let c = Index::color_adj("c");
    let d = Index::color_adj("d");

    let two_shared = ColorExpr::structure_constant(a.clone(), c.clone(), d.clone())
        .expect("f")
        .mul(&ColorExpr::structure_constant(b.clone(), c, d).expect("f"))
        .contract(&dimensions)
        .expect("f contraction");
    let expected = ColorExpr::delta(IndexSpace::ColorAdj, a, b)
        .expect("delta")
        .scale(c_a())
        .contract(&dimensions)
        .expect("expected f contraction");
    assert_eq!(two_shared, expected);

    let fully_contracted = ColorExpr::structure_constant(
        Index::color_adj("a"),
        Index::color_adj("b"),
        Index::color_adj("c"),
    )
    .expect("f")
    .mul(
        &ColorExpr::structure_constant(
            Index::color_adj("a"),
            Index::color_adj("b"),
            Index::color_adj("c"),
        )
        .expect("f"),
    )
    .contract(&dimensions)
    .expect("f squared");
    let nc = Expr::symbol("Nc");
    let expected = Expr::mul([
        c_a(),
        Expr::add([Expr::mul([nc.clone(), nc]), Expr::integer(-1)]),
    ]);
    assert_rational_eq(
        &fully_contracted.scalar_value().expect("scalar f squared"),
        &expected,
    );
}

#[test]
fn color_structure_constant_sign_depends_on_contracted_slot() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let b = Index::color_adj("b");
    let c = Index::color_adj("c");
    let d = Index::color_adj("d");
    let first = ColorExpr::structure_constant(a.clone(), b.clone(), c.clone()).unwrap();
    let second = ColorExpr::structure_constant(a, c, d.clone()).unwrap();
    let expected = ColorExpr::delta(IndexSpace::ColorAdj, b, d)
        .unwrap()
        .scale(Expr::mul([Expr::integer(-1), c_a()]));
    assert_eq!(first.mul(&second).contract(&dimensions).unwrap(), expected);
}

#[test]
fn color_four_gluon_channel_interference_obeys_jacobi_identity() {
    let dimensions = symbolic_dimensions();
    let f = |a, b, c| {
        ColorExpr::structure_constant(
            Index::color_adj(a),
            Index::color_adj(b),
            Index::color_adj(c),
        )
        .unwrap()
    };
    let s = f("a", "b", "x").mul(&f("c", "d", "x"));
    let t = f("a", "c", "y").mul(&f("b", "d", "y"));
    let cross = s
        .mul(&t)
        .contract(&dimensions)
        .unwrap()
        .scalar_value()
        .unwrap();
    let expected = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        Expr::pow(c_a(), 2).unwrap(),
        dimensions.dimension(IndexSpace::ColorAdj),
    ]);
    assert_rational_eq(&cross, &expected);
}

#[test]
fn color_four_generator_traces() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let b = Index::color_adj("b");
    let make_trace = |word: Vec<Index>| {
        ColorExpr::trace(word)
            .expect("trace")
            .contract(&dimensions)
            .expect("trace contraction")
            .scalar_value()
            .expect("scalar trace")
    };
    let alternating = make_trace(vec![a.clone(), b.clone(), a.clone(), b.clone()]);
    let expected = Expr::mul([Expr::integer(-1), t_f(), c_f()]);
    assert_rational_eq(&alternating, &expected);

    let nested = make_trace(vec![a.clone(), b.clone(), b, a]);
    let expected = Expr::mul([Expr::symbol("Nc"), c_f(), c_f()]);
    assert_rational_eq(&nested, &expected);
}

#[test]
fn su3_color_factors_have_textbook_values() {
    let dimensions = symbolic_dimensions();
    let a = Index::color_adj("a");
    let b = Index::color_adj("b");
    let scalar_trace = |word: Vec<Index>| {
        ColorExpr::trace(word)
            .expect("trace")
            .contract(&dimensions)
            .expect("color reduction")
            .scalar_value()
            .expect("scalar trace")
    };
    let at_su3 = |expression: Expr| {
        let mut replacements = HashMap::new();
        replacements.insert(Expr::symbol("Nc"), Expr::integer(3));
        substitute(&expression, &replacements).expect("Nc substitution")
    };
    let alternating = scalar_trace(vec![a.clone(), b.clone(), a.clone(), b.clone()]);
    assert_rational_eq(
        &at_su3(alternating),
        &Expr::rational(-2, 3).expect("minus two thirds"),
    );
    let nested = scalar_trace(vec![a.clone(), b.clone(), b, a]);
    assert_rational_eq(
        &at_su3(nested),
        &Expr::rational(16, 3).expect("sixteen thirds"),
    );
    let structure = ColorExpr::structure_constant(
        Index::color_adj("a"),
        Index::color_adj("b"),
        Index::color_adj("c"),
    )
    .expect("f")
    .mul(
        &ColorExpr::structure_constant(
            Index::color_adj("a"),
            Index::color_adj("b"),
            Index::color_adj("c"),
        )
        .expect("f"),
    )
    .contract(&dimensions)
    .expect("f squared");
    assert_rational_eq(
        &at_su3(structure.scalar_value().expect("scalar f squared")),
        &Expr::integer(24),
    );
}
