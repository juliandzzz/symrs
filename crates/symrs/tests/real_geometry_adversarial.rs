//! Exact CAD and quantifier-elimination regressions for ill-conditioned and singular inputs.

use std::cmp::Ordering::{self, Equal, Greater, Less};

use num_rational::BigRational;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::cad::{
    CadCell, CadCellKind, cylindrical_algebraic_decomposition,
    cylindrical_algebraic_decomposition_with_stats,
};
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::{decide_real_sentence, eliminate_quantifiers};
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol, real_roots};

#[test]
fn mignotte_separates_close_roots_and_preserves_the_middle_positive_sector() {
    let x = var("x");
    let a: i64 = 64;
    let denominator = a.pow(3);
    let center = a.pow(2);
    let f = sub(
        pow(x.clone(), 5),
        mul([int(2), pow(sub(mul([int(a), x.clone()]), int(1)), 2)]),
    );
    let polynomial = poly(&f);
    let roots = real_roots(&polynomial).unwrap();
    let [left, right, far] = roots.as_slice() else {
        panic!("expected three distinct real roots, found {}", roots.len());
    };
    let lower = BigRational::new((center - 1).into(), denominator.into());
    let middle = BigRational::new(1.into(), a.into());
    let upper = BigRational::new((center + 1).into(), denominator.into());
    assert_between(left, &lower, &middle);
    assert_between(right, &middle, &upper);
    assert_between(far, &rational(1), &rational(32));

    let tree = cylindrical_algebraic_decomposition(
        &[polynomial],
        &[Symbol::new("x")],
        CadLimits::default(),
    )
    .unwrap();
    assert_stack_signs(
        tree.root(),
        &[Less, Equal, Greater, Equal, Less, Equal, Greater],
    );
    for (section, expected) in tree
        .cells_at(1)
        .filter(|c| c.kind() == CadCellKind::Section)
        .zip(&roots)
    {
        assert_eq!(section.sample()[0].1.compare(expected).unwrap(), Equal);
    }

    let no_root_in_gap = exists(
        "x",
        RealFormula::And(vec![
            atom(&f, RelationOp::Eq),
            atom(
                &sub(mul([int(denominator), x.clone()]), int(center + 1)),
                RelationOp::Gt,
            ),
            atom(&sub(x, int(1)), RelationOp::Lt),
        ]),
    );
    assert_eq!(
        eliminate_quantifiers(&no_root_in_gap, CadLimits::default()).unwrap(),
        RealFormula::False
    );
}

#[test]
fn wilkinson_degree_twenty_has_twenty_certified_integer_roots() {
    let roots = real_roots(&poly(&wilkinson(20))).unwrap();
    assert_eq!(roots.len(), 20);
    for (root, integer) in roots.iter().zip(1..=20) {
        root.verify_certificate().unwrap();
        assert_coordinate(root, integer);
    }
}

#[test]
fn wilkinson_cad_signs_alternate_and_qe_rejects_a_root_beyond_the_last_section() {
    // Use the degree-10 family member for the full CAD path so the test stays fast.
    let degree: i64 = 10;
    let f = wilkinson(degree);
    let tree =
        cylindrical_algebraic_decomposition(&[poly(&f)], &[Symbol::new("x")], CadLimits::default())
            .unwrap();
    let signs: Vec<_> = (0..=2 * degree)
        .map(|index| match index % 4 {
            0 => Greater,
            2 => Less,
            _ => Equal,
        })
        .collect();
    assert_stack_signs(tree.root(), &signs);
    for (section, integer) in tree
        .cells_at(1)
        .filter(|cell| cell.kind() == CadCellKind::Section)
        .zip(1..=degree)
    {
        assert_coordinate(&section.sample()[0].1, integer);
    }

    let root_above_last_section = exists(
        "x",
        RealFormula::And(vec![
            atom(&f, RelationOp::Eq),
            atom(&sub(var("x"), int(degree)), RelationOp::Gt),
        ]),
    );
    assert_eq!(
        eliminate_quantifiers(&root_above_last_section, CadLimits::default()).unwrap(),
        RealFormula::False
    );
}

#[test]
fn high_order_cusp_and_tacnode_agree_with_exact_fiber_signs() {
    let y = var("y");
    let cusp = sub(pow(y.clone(), 2), pow(var("x"), 7));
    let tacnode = sub(pow(y.clone(), 2), pow(var("x"), 8));
    let two_branches = [Greater, Equal, Less, Equal, Greater];
    assert_planar_fibers(
        &cusp,
        &[&[Greater], &[Greater, Equal, Greater], &two_branches],
    );
    assert_planar_fibers(
        &tacnode,
        &[&two_branches, &[Greater, Equal, Greater], &two_branches],
    );

    for (curve, expected_negative_side) in [(cusp, false), (tacnode, true)] {
        let positive_branch = exists(
            "y",
            RealFormula::And(vec![atom(&curve, RelationOp::Eq), atom(&y, RelationOp::Gt)]),
        );
        let result = eliminate_quantifiers(&positive_branch, CadLimits::default()).unwrap();
        assert_qe_samples(
            &result,
            &[(-1, expected_negative_side), (0, false), (1, true)],
        );
    }
}

#[test]
fn tangent_circles_and_ellipses_meet_without_overlapping_interiors() {
    let oval = |x_scale, y_center| {
        sub(
            Expr::add([
                mul([int(x_scale), pow(var("x"), 2)]),
                pow(sub(var("y"), int(y_center)), 2),
            ]),
            int(1),
        )
    };
    for (upper_scale, lower_scale) in [(1, 1), (2, 3)] {
        let upper = oval(upper_scale, 1);
        let lower = oval(lower_scale, -1);
        assert_unique_planar_contact(&[upper.clone(), lower.clone()], [0, 0]);

        let overlap = exists(
            "x",
            exists(
                "y",
                RealFormula::And(vec![
                    atom(&upper, RelationOp::Lt),
                    atom(&lower, RelationOp::Lt),
                ]),
            ),
        );
        assert!(
            !decide_real_sentence(&overlap, CadLimits::default())
                .unwrap()
                .is_true(),
            "scales {upper_scale}, {lower_scale}"
        );
    }
}

#[test]
fn tangent_parabolas_have_a_strict_gap_except_at_contact() {
    let (x, y) = (var("x"), var("y"));
    let lower = sub(y, pow(x.clone(), 2));
    let upper = sub(lower.clone(), pow(sub(x, int(1)), 2));
    assert_unique_planar_contact(&[lower.clone(), upper.clone()], [1, 1]);

    let gap = exists(
        "y",
        RealFormula::And(vec![
            atom(&lower, RelationOp::Gt),
            atom(&upper, RelationOp::Lt),
        ]),
    );
    let result = eliminate_quantifiers(&gap, CadLimits::default()).unwrap();
    assert_qe_samples(&result, &[(0, true), (1, false), (2, true)]);
}

#[test]
fn three_curves_share_one_section_at_their_triple_intersection() {
    let (x, y) = (var("x"), var("y"));
    assert_unique_planar_contact(
        &[sub(y.clone(), x.clone()), y.clone(), Expr::add([y, x])],
        [0, 0],
    );
}

#[test]
fn high_multiplicity_product_switches_sign_only_at_odd_multiplicity_sections() {
    let (x, y) = (var("x"), var("y"));
    let product = mul([pow(sub(y.clone(), x.clone()), 4), pow(Expr::add([y, x]), 3)]);
    assert_planar_fibers(
        &product,
        &[
            &[Less, Equal, Less, Equal, Greater],
            &[Less, Equal, Greater],
            &[Less, Equal, Greater, Equal, Greater],
        ],
    );
}

#[test]
fn whitney_umbrella_splits_its_nullified_axis_at_zero() {
    let (x, y, z) = (var("x"), var("y"), var("z"));
    assert_nullified_axis(&sub(pow(x, 2), mul([pow(y, 2), z])), &[0]);
}

#[test]
fn cartan_umbrella_splits_its_nullified_axis_at_zero() {
    let (x, y, z) = (var("x"), var("y"), var("z"));
    let radial_square = Expr::add([pow(x.clone(), 2), pow(y, 2)]);
    assert_nullified_axis(&sub(pow(x, 3), mul([z, radial_square])), &[0]);
}

#[test]
fn zy_minus_x_retains_the_zero_section_after_nullification() {
    let (x, y, z) = (var("x"), var("y"), var("z"));
    assert_nullified_axis(&sub(mul([z, y]), x), &[0]);
}

#[test]
fn xyz_minus_xy_squares_has_a_constant_lazard_evaluation_on_the_nullified_axis() {
    let (x, y, z) = (var("x"), var("y"), var("z"));
    let radial_square = Expr::add([pow(x.clone(), 2), pow(y.clone(), 2)]);
    assert_nullified_axis(&sub(mul([x, y, z]), radial_square), &[]);
}

fn wilkinson(degree: i64) -> Expr {
    mul((1..=degree).map(|k| sub(var("x"), int(k))))
}

fn assert_nullified_axis(input: &Expr, sections: &[i64]) {
    let order = ["x", "y", "z"].map(Symbol::new);
    let (tree, stats) = cylindrical_algebraic_decomposition_with_stats(
        &[poly(input)],
        &order,
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(tree.variable_order(), order);
    assert!(
        stats.nullifications > 0,
        "expected ordinary specialization to vanish"
    );

    let mut origin = tree
        .cells_at(2)
        .filter(|cell| cell.sample().iter().all(|(_, value)| value.is_zero()));
    let origin_cell = origin.next().expect("missing the origin base cell");
    assert!(origin.next().is_none(), "duplicate origin base cells");
    assert_eq!(origin_cell.dimension(), 0);

    // The valuation residual can cut the axis without changing the original signs.
    assert_stack_signs(origin_cell, &vec![Equal; 2 * sections.len() + 1]);
    for (section, &z) in origin_cell
        .children()
        .iter()
        .skip(1)
        .step_by(2)
        .zip(sections)
    {
        assert_coordinate(&section.sample()[2].1, z);
    }
}

fn assert_between(root: &RealAlgebraic, lower: &BigRational, upper: &BigRational) {
    root.verify_certificate().unwrap();
    for (bound, expected) in [(lower, Greater), (upper, Less)] {
        let bound = RealAlgebraic::from_rational(bound.clone()).unwrap();
        assert_eq!(root.compare(&bound).unwrap(), expected);
    }
}

fn assert_stack_signs(base: &CadCell, expected: &[Ordering]) {
    assert_eq!(base.children().len(), expected.len());
    for (index, (fiber, sign)) in base.children().iter().zip(expected).enumerate() {
        let kind = if index % 2 == 0 {
            CadCellKind::Sector
        } else {
            CadCellKind::Section
        };
        assert_eq!(fiber.kind(), kind, "stack index {index}");
        assert_eq!(fiber.sign_table(), &[Some(*sign)], "stack index {index}");
    }
}

fn assert_planar_fibers(input: &Expr, expected: &[&[Ordering]; 3]) {
    let order = ["x", "y"].map(Symbol::new);
    let tree =
        cylindrical_algebraic_decomposition(&[poly(input)], &order, CadLimits::default()).unwrap();
    let base = tree.root().children();
    assert_eq!(base.len(), 3);
    let zero = algebraic_integer(0);
    for ((cell, signs), expected_x) in base.iter().zip(expected).zip([Less, Equal, Greater]) {
        assert_eq!(cell.sample()[0].1.compare(&zero).unwrap(), expected_x);
        assert_stack_signs(cell, signs);
    }
}

fn assert_qe_samples(formula: &RealFormula, samples: &[(i64, bool)]) {
    let limits = CadLimits::default();
    assert!(formula.prenex_normal_form(limits).unwrap().0.is_empty());
    assert_eq!(
        formula.free_variables().into_iter().collect::<Vec<_>>(),
        [Symbol::new("x")]
    );
    for &(x, expected) in samples {
        let point = [(Symbol::new("x"), algebraic_integer(x))];
        assert_eq!(
            formula.evaluate(&point, limits).unwrap(),
            expected,
            "at x = {x}"
        );
    }
}

fn assert_unique_planar_contact(input: &[Expr], point: [i64; 2]) {
    let order = ["x", "y"].map(Symbol::new);
    let input: Vec<_> = input.iter().map(poly).collect();
    let tree = cylindrical_algebraic_decomposition(&input, &order, CadLimits::default()).unwrap();
    let contacts: Vec<_> = tree
        .cells_at(2)
        .filter(|cell| cell.sign_table().iter().all(|&sign| sign == Some(Equal)))
        .collect();
    let [contact] = contacts.as_slice() else {
        panic!(
            "expected exactly one contact cell, found {}",
            contacts.len()
        );
    };
    assert_eq!(contact.kind(), CadCellKind::Section);
    assert_eq!(contact.dimension(), 0);
    for ((variable, coordinate), (expected_variable, expected)) in
        contact.sample().iter().zip(order.iter().zip(point))
    {
        assert_eq!(variable, expected_variable);
        assert_coordinate(coordinate, expected);
    }
}

fn assert_coordinate(value: &RealAlgebraic, expected: i64) {
    assert_eq!(value.compare(&algebraic_integer(expected)).unwrap(), Equal);
}

fn algebraic_integer(value: i64) -> RealAlgebraic {
    RealAlgebraic::from_rational(rational(value)).unwrap()
}

fn rational(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn exists(variable: &str, body: RealFormula) -> RealFormula {
    RealFormula::Exists(Symbol::new(variable), Box::new(body))
}

fn atom(expression: &Expr, relation: RelationOp) -> RealFormula {
    RealFormula::atom(poly(expression), relation)
}

fn poly(expression: &Expr) -> Polynomial {
    Polynomial::from_expr(expression).unwrap()
}

fn var(name: &str) -> Expr {
    Expr::symbol(name)
}

fn int(value: i64) -> Expr {
    Expr::integer(value)
}

fn pow(base: Expr, exponent: u32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn mul(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(terms)
}

fn sub(left: Expr, right: Expr) -> Expr {
    Expr::add([left, mul([int(-1), right])])
}
