use std::num::NonZeroUsize;

use symrs::{Expr, SymbolicExprMatrix};

use super::*;
use crate::matrix_calc::{MatrixBindings, MatrixExprView};

#[test]
fn stiefel_quadratic_becomes_linear_under_typed_relations() {
    let m = Dimension::named("m");
    let n = Dimension::named("n");
    let z = symbol("Z", &m, &n);
    let star = symbol("Z_star", &m, &n);
    let target = symbol("M_hat", &m, &n);
    let s = MatrixExpr::variable_with_attributes(
        MatrixVar::new("S", Shape::square(m.clone())),
        MatrixAttributes::default().with_psd(true),
    )
    .unwrap();
    let root = s.matrix_power(Expr::rational(1, 2).unwrap()).unwrap();
    let i = MatrixExpr::identity(m);
    let relations = [
        MatrixRelation::new(z.matmul(&z.transpose()).unwrap(), i.clone()).unwrap(),
        MatrixRelation::new(star.matmul(&star.transpose()).unwrap(), i).unwrap(),
        MatrixRelation::new(s.matmul(&star).unwrap(), target.scale(Expr::integer(-1))).unwrap(),
    ];
    let delta = z.minus(&star).unwrap();
    let quadratic = root
        .matmul(&delta)
        .unwrap()
        .frobenius_norm_squared()
        .scale(Expr::rational(1, 2).unwrap());
    let linear = target.inner(&delta).unwrap();
    assert!(matrices_equivalent(&quadratic, &linear, &relations).unwrap());
    let reduced = simplify_matrix(&quadratic.minus(&linear).unwrap(), &relations).unwrap();
    assert!(matches!(reduced.view(), MatrixExprView::Fill(c) if c.is_zero()));
    assert!(
        !matrices_equivalent(
            &z.transpose().matmul(&z).unwrap(),
            &MatrixExpr::identity(n),
            &relations
        )
        .unwrap()
    );
}

#[test]
fn cyclic_rectangular_traces_and_orthogonal_projector_words_normalize() {
    let (a, b, c) = (
        Dimension::named("a"),
        Dimension::named("b"),
        Dimension::named("c"),
    );
    let x = symbol("X", &a, &b);
    let y = symbol("Y", &b, &c);
    let z = symbol("Z", &c, &a);
    let left = x.matmul(&y).unwrap().matmul(&z).unwrap().trace().unwrap();
    let right = z
        .matmul(&x)
        .unwrap()
        .matmul(&y)
        .unwrap()
        .transpose()
        .trace()
        .unwrap();
    assert_eq!(
        simplify_matrix(&left, &[]).unwrap(),
        simplify_matrix(&right, &[]).unwrap()
    );
    let q = MatrixExpr::variable_with_attributes(
        MatrixVar::new("Q", Shape::new(a, b.clone())),
        MatrixAttributes::default().with_orthonormal(true),
    )
    .unwrap();
    let p = q.matmul(&q.transpose()).unwrap();
    assert!(matrices_equivalent(&p.matmul(&p).unwrap(), &p, &[]).unwrap());
    assert!(
        matrices_equivalent(
            &q.transpose().matmul(&q).unwrap(),
            &MatrixExpr::identity(b),
            &[]
        )
        .unwrap()
    );
}

#[test]
fn inverse_reverses_square_factors_but_not_rectangular_products() {
    let (a, b) = (Dimension::named("a"), Dimension::named("b"));
    let x = symbol("X", &a, &a);
    let y = symbol("Y", &a, &a);
    assert_eq!(
        x.matmul(&y).unwrap().inverse().unwrap(),
        y.inverse().unwrap().matmul(&x.inverse().unwrap()).unwrap()
    );
    let z = symbol("Z", &a, &b);
    assert!(matches!(
        z.matmul(&z.transpose()).unwrap().inverse().unwrap().view(),
        MatrixExprView::Inverse(_)
    ));
}

#[test]
fn nuclear_trace_gradient_is_inverse_square_root_times_input() {
    let (m, n) = (Dimension::named("m"), Dimension::named("n"));
    let key = MatrixVar::new("X", Shape::new(m.clone(), n));
    let x = MatrixExpr::variable(key.clone());
    let a = MatrixExpr::variable_with_attributes(
        MatrixVar::new("A", Shape::square(m)),
        MatrixAttributes::default().with_spd(true),
    )
    .unwrap();
    let s = x
        .matmul(&x.transpose())
        .unwrap()
        .plus(&a.matrix_power(Expr::integer(2)).unwrap())
        .unwrap();
    let trace = s
        .matrix_power(Expr::rational(1, 2).unwrap())
        .unwrap()
        .trace()
        .unwrap();
    let predicted = s
        .matrix_power(Expr::rational(-1, 2).unwrap())
        .unwrap()
        .matmul(&x)
        .unwrap();
    assert!(matrices_equivalent(&trace.gradient(&key).unwrap(), &predicted, &[]).unwrap());
}

#[test]
fn first_and_second_square_root_frechet_derivatives_satisfy_sylvester_equations() {
    let n = Dimension::known(NonZeroUsize::new(2).unwrap());
    let shape = Shape::square(n);
    let key = MatrixVar::new("A", shape.clone());
    let h = MatrixVar::new("H", shape);
    let x = MatrixExpr::variable_with_attributes(
        key.clone(),
        MatrixAttributes::default().with_spd(true),
    )
    .unwrap();
    let direction = MatrixExpr::variable(h.clone());
    let root = x.matrix_power(Expr::rational(1, 2).unwrap()).unwrap();
    let first = root.frechet(&key, &direction).unwrap();
    let second = first.frechet(&key, &direction).unwrap();
    assert!(matches!(first.view(), MatrixExprView::Sylvester(_, _)));
    let mut bindings = MatrixBindings::default();
    bindings.bind(key, matrix([[4, 0], [0, 9]])).unwrap();
    bindings.bind(h, matrix([[0, 2], [2, 0]])).unwrap();
    let d1 = bindings.evaluate(&first).unwrap();
    let d2 = bindings.evaluate(&second).unwrap();
    assert_eq!(d1.get(0, 1), Some(&Expr::rational(2, 5).unwrap()));
    assert_eq!(d1.get(1, 0), d1.get(0, 1));
    assert_eq!(d2.get(0, 0), Some(&Expr::rational(-2, 25).unwrap()));
    assert_eq!(d2.get(1, 1), Some(&Expr::rational(-4, 75).unwrap()));
}

#[test]
fn blocks_form_a_symbolic_dilation_and_pull_back_to_a_block() {
    let m = Dimension::named("m");
    let n = Dimension::named("n");
    let key = MatrixVar::new("X", Shape::new(m.clone(), n.clone()));
    let x = MatrixExpr::variable(key.clone());
    let dilation = MatrixExpr::block(vec![
        vec![MatrixExpr::zero(&Shape::square(m.clone())), x.clone()],
        vec![x.transpose(), MatrixExpr::zero(&Shape::square(n.clone()))],
    ])
    .unwrap();
    assert_eq!(dilation.shape(), &Shape::square(m.plus(&n)));
    let mut bindings = MatrixBindings::default();
    bindings.define_dimension("m", NonZeroUsize::new(2).unwrap());
    bindings.define_dimension("n", NonZeroUsize::MIN);
    bindings
        .bind(
            key,
            SymbolicExprMatrix::from_triplets(
                2,
                1,
                [(0, 0, Expr::integer(3)), (1, 0, Expr::integer(4))],
            )
            .unwrap(),
        )
        .unwrap();
    let realized = bindings.evaluate(&dilation).unwrap();
    assert_eq!(realized.shape(), (3, 3));
    assert_eq!(realized.get(1, 2), Some(&Expr::integer(4)));
    assert_eq!(realized.get(2, 1), Some(&Expr::integer(4)));
}

#[test]
fn zero_rhs_does_not_remove_sylvester_nonsingularity_conditions() {
    let n = Dimension::known(NonZeroUsize::new(2).unwrap());
    let shape = Shape::square(n);
    let key = MatrixVar::new("A", shape.clone());
    let a = MatrixExpr::variable(key.clone());
    let h = a.sylvester(&MatrixExpr::zero(&shape)).unwrap();
    let (u, v) = (Expr::symbol("u"), Expr::symbol("v"));
    let mut bindings = MatrixBindings::default();
    bindings
        .bind(
            key,
            SymbolicExprMatrix::from_triplets(2, 2, [(0, 0, u.clone()), (1, 1, v.clone())])
                .unwrap(),
        )
        .unwrap();
    let result = bindings.evaluate(&h).unwrap();
    assert_eq!(result.stored_entries(), 0);
    assert!(
        result
            .domain_conditions()
            .contains(&symrs::DomainCondition::NonZero(Expr::add([u, v])))
    );
}

#[test]
fn block_matrix_multiplication_and_sums_expand_in_equivalence() {
    let (m, n) = (Dimension::named("m"), Dimension::named("n"));
    let x = symbol("X", &m, &n);
    let y = symbol("Y", &m, &n);
    let a = MatrixExpr::variable_with_attributes(
        MatrixVar::new("A", Shape::square(m.clone())),
        MatrixAttributes::default().with_spd(true),
    )
    .unwrap();
    let b_mat = MatrixExpr::variable_with_attributes(
        MatrixVar::new("B", Shape::square(m.clone())),
        MatrixAttributes::default().with_spd(true),
    )
    .unwrap();
    let block = MatrixExpr::block(vec![vec![x.clone(), a.clone()]]).unwrap();
    let gram = block.matmul(&block.transpose()).unwrap();
    let expected_gram = x
        .matmul(&x.transpose())
        .unwrap()
        .plus(&a.matmul(&a.transpose()).unwrap())
        .unwrap();
    let expected_square = x
        .matmul(&x.transpose())
        .unwrap()
        .plus(&a.matrix_power(Expr::integer(2)).unwrap())
        .unwrap();
    assert!(matrices_equivalent(&gram, &expected_gram, &[]).unwrap());
    assert!(matrices_equivalent(&gram, &expected_square, &[]).unwrap());
    assert!(
        matrices_equivalent(&simplify_matrix(&gram, &[]).unwrap(), &expected_square, &[]).unwrap()
    );

    let two_by_two = block.transpose().matmul(&block).unwrap();
    let expected_two_by_two = MatrixExpr::block(vec![
        vec![
            x.transpose().matmul(&x).unwrap(),
            x.transpose().matmul(&a).unwrap(),
        ],
        vec![
            a.transpose().matmul(&x).unwrap(),
            a.matrix_power(Expr::integer(2)).unwrap(),
        ],
    ])
    .unwrap();
    assert!(matrices_equivalent(&two_by_two, &expected_two_by_two, &[]).unwrap());

    let other = MatrixExpr::block(vec![vec![y.clone(), b_mat.clone()]]).unwrap();
    let transposed_sum = block.plus(&other).unwrap().transpose();
    let expected_transposed_sum = MatrixExpr::block(vec![
        vec![x.transpose().plus(&y.transpose()).unwrap()],
        vec![a.plus(&b_mat).unwrap()],
    ])
    .unwrap();
    assert!(matrices_equivalent(&transposed_sum, &expected_transposed_sum, &[]).unwrap());

    let dilation = MatrixExpr::block(vec![
        vec![MatrixExpr::zero(&Shape::square(m.clone())), x.clone()],
        vec![x.transpose(), MatrixExpr::zero(&Shape::square(n.clone()))],
    ])
    .unwrap();
    let dilation_sq = dilation.matrix_power(Expr::integer(2)).unwrap();
    let expected_dilation_sq = MatrixExpr::block(vec![
        vec![
            x.matmul(&x.transpose()).unwrap(),
            MatrixExpr::zero(&Shape::new(m.clone(), n.clone())),
        ],
        vec![
            MatrixExpr::zero(&Shape::new(n.clone(), m.clone())),
            x.transpose().matmul(&x).unwrap(),
        ],
    ])
    .unwrap();
    assert!(matrices_equivalent(&dilation_sq, &expected_dilation_sq, &[]).unwrap());
    let identity = MatrixExpr::identity(m.plus(&n));
    assert!(
        matrices_equivalent(
            &dilation.matrix_power(Expr::integer(0)).unwrap(),
            &identity,
            &[]
        )
        .unwrap()
    );
    let single_block = MatrixExpr::block(vec![vec![dilation.clone()]]).unwrap();
    assert!(matrices_equivalent(&single_block, &dilation, &[]).unwrap());
    assert!(!matrices_equivalent(&gram, &x.matmul(&x.transpose()).unwrap(), &[]).unwrap());
}

#[test]
fn block_expansion_preserves_domain_guards_and_expands_relations() {
    let (m, n) = (Dimension::named("m"), Dimension::named("n"));
    let x = symbol("X", &m, &n);
    let a = symbol("A", &m, &m);
    let a_inv = a.inverse().unwrap();
    let block = MatrixExpr::block(vec![vec![x.clone(), a_inv.clone()]]).unwrap();
    let zero_block = MatrixExpr::block(vec![vec![
        MatrixExpr::zero(&Shape::new(m.clone(), n.clone())),
        MatrixExpr::zero(&Shape::square(m.clone())),
    ]])
    .unwrap();
    let zero = MatrixExpr::zero(zero_block.shape());
    assert!(matrices_equivalent(&zero_block, &zero, &[]).unwrap());
    assert!(matrices_equivalent(&zero, &zero_block, &[]).unwrap());

    let simplified = simplify_matrix(&zero_block.matmul(&block.transpose()).unwrap(), &[]).unwrap();
    assert!(matches!(
        simplified.view(),
        MatrixExprView::Restricted { .. }
    ));

    let y = symbol("Y", &m, &n);
    let relation = MatrixRelation::new(
        MatrixExpr::block(vec![vec![x.clone(), a.clone()]]).unwrap(),
        MatrixExpr::block(vec![vec![y.clone(), MatrixExpr::identity(m.clone())]]).unwrap(),
    )
    .unwrap();
    let lhs = MatrixExpr::block(vec![vec![x, a]]).unwrap();
    let lhs_gram = lhs.matmul(&lhs.transpose()).unwrap();
    let rhs_gram = y
        .matmul(&y.transpose())
        .unwrap()
        .plus(&MatrixExpr::identity(m))
        .unwrap();
    assert!(matrices_equivalent(&lhs_gram, &rhs_gram, &[relation]).unwrap());
}

#[test]
fn equal_total_shapes_do_not_imply_equal_block_partitions() {
    let (m, n) = (Dimension::named("m"), Dimension::named("n"));
    let x = symbol("X", &m, &n);
    let a = symbol("A", &m, &m);
    let left = MatrixExpr::block(vec![vec![x.clone(), a.clone()]]).unwrap();
    let wrong = MatrixExpr::block(vec![vec![a.transpose()], vec![x.transpose()]]).unwrap();
    let product = left.matmul(&wrong).unwrap();
    assert_eq!(simplify_matrix(&product, &[]).unwrap(), product);
    assert!(!matrices_equivalent(&product, &left.matmul(&left.transpose()).unwrap(), &[]).unwrap());
}

fn symbol(name: &str, m: &Dimension, n: &Dimension) -> MatrixExpr {
    MatrixExpr::variable(MatrixVar::new(name, Shape::new(m.clone(), n.clone())))
}

fn matrix(entries: [[i64; 2]; 2]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(
        2,
        2,
        entries.into_iter().enumerate().flat_map(|(i, row)| {
            row.into_iter()
                .enumerate()
                .map(move |(j, value)| (i, j, Expr::integer(value)))
        }),
    )
    .unwrap()
}
