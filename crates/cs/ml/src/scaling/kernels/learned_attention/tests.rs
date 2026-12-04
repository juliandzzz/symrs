use super::*;
use crate::scaling::kernels::{GaussianExpectation, Parameter};
use symrs::DomainCondition;

const FULL_MASK: [&[bool]; 2] = [&[true; 2], &[true; 2]];

#[test]
fn tied_logits_keep_the_learned_score_tangent() {
    let query = kernel([[2, 1], [1, 3]], [[5, 2], [2, 5]]);
    let key = kernel([[1, 1], [1, 1]], [[1, 0], [0, 1]]);
    let value = kernel([[4, 0], [0, 8]], [[2, 0], [0, 6]]);
    let output = Affine::new(Parameter::Frozen(int(2)), Parameter::Trainable(int(3))).unwrap();
    let result = learned_attention(&query, &key, &value, &FULL_MASK, &output).unwrap();

    // A=(1/2,1/2). The query tangent proportional to all-ones is killed
    // by the Jacobian, while the key part contributes (3/2)K_Q(i,j).
    assert_eq!(result.nngp(), &matrix([[9, 9], [9, 9]]));
    assert_eq!(result.ntk(), &matrix([[13, 10], [10, 16]]));
}

#[test]
fn zero_query_covariance_keeps_the_query_tangent_with_tied_logits() {
    let query = kernel([[0, 0], [0, 0]], [[2, 1], [1, 3]]);
    let key = kernel([[1, 0], [0, 1]], [[7, 0], [0, 7]]);
    let value = kernel([[4, 0], [0, 8]], [[0, 0], [0, 0]]);
    let result = learned_attention(&query, &key, &value, &FULL_MASK, &identity()).unwrap();
    assert_eq!(result.nngp(), &matrix([[3, 3], [3, 3]]));
    assert_eq!(result.ntk().entry(0, 0).unwrap(), int(3));
    assert_eq!(
        result.ntk().entry(0, 1).unwrap(),
        Expr::rational(3, 2).unwrap()
    );
    assert_eq!(
        result.ntk().entry(1, 1).unwrap(),
        Expr::rational(9, 2).unwrap()
    );
}

#[test]
fn one_key_rows_route_value_grams_without_any_score_term() {
    let query = kernel([[2, 0], [0, 2]], [[3, 0], [0, 3]]);
    let key = kernel([[3, 0], [0, 3]], [[4, 0], [0, 4]]);
    let value = kernel([[7, 2], [2, 5]], [[9, 3], [3, 6]]);
    let result = learned_attention(
        &query,
        &key,
        &value,
        &[&[false, true], &[true, false]],
        &identity(),
    )
    .unwrap();
    assert_eq!(result.nngp(), &matrix([[5, 2], [2, 7]]));
    assert_eq!(result.ntk(), &matrix([[6, 3], [3, 9]]));
}

#[test]
fn exposed_joint_functional_accepts_a_thin_factor_for_singular_scores() {
    let guard = DomainCondition::NonZero(Expr::symbol("external"));
    let query_covariance = SymbolicExprMatrix::from_rows(vec![
        vec![int(1), int(1).with_domain_condition(guard.clone())],
        vec![int(1), int(1)],
    ])
    .unwrap();
    let query = Kernel::new(query_covariance, matrix([[1, 0], [0, 1]])).unwrap();
    let key = kernel([[1, 0], [0, 4]], [[1, 0], [0, 1]]);
    let value = kernel([[2, 1], [1, 3]], [[1, 0], [0, 1]]);
    let result = learned_attention(&query, &key, &value, &FULL_MASK, &identity()).unwrap();
    let entry = result.nngp().entry(0, 1).unwrap();
    let functional = GaussianExpectation::from_expr(&entry).unwrap();
    assert_eq!(functional.coordinates().len(), 4);
    let covariance = [1, 0, 1, 0, 0, 4, 0, 4, 1, 0, 1, 0, 0, 4, 0, 4].map(int);
    assert!(
        functional
            .covariance()
            .iter()
            .zip(&covariance)
            .all(|(actual, expected)| actual.without_conditions() == *expected)
    );
    assert!(functional.integrand().free_symbols_iter().next().is_none());

    let [u, v] = [Expr::symbol("u"), Expr::symbol("v")];
    let factor = matrix([[1, 0], [0, 2], [1, 0], [0, 2]]);
    let pulled = functional
        .pullback(&factor, &[u.clone(), v.clone()])
        .unwrap();
    assert!(pulled.domain_conditions().contains(&guard));
    let [e_u, e_2v] = [exp(u), exp(Expr::mul([int(2), v]))];
    let inv_sum = Expr::pow(Expr::add([e_u.clone(), e_2v.clone()]), -1).unwrap();
    let a = Expr::mul([e_u, inv_sum.clone()]);
    let b = Expr::mul([e_2v, inv_sum]);
    let expected = Expr::add([
        Expr::mul([
            a.clone(),
            Expr::add([Expr::mul([int(2), a.clone()]), b.clone()]),
        ]),
        Expr::mul([b.clone(), Expr::add([a, Expr::mul([int(3), b])])]),
    ]);
    assert_eq!(pulled.without_conditions(), expected.without_conditions());
    assert!(matches!(
        functional.pullback(&factor, &[int(0)]),
        Err(KernelError::GaussianFactorShape { .. })
    ));
    assert!(GaussianExpectation::from_expr(&result.ntk().entry(0, 1).unwrap()).is_some());
}

#[test]
fn composing_attention_does_not_capture_upstream_gaussian_coordinates() {
    let stream = kernel([[1, 0], [0, 1]], [[1, 0], [0, 1]]);
    let mask: &[&[bool]] = &FULL_MASK;
    let first = learned_attention(&stream, &stream, &stream, mask, &identity()).unwrap();
    let second = learned_attention(&stream, &stream, &first, mask, &identity()).unwrap();
    let inner_expr = first.nngp().entry(0, 1).unwrap();
    let outer_expr = second.nngp().entry(0, 1).unwrap();
    let inner = GaussianExpectation::from_expr(&inner_expr).unwrap();
    let outer = GaussianExpectation::from_expr(&outer_expr).unwrap();
    assert!(
        inner
            .coordinates()
            .iter()
            .all(|coordinate| !outer.coordinates().contains(coordinate))
    );
    let function = outer
        .pullback(
            &SymbolicExprMatrix::identity(4).unwrap(),
            &[int(0), int(0), int(0), int(0)],
        )
        .unwrap();
    let mut found_inner = false;
    function.visit_unique(|node| {
        if let Some(functional) = GaussianExpectation::from_expr(node) {
            found_inner |= functional.coordinates() == inner.coordinates();
        }
    });
    assert!(found_inner);
}

#[test]
fn learned_attention_validates_shared_site_layout_and_fixed_mask() {
    let two = kernel([[1, 0], [0, 1]], [[1, 0], [0, 1]]);
    let one = kernel([[1]], [[1]]);
    assert_eq!(
        learned_attention(&two, &one, &two, &FULL_MASK, &identity()),
        Err(KernelError::AttentionSites {
            query: 2,
            key: 1,
            value: 2
        }),
    );
    assert_eq!(
        learned_attention(&two, &two, &two, &[&[true; 2], &[false; 2]], &identity()),
        Err(KernelError::EmptyMaskRow { row: 1 }),
    );
}

fn kernel<const N: usize>(covariance: [[i32; N]; N], tangent: [[i32; N]; N]) -> Kernel {
    Kernel::new(matrix(covariance), matrix(tangent)).unwrap()
}

fn matrix<const R: usize, const C: usize>(rows: [[i32; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows.into_iter().map(|row| row.map(int).to_vec()).collect())
        .unwrap()
}

fn int(value: i32) -> Expr {
    Expr::integer(value)
}

fn identity() -> Affine {
    Affine::new(Parameter::Frozen(int(1)), Parameter::Frozen(int(0))).unwrap()
}
