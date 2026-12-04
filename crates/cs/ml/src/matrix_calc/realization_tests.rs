use num_rational::BigRational;

use super::*;
use crate::matrix_calc::{Dimension, KronMap, TensorExpr};

#[test]
fn bindings_check_named_shapes_when_bound_and_used() {
    let mut bindings = MatrixBindings::default();
    let n = Dimension::named("n");
    let var = MatrixVar::new("v", Shape::square(n.clone()));
    let expr = MatrixExpr::variable(var.clone());
    assert!(
        matches!(bindings.bind(var.clone(), matrix([[1, 0], [0, 1]])), Err(MatrixCalcError::UnboundDimension(name)) if name == "n")
    );
    bindings.define_dimension("n", NonZeroUsize::new(2).unwrap());
    assert!(
        matches!(bindings.evaluate(&expr), Err(MatrixCalcError::UnboundMatrix(name)) if name == "v")
    );
    assert!(matches!(
        bindings.bind(var.clone(), matrix([[1]])),
        Err(MatrixCalcError::ShapeMismatch)
    ));
    bindings.bind(var, matrix([[1, 2], [3, 4]])).unwrap();
    assert_eq!(bindings.evaluate(&expr).unwrap(), matrix([[1, 2], [3, 4]]));
    assert_eq!(
        bindings.evaluate(&MatrixExpr::extent(n)).unwrap(),
        matrix([[2]])
    );
    bindings.define_dimension("n", NonZeroUsize::MIN);
    assert!(matches!(
        bindings.evaluate(&expr),
        Err(MatrixCalcError::ShapeMismatch)
    ));
}

#[test]
fn exact_matrix_ops_reuse_shared_dag_nodes() {
    let mut bindings = MatrixBindings::default();
    let a = bind(&mut bindings, "a", [[1, 2], [3, 4]]);
    let doubled = a.plus(&a).unwrap();
    let expr = doubled.hadamard(&a.transpose()).unwrap();
    let mut lowering = Lowering {
        bindings: &bindings,
        bounds: SymbolicMatrixLimits::default(),
        memo: HashMap::new(),
    };
    let result = lowering.visit(&expr).unwrap();
    assert!(Arc::ptr_eq(&result, &lowering.visit(&expr).unwrap()));
    assert_eq!(lowering.memo.len(), 4);
    assert_eq!(*result, matrix([[2, 12], [12, 32]]));
    let product = a.matmul(&a.inverse().unwrap()).unwrap();
    assert_eq!(
        bindings.evaluate(&product).unwrap(),
        matrix([[1, 0], [0, 1]])
    );
    assert_eq!(
        bindings.evaluate(&product.trace().unwrap()).unwrap(),
        matrix([[2]])
    );
}

#[test]
fn kronecker_lowering_uses_both_quotient_and_remainder_indices() {
    let mut bindings = MatrixBindings::default();
    let a = bind(&mut bindings, "a", [[2], [3]]);
    let b = bind(&mut bindings, "b", [[5, 7, 11]]);
    let c = bind(&mut bindings, "c", [[1, 2, 3], [4, 5, 6]]);
    let mut kron = KronMap {
        a: a.shape().clone(),
        b: b.shape().clone(),
        target: Slot::A,
    };
    assert_eq!(
        bindings.evaluate(&a.kronecker(&b)).unwrap(),
        matrix([[10, 14, 22], [15, 21, 33]])
    );
    assert_eq!(
        bindings
            .evaluate(&MatrixExpr::tensor(&kron, &b, &c))
            .unwrap(),
        matrix([[52], [121]])
    );
    kron.target = Slot::B;
    assert_eq!(
        bindings
            .evaluate(&MatrixExpr::tensor(&kron, &a, &c))
            .unwrap(),
        matrix([[14, 19, 24]])
    );
}

#[test]
fn scalar_maps_apply_to_implicit_zeros_and_preserve_exact_values() {
    let mut bindings = MatrixBindings::default();
    let a = bind(&mut bindings, "a", [[0, -8, 1]]);
    let power = ScalarMap::Power(BigRational::new(1.into(), 3.into()));
    assert_eq!(
        bindings.evaluate(&a.elementwise(power).unwrap()).unwrap(),
        matrix([[0, -2, 1]])
    );
    assert_eq!(
        bindings
            .evaluate(&a.elementwise(ScalarMap::Abs).unwrap())
            .unwrap(),
        matrix([[0, 8, 1]])
    );
    let result = bindings
        .evaluate(&a.elementwise(ScalarMap::Exp).unwrap())
        .unwrap();
    assert_eq!(result.entry(0, 0).unwrap(), Expr::integer(1));
    assert_eq!(result.entry(0, 1).unwrap(), exp(Expr::integer(-8)));
    assert!(matches!(
        bindings.evaluate(&a.elementwise(ScalarMap::Log).unwrap()),
        Err(MatrixCalcError::NonPositiveLog)
    ));
    let negative = bind(&mut bindings, "negative", [[1, -8]]);
    assert!(matches!(
        bindings.evaluate(&negative.elementwise(ScalarMap::Log).unwrap()),
        Err(MatrixCalcError::NonPositiveLog)
    ));
    let reciprocal = a
        .elementwise(ScalarMap::Power(BigRational::from_integer((-1).into())))
        .unwrap();
    assert!(matches!(
        bindings.evaluate(&reciprocal),
        Err(MatrixCalcError::Scalar(_))
    ));
}

#[test]
fn sparse_map_and_product_keep_detached_source_conditions() {
    let mut bindings = MatrixBindings::default();
    let guard = DomainCondition::NonZero(Expr::symbol("x"));
    let guarded_zero = Expr::integer(0).with_domain_condition(guard.clone());
    let a = MatrixExpr::fill(Shape::scalar(), guarded_zero);
    let b = bind(&mut bindings, "b", [[2]]);
    let one = MatrixExpr::fill(
        Shape::scalar(),
        Expr::integer(1).with_domain_condition(guard.clone()),
    );
    let kron = KronMap {
        a: a.shape().clone(),
        b: b.shape().clone(),
        target: Slot::A,
    };
    for (expr, expected) in [
        (a.elementwise(ScalarMap::Exp).unwrap(), matrix([[1]])),
        (a.elementwise(ScalarMap::Abs).unwrap(), matrix([[0]])),
        (one.elementwise(ScalarMap::Log).unwrap(), matrix([[0]])),
        (a.hadamard(&b).unwrap(), matrix([[0]])),
        (a.kronecker(&b), matrix([[0]])),
        (MatrixExpr::tensor(&kron, &b, &a), matrix([[0]])),
    ] {
        let result = bindings.evaluate(&expr).unwrap();
        assert_eq!(
            result.entry(0, 0).unwrap().without_conditions(),
            expected.entry(0, 0).unwrap()
        );
        assert_eq!(result.domain_conditions(), std::slice::from_ref(&guard));
    }
}

#[test]
fn logdet_rejects_nonpositive_determinants_and_preserves_symbolic_source_domain() {
    let mut bindings = MatrixBindings::default();
    let negative = bind(&mut bindings, "neg", [[1, 2], [3, 4]]);
    let singular = bind(&mut bindings, "zero", [[1, 1], [1, 1]]);
    for expr in [negative, singular] {
        assert!(matches!(
            bindings.evaluate(&expr.logdet().unwrap()),
            Err(MatrixCalcError::NonPositiveLog)
        ));
    }
    let a = bind(&mut bindings, "a", [[-2, 0], [0, -3]]);
    assert_eq!(
        bindings
            .evaluate(&a.logdet().unwrap())
            .unwrap()
            .entry(0, 0)
            .unwrap(),
        ln(Expr::integer(6))
    );
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let supplied = DomainCondition::NonZero(y);
    let guarded_x = x.with_domain_condition(supplied.clone());
    let expr = MatrixExpr::fill(Shape::scalar(), guarded_x)
        .logdet()
        .unwrap();
    let result = bindings.evaluate(&expr).unwrap();
    let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()]);
    assert!(result.domain_conditions().contains(&supplied));
    assert!(result.domain_conditions().contains(&positive));
    assert_eq!(result.entry(0, 0).unwrap().without_conditions(), ln(x));
}

#[test]
fn reindex_permutates_packed_axes_and_preserves_a_detached_guard() {
    let batch = Dimension::known(NonZeroUsize::new(2).unwrap());
    let steps = Dimension::named("steps");
    let features = batch.clone();
    let shape = Shape::new(batch.product(&steps), features.clone());
    let var = MatrixVar::new("tensor", shape);
    let tensor = TensorExpr::from_matrix(
        vec![batch, steps, features],
        MatrixExpr::variable(var.clone()),
    )
    .unwrap();
    let unfolded = tensor.unfold(&[2, 0, 1], 1).unwrap();
    let mut bindings = MatrixBindings::default();
    assert!(matches!(
        bindings.evaluate(&unfolded),
        Err(MatrixCalcError::UnboundDimension(name)) if name == "steps"
    ));
    bindings.define_dimension("steps", NonZeroUsize::new(3).unwrap());
    let guard = DomainCondition::NonZero(Expr::symbol("u"));
    let value = SymbolicExprMatrix::from_triplets(
        6,
        2,
        [
            (0, 0, Expr::integer(0).with_domain_condition(guard.clone())),
            (2, 1, Expr::integer(5)),
            (4, 0, Expr::integer(7)),
        ],
    )
    .unwrap();
    bindings.bind(var, value).unwrap();
    let result = bindings.evaluate(&unfolded).unwrap();
    assert_eq!(result.shape(), (2, 6));
    assert_eq!(result.stored_entries(), 2);
    assert_eq!(result.entry(0, 4).unwrap(), Expr::integer(7));
    assert_eq!(result.entry(1, 2).unwrap(), Expr::integer(5));
    assert_eq!(result.domain_conditions(), &[guard]);
}

#[test]
fn resource_guards_distinguish_dense_work_from_sparse_shapes() {
    let bindings = MatrixBindings::default();
    let dim = Dimension::known(NonZeroUsize::new(512).unwrap());
    let shape = Shape::square(dim.clone());
    let zero = MatrixExpr::fill(shape.clone(), Expr::integer(0));
    assert_eq!(bindings.evaluate(&zero).unwrap().stored_entries(), 0);
    for dense in [
        MatrixExpr::fill(shape, Expr::integer(1)),
        zero.elementwise(ScalarMap::Exp).unwrap(),
    ] {
        assert!(matches!(
            bindings.evaluate(&dense),
            Err(MatrixCalcError::Matrix(
                SymbolicMatrixError::ResourceLimit {
                    resource: SymbolicMatrixResource::InputEntries,
                    ..
                }
            ))
        ));
    }
    assert_eq!(
        bindings
            .evaluate(&MatrixExpr::identity(dim))
            .unwrap()
            .stored_entries(),
        512
    );
    let huge = MatrixExpr::identity(Dimension::known(NonZeroUsize::MAX));
    let larger = huge.kronecker(&MatrixExpr::identity(Dimension::known(
        NonZeroUsize::new(2).unwrap(),
    )));
    assert!(matches!(
        bindings.evaluate(&larger),
        Err(MatrixCalcError::DimensionOverflow)
    ));
}

fn matrix<const R: usize, const C: usize>(data: [[i32; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        data.into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}

fn bind<const R: usize, const C: usize>(
    bindings: &mut MatrixBindings,
    name: &str,
    data: [[i32; C]; R],
) -> MatrixExpr {
    let shape = Shape::new(
        Dimension::known(NonZeroUsize::new(R).unwrap()),
        Dimension::known(NonZeroUsize::new(C).unwrap()),
    );
    let var = MatrixVar::new(name, shape);
    bindings.bind(var.clone(), matrix(data)).unwrap();
    MatrixExpr::variable(var)
}
