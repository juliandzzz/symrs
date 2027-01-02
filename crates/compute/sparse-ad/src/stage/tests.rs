//! Differential oracles for the map, including aliases not visible to local AD.

use std::collections::HashMap;

use symrs::math::differentiate;
use symrs_core::{CancellationToken, DomainCondition, substitute, with_cancellation};

use super::*;

#[test]
fn shared_arrays_fold_constants_and_preserve_implicit_zeros_and_guards() {
    let x = Expr::symbol("x");
    let zero = Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()));
    let a = StageArray::from_rows(vec![
        vec![zero, Expr::integer(2)],
        vec![x.clone(), Expr::integer(0)],
    ])
    .unwrap();
    let b = StageArray::from_rows(vec![vec![Expr::integer(3)], vec![Expr::integer(4)]]).unwrap();
    assert!(a.plus(&b).is_err());
    assert!(b.matmul(&a).is_err());
    let product = a.matmul(&b).unwrap();
    let doubled = product.plus(&product).unwrap();
    assert_eq!(doubled.shape(), (2, 1));
    let result = doubled.sum().expressions().unwrap();
    assert_eq!(
        result,
        [
            Expr::add([Expr::integer(16), Expr::mul([Expr::integer(6), x.clone()])])
                .with_domain_condition(DomainCondition::NonZero(x))
        ]
    );
    let map = StageMap::new(&[Symbol::new("x")], &a.apply("cos"), &[load(0, 1)], 2, 2).unwrap();
    let program = map.compile().unwrap();
    let mut values = [0.0; 8];
    program.evaluate(&[1., 2.], &mut values).unwrap();
    assert_eq!(
        values,
        [
            1.,
            2_f64.cos(),
            1_f64.cos(),
            1.,
            1.,
            2_f64.cos(),
            2_f64.cos(),
            1.
        ]
    );
    assert!(program.evaluate(&[1., 0.], &mut values).is_err());
}

#[test]
fn overlapping_and_aliased_gathers_match_dense_direct_derivatives() {
    let vars = ["x", "p", "y", "a", "b"].map(Symbol::new);
    let [x, p, y, a, b] = vars.each_ref().map(|v| Expr::symbol(v.name()));
    let cost = Expr::add([
        Expr::pow(Expr::add([x.clone(), y.clone()]), 2).unwrap(),
        Expr::mul([
            p,
            Expr::add([Expr::mul([a, x.clone()]), Expr::mul([y, b.clone()])]),
        ]),
        Expr::mul([x, Expr::pow(b, 2).unwrap()]),
    ]);
    let array = StageArray::from_rows(vec![vec![cost.clone()]]).unwrap();
    for n in [1, 3, 7] {
        let decisions = n + 2;
        let loads = [
            load(1, 1),
            load(decisions, 1),
            load(2, 1),
            load(1, 1),
            load(0, 0),
        ];
        let map = StageMap::new(&vars, &array, &loads, n, decisions).unwrap();
        let flat: Vec<_> = (0..decisions + n)
            .map(|i| Symbol::new(format!("z{i}")))
            .collect();
        let unrolled: Vec<_> = (0..n)
            .map(|k| {
                let substitution: HashMap<_, _> = vars
                    .iter()
                    .zip(loads)
                    .map(|(v, input)| {
                        let global = &flat[input.offset + k * input.stride];
                        (Expr::symbol(v.name()), Expr::symbol(global.name()))
                    })
                    .collect();
                substitute(&cost, &substitution).unwrap()
            })
            .collect();
        let total = Expr::add(unrolled.clone());
        let grad: Vec<_> = flat[..decisions]
            .iter()
            .map(|v| differentiate(&total, v).unwrap())
            .collect();
        assert_dense(&map.jacobian().unwrap(), &flat, &unrolled);
        assert_dense(&map.hessian().unwrap(), &flat, &grad);
    }
}

#[test]
fn horizon_changes_only_loop_and_sparse_tables() {
    let vars = ["x", "v", "u", "y"].map(Symbol::new);
    let [x, v, u, y] = vars.each_ref().map(|s| Expr::symbol(s.name()));
    let costs = StageArray::from_rows(vec![vec![
        Expr::mul([x.clone(), v.clone()]),
        Expr::mul([v, u.clone()]),
        Expr::mul([u, y]),
    ]])
    .unwrap();
    let loads = [load(0, 2), load(1, 2), load(2, 2), load(3, 2)];
    let mut sizes = Vec::new();
    for n in [20, 100, 1_000_000] {
        let map = StageMap::new(&vars, &costs, &loads, n, 2 * n + 2).unwrap();
        let jac = map.jacobian().unwrap();
        assert_eq!(
            jac.local().pattern().color_columns().unwrap().color_count(),
            2
        );
        assert!(matches!(map.hessian(), Err(StageError::NonScalar)));
        let sum = StageMap::new(&vars, &costs.sum(), &loads, n, 2 * n + 2).unwrap();
        let hess = sum.hessian().unwrap();
        let j = jac.compile().unwrap();
        let h = hess.compile().unwrap();
        sizes.push((j.instruction_count(), h.instruction_count()));
        assert_eq!(j.output_len(), 6 * n);
        assert_eq!(h.output_len(), 6 * n);
        if n == 100 {
            let plan = hess.scatter_plan().unwrap();
            assert_eq!(plan.pattern().column_indices().len(), 4 * n + 2);
            let mut out = vec![0.0; 4 * n + 2];
            assert!(plan.scatter(&[], &mut out).is_err());
            assert!(matches!(
                plan.scatter(&vec![f64::MAX; 6 * n], &mut out),
                Err(StageError::NonFinite(_))
            ));
        }
    }
    assert!(sizes.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn layout_errors_empty_derivatives_and_cancellation() {
    let vars = [Symbol::new("x")];
    let array = StageArray::from_rows(vec![vec![Expr::symbol("x")]]).unwrap();
    let make = |inputs: &[StageInput], n| StageMap::new(&vars, &array, inputs, n, 2);
    assert!(matches!(make(&[], 1), Err(StageError::BindingCount)));
    assert!(matches!(
        make(&[load(0, 1)], 3),
        Err(StageError::MixedRole(_))
    ));
    assert!(matches!(
        make(&[load(0, usize::MAX)], 3),
        Err(StageError::Size)
    ));
    assert!(matches!(
        make(&[load(0, 0)], usize::MAX),
        Err(StageError::Size)
    ));
    assert!(matches!(
        StageMap::new(&[], &array, &[], 1, 1),
        Err(StageError::Unbound(_))
    ));
    let duplicate = [Symbol::new("x"), Symbol::new("x")];
    assert!(matches!(
        StageMap::new(&duplicate, &array, &[load(0, 0); 2], 2, 2),
        Err(StageError::Ad(SparseAdError::DuplicateVariable(_)))
    ));
    for n in [0, 2] {
        let map = make(&[load(0, 1)], n).unwrap();
        let hessian = map.hessian().unwrap();
        hessian
            .compile()
            .unwrap()
            .evaluate(&[0., 1.], &mut [])
            .unwrap();
        let plan = hessian.scatter_plan().unwrap();
        assert_eq!(plan.pattern().row_offsets(), [0, 0, 0]);
        plan.scatter(&[], &mut []).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                make(&[load(0, 0)], n),
                Err(StageError::Cancelled(_))
            ));
            assert!(matches!(
                hessian.scatter_plan(),
                Err(StageError::Cancelled(_))
            ));
            assert!(matches!(
                plan.scatter(&[], &mut []),
                Err(StageError::Cancelled(_))
            ));
        });
    }
}

#[test]
fn algebraic_cancellation_drops_only_zero_lanes() {
    let vars = ["x", "y"].map(Symbol::new);
    let [x, y] = vars.each_ref().map(|s| Expr::symbol(s.name()));
    // The mixed term cancels, even when the source has not been expanded.
    let cost = Expr::add([
        Expr::pow(Expr::add([x.clone(), y.clone()]), 2).unwrap(),
        Expr::mul([Expr::integer(-2), x, y]),
    ]);
    let array = StageArray::from_rows(vec![vec![cost]]).unwrap();
    let map = StageMap::new(&vars, &array, &[load(0, 1), load(1, 1)], 3, 4).unwrap();
    let derivative = map.hessian().unwrap();
    assert_eq!(derivative.local().pattern().column_indices(), &[0, 1]);
    assert_eq!(derivative.compile().unwrap().output_len(), 6);
    let plan = derivative.scatter_plan().unwrap();
    assert_eq!(plan.pattern().column_indices(), &[0, 1, 2, 3]);
    let mut csr = [0.; 4];
    plan.scatter(&[2.; 6], &mut csr).unwrap();
    assert_eq!(csr, [2., 4., 4., 2.]);
}

fn load(offset: usize, stride: usize) -> StageInput {
    StageInput { offset, stride }
}

fn assert_dense(derivative: &MappedDerivative<'_>, flat: &[Symbol], rows: &[Expr]) {
    let plan = derivative.scatter_plan().unwrap();
    let pat = plan.pattern();
    assert_eq!(pat.rows(), rows.len());
    let direct = rows
        .iter()
        .flat_map(|f| {
            flat[..pat.cols()]
                .iter()
                .map(move |v| differentiate(f, v).unwrap())
        })
        .collect::<Vec<_>>();
    let loads = (0..flat.len()).map(|i| load(i, 0)).collect::<Vec<_>>();
    let oracle = StageProgram::compile(flat, &direct, &loads, 1).unwrap();
    let mapped = derivative.compile().unwrap();
    for shift in [-2, 1] {
        let input: Vec<_> = (0..flat.len()).map(|i| (i as i32 + shift) as f64).collect();
        let mut expected = vec![0.; direct.len()];
        oracle.evaluate(&input, &mut expected).unwrap();
        let mut local = vec![0.; mapped.output_len()];
        let mut global = vec![f64::NAN; pat.column_indices().len()];
        mapped.evaluate(&input, &mut local).unwrap();
        plan.scatter(&local, &mut global).unwrap();
        for (r, rhs) in expected.chunks_exact(pat.cols()).enumerate() {
            let mut actual = vec![0.; pat.cols()];
            let start = pat.row_offsets()[r];
            for (j, &col) in pat.row(r).iter().enumerate() {
                actual[col] = global[start + j];
            }
            assert_eq!(actual, rhs);
        }
    }
}
