use super::*;
use crate::{Expr, ExprExt};
use std::{collections::BTreeMap, num::NonZeroUsize};

fn fixed(n: usize) -> DimExpr {
    DimExpr::known(NonZeroUsize::new(n).unwrap())
}
fn matrix(name: &str, m: &DimExpr, n: &DimExpr) -> TensorExpr {
    TensorExpr::variable(name, vec![m.clone(), n.clone()])
}
fn integers(xs: &[i64]) -> Vec<Expr> {
    xs.iter().copied().map(Expr::integer).collect()
}

#[test]
fn least_squares_matches_independent_entrywise_first_and_second_derivatives() -> Result<()> {
    let [m, n, k] = ["m", "n", "k"].map(DimExpr::named);
    let a = matrix("A", &m, &n);
    let x = matrix("X", &n, &k);
    let b = matrix("B", &m, &k);
    let v = matrix("V", &n, &k);
    let residual = a.matmul(&x)?.sub(&b)?;
    let loss = residual.squared_norm()?;
    let gradient = loss.gradient(&x)?;
    let hessian = loss.hessian(&x)?;
    let hvp = loss.hvp(&x, &v)?;
    assert_eq!(hessian.axes(), [n.clone(), k.clone(), n, k]);
    for (m, n, k) in [(2, 3, 2), (4, 2, 1), (3, 1, 3)] {
        let mut env = TensorBindings::default();
        for (name, value) in [("m", m), ("n", n), ("k", k)] {
            env.set_size(name, NonZeroUsize::new(value).unwrap());
        }
        let entries: Vec<_> = (0..n * k).map(|i| format!("x{i}")).collect();
        let coefficients = |count| {
            (0..count)
                .map(|i| Expr::integer(((i * 5 + 2) % 7) as i64 - 3))
                .collect::<Vec<_>>()
        };
        env.bind(&a, coefficients(m * n))?;
        env.bind(&b, coefficients(m * k))?;
        env.bind(&x, entries.iter().map(Expr::symbol).collect())?;
        let direction = coefficients(n * k);
        env.bind(&v, direction.clone())?;
        let objective = env.evaluate(&loss)?.remove(0);
        let g = env.evaluate(&gradient)?;
        let h = env.evaluate(&hessian)?;
        let flat = env.unfold(&hessian, 2)?;
        assert_eq!((flat.rows(), flat.columns()), (n * k, n * k));
        let action = env.evaluate(&hvp)?;
        let gn = env.evaluate(&residual.gauss_newton_product(&x, &v)?)?;
        for (i, xi) in entries.iter().enumerate() {
            let dg = objective.diff(xi.as_str()).unwrap();
            assert_eq!(g[i].expand()?, dg.expand()?);
            let mut row = vec![];
            for (j, xj) in entries.iter().enumerate() {
                let d2 = dg.diff(xj.as_str()).unwrap();
                assert_eq!(h[i * n * k + j], d2);
                assert_eq!(flat[(i, j)], d2);
                row.push(Expr::mul([d2, direction[j].clone()]));
            }
            assert_eq!(action[i], Expr::add(row));
            assert_eq!(action[i], Expr::mul([Expr::integer(2), gn[i].clone()]));
        }
    }
    Ok(())
}

#[test]
fn trace_and_quadratic_preserve_nonsymmetric_factor_order() -> Result<()> {
    let d = DimExpr::named("n");
    let a = matrix("A", &d, &d);
    let x = matrix("X", &d, &d);
    let b = matrix("B", &d, &d);
    let trace = a.matmul(&x)?.matmul(&b)?.trace()?;
    assert_eq!(trace.gradient(&x)?, b.matmul(&a)?.transpose()?);
    let v = matrix("v", &d, &DimExpr::one());
    let q = v.transpose()?.matmul(&a)?.matmul(&v)?.sum_all()?;
    let mut env = TensorBindings::default();
    env.set_size("n", NonZeroUsize::new(2).unwrap());
    env.bind(&a, integers(&[1, 2, -3, 4]))?;
    env.bind(&v, integers(&[2, 3]))?;
    assert_eq!(env.evaluate(&q.gradient(&v)?)?, integers(&[1, 22]));
    assert_eq!(env.evaluate(&q.hessian(&v)?)?, integers(&[2, -1, -1, 8]));
    Ok(())
}

#[test]
fn inverse_logdet_solve_and_cholesky_have_exact_directional_residuals() -> Result<()> {
    let n = fixed(2);
    let x = matrix("X", &n, &n);
    let v = matrix("V", &n, &n);
    let id = TensorExpr::delta(n);
    let mut env = TensorBindings::default();
    env.bind(&x, integers(&[2, 1, 0, 3]))?;
    env.bind(&v, integers(&[1, 2, -1, 0]))?;
    let d = x.inverse()?.jvp(&x, &v)?;
    let exact = [(-1, 3), (-2, 9), (1, 6), (-1, 18)]
        .into_iter()
        .map(|(p, q)| Expr::rational(p, q))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(env.evaluate(&d)?, exact);
    assert_eq!(env.evaluate(&x.solve(&id)?.jvp(&x, &v)?)?, exact);
    assert_eq!(
        env.evaluate(&x.logdet()?.hvp(&x, &v)?)?,
        env.evaluate(&d.transpose()?)?
    );
    env.bind(&x, integers(&[4, 2, 2, 10]))?;
    env.bind(&v, integers(&[4, 1, 1, 6]))?;
    let l = x.cholesky()?;
    let dl = l.jvp(&x, &v)?;
    assert_eq!(env.evaluate(&dl)?, integers(&[1, 0, 0, 1]));
    Ok(())
}

#[test]
fn softmax_loss_matches_independent_directional_finite_differences() -> Result<()> {
    let n = fixed(3);
    let x = TensorExpr::variable("logits", vec![n.clone()]);
    let v = TensorExpr::variable("direction", vec![n]);
    let y = x.map(Unary::Tanh).softmax(0)?;
    let objective = y.squared_norm()?;
    let mut env = TensorBindings::default();
    env.bind(&x, integers(&[1, -1, 0]))?;
    env.bind(&v, integers(&[2, 1, -1]))?;
    let number = |expr: Expr| {
        crate::math::numeric::eval::evaluate_real_binary64(&expr, &BTreeMap::new()).unwrap()
    };
    let actual = number(env.evaluate(&objective.jvp(&x, &v)?)?.remove(0));
    let d2 = number(
        env.evaluate(&objective.hvp(&x, &v)?.hadamard(&v)?.sum_all()?)?
            .remove(0),
    );
    let f = |t: f64| {
        let a = [1.0 + 2.0 * t, -1.0 + t, -t].map(|z| z.tanh().exp());
        let sum = a.iter().sum::<f64>();
        a.into_iter().map(|p| (p / sum).powi(2)).sum::<f64>()
    };
    let h = 1e-4;
    let expected = (f(h) - f(-h)) / (2.0 * h);
    let second = (f(h) - 2.0 * f(0.0) + f(-h)) / (h * h);
    assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
    assert!((d2 - second).abs() < 1e-6, "{d2} vs {second}");
    Ok(())
}

#[test]
fn scalar_and_disconnected_paths_respect_shape_and_zero_derivatives() -> Result<()> {
    let a = TensorExpr::variable("a", vec![]);
    let x = TensorExpr::variable("x", vec![fixed(2)]);
    assert_eq!(a.gradient(&a)?, TensorExpr::scalar(Expr::integer(1)));
    assert!(a.jacobian(&x)?.is_zero());
    assert!(x.gradient(&a).is_err());
    assert!(x.jvp(&x, &a).is_err());
    assert!(x.vjp(&a, &a).is_err());
    assert!(a.gradient(&x.map(Unary::Exp)).is_err());
    assert!(x.permute(&[1]).is_err());
    assert!(x.sum(1).is_err());
    assert!(x.trace().is_err());
    assert!(x.reshape(vec![fixed(3)]).is_err());
    Ok(())
}

#[test]
fn svd_reconstruction_has_identity_differential_including_rectangular_complement() -> Result<()> {
    let x = matrix("X", &fixed(3), &fixed(2));
    let dx = matrix("H", &fixed(3), &fixed(2));
    let [i, j, k] = [0, 1, 2].map(IndexId);
    let reconstructed = TensorExpr::einsum(
        vec![
            (x.svd(SvdPart::U)?, vec![i, k]),
            (x.svd(SvdPart::S)?, vec![k]),
            (x.svd(SvdPart::Vt)?, vec![k, j]),
        ],
        &[i, j],
    )?;
    let mut env = TensorBindings::default();
    env.bind(&x, integers(&[2, 0, 0, 3, 0, 0]))?;
    let tangent = integers(&[1, 2, -1, 0, 2, 4]);
    env.bind(&dx, tangent.clone())?;
    assert_eq!(env.evaluate(&reconstructed.jvp(&x, &dx)?)?, tangent);
    Ok(())
}

#[test]
fn shared_residual_dags_compare_by_graph_not_tree_size() -> Result<()> {
    let build = || -> Result<TensorExpr> {
        let mut x = TensorExpr::variable("x", vec![DimExpr::named("n")]);
        for _ in 0..96 {
            x = x.add(&x.map(Unary::Tanh))?;
        }
        Ok(x)
    };
    let a = build()?;
    let b = build()?;
    assert_eq!(a, b);
    assert_eq!(a.node_count(), 193);
    let x = TensorExpr::variable("x", a.axes().to_vec());
    let loss = a.sum_all()?;
    let g = loss.gradient(&x)?;
    let hv = loss.hvp(&x, &TensorExpr::ones(x.axes().to_vec()))?;
    assert!(g.node_count() < 10 * a.node_count());
    assert!(hv.node_count() < 30 * a.node_count());
    Ok(())
}

#[test]
fn repeated_and_free_labels_agree_in_pushforward_pullback_and_gram() -> Result<()> {
    let n = fixed(2);
    let x = matrix("x", &n, &n);
    let v = matrix("v", &n, &n);
    let [i, j] = [usize::MAX, 0].map(IndexId);
    // y_i = x_ii sum_j x_ij, with two paths to the diagonal.
    let y = TensorExpr::einsum(vec![(x.clone(), vec![i, i]), (x.clone(), vec![i, j])], &[i])?;
    let mut env = TensorBindings::default();
    env.bind(&x, integers(&[1, 2, 3, 4]))?;
    env.bind(&v, integers(&[1, 2, 1, -1]))?;
    assert_eq!(
        env.evaluate(&y.jacobian(&x)?)?,
        integers(&[4, 1, 0, 0, 0, 0, 4, 11])
    );
    assert_eq!(env.evaluate(&y.jvp(&x, &v)?)?, integers(&[6, -7]));
    assert_eq!(
        env.evaluate(&y.vjp(&x, &TensorExpr::ones(vec![n]))?)?,
        integers(&[4, 1, 4, 11])
    );
    let gram = env.evaluate(&y.gauss_newton(&x)?)?;
    assert_eq!(
        gram,
        integers(&[16, 4, 0, 0, 4, 1, 0, 0, 0, 0, 16, 44, 0, 0, 44, 121])
    );
    assert_eq!(
        env.evaluate(&y.gauss_newton_product(&x, &v)?)?,
        integers(&[24, 6, -28, -77])
    );
    Ok(())
}

#[test]
fn third_derivative_and_smooth_activation_identities() -> Result<()> {
    let x = TensorExpr::variable("x", vec![]);
    let mut env = TensorBindings::default();
    env.bind(&x, integers(&[0]))?;
    let cube = x.map(Unary::Pow(num_rational::BigRational::from_integer(
        3.into(),
    )));
    assert_eq!(
        env.evaluate(&cube.hessian(&x)?.gradient(&x)?)?,
        integers(&[6])
    );
    let softplus = x.map(Unary::Softplus);
    assert_eq!(softplus.gradient(&x)?, x.map(Unary::Sigmoid));
    assert_eq!(
        env.evaluate(&softplus.hessian(&x)?)?,
        vec![Expr::rational(1, 4)?]
    );
    assert_eq!(
        env.evaluate(&x.map(Unary::Sin).hessian(&x)?.gradient(&x)?)?,
        integers(&[-1])
    );
    Ok(())
}

#[test]
fn weyl_cycles_cost_primal_contractions_independently_of_ad() -> Result<()> {
    let d = DimExpr::named("d");
    let pair = d.product(&d);
    let block = pair.product(&pair);
    let c = TensorExpr::variable("C", vec![d; 4]);
    let x = c.reshape(vec![pair.clone(); 2])?;
    // Diagonal Weyl curvature: each Ricci row sums to 1 + 2 - 3 = 0.
    let mut env = TensorBindings::default();
    env.set_size("d", NonZeroUsize::new(4).unwrap());
    let entries = (0..256).map(|p| {
        let [i, j, k, l] = [p / 64, p / 16 % 4, p / 4 % 4, p % 4];
        let sign = i32::from((i, j) == (k, l)) - i32::from((i, j) == (l, k));
        Expr::integer([0, 1, 2, -3][i ^ j] * sign)
    });
    env.bind(&c, entries.collect())?;
    for (n, expected) in [(4, 3136), (5, -13440)] {
        let factors = (0..n)
            .map(|i| {
                let ids = (0..4).map(|j| IndexId((2 * i + j) % (2 * n))).collect();
                (c.clone(), ids)
            })
            .collect();
        let direct = TensorExpr::einsum(factors, &[])?;
        let paired = (1..n).try_fold(x.clone(), |y, _| y.matmul(&x))?.trace()?;
        for expr in [&direct, &paired] {
            assert_eq!(env.evaluate(expr)?, [Expr::integer(expected)]);
        }
        let cost = direct.primal_cost()?;
        assert_eq!(cost, paired.primal_cost()?);
        // n-2 dense d²-by-d² products, then a scalar inner product.
        let flops = fixed(2 * (n - 2))
            .product(&block)
            .product(&pair)
            .plus(&fixed(2).product(&block));
        assert_eq!(cost.flops, Some(flops));
        assert_eq!(
            cost.peak_scratch,
            [fixed(2).product(&block).plus(&DimExpr::one())]
        );
        for width in [4_usize, 5, 6, 8] {
            let sizes = BTreeMap::from([("d".into(), NonZeroUsize::new(width).unwrap())]);
            assert_eq!(
                cost.realize(&sizes)?,
                (
                    2 * ((n - 2) * width.pow(6) + width.pow(4)),
                    2 * width.pow(4) + 1
                )
            );
            assert_eq!(direct.cross_country(&c, &sizes)?.1.work, 0);
            assert_eq!(
                paired.cross_country(&c, &sizes)?.1.work,
                width.pow(8) as u128
            );
        }
    }
    Ok(())
}

#[test]
fn primal_cost_tracks_shared_results_through_views_until_last_use() -> Result<()> {
    let sizes = BTreeMap::new();
    let a = matrix("A", &fixed(2), &fixed(3));
    assert_eq!(a.transpose()?.primal_cost()?.realize(&sizes)?, (0, 0));
    let gram = a.matmul(&a.transpose()?)?;
    let flat = gram.reshape(vec![fixed(4)])?;
    // The two reads of the view share one 2×2 buffer; the final dot
    // product allocates a scalar before releasing it.
    let norm = flat.squared_norm()?;
    assert_eq!(norm.primal_cost()?.realize(&sizes)?, (24 + 8, 5));
    // The shared norm is computed only once, including through a map.
    let exp = norm.map(Unary::Exp);
    let product = exp.hadamard(&exp)?;
    assert_eq!(product.primal_cost()?.realize(&sizes)?, (24 + 8 + 1, 5));
    Ok(())
}

#[test]
fn primal_cost_preserves_symbolic_peaks_and_checked_binding() -> Result<()> {
    let [m, n] = ["m", "n"].map(DimExpr::named);
    let a = matrix("A", &m, &n);
    let b = matrix("B", &n, &m);
    let cost = a
        .sum(0)?
        .map(Unary::Exp)
        .sum_all()?
        .map(Unary::Exp)
        .add(&b.sum(0)?.map(Unary::Exp).sum_all()?.map(Unary::Exp))?
        .primal_cost()?;
    assert!(matches!(
        cost.realize(&BTreeMap::new()),
        Err(TensorError::UnboundDimension(_))
    ));
    for (m, n) in [(2, 10), (10, 2)] {
        let sizes = [("m", m), ("n", n)]
            .map(|(name, size)| (name.to_owned(), NonZeroUsize::new(size).unwrap()))
            .into();
        assert_eq!(cost.realize(&sizes)?, (2 * m * n + m + n, m.max(n)));
    }
    let huge = matrix("H", &fixed(usize::MAX), &fixed(2));
    assert!(matches!(
        huge.sum_all()?.primal_cost()?.realize(&BTreeMap::new()),
        Err(TensorError::DimensionOverflow)
    ));
    Ok(())
}
