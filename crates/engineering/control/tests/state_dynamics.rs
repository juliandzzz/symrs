use num_rational::BigRational;
use symrs::{DomainCondition, Expr, Polynomial, Symbol, parse_expr};
use symrs_control::prelude::*;

fn poly(source: &str) -> Polynomial {
    Polynomial::from_expr(&parse_expr(source).unwrap()).unwrap()
}

#[test]
fn nonlinear_origin_proofs_replay_on_the_original_dynamics() {
    let states = [Symbol::new("y"), Symbol::new("x")];
    let rhs = [poly("-y - x*y"), poly("-x + y^2")];
    let system =
        StateDynamics::new(&states, &[], rhs.iter().map(Polynomial::to_expr).collect()).unwrap();
    let eps = BigRational::new(1.into(), 2.into());
    let cert = system
        .synthesize_sos_lyapunov(2, &eps, SosOptions::default())
        .unwrap()
        .unwrap();
    assert!(cert.verify(&states, &rhs, &eps).unwrap());
    let proof = system
        .verify_sos_lyapunov(&poly("x^2 + y^2"), &eps, &[], 2, SosOptions::default())
        .unwrap()
        .unwrap();
    let target = Polynomial::from_expr(&Expr::mul([
        Expr::rational(1, 2).unwrap(),
        poly("x^2+y^2").to_expr(),
    ]))
    .unwrap();
    assert!(proof.positivity.verify(&target, &[], &[]).unwrap());
    assert!(
        proof
            .decrease
            .verify(&poly("2*x^2+2*y^2"), &[], &[])
            .unwrap()
    );
}

#[test]
fn putinar_uses_a_local_neighborhood_and_rejects_vacuous_proofs() {
    let states = [Symbol::new("x")];
    let system = StateDynamics::new(&states, &[], vec![parse_expr("-x+x^3").unwrap()]).unwrap();
    let eps = BigRational::from_integer(1.into());
    let verify = |candidate: &str, region: &[Polynomial]| {
        system.verify_sos_lyapunov(&poly(candidate), &eps, region, 4, SosOptions::default())
    };
    let region = [poly("1-x^2")];
    let proof = verify("x^2", &region).unwrap().unwrap();
    assert!(
        proof
            .decrease
            .verify(&poly("2*x^2-2*x^4"), &region, &[])
            .unwrap()
    );
    assert!(verify("x^2", &[]).unwrap().is_none());
    assert!(verify("x^2", &[poly("-1")]).is_err());
    assert!(verify("1+x^2", &region).is_err());
    assert!(verify("z^2", &region).is_err());
    let guarded = Expr::symbol("x").with_conditions([DomainCondition::NonZero(Expr::symbol("x"))]);
    for rhs in [guarded, Expr::integer(1)] {
        let bad = StateDynamics::new(&states, &[], vec![rhs]).unwrap();
        assert!(
            bad.verify_sos_lyapunov(&poly("x^2"), &eps, &[], 2, SosOptions::default())
                .is_err()
        );
    }
}

#[test]
fn state_and_input_blocks_scale_past_the_dense_control_order() {
    for n in [2, 32, 256] {
        let states: Vec<_> = (0..n).map(|i| Symbol::new(format!("x{i}"))).collect();
        let field = states
            .iter()
            .map(|state| Expr::mul([Expr::symbol(state.name()), Expr::symbol("u")]))
            .collect();
        let system = StateDynamics::new(&states, &[Symbol::new("u")], field).unwrap();
        let (a, b) = system
            .sparse_state_jacobians(SparseAdLimits::default())
            .unwrap();
        assert_eq!(a.pattern().column_indices(), (0..n).collect::<Vec<_>>());
        assert!(a.values().iter().all(|v| v == &Expr::symbol("u")));
        assert_eq!(b.pattern().column_indices(), vec![0; n]);
        assert!(
            b.values()
                .iter()
                .zip(&states)
                .all(|(v, s)| v == &Expr::symbol(s.name()))
        );
        let mut columns = vec![&[1.0, 3.0][..]; n];
        columns.push(&[-2.0, 4.0]);
        assert_eq!(
            system.eval_dynamics_batch(&columns).unwrap(),
            vec![vec![-2.0, 12.0]; n]
        );
        assert!(
            system
                .sparse_state_jacobians(SparseAdLimits::default().with_max_work(0))
                .is_err()
        );
        if n == 2 {
            for lang in [KernelLanguage::C99, KernelLanguage::Rust] {
                let kernel = system.emit_dynamics_kernel("plant", lang).unwrap();
                assert!(kernel.source().contains("symrs_sparse_plant"));
            }
        }
    }
}
