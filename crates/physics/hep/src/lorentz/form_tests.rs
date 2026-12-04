use super::*;

#[test]
fn form_roundtrips_exact_arithmetic_and_builtin_tensors() {
    let input = "(2/3)*p2.p1 + i_*g_(1,mu,p1,5_) + D_(mu,nu) + e_(mu,nu,rho,sig) - x^(-2);";
    let expression = from_form_expr(input).unwrap();
    let output = to_form_expr(&expression).unwrap();
    assert_eq!(from_form_expr(&output).unwrap(), expression);
    for expected in [
        "2/3",
        "p1.p2",
        "g_(1,mu,p1,5_)",
        "d_(mu,nu)",
        "e_(mu,nu,rho,sig)",
        "x^-2",
        "i_",
    ] {
        assert!(output.contains(expected), "{output}");
    }
    assert_eq!(
        from_form_expr("i_").unwrap(),
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    );
    assert_eq!(from_form_expr("-2^2 + 6/3*2").unwrap(), Expr::integer(0));
    assert_eq!(
        from_form_expr("3/(2*5)").unwrap(),
        Expr::rational(3, 10).unwrap()
    );
    assert_eq!(from_form_expr("[mu_1]").unwrap(), Expr::symbol("mu_1"));
    assert_eq!(
        from_form_expr("Printed = p2.p1;").unwrap(),
        dot(&Momentum::new("p1"), &Momentum::new("p2"))
    );
}

#[test]
fn form_roundtrips_ordered_gamma_products() {
    let input = "4*(g_(1,zeta)*g_(1,alpha)+g_(1,nu))*g_(1,mu)";
    let expression = from_form_expr(input).unwrap();
    assert_ne!(
        from_form_expr("g_(1,zeta)*g_(1,alpha)").unwrap(),
        from_form_expr("g_(1,alpha)*g_(1,zeta)").unwrap()
    );
    let output = to_form_expr(&expression).unwrap();
    assert!(output.contains("g_(1,zeta)*g_(1,alpha)"), "{output}");
    assert_eq!(from_form_expr(&output).unwrap(), expression);
    let reordered = Expr::mul([
        Expr::apply("g_", [Expr::integer(1), Expr::symbol("nu")]),
        Expr::apply("g_", [Expr::integer(1), Expr::symbol("mu")]),
    ]);
    assert!(matches!(
        to_form_expr(&reordered),
        Err(FormIoError::Unsupported(_))
    ));
}

#[test]
fn emits_typed_lorentz_tensor() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let p = Momentum::new("p1");
    let metric = TensorExpr::metric(mu.clone(), nu.clone()).unwrap();
    let momentum = TensorExpr::momentum(p.clone(), nu.clone());
    let tensor = metric.mul(&momentum);
    let text = tensor_to_form(&tensor).unwrap();
    assert_eq!(text, "Local TensorExpr = d_(mu,nu)*p1(nu);");
    assert_eq!(
        to_form_expr(&from_form_expr(&text).unwrap()).unwrap(),
        "d_(mu,nu)*p1(nu)"
    );
    let epsilon = TensorExpr::levi_civita_momenta([
        p.clone(),
        Momentum::new("p2"),
        Momentum::new("p3"),
        Momentum::new("p4"),
    ]);
    assert!(from_form_expr(&tensor_to_form(&epsilon).unwrap()).is_ok());
    let projected = TensorExpr::projected_metric(IndexSpace::LorentzEps, mu, nu).unwrap();
    assert!(matches!(
        tensor_to_form(&projected),
        Err(FormIoError::Unsupported(_))
    ));
}

#[test]
fn rejects_nonexpressions_and_information_loss() {
    for input in [
        "Symbols x;",
        "Local F = x",
        "x; y;",
        "d_(mu)",
        "e_(mu,nu,rho)",
        "g_()",
        "g_(5_,mu)",
        "g_(1,mu)^2",
        "1/g_(1,mu)",
        "x^(1/2)",
        "x+",
        "1/0",
    ] {
        assert!(from_form_expr(input).is_err(), "accepted {input}");
    }
    assert!(to_form_expr(&from_form_expr("x/x").unwrap()).is_err());
    let text = format!("{}x{}", "(".repeat(130), ")".repeat(130));
    assert!(matches!(
        from_form_expr(&text),
        Err(FormIoError::Syntax { .. })
    ));
}
