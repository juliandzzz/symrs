use symrs_core::Expr;
use symrs_hep::{Index, Momentum, TensorExpr, dot};

use super::support::*;

#[test]
fn metric_contracts_to_kronecker_delta() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let rho = Index::lorentz("rho");
    let dimensions = symbolic_dimensions();
    let left = TensorExpr::metric(mu.clone(), nu.clone())
        .expect("upper metric")
        .mul(&TensorExpr::metric(nu.flipped(), rho.flipped()).expect("lower metric"))
        .contract(&dimensions)
        .expect("metric contraction");
    let expected = TensorExpr::delta(mu, rho.flipped())
        .expect("delta")
        .contract(&dimensions)
        .expect("delta canonicalization");
    assert_eq!(left, expected);
}

#[test]
fn metric_trace_is_the_dimension() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let dimensions = symbolic_dimensions();
    let contraction = TensorExpr::metric(mu.clone(), nu.clone())
        .expect("upper metric")
        .mul(&TensorExpr::metric(mu.flipped(), nu.flipped()).expect("lower metric"))
        .contract(&dimensions)
        .expect("metric trace");
    assert_eq!(
        contraction.scalar_value().expect("scalar metric trace"),
        Expr::symbol("d")
    );
}

#[test]
fn momentum_metric_raises_an_index() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let momentum = Momentum::new("p");
    let dimensions = symbolic_dimensions();
    let raised = TensorExpr::momentum(momentum.clone(), mu.flipped())
        .mul(&TensorExpr::metric(mu, nu.clone()).expect("metric"))
        .contract(&dimensions)
        .expect("index raising");
    let expected = TensorExpr::momentum(momentum, nu);
    assert_eq!(raised, expected);
}

#[test]
fn momentum_contraction_is_the_inner_product() {
    let mu = Index::lorentz("mu");
    let left = Momentum::new("p");
    let right = Momentum::new("q");
    let dimensions = symbolic_dimensions();
    let contraction = TensorExpr::momentum(left.clone(), mu.flipped())
        .mul(&TensorExpr::momentum(right.clone(), mu))
        .contract(&dimensions)
        .expect("momentum contraction");
    assert_eq!(
        contraction
            .scalar_value()
            .expect("scalar momentum contraction"),
        dot(&left, &right)
    );
}

#[test]
fn dummy_indices_alpha_rename_and_combine() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let dimensions = symbolic_dimensions();
    let first = TensorExpr::tensor("T", vec![mu.clone(), mu.flipped()]);
    let second = TensorExpr::tensor("T", vec![nu.clone(), nu.flipped()]);
    let combined = first
        .add(&second)
        .contract(&dimensions)
        .expect("dummy canonicalization");
    assert_eq!(combined.terms().len(), 1);
    assert_eq!(combined.terms()[0].coefficient(), &Expr::integer(2));
}

#[test]
fn kronecker_delta_contracts_a_tensor_index() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let rho = Index::lorentz("rho");
    let dimensions = symbolic_dimensions();
    let contraction = TensorExpr::delta(mu.clone(), nu.flipped())
        .expect("delta")
        .mul(&TensorExpr::tensor("T", vec![nu.clone(), rho.clone()]))
        .contract(&dimensions)
        .expect("delta contraction");
    let expected = TensorExpr::tensor("T", vec![mu, rho]);
    assert_eq!(contraction, expected);
}

#[test]
fn metric_network_dummy_indices_combine() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let rho = Index::lorentz("rho");
    let sigma = Index::lorentz("sigma");
    let dimensions = symbolic_dimensions();
    let build = |left: Index, right: Index| {
        TensorExpr::metric(left.clone(), right.clone())
            .expect("metric")
            .mul(&TensorExpr::tensor(
                "T",
                vec![left.flipped(), right.flipped()],
            ))
    };
    let combined = build(mu, nu)
        .add(&build(rho, sigma))
        .contract(&dimensions)
        .expect("network contraction");
    assert_eq!(combined.terms().len(), 1);
    assert_eq!(combined.terms()[0].coefficient(), &Expr::integer(2));
}

#[test]
fn kronecker_delta_chain_contracts() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let rho = Index::lorentz("rho");
    let dimensions = symbolic_dimensions();
    let contraction = TensorExpr::delta(mu.clone(), nu.flipped())
        .expect("delta")
        .mul(&TensorExpr::delta(nu, rho.flipped()).expect("delta"))
        .contract(&dimensions)
        .expect("delta chain");
    let expected = TensorExpr::delta(mu, rho.flipped()).expect("delta");
    assert_eq!(contraction, expected);
}
