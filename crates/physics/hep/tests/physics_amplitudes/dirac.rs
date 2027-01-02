use symrs_core::{Expr, ExprView, expand};
use symrs_hep::{
    DiracChain, DiracElement, DiracSum, DiracTerm, Index, Momentum, TensorExpr, dirac_trace, dot,
};

use super::support::*;

#[test]
fn dirac_trace_normalization_is_four() {
    let trace =
        dirac_trace(&DiracChain::scalar(Expr::integer(1)), &symbolic_d()).expect("trivial trace");
    assert_eq!(
        trace.scalar_value().expect("scalar trace"),
        Expr::integer(4)
    );
}

#[test]
fn dirac_odd_trace_vanishes() {
    let mu = Index::lorentz("mu");
    let chain = DiracChain::new(vec![DiracElement::Gamma(mu)]).expect("gamma chain");
    let trace = dirac_trace(&chain, &symbolic_d()).expect("odd trace");
    assert_eq!(trace.scalar_value().expect("scalar zero"), Expr::integer(0));
}

#[test]
fn dirac_two_gamma_trace_is_a_metric() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let chain = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(nu.clone()),
    ])
    .expect("gamma chain");
    let trace = dirac_trace(&chain, &symbolic_d()).expect("two-gamma trace");
    let expected = TensorExpr::metric(mu, nu)
        .expect("metric")
        .scale(Expr::integer(4))
        .contract(&symbolic_dimensions())
        .expect("canonical metric");
    assert_eq!(trace, expected);
}

#[test]
fn dirac_slashed_trace_is_four_dot_products() {
    let left = Momentum::new("p");
    let right = Momentum::new("q");
    let chain = DiracChain::slash(left.clone()).product(&DiracChain::slash(right.clone()));
    let trace = dirac_trace(&chain, &symbolic_d()).expect("slashed trace");
    assert_eq!(
        trace.scalar_value().expect("scalar slashed trace"),
        Expr::mul([Expr::integer(4), dot(&left, &right)])
    );
}

#[test]
fn dirac_four_gamma_trace_matches_wick_pairings() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let rho = Index::lorentz("rho");
    let sigma = Index::lorentz("sigma");
    let chain = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(nu.clone()),
        DiracElement::Gamma(rho.clone()),
        DiracElement::Gamma(sigma.clone()),
    ])
    .expect("gamma chain");
    let trace = dirac_trace(&chain, &symbolic_d()).expect("four-gamma trace");
    let dimensions = symbolic_dimensions();
    let metric = |left: Index, right: Index| {
        TensorExpr::metric(left, right)
            .expect("metric")
            .contract(&dimensions)
            .expect("metric canonicalization")
    };
    let expected = metric(mu.clone(), nu.clone())
        .mul(&metric(rho.clone(), sigma.clone()))
        .add(
            &metric(mu.clone(), rho.clone())
                .mul(&metric(nu.clone(), sigma.clone()))
                .scale(Expr::integer(-1)),
        )
        .add(&metric(mu, sigma).mul(&metric(nu, rho)))
        .scale(Expr::integer(4))
        .contract(&dimensions)
        .expect("expected trace");
    assert_eq!(trace, expected);
}

#[test]
fn dirac_contraction_identities_zero_and_one_gamma() {
    let dimensions = symbolic_dimensions();
    let d = symbolic_d();
    let mu = Index::lorentz("mu");
    let alpha = Index::lorentz("alpha");

    let zero_gamma = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(mu.flipped()),
    ])
    .expect("gamma chain")
    .contract_dummy(&dimensions)
    .expect("zero-gamma contraction");
    assert_eq!(zero_gamma, DiracSum::scalar(d.expr().clone()));

    let one_gamma = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(alpha.clone()),
        DiracElement::Gamma(mu.flipped()),
    ])
    .expect("gamma chain")
    .contract_dummy(&dimensions)
    .expect("one-gamma contraction");
    let expected = contraction_sum(
        Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(-1), d.expr().clone()]),
        ]),
        DiracChain::gamma(alpha).expect("gamma chain"),
    );
    assert_eq!(one_gamma, expected);
}

#[test]
fn cliford_anticommutator_is_the_metric() {
    let mu = Index::lorentz("mu");
    let nu = Index::lorentz("nu");
    let mut anticommutator = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(nu.clone()),
    ])
    .expect("gamma chain")
    .anticommute()
    .expect("first ordering")
    .add(
        &DiracChain::new(vec![
            DiracElement::Gamma(nu.clone()),
            DiracElement::Gamma(mu.clone()),
        ])
        .expect("gamma chain")
        .anticommute()
        .expect("second ordering"),
    );
    anticommutator.canonicalize();
    let expected = DiracSum::from_term(DiracTerm::new(
        Expr::integer(2),
        TensorExpr::metric(mu, nu).expect("metric"),
        DiracChain::new(Vec::new()).expect("scalar chain"),
    ));
    assert_eq!(anticommutator, expected);
}

#[test]
fn dirac_six_gamma_trace_contracts_to_four_d_cubed() {
    let dimensions = symbolic_dimensions();
    let indices: Vec<Index> = ["a", "b", "c", "d", "e", "f"]
        .into_iter()
        .map(Index::lorentz)
        .collect();
    let chain = DiracChain::new(indices.iter().cloned().map(DiracElement::Gamma).collect())
        .expect("gamma chain");
    let mut contracted = dirac_trace(&chain, &symbolic_d()).expect("six-gamma trace");
    for pair in 0..3 {
        let left = indices[2 * pair].flipped();
        let right = indices[2 * pair + 1].flipped();
        contracted = contracted.mul(&TensorExpr::metric(left, right).expect("metric"));
    }
    let scalar = contracted
        .contract(&dimensions)
        .expect("six-gamma contraction")
        .scalar_value()
        .expect("scalar six-gamma trace");
    let d = symbolic_d();
    let expected = Expr::mul([
        Expr::integer(4),
        Expr::pow(d.expr().clone(), 3).expect("d cubed"),
    ]);
    assert_rational_eq(&scalar, &expected);
}

#[test]
fn dirac_four_slashed_trace_matches_wick_expansion() {
    let p = Momentum::new("p");
    let q = Momentum::new("q");
    let r = Momentum::new("r");
    let s = Momentum::new("s");
    let chain = DiracChain::slash(p.clone())
        .product(&DiracChain::slash(q.clone()))
        .product(&DiracChain::slash(r.clone()))
        .product(&DiracChain::slash(s.clone()));
    let trace = dirac_trace(&chain, &symbolic_d())
        .expect("four-slashed trace")
        .scalar_value()
        .expect("scalar four-slashed trace");
    let expected = Expr::mul([
        Expr::integer(4),
        Expr::add([
            Expr::mul([dot(&p, &q), dot(&r, &s)]),
            Expr::mul([Expr::integer(-1), dot(&p, &r), dot(&q, &s)]),
            Expr::mul([dot(&p, &s), dot(&q, &r)]),
        ]),
    ]);
    assert_rational_eq(&abstract_dots(&trace), &abstract_dots(&expected));
}

#[test]
fn long_slash_traces_have_every_signed_matching() {
    for n in [8, 10, 12] {
        let momenta = shuffled_momenta(n);
        let chain = DiracChain::new(momenta.iter().cloned().map(DiracElement::Slash).collect())
            .expect("slash chain");
        let scalar = trace_scalar(&chain);
        let ExprView::Add(terms) = scalar.view() else {
            panic!("expected a sum of matchings")
        };
        assert_eq!(terms.len(), (1..n).step_by(2).product::<usize>());
        let mut pairs = std::collections::HashMap::new();
        for (i, p) in momenta.iter().enumerate() {
            for (j, q) in momenta.iter().enumerate().skip(i + 1) {
                pairs.insert(dot(p, q), [i, j]);
            }
        }
        // Each matching has the sign of its permutation of the original slots.
        // The order of whole pairs does not change this parity.
        for term in terms {
            let ExprView::Mul(factors) = term.view() else {
                panic!("expected a product")
            };
            let (coefficient, dots) = factors.split_first().expect("trace coefficient");
            let mut permutation: Vec<_> = dots.iter().flat_map(|d| pairs[d]).collect();
            let inversions: usize = permutation
                .iter()
                .enumerate()
                .map(|(i, x)| permutation[..i].iter().filter(|y| *y > x).count())
                .sum();
            assert_eq!(
                coefficient,
                &Expr::integer(if inversions % 2 == 0 { 4 } else { -4 })
            );
            permutation.sort_unstable();
            assert!(permutation.into_iter().eq(0..n));
        }
    }
}

#[test]
fn crossed_gamma_traces_obey_cyclic_clifford_contraction() {
    let momenta = shuffled_momenta(10);
    let elements: Vec<_> = momenta.into_iter().map(DiracElement::Slash).collect();
    let plain = trace_scalar(&DiracChain::new(elements.clone()).expect("slash chain"));
    let gamma = Index::lorentz("a");
    let d = symbolic_d().expr().clone();
    for width in [1, 3] {
        let mut crossed = elements.clone();
        let split = elements.len() - width;
        crossed.insert(split, DiracElement::Gamma(gamma.flipped()));
        crossed.insert(0, DiracElement::Gamma(gamma.clone()));
        if width == 3 {
            crossed.rotate_left(4);
        }
        let contracted = trace_scalar(&DiracChain::new(crossed).expect("crossed chain"));
        let expected = if width == 1 {
            (2 - &d) * &plain
        } else {
            let mut reversed = elements.clone();
            reversed[split..].reverse();
            let reversed = trace_scalar(&DiracChain::new(reversed).expect("reversed"));
            (4 - &d) * &plain - 2 * reversed
        };
        assert_eq!(expand(&contracted).unwrap(), expand(&expected).unwrap());
    }
}

#[test]
fn trace_and_tensor_contraction_propagate_cancellation() {
    use symrs_core::{CancellationToken, with_cancellation};
    use symrs_hep::{DiracError, TensorError};

    let token = CancellationToken::new();
    token.cancel();
    let chain = DiracChain::new(
        shuffled_momenta(12)
            .into_iter()
            .map(DiracElement::Slash)
            .collect(),
    )
    .unwrap();
    with_cancellation(&token, || {
        assert!(
            matches!(dirac_trace(&chain, &symbolic_d()), Err(DiracError::Cancelled(error)) if error.is_requested())
        );
        assert!(
            matches!(TensorExpr::one().contract(&symbolic_dimensions()), Err(TensorError::Cancelled(error)) if error.is_requested())
        );
    });
}

fn shuffled_momenta(n: usize) -> Vec<Momentum> {
    (0..n)
        .step_by(2)
        .chain((1..n).step_by(2).rev())
        .map(|i| Momentum::new(format!("p{i}")))
        .collect()
}

fn trace_scalar(chain: &DiracChain) -> Expr {
    dirac_trace(chain, &symbolic_d())
        .expect("trace")
        .contract(&symbolic_dimensions())
        .expect("contracted trace")
        .scalar_value()
        .expect("scalar trace")
}

#[test]
fn dirac_contraction_identities_two_and_three_gammas() {
    let dimensions = symbolic_dimensions();
    let d = symbolic_d();
    let mu = Index::lorentz("mu");
    let alpha = Index::lorentz("alpha");
    let beta = Index::lorentz("beta");
    let rho = Index::lorentz("rho");

    let two_gamma = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(alpha.clone()),
        DiracElement::Gamma(beta.clone()),
        DiracElement::Gamma(mu.flipped()),
    ])
    .expect("gamma chain")
    .contract_dummy(&dimensions)
    .expect("two-gamma contraction");
    let mut expected = DiracSum::from_term(DiracTerm::new(
        Expr::integer(4),
        TensorExpr::metric(alpha.clone(), beta.clone()).expect("metric"),
        DiracChain::new(Vec::new()).expect("scalar chain"),
    ))
    .add(&contraction_sum(
        Expr::add([d.expr().clone(), Expr::integer(-4)]),
        DiracChain::new(vec![
            DiracElement::Gamma(alpha.clone()),
            DiracElement::Gamma(beta.clone()),
        ])
        .expect("gamma chain"),
    ));
    expected.canonicalize();
    assert_eq!(two_gamma, expected);

    let three_gamma = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Gamma(alpha.clone()),
        DiracElement::Gamma(beta.clone()),
        DiracElement::Gamma(rho.clone()),
        DiracElement::Gamma(mu.flipped()),
    ])
    .expect("gamma chain")
    .contract_dummy(&dimensions)
    .expect("three-gamma contraction");
    let descending = DiracChain::new(vec![
        DiracElement::Gamma(rho.clone()),
        DiracElement::Gamma(beta.clone()),
        DiracElement::Gamma(alpha.clone()),
    ])
    .expect("gamma chain")
    .scale(Expr::integer(-2));
    let ascending = DiracChain::new(vec![
        DiracElement::Gamma(alpha),
        DiracElement::Gamma(beta),
        DiracElement::Gamma(rho),
    ])
    .expect("gamma chain")
    .scale(Expr::add([
        Expr::integer(4),
        Expr::mul([Expr::integer(-1), d.expr().clone()]),
    ]));
    let mut expected = descending
        .anticommute()
        .expect("descending ordering")
        .add(&ascending.anticommute().expect("ascending ordering"));
    expected.canonicalize();
    assert_eq!(three_gamma, expected);
}

#[test]
fn dimensional_trace_identity() {
    let mu = Index::lorentz("mu");
    let first = Momentum::new("p1");
    let second = Momentum::new("p2");
    let chain = DiracChain::new(vec![
        DiracElement::Gamma(mu.clone()),
        DiracElement::Slash(first.clone()),
        DiracElement::Gamma(mu.flipped()),
        DiracElement::Slash(second.clone()),
    ])
    .expect("gamma chain");
    let trace = dirac_trace(&chain, &symbolic_d())
        .expect("trace")
        .scalar_value()
        .expect("scalar trace");
    let d = symbolic_d();
    let expected = Expr::mul([
        Expr::integer(4),
        Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(-1), d.expr().clone()]),
        ]),
        dot(&first, &second),
    ]);
    assert_rational_eq(&abstract_dots(&trace), &abstract_dots(&expected));
}

#[test]
fn encodes_a_typed_chiral_dirac_chain_for_form() {
    use symrs_hep::{dirac_chain_to_form, from_form_expr, to_form_expr};

    let chain = DiracChain::new(vec![
        DiracElement::Gamma(Index::lorentz("nu")),
        DiracElement::Slash(Momentum::new("p1")),
        DiracElement::Gamma5,
        DiracElement::ProjL,
        DiracElement::ProjR,
    ])
    .unwrap();
    let text = dirac_chain_to_form(&chain, 3).unwrap();
    assert_eq!(text, "Local DiracExpr = 1/4*g_(3,nu,p1,5_,7_,6_);");
    assert_eq!(
        to_form_expr(&from_form_expr(&text).unwrap()).unwrap(),
        "1/4*g_(3,nu,p1,5_,7_,6_)"
    );
    assert_eq!(
        dirac_chain_to_form(&DiracChain::scalar(Expr::integer(1)), 2).unwrap(),
        "Local DiracExpr = g_(2);"
    );
    assert!(dirac_chain_to_form(&chain, 0).is_err());
}
