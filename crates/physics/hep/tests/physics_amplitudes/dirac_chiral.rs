use symrs_core::{ExactConstant, Expr, expand};
use symrs_hep::dirac::{
    DiracChain, DiracElement, DiracError, Gamma5Scheme, dirac_trace, dirac_trace_with_scheme,
};
use symrs_hep::{Dimension, Dimensions, Index, IndexSpace, Momentum, TensorExpr, dot};

const D4: IndexSpace = IndexSpace::Lorentz4;
const EPS: IndexSpace = IndexSpace::LorentzEps;

#[test]
fn gamma5_trace_has_minkowski_orientation_and_requires_an_explicit_scheme() {
    let indices = lorentz(["0", "1", "2", "3"]);
    let chain = DiracChain::gamma5().product(&gamma_word(indices.clone()));
    let four = Dimensions::four_dimensional();
    assert_eq!(
        dirac_trace(&chain, four.lorentz()),
        Err(DiracError::ChiralTraceUnsupported)
    );
    let expected = epsilon(indices).scale(imaginary(-4));
    for scheme in [
        Gamma5Scheme::FourDim,
        Gamma5Scheme::Ndr,
        Gamma5Scheme::Larin,
        Gamma5Scheme::Bmhv,
    ] {
        assert_tensor_eq(&trace(&chain, &four, scheme), &expected, &four);
    }
    let symbolic = Dimensions::symbolic();
    assert!(matches!(
        dirac_trace_with_scheme(&chain, symbolic.lorentz(), Gamma5Scheme::FourDim),
        Err(DiracError::FourDimRequiresFour(_))
    ));
}

#[test]
fn four_slash_chiral_trace_is_a_scalar_pseudoscalar() {
    let dimensions = Dimensions::four_dimensional();
    let momenta = ["p", "q", "r", "s"].map(Momentum::new);
    let chain = momenta
        .iter()
        .cloned()
        .fold(DiracChain::gamma5(), |chain, p| {
            chain.product(&DiracChain::slash(p))
        });
    let scheme = Gamma5Scheme::FourDim;
    let actual = trace(&chain, &dimensions, scheme)
        .contract(&dimensions)
        .unwrap();
    let expected = TensorExpr::levi_civita_momenta(momenta)
        .scale(imaginary(-4))
        .contract(&dimensions)
        .unwrap();
    assert_eq!(actual.scalar_value(), Some(expected.to_expr()));

    let open = DiracChain::gamma5().product(&gamma_word(lorentz(["0", "1", "2", "3"])));
    assert!(trace(&open, &dimensions, scheme).scalar_value().is_none());
}

#[test]
fn two_gamma5_factors_trace_to_four_in_exactly_four_dimensions() {
    let chain = DiracChain::gamma5().product(&DiracChain::gamma5());
    let dimensions = Dimensions::four_dimensional();
    for scheme in [
        Gamma5Scheme::FourDim,
        Gamma5Scheme::Ndr,
        Gamma5Scheme::Larin,
        Gamma5Scheme::Bmhv,
    ] {
        assert_eq!(
            trace(&chain, &dimensions, scheme).scalar_value(),
            Some(Expr::integer(4))
        );
    }
}

#[test]
fn va_projector_trace_includes_the_momentum_contracted_epsilon() {
    let four = Dimensions::four_dimensional();
    let p = Momentum::new("p");
    let q = Momentum::new("q");
    let [mu, nu] = lorentz(["mu", "nu"]);
    let chain = DiracChain::proj_l()
        .product(&DiracChain::slash(p.clone()))
        .product(&gamma_word([mu.clone()]))
        .product(&DiracChain::slash(q.clone()))
        .product(&gamma_word([nu.clone()]));
    let p_mu_q_nu = TensorExpr::momentum(p.clone(), mu.clone())
        .mul(&TensorExpr::momentum(q.clone(), nu.clone()));
    let p_nu_q_mu = TensorExpr::momentum(p.clone(), nu.clone())
        .mul(&TensorExpr::momentum(q.clone(), mu.clone()));
    let symmetric = p_mu_q_nu
        .add(&p_nu_q_mu)
        .add(
            &metric(IndexSpace::Lorentz, mu.clone(), nu.clone())
                .scale(Expr::mul([Expr::integer(-1), dot(&p, &q)])),
        )
        .scale(Expr::integer(2));
    let a = Index::up(D4, "a");
    let b = Index::up(D4, "b");
    let antisymmetric = epsilon([a.clone(), mu, b.clone(), nu])
        .mul(&TensorExpr::momentum(p, a.flipped()))
        .mul(&TensorExpr::momentum(q, b.flipped()))
        .scale(imaginary(2));
    let expected = symmetric.add(&antisymmetric);
    for scheme in [
        Gamma5Scheme::FourDim,
        Gamma5Scheme::Ndr,
        Gamma5Scheme::Larin,
        Gamma5Scheme::Bmhv,
    ] {
        assert_tensor_eq(&trace(&chain, &four, scheme), &expected, &four);
    }
    let symbolic = Dimensions::symbolic();
    assert_eq!(
        dirac_trace_with_scheme(&chain, symbolic.lorentz(), Gamma5Scheme::Ndr),
        Err(DiracError::NdrAmbiguousTrace)
    );
}

#[test]
fn ndr_cancels_even_gamma5_and_rejects_only_ambiguous_odd_traces() {
    let symbolic = Dimensions::symbolic();
    let a = Index::lorentz("a");
    let chain = DiracChain::gamma5()
        .product(&gamma_word([a.clone()]))
        .product(&DiracChain::gamma5())
        .product(&gamma_word([a.flipped()]));
    assert_eq!(
        trace(&chain, &symbolic, Gamma5Scheme::Ndr).scalar_value(),
        Some(Expr::mul([
            Expr::integer(-4),
            symbolic.lorentz().expr().clone()
        ]))
    );
    for gammas in [gamma_word([]), gamma_word(lorentz(["a", "b"]))] {
        assert!(
            trace(
                &DiracChain::gamma5().product(&gammas),
                &symbolic,
                Gamma5Scheme::Ndr
            )
            .is_zero()
        );
    }
    let vanishing = DiracChain::proj_l()
        .product(&DiracChain::proj_r())
        .product(&gamma_word(lorentz(["a", "b", "c", "d"])));
    assert!(trace(&vanishing, &symbolic, Gamma5Scheme::Ndr).is_zero());
}

#[test]
fn six_gamma_trace_is_the_signed_sum_of_fifteen_clifford_pairings() {
    let four = Dimensions::four_dimensional();
    let slots = lorentz(["a", "b", "c", "d", "e", "f"]);
    let chain = DiracChain::gamma5().product(&gamma_word(slots.clone()));
    let mut expected = TensorExpr::zero();
    for i in 0..6 {
        for j in i + 1..6 {
            let remainder = slots
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i && *k != j)
                .map(|(_, index)| index.clone())
                .collect::<Vec<_>>();
            let contribution = metric(IndexSpace::Lorentz, slots[i].clone(), slots[j].clone())
                .mul(&epsilon(remainder.try_into().unwrap()))
                .scale(imaginary(if (j - i) % 2 == 1 { -4 } else { 4 }));
            expected = expected.add(&contribution);
        }
    }
    for scheme in [
        Gamma5Scheme::FourDim,
        Gamma5Scheme::Larin,
        Gamma5Scheme::Bmhv,
    ] {
        assert_tensor_eq(&trace(&chain, &four, scheme), &expected, &four);
    }
    let a = Index::lorentz("u");
    let b = Index::lorentz("v");
    let free = lorentz(["a", "b", "c", "d"]);
    let eight = DiracChain::gamma5()
        .product(&gamma_word([
            a.clone(),
            a.flipped(),
            b.clone(),
            b.flipped(),
        ]))
        .product(&gamma_word(free.clone()));
    assert_tensor_eq(
        &trace(&eight, &four, Gamma5Scheme::FourDim),
        &epsilon(free).scale(imaginary(-64)),
        &four,
    );
}

#[test]
fn bmhv_and_ndr_gamma_five_sandwich_have_different_exact_coefficients() {
    let dimensions = Dimensions::symbolic();
    let a = Index::lorentz("a");
    let chain = gamma_word([a.clone()])
        .product(&DiracChain::gamma5())
        .product(&gamma_word([a.flipped()]));
    let d = dimensions.lorentz().expr();
    for (scheme, expected) in [
        (
            Gamma5Scheme::Bmhv,
            Expr::add([d.clone(), Expr::integer(-8)]),
        ),
        (Gamma5Scheme::Ndr, Expr::mul([Expr::integer(-1), d.clone()])),
    ] {
        let result = chain
            .contract_dummy_with_scheme(&dimensions, scheme)
            .unwrap();
        let [term] = result.terms() else {
            panic!("expected a single gamma5 term: {result:?}")
        };
        assert_eq!(term.chain(), &DiracChain::gamma5());
        assert_eq!(term.tensors().scalar_value(), Some(Expr::integer(1)));
        assert_eq!(*term.coefficient(), expected);
    }
    let four = Dimensions::four_dimensional();
    assert_eq!(
        chain
            .contract_dummy_with_scheme(&four, Gamma5Scheme::FourDim)
            .unwrap()
            .terms()[0]
            .coefficient(),
        &Expr::integer(-4)
    );
    assert_eq!(
        chain.contract_dummy(&dimensions),
        Err(DiracError::ChiralContractionUnsupported)
    );
}

#[test]
fn larin_and_bmhv_agree_at_four_but_not_for_an_evanescent_axial_current() {
    let eps = Expr::symbol("eps");
    let dim = Dimension::from_expr(Expr::add([
        Expr::integer(4),
        Expr::mul([Expr::integer(-2), eps.clone()]),
    ]));
    let dimensions = Dimensions::new(dim, Dimension::symbolic("Nc"));
    let alpha = Index::lorentz("alpha");
    let [mu, nu, rho, sigma] = lorentz(["mu", "nu", "rho", "sigma"]);
    let base = epsilon([mu.clone(), nu.clone(), rho.clone(), sigma.clone()]).scale(imaginary(-4));
    let vector_sandwich = DiracChain::gamma5().product(&gamma_word([
        alpha.clone(),
        mu.clone(),
        alpha.flipped(),
        nu.clone(),
        rho.clone(),
        sigma.clone(),
    ]));
    let vector_factor = Expr::add([
        Expr::integer(-2),
        Expr::mul([Expr::integer(2), eps.clone()]),
    ]);
    for scheme in [Gamma5Scheme::Larin, Gamma5Scheme::Bmhv] {
        assert_tensor_eq(
            &trace(&vector_sandwich, &dimensions, scheme),
            &base.scale(vector_factor.clone()),
            &dimensions,
        );
    }
    let axial_sandwich = gamma_word([alpha.clone()])
        .product(&DiracChain::gamma5())
        .product(&gamma_word([alpha.flipped(), mu, nu, rho, sigma]));
    let larin = trace(&axial_sandwich, &dimensions, Gamma5Scheme::Larin);
    let bmhv = trace(&axial_sandwich, &dimensions, Gamma5Scheme::Bmhv);
    assert_tensor_eq(&larin, &base.scale(Expr::integer(-4)), &dimensions);
    assert_tensor_eq(
        &bmhv.add(&larin.scale(Expr::integer(-1))),
        &base.scale(Expr::mul([Expr::integer(-2), eps])),
        &dimensions,
    );
    let four = Dimensions::four_dimensional();
    assert_tensor_eq(
        &trace(&axial_sandwich, &four, Gamma5Scheme::Larin),
        &trace(&axial_sandwich, &four, Gamma5Scheme::Bmhv),
        &four,
    );
}

#[test]
fn bmhv_odd_trace_reduces_pairs_of_evanescent_gammas_without_leaking_into_epsilon() {
    let dimensions = Dimensions::symbolic();
    let a = Index::up(EPS, "a");
    let physical = ["b", "c", "d", "e"].map(|name| Index::up(D4, name));
    let chain = gamma_word([a.clone()])
        .product(&DiracChain::gamma5())
        .product(&gamma_word([a.flipped()]))
        .product(&gamma_word(physical.clone()));
    let expected =
        epsilon(physical.clone()).scale(Expr::mul([imaginary(-4), dimensions.dimension(EPS)]));
    assert_tensor_eq(
        &trace(&chain, &dimensions, Gamma5Scheme::Bmhv),
        &expected,
        &dimensions,
    );
    let [b, c, d, _] = physical;
    let orthogonal = DiracChain::gamma5().product(&gamma_word([a, b, c, d]));
    assert!(trace(&orthogonal, &dimensions, Gamma5Scheme::Bmhv).is_zero());
}

#[test]
fn projected_metrics_compose_and_resolve_ambient_momenta() {
    let dimensions = Dimensions::symbolic();
    let [a, b, c] = lorentz(["a", "b", "c"]);
    let full = IndexSpace::Lorentz;
    let bar = metric(D4, a.clone(), b.clone());
    let hat = metric(EPS, a.clone(), b.clone());
    assert_tensor_eq(
        &bar.add(&hat),
        &metric(full, a.clone(), b.clone()),
        &dimensions,
    );
    assert!(
        bar.mul(&metric(EPS, b.flipped(), c.flipped()))
            .contract(&dimensions)
            .unwrap()
            .is_zero()
    );
    for sector in [D4, EPS] {
        assert_eq!(
            metric(sector, a.clone(), a.flipped())
                .contract(&dimensions)
                .unwrap()
                .scalar_value(),
            Some(dimensions.dimension(sector))
        );
        let projected = metric(sector, a.clone(), b.clone());
        for other in [full, sector] {
            assert_tensor_eq(
                &projected.mul(&metric(other, b.flipped(), c.flipped())),
                &metric(sector, a.clone(), c.flipped()),
                &dimensions,
            );
        }
        let p = Momentum::new("p");
        assert_tensor_eq(
            &projected.mul(&TensorExpr::momentum(p.clone(), b.flipped())),
            &TensorExpr::projected_momentum(sector, p, a.clone()).unwrap(),
            &dimensions,
        );
    }
    let p = Momentum::new("p");
    let q = Momentum::new("q");
    let alpha = Index::up(D4, "alpha");
    let projected_dot = TensorExpr::momentum(p.clone(), alpha.clone())
        .mul(&TensorExpr::momentum(q.clone(), alpha.flipped()));
    assert_eq!(
        projected_dot.contract(&dimensions).unwrap().scalar_value(),
        Some(Expr::apply("dot4", [p.to_expr(), q.to_expr()]))
    );
}

#[test]
fn epsilon_antisymmetry_and_repeated_momenta_are_canonical() {
    let dimensions = Dimensions::symbolic();
    let [a, b, c, d] = lorentz(["a", "b", "c", "d"]);
    let plain = epsilon([a.clone(), b.clone(), c.clone(), d.clone()]);
    assert_eq!(
        epsilon([b.clone(), a.clone(), c.clone(), d.clone()]),
        plain.scale(Expr::integer(-1))
    );
    assert!(epsilon([a.clone(), a.flipped(), c.clone(), d.clone()]).is_zero());
    let p = Momentum::new("p");
    let q = Momentum::new("q");
    let r = Momentum::new("r");
    let s = Momentum::new("s");
    assert!(
        TensorExpr::levi_civita_momenta([p.clone(), q.clone(), r.clone(), p.clone()]).is_zero()
    );
    let contracted = plain
        .mul(&TensorExpr::momentum(p.clone(), a.flipped()))
        .mul(&TensorExpr::momentum(p.clone(), b.flipped()));
    assert!(contracted.contract(&dimensions).unwrap().is_zero());
    let lhs = plain
        .mul(&TensorExpr::momentum(p.clone(), a.flipped()))
        .mul(&TensorExpr::momentum(q.clone(), b.flipped()))
        .mul(&TensorExpr::momentum(r.clone(), c.flipped()))
        .mul(&TensorExpr::momentum(s.clone(), d.flipped()));
    assert_tensor_eq(
        &lhs,
        &TensorExpr::levi_civita_momenta([p, q, r, s]),
        &dimensions,
    );
}

#[test]
fn double_epsilon_yields_negative_antisymmetric_metric_determinants() {
    let dimensions = Dimensions::symbolic();
    let [a, b, c, d] = lorentz(["a", "b", "c", "d"]);
    let [x, y] = lorentz(["x", "y"]).map(|i| i.flipped());
    let upper = epsilon([a.clone(), b.clone(), c.clone(), d.clone()]);
    let lower_two = epsilon([a.flipped(), b.flipped(), x.clone(), y.clone()]);
    let direct = metric(D4, c.clone(), x.clone()).mul(&metric(D4, d.clone(), y.clone()));
    let crossed = metric(D4, d.clone(), x.clone()).mul(&metric(D4, c.clone(), y));
    assert_tensor_eq(
        &upper.mul(&lower_two),
        &direct
            .add(&crossed.scale(Expr::integer(-1)))
            .scale(Expr::integer(-2)),
        &dimensions,
    );
    let lower_three = epsilon([a.flipped(), b.flipped(), c.flipped(), x.clone()]);
    assert_tensor_eq(
        &upper.mul(&lower_three),
        &metric(D4, d.clone(), x).scale(Expr::integer(-6)),
        &dimensions,
    );
    let lower_four = epsilon([a.flipped(), b.flipped(), c.flipped(), d.flipped()]);
    assert_eq!(
        upper
            .mul(&lower_four)
            .contract(&dimensions)
            .unwrap()
            .scalar_value(),
        Some(Expr::integer(-24))
    );
    let uncontracted = epsilon(lorentz(["w", "x", "y", "z"]).map(|i| i.flipped()));
    assert_eq!(
        upper
            .mul(&uncontracted)
            .contract(&dimensions)
            .unwrap()
            .terms()
            .len(),
        24
    );
}

#[test]
fn schouten_identity_survives_tracing_the_spectator() {
    let dimensions = Dimensions::symbolic();
    let [a, b, c, d, e] = lorentz(["a", "b", "c", "d", "e"]);
    let schouten = TensorExpr::schouten(
        [a.clone(), b.clone(), c.clone(), d.clone(), e.clone()],
        a.flipped(),
    )
    .unwrap();
    assert_tensor_eq(
        &schouten,
        &epsilon([b, c, d, e]).scale(Expr::integer(4)),
        &dimensions,
    );
}

fn lorentz<const N: usize>(names: [&str; N]) -> [Index; N] {
    names.map(Index::lorentz)
}

fn gamma_word<const N: usize>(indices: [Index; N]) -> DiracChain {
    DiracChain::new(indices.into_iter().map(DiracElement::Gamma).collect()).unwrap()
}

fn imaginary(n: i32) -> Expr {
    Expr::mul([
        Expr::integer(n),
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
    ])
}

fn epsilon(indices: [Index; 4]) -> TensorExpr {
    TensorExpr::levi_civita(indices).unwrap()
}

fn metric(sector: IndexSpace, a: Index, b: Index) -> TensorExpr {
    TensorExpr::projected_metric(sector, a, b).unwrap()
}

fn trace(chain: &DiracChain, dimensions: &Dimensions, scheme: Gamma5Scheme) -> TensorExpr {
    dirac_trace_with_scheme(chain, dimensions.lorentz(), scheme).unwrap()
}

fn assert_tensor_eq(actual: &TensorExpr, expected: &TensorExpr, dimensions: &Dimensions) {
    let actual = actual.contract(dimensions).unwrap().to_expr();
    let expected = expected.contract(dimensions).unwrap().to_expr();
    let difference = expand(&Expr::add([
        actual.clone(),
        Expr::mul([Expr::integer(-1), expected.clone()]),
    ]))
    .unwrap();
    assert_eq!(
        difference,
        Expr::integer(0),
        "actual: {actual}
expected: {expected}"
    );
}
