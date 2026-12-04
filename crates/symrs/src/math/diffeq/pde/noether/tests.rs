use crate::math::diffeq::pde::SolvedJetEquation;
use crate::{Expr, Symbol};

use super::*;
use JetCoordinate::{U, Ut, Utt, Ux, Uxt, Uxx};

#[test]
fn klein_gordon_time_translation_gives_negative_canonical_energy() {
    let jet = jet();
    let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
    let potential = Expr::mul([Expr::symbol("m_sq"), square(u)]);
    let (lagrangian, kg) = klein_gordon(&jet);
    let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());

    let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

    assert_equivalent(
        current.density(),
        neg(half(Expr::add([
            square(ut.clone()),
            square(ux.clone()),
            potential,
        ]))),
    );
    assert_eq!(current.flux(), &Expr::mul([ut.clone(), ux]));
    assert_eq!(current.characteristic(), &neg(ut.clone()));
    assert_equivalent(current.euler_lagrange(), neg(kg.clone()));
    assert_equivalent(
        &divergence(&jet, [current.density(), current.flux()]).unwrap(),
        neg(Expr::mul([ut, kg])),
    );
}

#[test]
fn klein_gordon_space_translation_gives_momentum_conservation() {
    let jet = jet();
    let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
    let mass = Expr::symbol("m_sq");
    let (lagrangian, kg) = klein_gordon(&jet);
    let generator = LiePointSymmetry::new(1.into(), 0.into(), 0.into());

    let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

    assert_eq!(current.density(), &neg(Expr::mul([ut.clone(), ux.clone()])));
    assert_equivalent(
        current.flux(),
        half(Expr::add([
            square(ut),
            square(ux.clone()),
            neg(Expr::mul([mass.clone(), square(u.clone())])),
        ])),
    );
    assert_eq!(current.characteristic(), &neg(ux.clone()));
    assert_equivalent(
        &divergence(&jet, [current.density(), current.flux()]).unwrap(),
        neg(Expr::mul([ux, kg])),
    );
    let equation = SolvedJetEquation::new(
        jet.clone(),
        Utt,
        Expr::add([jet.coordinate(Uxx), neg(Expr::mul([mass, u]))]),
    )
    .unwrap();
    assert!(zero(
        &equation
            .conservation_residual(current.density(), current.flux())
            .unwrap()
    ));
}

#[test]
fn dilation_of_wave_lagrangian_checks_volume_and_ordered_boundary_terms() {
    let jet = jet();
    let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
    let [x, t] = ["x", "t"].map(Expr::symbol);
    let lagrangian = Expr::add([
        half(Expr::add([square(ut.clone()), neg(square(ux.clone()))])),
        ut.clone(),
        Expr::mul([2.into(), ux.clone()]),
    ]);
    let generator = LiePointSymmetry::new(x.clone(), t.clone(), 0.into());
    let b_x = Expr::mul([2.into(), u.clone()]);

    let current =
        noether_conservation_law(&jet, &lagrangian, &generator, Some([&u, &b_x])).unwrap();

    let q = neg(Expr::add([
        Expr::mul([x.clone(), ux.clone()]),
        Expr::mul([t.clone(), ut.clone()]),
    ]));
    assert_equivalent(current.characteristic(), q.clone());
    assert_equivalent(
        current.density(),
        Expr::add([
            Expr::mul([t, lagrangian.clone()]),
            Expr::mul([q.clone(), Expr::add([ut, 1.into()])]),
            neg(u.clone()),
        ]),
    );
    assert_equivalent(
        current.flux(),
        Expr::add([
            Expr::mul([x, lagrangian.clone()]),
            Expr::mul([q, Expr::add([neg(ux), 2.into()])]),
            neg(b_x.clone()),
        ]),
    );
    let why = Err(PdeAnalysisError::VerificationFailed(
        "Noether variational symmetry",
    ));
    assert_eq!(
        noether_conservation_law(&jet, &lagrangian, &generator, None),
        why
    );
    assert_eq!(
        noether_conservation_law(&jet, &lagrangian, &generator, Some([&b_x, &u])),
        why
    );
}

#[test]
fn second_jet_boundary_improvement_has_zero_divergence() {
    let jet = jet();
    let (lagrangian, _) = klein_gordon(&jet);
    let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());
    let b_t = jet.coordinate(Uxt);
    let b_x = neg(jet.coordinate(Utt));
    let strict = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

    let improved =
        noether_conservation_law(&jet, &lagrangian, &generator, Some([&b_t, &b_x])).unwrap();

    assert_equivalent(
        improved.density(),
        Expr::add([strict.density().clone(), neg(b_t)]),
    );
    assert_equivalent(
        improved.flux(),
        Expr::add([strict.flux().clone(), neg(b_x)]),
    );
}

#[test]
fn certification_reports_differentiation_domain_conditions() {
    let jet = jet();
    let ut = jet.coordinate(Ut);
    let lagrangian = Expr::pow_rational(
        ut.clone(),
        num_rational::BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());

    let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

    assert!(
        current
            .domain_conditions()
            .contains(&DomainCondition::NonZero(ut))
    );
}

#[test]
fn invalid_jet_orders_are_rejected_at_the_input_boundary() {
    let jet = jet();
    let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());
    let first = jet.coordinate(Ut);
    let second = jet.coordinate(Utt);
    let third = jet.coordinate(JetCoordinate::Uttt);
    let nonpoint = LiePointSymmetry::new(0.into(), 0.into(), first.clone());
    let why = Err(PdeAnalysisError::InvalidJetOrder);

    assert_eq!(
        noether_conservation_law(&jet, &second, &generator, None),
        why
    );
    assert_eq!(noether_conservation_law(&jet, &first, &nonpoint, None), why);
    assert_eq!(
        noether_conservation_law(&jet, &first, &generator, Some([&first, &third])),
        why
    );
}

fn jet() -> JetSpace {
    let [x, t, u] = ["x", "t", "u"].map(Symbol::new);
    JetSpace::new(x, t, u).unwrap()
}

fn klein_gordon(jet: &JetSpace) -> (Expr, Expr) {
    let [u, ut, ux, utt, uxx] = [U, Ut, Ux, Utt, Uxx].map(|coordinate| jet.coordinate(coordinate));
    let mass = Expr::symbol("m_sq");
    let lagrangian = half(Expr::add([
        square(ut),
        neg(square(ux)),
        neg(Expr::mul([mass.clone(), square(u.clone())])),
    ]));
    let equation_residual = Expr::add([utt, neg(uxx), Expr::mul([mass, u])]);
    (lagrangian, equation_residual)
}

fn half(expression: Expr) -> Expr {
    Expr::mul([Expr::rational(1, 2).unwrap(), expression])
}

fn square(expression: Expr) -> Expr {
    Expr::pow(expression, 2).unwrap()
}

fn assert_equivalent(actual: &Expr, expected: Expr) {
    let residual = normal_form(Expr::add([actual.clone(), neg(expected)])).unwrap();
    assert!(zero(&residual), "nonzero residual: {residual}");
}
