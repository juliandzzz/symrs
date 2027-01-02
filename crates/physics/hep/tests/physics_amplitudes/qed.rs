use symrs_core::Expr;
use symrs_hep::{
    Dimension, Dimensions, DiracChain, DiracElement, Index, Kinematics, Momentum, TensorExpr,
    dirac_trace,
};

use super::support::*;

fn lepton_tensor(
    first: &Momentum,
    second: &Momentum,
    mass: &Expr,
    upper_indices: bool,
    dimension: &Dimension,
) -> TensorExpr {
    let mu = if upper_indices {
        Index::lorentz("mu")
    } else {
        Index::lorentz_down("mu")
    };
    let nu = if upper_indices {
        Index::lorentz("nu")
    } else {
        Index::lorentz_down("nu")
    };
    let mass_squared = Expr::mul([mass.clone(), mass.clone()]);
    let chains = [
        (
            Expr::integer(1),
            vec![
                DiracElement::Slash(first.clone()),
                DiracElement::Gamma(mu.clone()),
                DiracElement::Slash(second.clone()),
                DiracElement::Gamma(nu.clone()),
            ],
        ),
        (
            mass.clone(),
            vec![
                DiracElement::Gamma(mu.clone()),
                DiracElement::Slash(second.clone()),
                DiracElement::Gamma(nu.clone()),
            ],
        ),
        (
            Expr::mul([Expr::integer(-1), mass.clone()]),
            vec![
                DiracElement::Slash(first.clone()),
                DiracElement::Gamma(mu.clone()),
                DiracElement::Gamma(nu.clone()),
            ],
        ),
        (
            Expr::mul([Expr::integer(-1), mass_squared]),
            vec![DiracElement::Gamma(mu), DiracElement::Gamma(nu)],
        ),
    ];
    let dimensions = Dimensions::new(dimension.clone(), Dimension::symbolic("Nc"));
    let mut tensor = TensorExpr::zero();
    for (coefficient, elements) in chains {
        let chain = DiracChain::new(elements)
            .expect("Dirac chain")
            .scale(coefficient);
        tensor = tensor.add(&dirac_trace(&chain, dimension).expect("Dirac trace"));
    }
    tensor.contract(&dimensions).expect("lepton tensor")
}

fn qed_amplitude_squared(electron_mass: Expr, muon_mass: Expr) -> Expr {
    let dimension = Dimension::exact(4);
    let kinematics = Kinematics::new([
        electron_mass.clone(),
        electron_mass.clone(),
        muon_mass.clone(),
        muon_mass.clone(),
    ]);
    let electron_tensor = lepton_tensor(
        &kinematics.momenta()[0],
        &kinematics.momenta()[1],
        &electron_mass,
        true,
        &dimension,
    );
    let muon_tensor = lepton_tensor(
        &kinematics.momenta()[2],
        &kinematics.momenta()[3],
        &muon_mass,
        false,
        &dimension,
    );
    let dimensions = Dimensions::new(dimension, Dimension::symbolic("Nc"));
    let contraction = electron_tensor
        .mul(&muon_tensor)
        .contract(&dimensions)
        .expect("amplitude contraction")
        .scalar_value()
        .expect("scalar amplitude");
    let reduced = kinematics
        .reduce(&contraction)
        .expect("Mandelstam substitution");
    Expr::mul([
        Expr::rational(1, 4).expect("spin average"),
        Expr::pow(Expr::symbol("s"), -2).expect("photon propagator"),
        reduced,
    ])
}

#[test]
fn qed_massless_amplitude_matches_peskin_5_10() {
    let amplitude = qed_amplitude_squared(Expr::integer(0), Expr::integer(0));
    let s = Expr::symbol("s");
    let t = Expr::symbol("t");
    let u = Expr::symbol("u");
    let expected = Expr::mul([
        Expr::integer(2),
        Expr::add([
            Expr::pow(t, 2).expect("t squared"),
            Expr::pow(u, 2).expect("u squared"),
        ]),
        Expr::pow(s, -2).expect("s inverse squared"),
    ]);
    assert_rational_eq(&abstract_dots(&amplitude), &expected);
}

#[test]
fn qed_massive_amplitude_matches_exact_trace_result() {
    let electron = Expr::symbol("me");
    let muon = Expr::symbol("mm");
    let amplitude = qed_amplitude_squared(electron.clone(), muon.clone());
    let s = Expr::symbol("s");
    let t = Expr::symbol("t");
    let u = Expr::symbol("u");
    let mass_squared = Expr::add([
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([muon.clone(), muon.clone()]),
    ]);
    let shifted_t = Expr::add([mass_squared.clone(), Expr::mul([Expr::integer(-1), t])]);
    let shifted_u = Expr::add([mass_squared.clone(), Expr::mul([Expr::integer(-1), u])]);
    let expected = Expr::add([
        Expr::mul([
            Expr::integer(2),
            Expr::add([
                Expr::pow(shifted_t, 2).expect("t shifted squared"),
                Expr::pow(shifted_u, 2).expect("u shifted squared"),
            ]),
            Expr::pow(s.clone(), -2).expect("s inverse squared"),
        ]),
        Expr::mul([
            Expr::integer(4),
            mass_squared,
            Expr::pow(s, -1).expect("s inverse"),
        ]),
    ]);
    assert_rational_eq(&abstract_dots(&amplitude), &expected);
}
