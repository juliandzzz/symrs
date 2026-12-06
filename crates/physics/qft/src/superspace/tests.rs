use super::*;
use LorentzIndex::{Time, X, Y, Z};
use SpinorIndex::{One, Two};
use Theta::{Dotted, Undotted};

#[test]
fn component_jet_products_are_canonical_and_supercommutative() {
    let a = even("a");
    let p = odd("p");
    let q = odd("q");
    let r = odd("r");

    assert!((&p * &p).is_zero());
    assert_eq!(&p * &q, -&(&q * &p));
    assert_eq!(&(&q * &r) * &p, &p * &(&q * &r));
    assert_eq!(&(&p * &a) * &q, &a * &(&p * &q));
    let inhomogeneous = &a + &p;
    let square = &a.pow(2) + &(&a * &p).scale(&Gaussian::from_integer(2));
    assert_eq!(inhomogeneous.pow(2), square);
    assert!((&square - &square).is_zero());
    assert!(p.is_homogeneous(ComponentParity::Odd));
    assert!(!inhomogeneous.is_homogeneous(ComponentParity::Even));
    assert_eq!(
        ComponentPolynomial::zero().pow(0),
        ComponentPolynomial::one()
    );
}

#[test]
fn total_and_formal_jet_derivatives_preserve_signs_and_multiplicities() {
    let p = odd("p");
    let q = odd("q");
    let a = even("a");
    let p_jet = Jet::new("p", ComponentParity::Odd);
    let q_jet = Jet::new("q", ComponentParity::Odd);
    let a_jet = Jet::new("a", ComponentParity::Even);
    let dxp = ComponentPolynomial::jet(p_jet.derivative(X));
    let dxq = ComponentPolynomial::jet(q_jet.derivative(X));
    let dxa = ComponentPolynomial::jet(a_jet.derivative(X));
    let pq = &p * &q;

    assert_eq!(pq.partial(X), &(&dxp * &q) + &(&p * &dxq));
    assert_eq!(pq.jet_derivative(&p_jet), q);
    assert_eq!(pq.jet_derivative(&q_jet), -&p);
    assert_eq!(pq.partial(X).partial(Y), pq.partial(Y).partial(X));
    assert_eq!((&p * &dxp).partial(X), &p * &dxp.partial(X));
    assert_eq!(
        a.pow(3).partial(X),
        (&a.pow(2) * &dxa).scale(&Gaussian::from_integer(3))
    );
    assert_eq!(
        a.pow(3).jet_derivative(&a_jet),
        a.pow(2).scale(&Gaussian::from_integer(3))
    );
    let (monomial, coefficient) = pq.terms().next().expect("nonzero product");
    assert_eq!(
        ComponentPolynomial::from_term(coefficient.clone(), monomial.clone()),
        pq
    );
    assert_eq!(
        monomial
            .factors()
            .map(|(jet, _)| jet.name())
            .collect::<Vec<_>>(),
        ["p", "q"]
    );
    assert_eq!(
        p_jet.derivative(X).derivative(Y).orders(),
        &[0u32, 1, 1, 0].map(Into::into)
    );
}

#[test]
fn left_coordinate_derivatives_obey_exterior_and_koszul_signs() {
    let t1 = coordinate(Undotted(One));
    let t2 = coordinate(Undotted(Two));
    let p = SuperspacePolynomial::component(odd("p"));
    let q = SuperspacePolynomial::component(odd("q"));
    let exterior = &t1 * &t2;
    let mixed = &(&t1 * &p) * &(&t2 * &q);

    assert_eq!(mixed, -&(&exterior * &(&p * &q)));
    assert_eq!(&p * &t1, -&(&t1 * &p));
    assert_eq!(exterior.left_derivative(Undotted(One)), t2);
    assert_eq!(exterior.left_derivative(Undotted(Two)), -&t1);
    assert_eq!((&p * &t1).left_derivative(Undotted(One)), -&p);
    assert!((&t1 * &t1).is_zero());
    assert!(
        exterior
            .left_derivative(Undotted(One))
            .left_derivative(Undotted(One))
            .is_zero()
    );
}

#[test]
fn sigma_matrices_obey_clifford_identity_and_epsilon_raising() {
    let i = Gaussian::imaginary_unit();
    assert_eq!(sigma(Y, One, Two), -i.clone());
    assert_eq!(bar_sigma(Y, One, Two), i);
    assert_eq!(sigma(Z, Two, Two), Gaussian::from_integer(-1));
    for mu in LorentzIndex::ALL {
        for a in SpinorIndex::ALL {
            for b in SpinorIndex::ALL {
                let mut raised = Gaussian::zero();
                for c in SpinorIndex::ALL {
                    for d in SpinorIndex::ALL {
                        let sign = epsilon_upper(a, c) * epsilon_upper(b, d);
                        raised = raised + Gaussian::from_integer(sign) * sigma(mu, d, c);
                    }
                }
                assert_eq!(bar_sigma(mu, a, b), raised);
                for nu in LorentzIndex::ALL {
                    let mut sum = Gaussian::zero();
                    for c in SpinorIndex::ALL {
                        sum = sum
                            + sigma(mu, a, c) * bar_sigma(nu, c, b)
                            + sigma(nu, a, c) * bar_sigma(mu, c, b);
                    }
                    let expected = if mu != nu || a != b {
                        0
                    } else if mu == Time {
                        2
                    } else {
                        -2
                    };
                    assert_eq!(sum, Gaussian::from_integer(expected));
                }
            }
        }
    }
}

#[test]
fn covariant_derivatives_realize_the_four_dimensional_algebra() {
    let p = Super::component(odd("p"));
    let a = Super::component(even("a"));
    let t1 = coordinate(Undotted(One));
    let b2 = coordinate(Dotted(Two));
    let probe = &(&a + &(&t1 * &p)) + &(&(&t1 * &b2) * &p);

    for a in SpinorIndex::ALL {
        for b in SpinorIndex::ALL {
            assert!((&probe.d(b).d(a) + &probe.d(a).d(b)).is_zero());
            assert!((&probe.dbar(b).dbar(a) + &probe.dbar(a).dbar(b)).is_zero());
            let mut expected = Super::zero();
            for mu in LorentzIndex::ALL {
                let c = Gaussian::from_integer(-2) * Gaussian::imaginary_unit() * sigma(mu, a, b);
                expected += &probe.partial(mu).scale(&c);
            }
            assert_eq!(&probe.dbar(b).d(a) + &probe.d(a).dbar(b), expected);
            assert_eq!(
                (&p * &probe).d(a),
                &(&p.d(a) * &probe) - &(&p * &probe.d(a))
            );
            assert_eq!(
                (&p * &probe).dbar(b),
                &(&p.dbar(b) * &probe) - &(&p * &probe.dbar(b))
            );
        }
    }
}

#[test]
fn berezin_measures_are_normalized_and_compatible_with_odd_derivatives() {
    let u1 = coordinate(Undotted(One));
    let u2 = coordinate(Undotted(Two));
    let d1 = coordinate(Dotted(One));
    let d2 = coordinate(Dotted(Two));
    let theta_sq = theta_squared();
    let bar_sq = bar_theta_squared();
    let top = &theta_sq * &bar_sq;
    let field = &(&top * &Super::component(odd("p"))) + &(&u1 * &d2);

    assert_eq!(theta_sq, (&u1 * &u2).scale(&Gaussian::from_integer(-2)));
    assert_eq!(bar_sq, (&d1 * &d2).scale(&Gaussian::from_integer(2)));
    assert_eq!(
        theta_sq.d_squared().body(),
        ComponentPolynomial::constant(Gaussian::from_integer(-4))
    );
    assert_eq!(
        bar_sq.dbar_squared().body(),
        ComponentPolynomial::constant(Gaussian::from_integer(-4))
    );
    assert_eq!(top.berezin_theta(), bar_sq);
    assert_eq!(top.berezin_bar_theta(), theta_sq);
    assert_eq!(field.berezin(), odd("p"));
    assert_eq!(
        field.berezin(),
        field.berezin_bar_theta().berezin_theta().body()
    );
    assert_eq!(
        field.berezin(),
        field.berezin_theta().berezin_bar_theta().body()
    );
    assert!(field.left_derivative(Undotted(One)).berezin().is_zero());
    assert!(field.left_derivative(Dotted(Two)).berezin().is_zero());
}

#[test]
fn translated_fields_are_chiral_and_preserve_the_component_normalization() {
    let phi = even("phi");
    let phi_bar = even("phi_bar");
    let psi = [odd("psi1"), odd("psi2")];
    let psi_bar = [odd("psi_bar1"), odd("psi_bar2")];
    let f = even("f");
    let f_bar = even("f_bar");
    let ch = chiral(&phi, &psi, &f);
    let ach = antichiral(&phi_bar, &psi_bar, &f_bar);

    assert_eq!(ch.body(), phi);
    assert_eq!(ach.body(), phi_bar);
    assert_eq!(ch.berezin_theta().body(), f);
    assert_eq!(ach.berezin_bar_theta().body(), f_bar);
    for a in SpinorIndex::ALL {
        assert!(ch.dbar(a).is_zero());
        assert!(ach.d(a).is_zero());
        assert_eq!(ch.left_derivative(Undotted(a)).body(), psi[a.slot()]);
        assert_eq!(ach.left_derivative(Dotted(a)).body(), -&psi_bar[a.slot()]);
    }
}

#[test]
fn scalar_kahler_integral_has_the_expected_exact_differential_terms() {
    let phi = even("phi");
    let phi_bar = even("phi_bar");
    let z = ComponentPolynomial::zero();
    let zs = [z.clone(), z.clone()];
    let ch = chiral(&phi, &zs, &z);
    let ach = antichiral(&phi_bar, &zs, &z);
    let mut expected = ComponentPolynomial::zero();
    for mu in LorentzIndex::ALL {
        let eta = if mu == Time { 1 } else { -1 };
        expected += &(&phi.partial(mu) * &phi_bar.partial(mu)).scale(&rational(eta, 2));
        expected += &(&phi * &phi_bar.partial(mu).partial(mu)).scale(&rational(-eta, 4));
        expected += &(&phi_bar * &phi.partial(mu).partial(mu)).scale(&rational(-eta, 4));
    }
    assert_eq!((&ach * &ch).berezin(), expected);
}

#[test]
fn abelian_field_strengths_are_chiral_gauge_invariant_and_obey_bianchi() {
    let vector = [even("v0"), even("v1"), even("v2"), even("v3")];
    let lambda = [odd("lambda1"), odd("lambda2")];
    let lambda_bar = [odd("lambda_bar1"), odd("lambda_bar2")];
    let d = even("d");
    let v = vector_wz(&vector, &lambda, &lambda_bar, &d);
    let gauge = &chiral(&even("a"), &lambda, &even("f"))
        + &antichiral(&even("a_bar"), &lambda_bar, &even("f_bar"));
    let shifted = &v + &gauge;
    let [w1, w2] = SpinorIndex::ALL.map(|a| w_alpha(&v, a));
    let [b1, b2] = SpinorIndex::ALL.map(|a| wbar_dot(&v, a));
    let i = Gaussian::imaginary_unit();

    assert_eq!(v.berezin(), d.scale(&rational(1, 2)));
    for a in SpinorIndex::ALL {
        let w = w_alpha(&v, a);
        let wb = wbar_dot(&v, a);
        assert_eq!(w.body(), lambda[a.slot()].scale(&-i.clone()));
        assert_eq!(wb.body(), lambda_bar[a.slot()].scale(&i));
        assert_eq!(w, w_alpha(&shifted, a));
        assert_eq!(wb, wbar_dot(&shifted, a));
        for b in SpinorIndex::ALL {
            assert!(w.dbar(b).is_zero());
            assert!(wb.d(b).is_zero());
        }
    }
    assert_eq!(&w1.d(Two) - &w2.d(One), &b2.dbar(One) - &b1.dbar(Two));
}

#[test]
fn abelian_strength_square_produces_maxwell_and_auxiliary_squares() {
    let v3 = even("v3");
    let d = even("d");
    let z = ComponentPolynomial::zero();
    let vec = [z.clone(), z.clone(), z.clone(), v3.clone()];
    let zs = [z.clone(), z];
    let v = vector_wz(&vec, &zs, &zs, &d);
    let [w1, w2] = SpinorIndex::ALL.map(|a| w_alpha(&v, a));
    let [b1, b2] = SpinorIndex::ALL.map(|a| wbar_dot(&v, a));
    let expected =
        &(&(&d.pow(2) + &v3.partial(Time).pow(2)) - &v3.partial(X).pow(2)) - &v3.partial(Y).pow(2);
    let gauge = (&w1 * &w2).scale(&Gaussian::from_integer(-2));
    let gauge_bar = (&b1 * &b2).scale(&Gaussian::from_integer(2));

    assert_eq!(gauge.berezin_theta().body(), expected);
    assert_eq!(gauge_bar.berezin_bar_theta().body(), expected);
    assert!(!expected.is_zero());
}

type Super = SuperspacePolynomial;

fn coordinate(theta: Theta) -> Super {
    Super::coordinate(theta)
}

fn even(name: &str) -> ComponentPolynomial {
    ComponentPolynomial::jet(Jet::new(name, ComponentParity::Even))
}

fn odd(name: &str) -> ComponentPolynomial {
    ComponentPolynomial::jet(Jet::new(name, ComponentParity::Odd))
}
