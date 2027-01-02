use symrs_algebra::UniPolynomial;
use symrs_core::{CancellationToken, Cancelled, with_cancellation};

use super::*;
use crate::elliptic::{PointCountLimits, WeierstrassCurve};
use crate::modular::Gamma0;

#[test]
fn manin_relations_and_reflection_hold_in_the_exact_quotient() {
    let symbols = plus(12, 2);
    let point = |coset| {
        let [c, d] = symbols.line.residues(coset);
        assert_eq!(symbols.line.index([c, d]), Some(coset));
        symbols.manin_coordinates(c, d, 0).unwrap()
    };
    let presentation = Presentation::new(&symbols.line, symbols.degree);
    for i in 0..symbols.line.len() {
        let first = point(i);
        let second = point(presentation.s[i]);
        assert!(first.iter().zip(second).all(|(a, b)| (a + b).is_zero()));
        let second = point(presentation.r[i]);
        let third = point(presentation.r[presentation.r[i]]);
        assert!(
            first
                .iter()
                .zip(second)
                .zip(third)
                .all(|((a, b), c)| (a + b + c).is_zero())
        );
        assert_eq!(first, point(presentation.j[i]));
    }
    assert_eq!(symbols.line.len(), 24);
    assert_eq!(
        symbols.manin_coordinates(2, 4, 0),
        Err(AntError::InvalidInput("nonprimitive Manin row"))
    );
    assert_eq!(
        symbols.cusp_representatives().len(),
        symbols.boundary_matrix().cols()
    );
}

#[test]
fn hecke_characteristic_polynomial_preserves_cancellation() {
    let action = DenseMatrix::from_fn(1, 1, |_, _| BigRational::one()).unwrap();
    let token = CancellationToken::new();
    token.cancel();
    let result = with_cancellation(&token, || {
        linear::characteristic_polynomial(&action, NormalFormLimits::default())
    });
    assert_eq!(result, Err(AntError::Cancelled(Cancelled::requested())));
}

#[test]
fn known_weight_two_dimensions_and_hecke_eigenpolynomials() {
    let eleven = plus(11, 2);
    assert_eq!(eleven.cuspidal_basis().rows(), 1);
    let cusp_boundary = eleven
        .cuspidal_basis()
        .multiply(eleven.boundary_matrix())
        .unwrap();
    assert!(cusp_boundary.as_slice().iter().all(BigRational::is_zero));
    let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
    for (p, eigenvalue) in [(2, -2), (3, -1), (5, 1), (11, 1)] {
        assert_eq!(
            curve
                .frobenius_trace(p, PointCountLimits::default())
                .unwrap(),
            i128::from(eigenvalue)
        );
        assert_eq!(
            eleven.cuspidal_hecke_polynomial(p).unwrap(),
            polynomial(&[-eigenvalue, 1])
        );
    }
    assert_eq!(plus(14, 2).cuspidal_basis().rows(), 1);
    let twenty_three = plus(23, 2);
    assert_eq!(twenty_three.cuspidal_basis().rows(), 2);
    assert_eq!(
        twenty_three.cuspidal_hecke_polynomial(2).unwrap(),
        polynomial(&[-1, 1, 1])
    );
    let components = twenty_three.newform_decomposition(&[(2, 1)]).unwrap();
    assert_eq!(components.len(), 1);
    assert_eq!(components[0].basis().rows(), 2);
    assert_eq!(components[0].eigenpolynomial(), &polynomial(&[-1, 1, 1]));
}

#[test]
fn level_thirty_seven_splits_into_two_simultaneous_rational_eigenlines() {
    let symbols = plus(37, 2);
    assert_eq!(symbols.cuspidal_basis().rows(), 2);
    let components = symbols.newform_decomposition(&[(2, 1)]).unwrap();
    assert_eq!(components.len(), 2);
    let t3 = symbols.hecke_matrix(3).unwrap();
    for (component, (a2, a3)) in components.iter().zip([(0, 1), (-2, -3)]) {
        assert_eq!(component.eigenpolynomial(), &polynomial(&[-a2, 1]));
        assert_eq!(component.basis().rows(), 1);
        let image = component.basis().multiply(&t3).unwrap();
        assert!(
            image
                .as_slice()
                .iter()
                .zip(component.basis().as_slice())
                .all(|(output, input)| output == &(input * BigInt::from(a3)))
        );
    }
    let combined = symbols.newform_decomposition(&[(2, 1), (3, 1)]).unwrap();
    assert_eq!(combined[0].eigenpolynomial(), &polynomial(&[-1, 1]));
    assert_eq!(combined[1].eigenpolynomial(), &polynomial(&[5, 1]));
    assert!(matches!(
        symbols.newform_decomposition(&[(2, -2), (3, 1)]),
        Err(AntError::Unsupported(_))
    ));
}

#[test]
fn parity_and_higher_weight_match_dimensions_and_delta_eigenvalues() {
    let limits = ModularSymbolLimits::default();
    for (level, weight) in [(1, 2), (5, 6), (11, 2), (16, 4)] {
        let gamma = Gamma0::new(level, ModularLimits::default()).unwrap();
        let expected = gamma
            .cusp_dimension(weight, ModularLimits::default())
            .unwrap();
        for (sign, multiplier) in [
            (ModularSymbolSign::Full, 2),
            (ModularSymbolSign::Plus, 1),
            (ModularSymbolSign::Minus, 1),
        ] {
            let symbols = ModularSymbols::new(level, weight, sign, limits).unwrap();
            assert_eq!(
                symbols.cuspidal_basis().rows(),
                multiplier * expected,
                "level {level}, weight {weight}, sign {sign:?}"
            );
        }
    }
    let delta = plus(1, 12);
    assert_eq!(delta.newspace_basis().unwrap().rows(), 1);
    assert_eq!(
        delta.cuspidal_hecke_polynomial(2).unwrap(),
        polynomial(&[24, 1])
    );
    assert_eq!(
        delta.cuspidal_hecke_polynomial(3).unwrap(),
        polynomial(&[-252, 1])
    );
    let delta_old = plus(2, 12);
    assert_eq!(
        delta_old.cuspidal_hecke_polynomial(2).unwrap(),
        polynomial(&[2048, 24, 1])
    );
    assert_eq!(delta_old.newspace_basis().unwrap().rows(), 0);
}

#[test]
fn degeneracy_traces_exclude_oldforms_at_composite_level() {
    let all_old = plus(22, 2);
    assert_eq!(all_old.cuspidal_basis().rows(), 2);
    assert_eq!(all_old.newspace_basis().unwrap().rows(), 0);
    assert!(all_old.newform_decomposition(&[(3, 1)]).unwrap().is_empty());
    let mixed = plus(33, 2);
    assert_eq!(mixed.cuspidal_basis().rows(), 3);
    assert_eq!(mixed.newspace_basis().unwrap().rows(), 1);
    assert_eq!(mixed.newform_decomposition(&[(2, 1)]).unwrap().len(), 1);
}

#[test]
fn malformed_and_over_budget_inputs_are_rejected() {
    let sign = ModularSymbolSign::Plus;
    let limits = ModularSymbolLimits::default()
        .with_max_generators(11)
        .with_max_hecke_prime(2);
    assert!(matches!(
        ModularSymbols::new(11, 2, sign, limits),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        ModularSymbols::new(1, 3, sign, limits),
        Err(AntError::InvalidInput(_))
    ));
    let zero = ModularSymbols::new(1, 2, sign, limits).unwrap();
    assert_eq!(
        zero.cuspidal_hecke_polynomial(2).unwrap(),
        UniPolynomial::one()
    );
    assert_eq!(zero.hecke_matrix(1), Err(AntError::NotPrime(1)));
    assert!(matches!(
        zero.hecke_matrix(3),
        Err(AntError::ResourceLimit(_))
    ));
    assert_eq!(plus(1, 2).hecke_matrix(4), Err(AntError::NotPrime(4)));
}

fn plus(level: u64, weight: u32) -> ModularSymbols {
    ModularSymbols::new(
        level,
        weight,
        ModularSymbolSign::Plus,
        ModularSymbolLimits::default(),
    )
    .unwrap()
}

fn polynomial(coefficients: &[i32]) -> UniPolynomial {
    coefficients
        .iter()
        .copied()
        .map(|x| BigRational::from_integer(BigInt::from(x)))
        .collect()
}
