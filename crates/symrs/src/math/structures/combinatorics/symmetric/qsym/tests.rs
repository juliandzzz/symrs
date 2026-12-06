use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{Composition, Fundamental, NSym, QSym, pair, to_fundamental, to_monomial};
use crate::math::hopf::core::{GradedConnectedHopf, HopfElement, TensorElement};
use crate::math::hopf::{HopfError, HopfLimits};

#[test]
fn quasi_shuffle_counts_colliding_paths_and_preserves_order() {
    let limits = HopfLimits::default();
    let x = element(&[1]);
    assert_eq!(
        QSym.multiply(&x, &x, limits).unwrap(),
        expansion(&[(&[1, 1], 2), (&[2], 1)]),
    );
    let expected = expansion(&[
        (&[2, 1, 3], 1),
        (&[2, 3, 1], 1),
        (&[3, 2, 1], 1),
        (&[2, 4], 1),
        (&[5, 1], 1),
    ]);
    let a = element(&[2, 1]);
    let b = element(&[3]);
    assert_eq!(QSym.multiply(&a, &b, limits).unwrap(), expected);
    assert_eq!(QSym.multiply(&b, &a, limits).unwrap(), expected);
    assert_eq!(NSym.multiply(&a, &b, limits).unwrap(), element(&[2, 1, 3]));
    assert_eq!(NSym.multiply(&b, &a, limits).unwrap(), element(&[3, 2, 1]));
}

#[test]
fn coproducts_and_antipodes_match_closed_forms() {
    let limits = HopfLimits::default();
    let a = composition(&[2, 1, 1]);
    let expected_delta = [
        (&[][..], &[2, 1, 1][..]),
        (&[2][..], &[1, 1][..]),
        (&[2, 1][..], &[1][..]),
        (&[2, 1, 1][..], &[][..]),
    ]
    .into_iter()
    .map(|(left, right)| ((composition(left), composition(right)), BigRational::one()))
    .collect();
    assert_eq!(
        QSym.coproduct(&element(&[2, 1, 1]), limits).unwrap(),
        expected_delta
    );
    assert_eq!(
        QSym.antipode(&element(&[2, 1, 1]), limits).unwrap(),
        expansion(&[(&[1, 1, 2], -1), (&[1, 3], -1), (&[2, 2], -1), (&[4], -1)]),
    );
    assert_eq!(
        NSym.coproduct(&element(&[1, 1]), limits)
            .unwrap()
            .coefficient(&(composition(&[1]), composition(&[1]))),
        BigRational::from_integer(2.into()),
    );
    assert_eq!(
        NSym.antipode(&element(&[2, 1]), limits).unwrap(),
        expansion(&[(&[1, 2], 1), (&[1, 1, 1], -1)]),
    );
    assert!(QSym.verify_coassociativity(&a, limits).unwrap());
    assert!(NSym.verify_coassociativity(&a, limits).unwrap());
    assert!(QSym.verify_antipode_axiom(&a, limits).unwrap());
    assert!(NSym.verify_antipode_axiom(&a, limits).unwrap());
    assert!(
        QSym.verify_bialgebra_homomorphism(&a, &composition(&[1, 2]), limits)
            .unwrap()
    );
    assert!(
        NSym.verify_bialgebra_homomorphism(&a, &composition(&[1, 2]), limits)
            .unwrap()
    );
}

#[test]
fn fundamental_conversion_is_boolean_mobius_inversion() {
    let limits = HopfLimits::default();
    let f = HopfElement::basis(Fundamental::from(composition(&[2, 2])));
    let m = expansion(&[
        (&[2, 2], 1),
        (&[2, 1, 1], 1),
        (&[1, 1, 2], 1),
        (&[1, 1, 1, 1], 1),
    ]);
    assert_eq!(to_monomial(&f, limits).unwrap(), m);
    assert_eq!(to_fundamental(&m, limits).unwrap(), f);
    let mixed = expansion(&[(&[], 3), (&[1, 2], -2), (&[3, 1], 4)]);
    let f_mixed = to_fundamental(&mixed, limits).unwrap();
    assert_eq!(to_monomial(&f_mixed, limits).unwrap(), mixed);
}

#[test]
fn product_and_coproduct_are_graded_dual_in_both_directions() {
    let limits = HopfLimits::default();
    for degree in 0..=4 {
        for gamma in compositions(degree) {
            let g = HopfElement::basis(gamma);
            let delta_qsym = QSym.coproduct(&g, limits).unwrap();
            let delta_nsym = NSym.coproduct(&g, limits).unwrap();
            for split in 0..=degree {
                for alpha in compositions(split) {
                    for beta in compositions(degree - split) {
                        let a = HopfElement::basis(alpha.clone());
                        let b = HopfElement::basis(beta.clone());
                        let product_qsym = QSym.multiply(&a, &b, limits).unwrap();
                        let product_nsym = NSym.multiply(&a, &b, limits).unwrap();
                        let ab = (alpha.clone(), beta);
                        assert_eq!(pair(&product_qsym, &g), delta_nsym.coefficient(&ab));
                        assert_eq!(pair(&g, &product_nsym), delta_qsym.coefficient(&ab));
                    }
                }
            }
            assert!(pair(&g, &element(&[5])).is_zero());
        }
    }
    let unit_delta: TensorElement<Composition> = HopfElement::basis((QSym.unit(), NSym.unit()));
    assert_eq!(QSym.coproduct(&element(&[]), limits).unwrap(), unit_delta);
    assert_eq!(NSym.coproduct(&element(&[]), limits).unwrap(), unit_delta);
}

#[test]
fn invalid_parts_and_shared_hopf_limits_are_enforced() {
    assert!(Composition::new(vec![2, 0, 3]).is_err());
    assert!(Composition::new(vec![usize::MAX, 1]).is_err());
    let limits = HopfLimits::default();
    let x = element(&[1]);
    assert_eq!(
        QSym.multiply(&x, &x, limits.with_max_degree(1)),
        Err(HopfError::LimitExceeded("degree"))
    );
    assert_eq!(
        QSym.multiply(&x, &x, limits.with_max_terms(1)),
        Err(HopfError::LimitExceeded("terms"))
    );
    assert_eq!(
        NSym.coproduct(&element(&[4]), limits.with_max_steps(0)),
        Err(HopfError::LimitExceeded("steps"))
    );
    assert_eq!(
        to_fundamental(&element(&[4]), limits.with_max_terms(1)),
        Err(HopfError::LimitExceeded("terms"))
    );
}

fn composition(parts: &[usize]) -> Composition {
    Composition::new(parts.to_vec()).unwrap()
}

fn element(parts: &[usize]) -> HopfElement<Composition> {
    HopfElement::basis(composition(parts))
}

fn expansion(terms: &[(&[usize], i32)]) -> HopfElement<Composition> {
    terms
        .iter()
        .map(|&(parts, coefficient)| {
            (
                composition(parts),
                BigRational::from_integer(coefficient.into()),
            )
        })
        .collect()
}

fn compositions(n: usize) -> Vec<Composition> {
    if n == 0 {
        return vec![Composition::default()];
    }
    (1..=n)
        .flat_map(|first| {
            compositions(n - first).into_iter().map(move |tail| {
                let parts = std::iter::once(first)
                    .chain(tail.parts().iter().copied())
                    .collect();
                Composition::new(parts).unwrap()
            })
        })
        .collect()
}
