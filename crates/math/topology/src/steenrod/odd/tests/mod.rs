use super::*;

fn at(prime: u64, word: &[OddOperation]) -> OddAdem {
    OddAdem::from_word(prime, word).unwrap()
}

fn assert_terms(value: &OddAdem, expected: &[(&[OddOperation], u64)]) {
    assert_eq!(
        value.terms().collect::<BTreeMap<_, _>>(),
        expected.iter().copied().collect()
    );
}

#[test]
fn bockstein_squares_to_zero_and_power_zero_is_the_unit() {
    for p in [3, 5, 7] {
        assert_eq!(at(p, &[Beta, Beta]), OddAdem::zero(p).unwrap());
        assert_eq!(at(p, &[Beta, P(0), Beta]), OddAdem::zero(p).unwrap());
        assert_eq!(at(p, &[P(0)]), OddAdem::one(p).unwrap());
        assert_terms(&at(p, &[P(0), Beta, P(0)]), &[(&[Beta], 1)]);
    }
}

#[test]
fn odd_power_relations_include_lucas_digits_and_signs() {
    assert_terms(&at(3, &[P(1), P(1)]), &[(&[P(2)], 2)]);
    assert_terms(&at(5, &[P(1), P(1)]), &[(&[P(2)], 2)]);
    assert_terms(&at(3, &[P(1), P(2)]), &[]);
    assert_terms(&at(3, &[P(3), P(2)]), &[(&[P(5)], 2), (&[P(4), P(1)], 1)]);
    assert_terms(&at(3, &[P(3), P(1)]), &[(&[P(3), P(1)], 1)]);
}

#[test]
fn mixed_adem_relations_include_both_sums_and_the_boundary() {
    for p in [3, 5, 7] {
        assert_terms(
            &at(p, &[P(1), Beta, P(1)]),
            &[(&[Beta, P(2)], 1), (&[P(2), Beta], 1)],
        );
    }
    assert_terms(
        &at(3, &[P(2), Beta, P(1)]),
        &[(&[Beta, P(3)], 1), (&[P(3), Beta], 2)],
    );
    assert_terms(&at(3, &[P(3), Beta, P(1)]), &[(&[Beta, P(3), P(1)], 1)]);
    assert_terms(&at(3, &[P(4), Beta, P(1)]), &[(&[P(4), Beta, P(1)], 1)]);
    assert_terms(&at(3, &[Beta, P(3), Beta, P(1)]), &[]);
}

#[test]
fn odd_adem_products_are_associative_on_generators_and_mixed_words() {
    for p in [3, 5, 7] {
        let mut elements: Vec<_> = (0..=6).map(|a| at(p, &[P(a)])).collect();
        elements.extend([at(p, &[Beta]), at(p, &[Beta, P(1)]), at(p, &[P(1), Beta])]);
        for x in &elements {
            for y in &elements {
                for z in &elements {
                    let lhs = x.multiply(y).unwrap().multiply(z).unwrap();
                    let rhs = x.multiply(&y.multiply(z).unwrap()).unwrap();
                    assert_eq!(lhs, rhs, "p={p}, {x:?}, {y:?}, {z:?}");
                }
            }
        }
    }
}

#[test]
fn validates_characteristic_and_degree() {
    for p in [0, 1, 2, 9] {
        assert_eq!(OddAdem::one(p), Err(TopologyError::ExpectedOddPrime(p)));
    }
    assert_eq!(
        at(3, &[Beta]).multiply(&at(5, &[Beta])),
        Err(TopologyError::IncompatibleCoefficients)
    );
    assert_eq!(
        OddAdem::from_word(3, &[P(usize::MAX)]),
        Err(TopologyError::SizeOverflow)
    );
    let q = u64::MAX - 58;
    assert_terms(&at(q, &[P(0), Beta]), &[(&[Beta], 1)]);
    assert_eq!(
        OddAdem::from_word(q, &[P(1)]),
        Err(TopologyError::SizeOverflow)
    );
}

#[test]
fn odd_cartan_coproduct_on_generators_and_unit() {
    let p = 3;
    assert_eq!(OddAdem::zero(p).unwrap().coproduct(), BTreeMap::new());
    assert_eq!(
        OddAdem::one(p).unwrap().coproduct(),
        BTreeMap::from([((vec![], vec![]), 1)])
    );
    assert_eq!(
        at(p, &[Beta]).coproduct(),
        BTreeMap::from([((vec![Beta], vec![]), 1), ((vec![], vec![Beta]), 1)]),
    );
    assert_eq!(
        at(p, &[P(2)]).coproduct(),
        BTreeMap::from([
            ((vec![P(2)], vec![]), 1),
            ((vec![P(1)], vec![P(1)]), 1),
            ((vec![], vec![P(2)]), 1)
        ]),
    );
}

#[test]
fn odd_cartan_coproduct_uses_koszul_signs_in_mixed_words() {
    let word = vec![Beta, P(1), Beta];
    for p in [3, 5, 7] {
        let field = odd_field(p).unwrap();
        assert!(cartan_word(field, &[Beta, Beta]).is_empty());
        let mixed = [P(1), Beta, P(1)];
        assert_eq!(cartan_word(field, &mixed), at(p, &mixed).coproduct());
        assert_eq!(
            at(p, &word).coproduct(),
            BTreeMap::from([
                ((word.clone(), vec![]), 1),
                ((vec![Beta, P(1)], vec![Beta]), 1),
                ((vec![P(1), Beta], vec![Beta]), p - 1),
                ((vec![Beta], vec![P(1), Beta]), 1),
                ((vec![Beta], vec![Beta, P(1)]), p - 1),
                ((vec![], word.clone()), 1),
            ]),
        );
    }
}
