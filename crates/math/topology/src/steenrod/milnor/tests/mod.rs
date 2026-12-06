use super::*;

fn milnor(exponents: &[usize]) -> Mod2Milnor {
    Mod2Milnor::from_exponents(exponents).unwrap()
}

#[test]
fn dual_multiplication_is_not_coordinatewise_or_commutative() {
    let sq1 = milnor(&[1]);
    let sq2 = milnor(&[2]);
    assert_eq!(sq1.multiply(&sq1).unwrap(), Mod2Milnor::zero());
    assert_eq!(sq1.multiply(&sq2).unwrap(), milnor(&[3]));
    assert_eq!(
        sq2.multiply(&sq1).unwrap(),
        milnor(&[3]).add(&milnor(&[0, 1]))
    );
    assert_eq!(sq2.multiply(&sq2).unwrap(), milnor(&[1, 1]));
    assert_eq!(milnor(&[0, 1]).multiply(&sq1).unwrap(), milnor(&[1, 1]));
}

#[test]
fn both_bases_round_trip_through_degree_twenty_four() {
    for degree in 0..=24 {
        let adem = Mod2Adem::basis(degree);
        let milnor = Mod2Milnor::basis(degree);
        assert_eq!(adem.len(), milnor.len(), "degree {degree}");
        for a in adem {
            assert_eq!(Mod2Milnor::from_adem(&a).to_adem(), a);
        }
        for m in milnor {
            assert_eq!(Mod2Milnor::from_adem(&m.to_adem()), m);
        }
    }
    let a = Mod2Adem::sq(3)
        .add(&Mod2Adem::from_word(&[2, 1]).unwrap())
        .add(&Mod2Adem::one());
    assert_eq!(
        Mod2Milnor::from_adem(&a),
        milnor(&[0, 1]).add(&Mod2Milnor::one())
    );
    assert_eq!(Mod2Milnor::from_adem(&a).to_adem(), a);
}

#[test]
fn conversion_intertwines_adem_and_milnor_products() {
    let basis: Vec<_> = (0..=18).map(Mod2Adem::basis).collect();
    for a in 0..=18 {
        for b in 0..=18 - a {
            for left in &basis[a] {
                for right in &basis[b] {
                    let product = left.multiply(right).unwrap();
                    let m = Mod2Milnor::from_adem(left)
                        .multiply(&Mod2Milnor::from_adem(right))
                        .unwrap();
                    assert_eq!(m, Mod2Milnor::from_adem(&product), "{left:?}, {right:?}");
                }
            }
        }
    }
}

#[test]
fn conversion_intertwines_both_cartan_coproducts() {
    assert_eq!(
        milnor(&[0, 1]).coproduct(),
        BTreeSet::from([(vec![], vec![0, 1]), (vec![0, 1], vec![])])
    );
    assert_eq!(
        milnor(&[2]).coproduct(),
        BTreeSet::from([(vec![], vec![2]), (vec![1], vec![1]), (vec![2], vec![])])
    );
    for a in (0..=12).flat_map(Mod2Adem::basis) {
        let mut converted = BTreeSet::new();
        for (u, v) in a.coproduct() {
            let left = expand_squares(&u);
            let right = expand_squares(&v);
            for x in &left {
                for y in &right {
                    toggle(&mut converted, (x.clone(), y.clone()));
                }
            }
        }
        assert_eq!(Mod2Milnor::from_adem(&a).coproduct(), converted, "{a:?}");
    }
}

#[test]
fn normalizes_trailing_zeros_and_checks_weighted_degrees() {
    assert_eq!(milnor(&[1, 0, 0]), milnor(&[1]));
    assert_eq!(milnor(&[0, 0]), Mod2Milnor::one());
    assert_eq!(
        Mod2Milnor::from_exponents(&[0, usize::MAX]),
        Err(TopologyError::SizeOverflow)
    );
    assert_eq!(
        milnor(&[usize::MAX]).multiply(&milnor(&[1])),
        Err(TopologyError::SizeOverflow)
    );
    let mut at_limit = vec![0; usize::BITS as usize];
    *at_limit.last_mut().unwrap() = 1;
    assert_eq!(checked_degree(&at_limit), Some(usize::MAX));
    at_limit.push(1);
    assert_eq!(
        Mod2Milnor::from_exponents(&at_limit),
        Err(TopologyError::SizeOverflow)
    );
}
