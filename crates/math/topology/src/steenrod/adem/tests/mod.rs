use super::*;

#[test]
fn standard_adem_relations_and_units() {
    assert_eq!(Mod2Adem::from_word(&[1, 1]).unwrap(), Mod2Adem::zero());
    assert_eq!(Mod2Adem::from_word(&[1, 2]).unwrap(), Mod2Adem::sq(3));
    assert_eq!(
        Mod2Adem::from_word(&[2, 2]).unwrap(),
        Mod2Adem::from_word(&[3, 1]).unwrap()
    );
    assert_eq!(
        Mod2Adem::from_word(&[4, 4]).unwrap(),
        Mod2Adem::from_word(&[7, 1])
            .unwrap()
            .add(&Mod2Adem::from_word(&[6, 2]).unwrap())
    );
    assert_eq!(
        Mod2Adem::from_word(&[0, 3, 0, 1, 0])
            .unwrap()
            .terms()
            .collect::<Vec<_>>(),
        vec![&[3, 1]]
    );
    assert_eq!(Mod2Adem::from_word(&[]).unwrap(), Mod2Adem::one());
}

#[test]
fn basis_has_the_expected_low_degree_words() {
    assert_eq!(admissible_basis(0), vec![Vec::<usize>::new()]);
    assert_eq!(
        admissible_basis(7),
        vec![vec![4, 2, 1], vec![5, 2], vec![6, 1], vec![7]]
    );
}

#[test]
fn adem_is_associative_on_low_degree_basis_triples() {
    let basis: Vec<_> = (0..=9).map(Mod2Adem::basis).collect();
    for a in 0..=9 {
        for b in 0..=9 - a {
            for c in 0..=9 - a - b {
                for x in &basis[a] {
                    for y in &basis[b] {
                        for z in &basis[c] {
                            let lhs = x.multiply(y).unwrap().multiply(z).unwrap();
                            let rhs = x.multiply(&y.multiply(z).unwrap()).unwrap();
                            assert_eq!(lhs, rhs, "{x:?}, {y:?}, {z:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cartan_respects_the_adem_relations_and_is_coassociative() {
    for n in 0..=8 {
        let cartan: AdemTensor = (0..=n)
            .map(|i| (square_word(&i).to_vec(), square_word(&(n - i)).to_vec()))
            .collect();
        assert_eq!(Mod2Adem::sq(n).coproduct(), cartan);
        for m in 0..=8 - n {
            let product = Mod2Adem::sq(n).multiply(&Mod2Adem::sq(m)).unwrap();
            assert_eq!(product.coproduct(), cartan_word(&[n, m]));
        }
    }
    for x in (0..=8).flat_map(Mod2Adem::basis) {
        let mut left = BTreeSet::new();
        let mut right = BTreeSet::new();
        for (a, b) in x.coproduct() {
            for (u, v) in cartan_word(&a) {
                toggle(&mut left, (u, v, b.clone()));
            }
            for (u, v) in cartan_word(&b) {
                toggle(&mut right, (a.clone(), u, v));
            }
        }
        assert_eq!(left, right, "{x:?}");
    }
}

#[test]
fn rejects_degree_overflow_at_the_public_boundary() {
    assert_eq!(
        Mod2Adem::from_word(&[usize::MAX, 1]),
        Err(TopologyError::SizeOverflow)
    );
    assert_eq!(
        Mod2Adem::sq(usize::MAX).multiply(&Mod2Adem::sq(1)),
        Err(TopologyError::SizeOverflow)
    );
}
