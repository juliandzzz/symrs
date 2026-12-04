use super::*;

#[test]
fn weight_eight_shuffle_retains_both_independent_word_orders() -> Result<(), MotivicError> {
    let f35 = FAlphabet::from_word(0, &[3, 5])?;
    let f53 = FAlphabet::from_word(0, &[5, 3])?;
    let mut both = f35.clone();
    both += &f53;
    assert_ne!(f35, f53);
    assert_eq!(FAlphabet::zeta_product(&[3, 5])?, both);
    assert_eq!(FAlphabet::zeta_product(&[5, 3])?, both);

    let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
    assert_eq!(z35, f53.scaled(&integer(-5)));

    let z53 = phi(&Mzv::new(vec![5, 3])?.reduce()?)?;
    let mut expected = f35;
    expected += &f53.scaled(&integer(6));
    expected += &FAlphabet::from_word(4, &[])?.scaled(&BigRational::new((-24).into(), 175.into()));
    assert_eq!(z53, expected);
    Ok(())
}

#[test]
fn products_count_repeated_letters_but_do_not_shuffle_f2() -> Result<(), MotivicError> {
    assert_eq!(
        FAlphabet::zeta_product(&[3, 2, 3])?,
        FAlphabet::from_word(1, &[3, 3])?.scaled(&integer(2)),
    );
    assert_eq!(
        FAlphabet::zeta_product(&[4, 4])?,
        FAlphabet::from_word(4, &[])?.scaled(&BigRational::new(4.into(), 25.into())),
    );
    Ok(())
}

#[test]
fn coaction_splits_only_the_odd_word_in_prefix_order() -> Result<(), MotivicError> {
    let word = FAlphabet::from_word(1, &[3, 3])?;
    let cuts = word.coaction();
    let actual: Vec<_> = cuts
        .terms()
        .map(|(left, right, c)| (left, right.f2_power(), right.odd_letters(), c.clone()))
        .collect();
    assert_eq!(
        actual,
        [
            (&[][..], 1, &[3, 3][..], integer(1)),
            (&[3][..], 1, &[3][..], integer(1)),
            (&[3, 3][..], 1, &[][..], integer(1)),
        ],
    );

    let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
    let cuts = z35.coaction();
    assert!(cuts.terms().any(|(left, right, c)| {
        left == [5] && right.f2_power() == 0 && right.odd_letters() == [3] && *c == integer(-5)
    }));
    assert!(!cuts.terms().any(|(left, _, _)| left == [3]));
    Ok(())
}

#[test]
fn coaction_is_coassociative_on_mixed_words_and_central_powers() -> Result<(), MotivicError> {
    let mut input = FAlphabet::from_word(0, &[3, 5])?;
    input += &FAlphabet::from_word(0, &[5, 3])?.scaled(&integer(-3));
    input += &FAlphabet::from_word(1, &[3, 3])?.scaled(&integer(5));
    input += &FAlphabet::from_word(4, &[])?.scaled(&integer(7));

    let mut left_assoc = BTreeMap::new();
    let mut right_assoc = BTreeMap::new();
    for (left, right, c) in input.coaction().terms() {
        for cut in 0..=left.len() {
            let (prefix, suffix) = left.split_at(cut);
            left_assoc.insert((prefix.to_vec(), suffix.to_vec(), right.clone()), c.clone());
        }
        let right = FAlphabet::from_word(right.f2_power(), right.odd_letters())?;
        for (middle, tail, d) in right.coaction().terms() {
            right_assoc.insert((left.to_vec(), middle.to_vec(), tail.clone()), c * d);
        }
    }
    assert_eq!(left_assoc.len(), 19);
    assert_eq!(left_assoc, right_assoc);
    Ok(())
}

#[test]
fn single_valued_is_shuffle_reversal_and_annihilates_f2() -> Result<(), MotivicError> {
    let one = FAlphabet::zeta_product(&[])?;
    assert_eq!(one.single_valued(), one);
    assert_eq!(
        FAlphabet::zeta_product(&[3])?.single_valued(),
        FAlphabet::from_word(0, &[3])?.scaled(&integer(2))
    );
    assert_eq!(
        FAlphabet::zeta_product(&[2, 3, 3])?.single_valued(),
        FAlphabet::default()
    );
    assert_eq!(
        FAlphabet::zeta_product(&[8])?.single_valued(),
        FAlphabet::default()
    );

    let f35 = FAlphabet::from_word(0, &[3, 5])?;
    let f53 = FAlphabet::from_word(0, &[5, 3])?;
    let mut expected = f35.scaled(&integer(2));
    expected += &f53.scaled(&integer(2));
    assert_eq!(f35.single_valued(), expected);
    assert_eq!(f53.single_valued(), expected);
    assert_eq!(
        FAlphabet::from_word(0, &[3, 3])?.single_valued(),
        FAlphabet::from_word(0, &[3, 3])?.scaled(&integer(4)),
    );
    Ok(())
}

#[test]
fn single_valued_zeta_35_is_minus_ten_times_zeta_3_zeta_5() -> Result<(), MotivicError> {
    let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
    let product = FAlphabet::zeta_product(&[3, 5])?;
    assert_eq!(z35.single_valued(), product.scaled(&integer(-10)));
    assert_eq!(
        product.single_valued(),
        FAlphabet::zeta_product(&[3])?
            .single_valued()
            .times(&FAlphabet::zeta_product(&[5])?.single_valued())?,
    );
    Ok(())
}

#[test]
fn zero_and_unsupported_weights_are_canonical() -> Result<(), MotivicError> {
    let f7 = FAlphabet::from_word(0, &[7])?;
    let mut sum = f7.clone();
    sum += &f7.scaled(&integer(-1));
    assert_eq!(sum, FAlphabet::default());
    assert_eq!(sum.terms().count(), 0);
    assert!(matches!(
        f7.times(&f7),
        Err(MotivicError::UnsupportedWeight { weight: 14 })
    ));
    assert!(matches!(
        phi(&MzvPolynomial::generator(MzvGenerator::Z9)),
        Err(MotivicError::UnsupportedWeight { weight: 9 })
    ));
    assert!(matches!(
        FAlphabet::zeta_product(&[2, 7]),
        Err(MotivicError::UnsupportedWeight { weight: 9 })
    ));
    assert!(matches!(
        FAlphabet::from_word(0, &[2]),
        Err(MotivicError::InvalidOddLetter(2))
    ));
    assert!(matches!(
        FAlphabet::from_word(u32::MAX, &[]),
        Err(MotivicError::UnsupportedWeight { .. })
    ));
    assert!(matches!(
        FAlphabet::zeta_product(&[1]),
        Err(MotivicError::Reduction(_))
    ));
    Ok(())
}

fn integer(n: i32) -> BigRational {
    BigRational::from_integer(n.into())
}
