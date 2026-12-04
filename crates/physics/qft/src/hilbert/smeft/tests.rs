use super::*;

#[test]
fn weinberg_tensor_is_symmetric_in_flavor() {
    for n in [1_u16, 2, 3, 5, u16::MAX] {
        let flavors = BigInt::from(n);
        let symmetric_pairs = (&flavors * (&flavors + 1)) / 2;
        let basis = smeft_basis(
            EftOrder::Five,
            NonZeroU16::new(n).expect("nonzero generations"),
        );
        assert_eq!(basis.sectors().len(), 2);
        for sector in basis.sectors() {
            assert_eq!(sector.derivatives(), 0);
            let higgs = sector.field_powers(Multiplet::Higgs);
            assert!(matches!(higgs, [2, 0] | [0, 2]));
            assert_eq!(higgs, sector.field_powers(Multiplet::LeptonDoublet));
            assert_eq!(sector.multiplicity(), &symmetric_pairs);
        }
    }
}

#[test]
fn dimension_six_and_seven_count_conjugates_separately() {
    let six = smeft_basis(EftOrder::Six, NonZeroU16::MIN);
    assert_eq!(six.total(), 84.into());
    assert_eq!(six.baryon_conserving(), 76.into());
    let representatives = six
        .warsaw_representatives()
        .expect("one generation at dimension six");
    assert_eq!(representatives.hermitian, 42.into());
    assert_eq!(representatives.complex, 17.into());
    assert_eq!(
        representatives.hermitian + representatives.complex,
        59.into()
    );
    let seven = smeft_basis(EftOrder::Seven, NonZeroU16::MIN);
    assert_eq!(seven.total(), 30.into());
    assert_eq!(seven.baryon_conserving(), 22.into());
    assert!(seven.warsaw_representatives().is_none());
}

#[test]
fn three_generation_hilbert_coefficients_include_flavor_antisymmetries() {
    let flavors = NonZeroU16::new(3).expect("three generations");
    let six = smeft_basis(EftOrder::Six, flavors);
    assert_eq!(six.total(), 3045.into());
    assert_eq!(six.baryon_conserving(), 2499.into());
    assert_eq!(smeft_basis(EftOrder::Seven, flavors).total(), 1542.into());
}
