use num_rational::BigRational;

use super::*;

#[test]
fn blocks_form_a_complex_multiorbital_pair_without_assuming_even_dispersion() {
    let i = GaussianRational::imaginary_unit();
    let fractional = GaussianRational::new(
        BigRational::new(1.into(), 3.into()),
        BigRational::new(1.into(), 3.into()),
    )
    .unwrap();
    let at_k = vec![vec![z(2, 0), i.clone()], vec![-i.clone(), z(-1, 0)]];
    let at_minus_k = vec![vec![z(3, 0), z(1, 2)], vec![z(1, -2), z(4, 0)]];
    let pairing = vec![vec![fractional.clone(), z(0, 2)], vec![z(3, 0), -i.clone()]];

    let pair = BdgPair::from_blocks(&at_k, &at_minus_k, &pairing).unwrap();
    let (h, partner) = pair.matrices();
    assert_eq!(
        h,
        [
            vec![z(2, 0), i.clone(), fractional.clone(), z(0, 2)],
            vec![z(0, -1), z(-1, 0), z(3, 0), z(0, -1)],
            vec![fractional.conjugate(), z(3, 0), z(-3, 0), z(-1, 2)],
            vec![z(0, -2), i.clone(), z(-1, -2), z(-4, 0)],
        ],
    );
    assert_eq!(
        partner,
        [
            vec![z(3, 0), z(1, 2), -fractional.clone(), z(-3, 0)],
            vec![z(1, -2), z(4, 0), z(0, -2), i.clone()],
            vec![-fractional.conjugate(), z(0, 2), z(-2, 0), i],
            vec![z(-3, 0), z(0, -1), z(0, -1), z(1, 0)],
        ],
    );
    assert_eq!(
        BdgPair::from_nambu(h.to_vec(), partner.to_vec()).unwrap(),
        pair
    );
}

#[test]
fn self_conjugate_momentum_rejects_non_antisymmetric_pairing() {
    let h = vec![vec![z(1, 0), z(0, 2)], vec![z(0, -2), z(-1, 0)]];
    assert_eq!(
        BdgPair::from_nambu(h.clone(), h),
        Err(BdgError::ParticleHoleMismatch { row: 0, column: 1 }),
    );
    let h = vec![vec![z(1, 0), z(0, 0)], vec![z(0, 0), z(-1, 0)]];
    assert!(BdgPair::from_nambu(h.clone(), h).is_ok());
}

#[test]
fn a_hermitian_but_unrelated_partner_is_rejected() {
    let h = vec![vec![z(1, 0), z(0, 1)], vec![z(0, -1), z(2, 0)]];
    let partner = vec![vec![z(-2, 0), z(0, -1)], vec![z(0, 1), z(-2, 0)]];
    assert_eq!(
        BdgPair::from_nambu(h, partner),
        Err(BdgError::ParticleHoleMismatch { row: 1, column: 1 }),
    );
}

#[test]
fn malformed_blocks_and_nonhermitian_matrices_are_rejected() {
    assert_eq!(
        BdgPair::from_nambu(vec![], vec![]),
        Err(BdgError::NoOrbitals)
    );
    let h = vec![vec![z(0, 0)]];
    assert_eq!(
        BdgPair::from_nambu(h.clone(), h),
        Err(BdgError::OddNambuDimension(1))
    );
    let h = vec![vec![z(0, 0), z(0, 0)], vec![z(0, 0), z(0, 0)]];
    let ragged = vec![vec![z(0, 0)], vec![z(0, 0), z(0, 0)]];
    assert_eq!(
        BdgPair::from_blocks(&h, &h, &ragged),
        Err(BdgError::Shape {
            matrix: "Δ(k)",
            expected: 2
        }),
    );
    let partner = vec![vec![z(0, 1), z(0, 0)], vec![z(0, 0), z(0, 0)]];
    assert_eq!(
        BdgPair::from_nambu(h, partner),
        Err(BdgError::NotHermitian {
            matrix: "H(-k)",
            row: 0,
            column: 0
        }),
    );
}

fn z(real: i64, imaginary: i64) -> GaussianRational {
    GaussianRational::new(
        BigRational::from_integer(real.into()),
        BigRational::from_integer(imaginary.into()),
    )
    .unwrap()
}
