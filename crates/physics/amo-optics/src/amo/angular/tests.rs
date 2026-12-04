use super::*;
use num_traits::{Signed, Zero};
use symrs_core::ExprView;

const LIMITS: AngularLimits = AngularLimits::new(64, 10_000);

#[test]
fn doubled_projections_and_couplings_enforce_parity_and_bounds() {
    assert!(matches!(
        MagneticState::new(spin(1), 0),
        Err(AtomicAngularError::InvalidProjection { .. })
    ));
    assert!(MagneticState::new(spin(i64::MAX), i64::MIN).is_err());
    assert!(CoupledMomentum::new([spin(1); 2], spin(1)).is_err());
    assert!(CoupledMomentum::new([spin(i64::MAX); 2], spin(0)).is_ok());
}

#[test]
fn wigner_eckart_prefactor_gets_the_condon_shortley_phase_and_selection_zeros() {
    let bra = state(2, 2);
    let ket = state(0, 0);
    let rank = spin(2);
    assert!(tensor_selection_allows(bra, rank, 2, ket));
    assert_eq!(
        signed_square(&wigner_eckart_coefficient(bra, rank, 2, ket, LIMITS).unwrap()),
        rational(1, 3)
    );
    assert_eq!(
        signed_square(&wigner_eckart_coefficient(ket, rank, -2, bra, LIMITS).unwrap()),
        rational(1, 3)
    );
    let middle = state(2, 0);
    assert_eq!(
        signed_square(&wigner_eckart_coefficient(ket, rank, 0, middle, LIMITS).unwrap()),
        rational(-1, 3)
    );
    assert!(!tensor_selection_allows(bra, rank, 0, ket));
    assert!(
        wigner_eckart_coefficient(bra, rank, 0, ket, AngularLimits::new(0, 0))
            .unwrap()
            .is_zero()
    );
    assert!(tensor_selection_allows(middle, rank, 0, middle));
    assert!(
        wigner_eckart_coefficient(middle, rank, 0, middle, LIMITS)
            .unwrap()
            .is_zero()
    );
    assert!(matches!(
        wigner_eckart_coefficient(bra, rank, 2, ket, AngularLimits::new(64, 0)),
        Err(AtomicAngularError::Wigner(AngularError::StepLimit))
    ));
}

#[test]
fn electric_and_magnetic_multipoles_have_opposite_parity_rules() {
    let k1 = NonZeroU32::MIN;
    let k2 = k1.saturating_add(1);
    let even = (state(4, 0), Parity::Even);
    let odd = (state(2, 0), Parity::Odd);
    let other_even = (odd.0, Parity::Even);
    for multipole in [Multipole::Electric(k1), Multipole::Magnetic(k2)] {
        assert!(multipole_selection_allows(even, multipole, 0, odd));
        assert!(!multipole_selection_allows(even, multipole, 0, other_even));
        assert!(!multipole_selection_allows(even, multipole, 1, odd));
        assert!(!multipole_selection_allows(even, multipole, 2, odd));
    }
    for multipole in [Multipole::Magnetic(k1), Multipole::Electric(k2)] {
        assert!(!multipole_selection_allows(even, multipole, 0, odd));
        assert!(multipole_selection_allows(even, multipole, 0, other_even));
    }
    let zero = (state(0, 0), Parity::Odd);
    assert!(!multipole_selection_allows(
        (zero.0, Parity::Even),
        Multipole::Electric(k1),
        0,
        zero
    ));
}

#[test]
fn recoupling_reproduces_two_spin_half_matrix_elements() {
    let singlet = term([1, 1], 0);
    let triplet = term([1, 1], 2);
    let vector = spin(2);
    let scalar = spin(0);
    // ⟨1,0|S₁z|0,0⟩ = 1/2. Its total 3j prefactor is 1/√3
    // and the spin-1/2 reduced element is √(3/2).
    let one = recouple_first_factor(triplet, vector, singlet, LIMITS).unwrap();
    assert_eq!(signed_square(&one), rational(1, 2));
    assert!(
        recouple_first_factor(triplet, vector, term([2, 2], 0), LIMITS)
            .unwrap()
            .is_zero()
    );
    // Coupling S₁ with the spectator identity gives the same operator,
    // but divides the coefficient by its spectator reduced element √2.
    let two = recouple_tensor_product(triplet, [vector, scalar], vector, singlet, LIMITS).unwrap();
    assert_eq!(signed_square(&two), rational(1, 4));
    // [S₁ ⊗ S₂]⁰ = −S₁·S₂/√3, with singlet expectation √3/4.
    let scalar_product =
        recouple_tensor_product(singlet, [vector; 2], scalar, singlet, LIMITS).unwrap();
    assert_eq!(signed_square(&scalar_product), rational(1, 12));
}

#[test]
fn weak_field_zeeman_uses_exact_lande_weights() {
    let orbital = rational(1, 1);
    let electron = rational(2, 1);
    assert_eq!(
        lande_g(term([2, 1], 1), [&orbital, &electron]),
        Some(rational(2, 3))
    );
    let g = lande_g(term([2, 1], 3), [&orbital, &electron]).unwrap();
    assert_eq!(g, rational(4, 3));
    assert_eq!(lande_g(term([2, 2], 0), [&orbital, &electron]), None);
    let mu = Expr::symbol("mu_B");
    let field = Expr::symbol("B");
    assert_eq!(
        zeeman_shift(state(3, -3), &g, &mu, &field),
        -2 * &mu * &field
    );
    assert!(zeeman_shift(state(0, 0), &g, &mu, &field).is_zero());
}

#[test]
fn static_stark_respects_parity_and_scalar_tensor_shifts() {
    let even = (state(0, 0), Parity::Even);
    let odd = (state(2, 0), Parity::Odd);
    let dipole = Expr::integer(3);
    let field = Expr::integer(2);
    let linear = linear_stark_element(odd, even, &dipole, &field, LIMITS).unwrap();
    assert_eq!(signed_square(&linear), rational(-12, 1));
    assert!(
        linear_stark_element((odd.0, Parity::Even), even, &dipole, &field, LIMITS)
            .unwrap()
            .is_zero()
    );
    assert!(
        linear_stark_element((state(2, 2), Parity::Odd), even, &dipole, &field, LIMITS)
            .unwrap()
            .is_zero()
    );
    let alpha = Expr::integer(5);
    let tensor = Expr::integer(1);
    assert_eq!(
        quadratic_stark_shift(state(2, 2), &alpha, &tensor, &field),
        Expr::integer(-12)
    );
    assert_eq!(
        quadratic_stark_shift(state(2, 0), &alpha, &tensor, &field),
        Expr::integer(-6)
    );
    assert_eq!(
        quadratic_stark_shift(state(1, 1), &alpha, &tensor, &field),
        Expr::integer(-10)
    );
}

fn spin(twice_j: i64) -> Spin {
    Spin::new(twice_j).unwrap()
}

fn state(twice_j: i64, twice_m: i64) -> MagneticState {
    MagneticState::new(spin(twice_j), twice_m).unwrap()
}

fn term(factors: [i64; 2], total: i64) -> CoupledMomentum {
    CoupledMomentum::new(factors.map(spin), spin(total)).unwrap()
}

// Comparing signed squares tests both magnitude and phase without demanding
// a specific symbolic factorization of products of exact square roots.
fn signed_square(expr: &Expr) -> BigRational {
    match expr.view() {
        ExprView::Rational(r) => r.signum() * r * r,
        ExprView::RationalPow { base, exponent } if *exponent == rational(1, 2) => {
            let base = base.as_rational().unwrap();
            assert!(*base >= BigRational::zero());
            base.clone()
        }
        ExprView::Mul(factors) => factors.iter().map(signed_square).product(),
        _ => panic!("expected a product of rational numbers and square roots, got {expr}"),
    }
}
