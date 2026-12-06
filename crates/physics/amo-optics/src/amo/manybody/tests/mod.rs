mod fixture;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_quantum::manybody::{
    bch::hausdorff,
    second_quant::{Index, OrbitalSpace, SqLimits, Vacuum},
};

use super::*;
use Orbital::{Occupied as O, Virtual as V};
use Reference::{RestrictedClosedShell as Rhf, SpinOrbital as So};
use TensorInput::*;
use fixture::{apply, concrete_h_t, dot, evaluate, exp_t, gap, spatial_integral};

#[test]
fn operator_normalizations_and_reference_are_explicit() {
    let operators = spin_orbital_operators().unwrap();
    for (expression, rank, weight) in [
        (operators.f_n, 2, ratio(1, 1)),
        (operators.v_n, 4, ratio(1, 4)),
        (operators.t1, 2, ratio(1, 1)),
        (operators.t2, 4, ratio(1, 4)),
    ] {
        let [(term, coefficient)] = expression.terms().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(*coefficient, weight);
        assert_eq!(term.operator_degree(), rank);
        assert_eq!(term.blocks()[0].reference(), Some(Vacuum::Fermi));
    }
    let restricted = closed_shell_operators();
    assert_eq!(restricted.v_n.pairs, [[0, 2], [1, 3]]);
    assert_eq!(restricted.v_n.coefficient, ratio(1, 2));
    assert_eq!(restricted.t2.tensor, SpatialDoubles);
}

#[test]
fn mp2_matches_spin_summed_direct_exchange_formula() {
    let limits = DerivationLimits::default();
    let spin = mp2_correlation_energy(So, limits).unwrap();
    let restricted = mp2_correlation_energy(Rhf, limits).unwrap();
    assert_eq!(spin.terms.len(), 1);
    assert_eq!(spin.terms[0].coefficient, ratio(1, 4));
    assert_eq!(restricted.terms.len(), 2);
    let mut expected = BigRational::zero();
    for i in 0..2 {
        for j in 0..2 {
            for a in 2..4 {
                for b in 2..4 {
                    let direct = spatial_integral([a, b, i, j]);
                    let exchange = spatial_integral([a, b, j, i]);
                    expected += &direct * (ratio(2, 1) * &direct - exchange) * gap([a, b, i, j]);
                }
            }
        }
    }
    assert_ne!(expected, BigRational::zero());
    assert_eq!(evaluate(&spin, &[], 2, So), expected);
    assert_eq!(evaluate(&restricted, &[], 2, Rhf), expected);
    assert_eq!(
        mp2_inverse_gap([&ratio(2, 1), &ratio(3, 1), &ratio(-1, 1), &ratio(-2, 1)]).unwrap(),
        ratio(-1, 8)
    );
    assert!(matches!(
        mp2_inverse_gap([&ratio(2, 1); 4]),
        Err(DerivationError::ZeroMp2Gap)
    ));
    let undefined = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        mp2_inverse_gap([&undefined; 4]),
        Err(DerivationError::InvalidOrbitalEnergy)
    ));
    assert!(matches!(
        mp2_correlation_energy(So, limits.with_tensor(TensorLimits::new(0, 0, 0))),
        Err(DerivationError::Tensor(_))
    ));
    assert!(matches!(
        mp2_correlation_energy(So, limits.with_wick(SqLimits::new(1, 1))),
        Err(DerivationError::Wick(_))
    ));
    let work_limits = contraction::ContractionLimits::default();
    let plans = contraction::plan_contractions(&spin, work_limits).unwrap();
    assert_eq!(plans.len(), 1);
    assert!(!plans[0].is_empty());
    let c = generate_c99_kernel(&spin, "mp2", work_limits).unwrap();
    let rust = generate_rust_kernel(&restricted, "rmp2", work_limits).unwrap();
    assert!(c.contains("symrs_mp2") && c.contains("inverse_gap"));
    assert!(rust.contains("symrs_rmp2") && rust.contains("inverse_gap"));
}

#[test]
fn ccsd_residuals_and_energy_agree_with_exact_determinant_algebra() {
    let limits = DerivationLimits::default();
    let spin = derive_ccsd(So, limits).unwrap();
    let restricted = derive_ccsd(Rhf, limits).unwrap();
    for equation in [
        &spin.energy,
        &spin.singles,
        &spin.doubles,
        &restricted.energy,
        &restricted.singles,
        &restricted.doubles,
    ] {
        assert_eq!(
            contraction::plan_contractions(equation, contraction::ContractionLimits::default())
                .unwrap()
                .len(),
            equation.terms.len()
        );
    }
    let (h, t) = concrete_h_t();
    let mut reference = vec![BigRational::zero(); 16];
    reference[0b0011] = BigRational::one();
    let transformed = exp_t(&t, &apply(&h, &exp_t(&t, &reference, 1)), -1);
    let singles_bra = apply(&[(ratio(1, 1), vec![(2, true), (0, false)])], &reference);
    let doubles_bra = apply(
        &[(
            ratio(1, 1),
            vec![(2, true), (3, true), (1, false), (0, false)],
        )],
        &reference,
    );
    let exact = [
        transformed[0b0011].clone(),
        dot(&singles_bra, &transformed),
        dot(&doubles_bra, &transformed),
    ];
    assert!(exact.iter().all(|coefficient| !coefficient.is_zero()));
    for ((spin_equation, spatial_equation), (value, (spin_indices, spatial_indices))) in [
        (&spin.energy, &restricted.energy),
        (&spin.singles, &restricted.singles),
        (&spin.doubles, &restricted.doubles),
    ]
    .into_iter()
    .zip(exact.into_iter().zip([
        (&[][..], &[][..]),
        (&[2, 0][..], &[1, 0][..]),
        (&[2, 3, 0, 1][..], &[1, 1, 0, 0][..]),
    ])) {
        assert_eq!(evaluate(spin_equation, spin_indices, 1, So), value);
        assert_eq!(evaluate(spatial_equation, spatial_indices, 1, Rhf), value);
    }
    for (a, b, i, j) in [(4, 7, 0, 3), (6, 5, 2, 1), (6, 7, 0, 1)] {
        assert_eq!(
            evaluate(&spin.doubles, &[a, b, i, j], 2, So),
            evaluate(&restricted.doubles, &[a / 2, b / 2, i / 2, j / 2], 2, Rhf)
        );
        assert_eq!(
            evaluate(&spin.doubles, &[b, a, i, j], 2, So),
            -evaluate(&spin.doubles, &[a, b, i, j], 2, So)
        );
    }
}

#[test]
fn eom_exterior_probes_get_bare_tensor_signs_and_trace_rhf_spin() {
    use OrbitalSpace::{Occupied, Virtual};
    let limits = DerivationLimits::default();
    let bare = spin_orbital_operators().unwrap();
    let h = bare.f_n.add(&bare.v_n).unwrap();
    let normal = hausdorff(&h, &bare.t1, 0, Vacuum::Fermi, limits.wick).unwrap();
    let spin = derive_eom_ccsd(So, limits).unwrap();
    let spatial = derive_eom_ccsd(Rhf, limits).unwrap();
    let cases = [
        (
            &[Occupied, Occupied][..],
            &[0, 2][..],
            Fock,
            &spin.oo,
            &spatial.oo,
        ),
        (
            &[Virtual, Virtual][..],
            &[4, 6][..],
            Fock,
            &spin.vv,
            &spatial.vv,
        ),
        (
            &[Occupied, Virtual][..],
            &[2, 4][..],
            Fock,
            &spin.ov,
            &spatial.ov,
        ),
        (
            &[Occupied, Virtual, Occupied, Virtual][..],
            &[0, 5, 2, 7][..],
            SpinInteraction,
            &spin.ovov,
            &spatial.ovov,
        ),
    ];
    for (spaces, indices, input, spin_equation, spatial_equation) in cases {
        let external = spaces
            .iter()
            .copied()
            .zip(["m", "n", "e", "f"])
            .map(|(space, name)| Index::free(space, name))
            .collect::<Vec<_>>();
        let projected = derivation::project_block(&normal, &external, limits.wick).unwrap();
        let bare = canonical::lower(&projected, &external, None, limits.tensor).unwrap();
        assert_eq!(bare.terms.len(), 1);
        assert_eq!(bare.terms[0].coefficient, BigRational::one());
        assert_eq!(bare.terms[0].factors[0].tensor, input);
        let spatial_indices = indices.iter().map(|i| i / 2).collect::<Vec<_>>();
        assert_eq!(
            evaluate(spin_equation, indices, 2, So),
            evaluate(spatial_equation, &spatial_indices, 2, Rhf)
        );
    }
    assert_eq!(
        evaluate(&spin.ovov, &[0, 4, 2, 6], 2, So),
        evaluate(
            spatial.ovov_parallel.as_ref().unwrap(),
            &[0, 2, 1, 3],
            2,
            Rhf
        )
    );
    check_eom_against_concrete_similarity(&spin);
}

#[test]
fn intermediates_have_expected_effective_symmetries() {
    let intermediates = ccsd_intermediates();
    let tau = evaluate(&intermediates.tau, &[4, 7, 0, 3], 2, So);
    assert!(!tau.is_zero());
    assert_eq!(
        evaluate(&intermediates.tau, &[7, 4, 0, 3], 2, So),
        -tau.clone()
    );
    assert_eq!(evaluate(&intermediates.tau, &[4, 7, 3, 0], 2, So), -tau);
    let w = evaluate(&intermediates.w_mnij, &[0, 3, 0, 3], 2, So);
    assert!(!w.is_zero());
    assert_eq!(
        evaluate(&intermediates.w_mnij, &[3, 0, 0, 3], 2, So),
        -w.clone()
    );
    assert_eq!(evaluate(&intermediates.w_mnij, &[0, 3, 3, 0], 2, So), -w);
    for (orbital, intermediate) in [(V, intermediates.f_ae), (O, intermediates.f_mi)] {
        assert_eq!(intermediate.output_spaces, [orbital; 2]);
        assert_eq!(intermediate.terms.len(), 6);
    }
}

fn check_eom_against_concrete_similarity(blocks: &EomCcsdBlocks) {
    let (h, t) = concrete_h_t();
    let mut reference = vec![BigRational::zero(); 16];
    reference[0b0011] = BigRational::one();
    let excitation = |word| apply(&[(BigRational::one(), word)], &reference);
    let matrix_element =
        |bra: &[BigRational], ket| dot(bra, &exp_t(&t, &apply(&h, &exp_t(&t, ket, 1)), -1));
    let energy = matrix_element(&reference, &reference);
    let hole = excitation(vec![(0, false)]);
    let particle = excitation(vec![(2, true)]);
    let single = excitation(vec![(2, true), (0, false)]);
    let oo = &energy - matrix_element(&hole, &hole);
    let vv = matrix_element(&particle, &particle) - &energy;
    let ov = matrix_element(&reference, &single);
    let ovov = &energy - &oo + &vv - matrix_element(&single, &single);
    for (equation, output, exact) in [
        (&blocks.oo, &[0, 0][..], oo),
        (&blocks.vv, &[2, 2][..], vv),
        (&blocks.ov, &[0, 2][..], ov),
        (&blocks.ovov, &[0, 2, 0, 2][..], ovov),
    ] {
        assert_eq!(evaluate(equation, output, 1, So), exact);
    }
}
