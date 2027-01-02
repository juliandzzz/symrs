use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::{PredicateDecision, SymbolicExprMatrix, exact_equal};
use symrs_core::{Expr, Symbol};

use super::VibrationalError;
use super::domain::{pi, sqrt};
use super::geometry::{Cartesian, InternalCoordinate as Coord, ZMatrix, ZReference, ZRow};
use super::kinetics::{
    EckartBarrier, StateCountLimits, beyer_swinehart, eyring_tst, rrkm_on_grid, rrkm_rate,
    wigner_correction,
};
use super::vpt2::{ForceConstant, ResonanceTreatment, Vpt2, Vpt2Limits};
use super::wilson::{gf_mode_eigenvalue, gf_secular_polynomial, gf_spectrum, wilson_b, wilson_g};

#[test]
fn z_matrix_round_trips_signed_and_non_right_charts() {
    let references = [
        ZReference::Origin,
        ZReference::Bond(0),
        ZReference::Angle([1, 0]),
        ZReference::Torsion([1, 0, 2]),
    ];
    for last in [[2, 0, 3], [2, 0, -3], [1, 2, 2]] {
        let cartesian = [[0, 0, 0], [2, 0, 0], [2, 1, 0], last].map(point);
        let z = ZMatrix::from_cartesian(&cartesian, &references).unwrap();
        if last[1] == 0 {
            let ZRow::Torsion { torsion, .. } = &z.rows()[3] else {
                panic!("expected a torsion row")
            };
            assert_exact(
                torsion,
                &(Expr::rational(last[2].signum(), 2).unwrap() * pi()),
            );
        }
        let reconstructed = z.to_cartesian().unwrap();
        for (calculated, expected) in reconstructed
            .iter()
            .flatten()
            .zip(cartesian.iter().flatten())
        {
            assert_exact(calculated, expected);
        }
    }
}

#[test]
fn geometry_retains_symbolic_premises_and_rejects_degenerate_charts() {
    let mut cartesian = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]].map(point);
    let angle = Coord::Angle([0, 1, 2]).evaluate(&cartesian).unwrap();
    assert_exact(&angle, &pi());
    assert!(wilson_b(&[Coord::Angle([0, 1, 2])], &cartesian).is_err());
    assert!(Coord::Torsion([0, 1, 2, 3]).evaluate(&cartesian).is_err());
    assert!(Coord::Bond([0, 0]).evaluate(&cartesian).is_err());
    cartesian[1][0] = Expr::symbol("r");
    let bond = Coord::Bond([0, 1]).evaluate(&cartesian).unwrap();
    assert!(!bond.domain_conditions().is_empty());
    let invalid = ZMatrix::new(vec![
        ZRow::Origin,
        ZRow::Bond {
            atom: 0,
            length: Expr::integer(1),
        },
        ZRow::Angle {
            atoms: [1, 0],
            length: Expr::integer(1),
            angle: pi(),
        },
    ]);
    assert!(invalid.is_err());
}

#[test]
fn torsion_wilson_row_respects_orientation_and_branch_cut() {
    let mut sites = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]].map(point);
    let torsion = Coord::Torsion([0, 1, 2, 3]);
    let b = wilson_b(std::slice::from_ref(&torsion), &sites).unwrap();
    assert_exact(&b.entry(0, 2).unwrap(), &Expr::integer(-1));
    assert_exact(&b.entry(0, 10).unwrap(), &Expr::integer(-1));
    for axis in 0..3 {
        let translated = Expr::add((0..4).map(|atom| b.entry(0, 3 * atom + axis).unwrap()));
        assert_exact(&translated, &Expr::integer(0));
    }
    sites[3] = point([1, -1, 0]);
    assert_exact(&torsion.evaluate(&sites).unwrap(), &pi());
    assert!(wilson_b(&[torsion], &sites).is_err());
}

#[test]
fn diatomic_wilson_gf_is_reduced_mass_and_assigns_stretch() {
    let sites = [[0, 0, 0], [1, 0, 0]].map(point);
    let b = wilson_b(&[Coord::Bond([0, 1])], &sites).unwrap();
    assert_exact(&b.entry(0, 0).unwrap(), &Expr::integer(-1));
    assert_exact(&b.entry(0, 3).unwrap(), &Expr::integer(1));
    let g = wilson_g(&b, &[2, 3].map(Expr::integer)).unwrap();
    let f = diagonal(&[6]);
    assert_exact(&g.entry(0, 0).unwrap(), &Expr::rational(5, 6).unwrap());
    assert_spectrum(&f, &g, &[(5, 1, 1)]);
    assert_assignment(&f, &g, &[1], 5, 1);
    assert!(gf_spectrum(&diagonal(&[0]), &g, &Symbol::new("lambda")).is_err());
}

#[test]
fn gf_isolates_irrational_modes_and_rejects_unspecialized_coefficients() {
    let f = SymbolicExprMatrix::from_rows(
        [[2, 1], [1, 1]]
            .map(|row| row.map(Expr::integer).to_vec())
            .to_vec(),
    )
    .unwrap();
    let lambda = Symbol::new("lambda");
    let modes = gf_spectrum(&f, &diagonal(&[1, 1]), &lambda).unwrap();
    let radical = sqrt(Expr::integer(5)).unwrap();
    for (mode, expected) in modes.iter().zip([3 - &radical, 3 + &radical]) {
        let value = symrs::math::evaluate_real_algebraic_expression(
            &expected.div(&Expr::integer(2)).unwrap(),
        )
        .unwrap();
        assert!(mode.value.equals(&value).unwrap());
        assert_eq!(mode.multiplicity, 1);
    }
    let symbolic = SymbolicExprMatrix::from_rows(vec![vec![Expr::symbol("k")]]).unwrap();
    let g = diagonal(&[1]);
    let secular = gf_secular_polynomial(&symbolic, &g, &lambda).unwrap();
    assert!(!secular.domain_conditions().is_empty());
    assert!(gf_spectrum(&symbolic, &g, &lambda).is_err());
}

#[test]
fn bent_water_stretch_and_bend_sector_assignments() {
    // An idealized right-angle H2O with isotope masses and a synthetic force field.
    let sites = [[0, 0, 0], [1, 0, 0], [0, 1, 0]].map(point);
    let coordinates = [
        Coord::Bond([0, 1]),
        Coord::Bond([0, 2]),
        Coord::Angle([1, 0, 2]),
    ];
    let b = wilson_b(&coordinates, &sites).unwrap();
    let g = wilson_g(&b, &[16, 1, 1].map(Expr::integer)).unwrap();
    assert_exact(&g.entry(0, 2).unwrap(), &Expr::rational(-1, 16).unwrap());
    let f = diagonal(&[8, 8, 4]);
    assert_spectrum(&f, &g, &[(8, 1, 1), (17, 2, 1), (9, 1, 1)]);
    assert_assignment(&f, &g, &[1, -1, 0], 17, 2); // antisymmetric stretch
    assert_assignment(&f, &g, &[1, 1, 2], 8, 1); // symmetric stretch / bend mixtures
    assert_assignment(&f, &g, &[1, 1, -2], 9, 1);
    assert!(gf_mode_eigenvalue(&f, &g, &[1, 1, 0].map(Expr::integer)).is_err());
    let x = Symbol::new("lambda");
    let variable = Expr::symbol(x.name());
    let expected = (&variable - 8) * (&variable - Expr::rational(17, 2).unwrap()) * (&variable - 9);
    assert_exact(&gf_secular_polynomial(&f, &g, &x).unwrap(), &expected);
}

#[test]
fn linear_co2_has_two_exactly_degenerate_transverse_modes() {
    let sites = [[-1, 0, 0], [0, 0, 0], [1, 0, 0]].map(point);
    let coordinates = [
        Coord::Bond([0, 1]),
        Coord::Bond([1, 2]),
        Coord::LinearBend {
            atoms: [0, 1, 2],
            direction: point([0, 1, 0]),
        },
        Coord::LinearBend {
            atoms: [0, 1, 2],
            direction: point([0, 0, 1]),
        },
    ];
    let b = wilson_b(&coordinates, &sites).unwrap();
    let g = wilson_g(&b, &[16, 12, 16].map(Expr::integer)).unwrap();
    let f = diagonal(&[1, 1, 1, 1]);
    assert_spectrum(&f, &g, &[(1, 16, 1), (11, 48, 1), (11, 24, 2)]);
    assert_assignment(&f, &g, &[1, 1, 0, 0], 1, 16);
    assert_assignment(&f, &g, &[1, -1, 0, 0], 11, 48);
    assert_assignment(&f, &g, &[0, 0, 1, 0], 11, 24);
    assert_assignment(&f, &g, &[0, 0, 0, 1], 11, 24);
}

#[test]
fn large_mode_sets_and_explicit_ladder_budgets_are_independent() {
    let frequencies = vec![rat(1, 1); 17];
    let model = Vpt2::new(frequencies.clone(), &[], Vpt2Limits::default()).unwrap();
    assert!(
        model
            .energy(&[0; 17], &ResonanceTreatment::RejectExact)
            .is_ok()
    );
    let limited = Vpt2::new(
        frequencies,
        &[],
        Vpt2Limits::unbounded()
            .with_max_modes(17)
            .with_max_ladder_steps(0),
    )
    .unwrap();
    assert!(matches!(
        limited.energy(&[0; 17], &ResonanceTreatment::RejectExact),
        Err(VibrationalError::Limit("VPT2 ladder operations"))
    ));
}

#[test]
fn vpt2_agrees_with_oscillator_closed_forms_and_cubic_interference() {
    let cubic = Vpt2::new(
        vec![rat(2, 1)],
        &[force(&[0, 0, 0], 6)],
        Vpt2Limits::default(),
    )
    .unwrap();
    let energy = cubic
        .energy(&[0], &ResonanceTreatment::RejectExact)
        .unwrap();
    assert_exact(
        &energy.cubic_second_order,
        &Expr::rational(-11, 128).unwrap(),
    );
    let chi = cubic.constants(&ResonanceTreatment::RejectExact).unwrap();
    assert_exact(&chi.chi[&(0, 0)], &Expr::rational(-15, 64).unwrap());
    let quartic = Vpt2::new(
        vec![rat(2, 1), rat(3, 1)],
        &[force(&[0, 0, 0, 0], 24), force(&[1, 0, 1, 0], 4)],
        Vpt2Limits::default(),
    )
    .unwrap();
    let chi = quartic.constants(&ResonanceTreatment::RejectExact).unwrap();
    assert_exact(&chi.chi[&(0, 0)], &Expr::rational(3, 8).unwrap());
    assert_exact(&chi.chi[&(0, 1)], &Expr::rational(1, 6).unwrap());
    assert_exact(&chi.chi[&(1, 1)], &Expr::integer(0));
    let coupled = Vpt2::new(
        vec![rat(2, 1), rat(3, 1)],
        &[force(&[0, 0, 0], 6), force(&[0, 1, 1], 2)],
        Vpt2Limits::default(),
    )
    .unwrap();
    let correction = coupled
        .energy(&[0, 0], &ResonanceTreatment::RejectExact)
        .unwrap();
    assert_exact(
        &correction.cubic_second_order,
        &Expr::rational(-47, 384).unwrap(),
    );
}

#[test]
fn vpt2_fermi_pair_is_detected_and_removed_without_dropping_coupling() {
    let term = force(&[0, 1, 1], 2);
    let resonant = Vpt2::new(
        vec![rat(4, 1), rat(2, 1)],
        std::slice::from_ref(&term),
        Vpt2Limits::default(),
    )
    .unwrap();
    assert!(matches!(
        resonant.energy(&[1, 0], &ResonanceTreatment::RejectExact),
        Err(VibrationalError::ExactResonance(..))
    ));
    let corrected = resonant
        .constants(&ResonanceTreatment::Deperturb {
            max_detuning: BigRational::zero(),
        })
        .unwrap();
    let pair = corrected
        .resonances
        .iter()
        .find(|r| r.states == [vec![0, 2], vec![1, 0]])
        .unwrap();
    assert_eq!(pair.absolute_detuning, rat(0, 1));
    assert_exact(&pair.coupling_squared, &Expr::rational(1, 64).unwrap());
    let model = Vpt2::new(vec![rat(41, 10), rat(2, 1)], &[term], Vpt2Limits::default()).unwrap();
    let uncorrected = model
        .energy(&[1, 0], &ResonanceTreatment::RejectExact)
        .unwrap();
    let small = model
        .energy(
            &[1, 0],
            &ResonanceTreatment::Deperturb {
                max_detuning: rat(1, 20),
            },
        )
        .unwrap();
    assert!(small.resonances.is_empty());
    let corrected = model
        .energy(
            &[1, 0],
            &ResonanceTreatment::Deperturb {
                max_detuning: rat(1, 10),
            },
        )
        .unwrap();
    assert_eq!(corrected.resonances.len(), 1);
    assert_exact(
        &(uncorrected.cubic_second_order - corrected.cubic_second_order),
        &(&corrected.resonances[0].coupling_squared * 10),
    );
}

#[test]
fn kinetics_and_grid_conventions_are_exact() {
    let [one, two, three, four] = [1, 2, 3, 4].map(Expr::integer);
    let eyring = eyring_tst(&two, &four, &three, &one).unwrap();
    assert_exact(
        &eyring,
        &(Expr::rational(1, 2).unwrap() * Expr::apply("exp", [Expr::rational(-3, 2).unwrap()])),
    );
    assert_exact(
        &wigner_correction(&two, &one).unwrap(),
        &Expr::rational(7, 6).unwrap(),
    );
    assert!(eyring_tst(&Expr::integer(0), &four, &three, &one).is_err());
    assert!(rrkm_rate(&one, &Expr::integer(0), &one).is_err());
    let limits = StateCountLimits::default();
    let counts = beyer_swinehart(&[1, 2, 2], 6, limits).unwrap();
    assert_eq!(
        counts.counts(),
        &[1u32, 1, 3, 3, 6, 6, 10].map(BigUint::from)
    );
    let ts = beyer_swinehart(&[1], 6, limits).unwrap();
    assert_exact(
        &rrkm_on_grid(&counts, &ts, 4, 2, &three, &two).unwrap(),
        &Expr::rational(3, 4).unwrap(),
    );
    assert!(
        rrkm_on_grid(&counts, &ts, 4, 5, &one, &two)
            .unwrap()
            .is_zero()
    );
    assert!(beyer_swinehart(&[0], 4, limits).is_err());
    assert!(beyer_swinehart(&[1, 2], 6, limits.with_max_updates(5)).is_err());
}

#[test]
fn eckart_validates_channels_and_both_exact_barrier_branches() {
    let barrier = EckartBarrier::new(rat(3, 1), rat(1, 1), rat(1, 1)).unwrap();
    assert!(barrier.transmission(&rat(1, 1)).unwrap().is_zero());
    assert!(barrier.transmission(&rat(2, 1)).unwrap().is_zero());
    assert!(barrier.transmission(&rat(-1, 1)).is_err());
    assert!(!barrier.transmission(&rat(3, 1)).unwrap().is_zero());
    let weak = EckartBarrier::new(rat(1, 1), rat(1, 1), rat(32, 1)).unwrap();
    let probability = weak.transmission(&rat(1, 1)).unwrap();
    let argument = 2 * pi() * sqrt(Expr::rational(1, 8).unwrap()).unwrap();
    let shape = Expr::apply("cos", [argument]);
    assert!(
        probability
            .without_conditions()
            .subexprs()
            .any(|expr| expr == &shape)
    );
    let thermal = barrier
        .thermal_integral(&Expr::symbol("kT"), Symbol::new("E_incident"))
        .unwrap();
    assert_eq!(thermal.lower_bound, rat(2, 1));
    assert!(thermal.integrand.contains_symbol(&thermal.energy));
    assert!(!thermal.integrand.domain_conditions().is_empty());
}

fn point(values: [i64; 3]) -> Cartesian {
    values.map(Expr::integer)
}

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn force(modes: &[usize], value: i64) -> ForceConstant {
    ForceConstant {
        modes: modes.to_vec(),
        derivative: Expr::integer(value),
    }
}

fn diagonal(values: &[i64]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(
        values.len(),
        values.len(),
        values
            .iter()
            .enumerate()
            .map(|(i, value)| (i, i, Expr::integer(*value))),
    )
    .unwrap()
}

fn assert_exact(calculated: &Expr, expected: &Expr) {
    assert!(
        exact_equal(&calculated.without_conditions(), expected) == PredicateDecision::True
            || super::domain::sign(&(&calculated.without_conditions() - expected))
                == Some(std::cmp::Ordering::Equal),
        "calculated {calculated}, expected {expected}"
    );
}

fn assert_spectrum(f: &SymbolicExprMatrix, g: &SymbolicExprMatrix, modes: &[(i64, i64, u32)]) {
    let lambda = Symbol::new("lambda");
    let polynomial = gf_secular_polynomial(f, g, &lambda).unwrap();
    let actual = gf_spectrum(f, g, &lambda)
        .unwrap_or_else(|e| panic!("{e:?}; secular {polynomial}; G: {g:?}"));
    assert_eq!(actual.len(), modes.len());
    for (mode, &(n, d, multiplicity)) in actual.iter().zip(modes) {
        assert_eq!(
            mode.value
                .compare_rational_with_limits(&rat(n, d), Default::default())
                .unwrap(),
            std::cmp::Ordering::Equal
        );
        assert_eq!(mode.multiplicity, multiplicity);
    }
}

fn assert_assignment(
    f: &SymbolicExprMatrix,
    g: &SymbolicExprMatrix,
    direction: &[i64],
    n: i64,
    d: i64,
) {
    let direction: Vec<_> = direction.iter().copied().map(Expr::integer).collect();
    assert_exact(
        &gf_mode_eigenvalue(f, g, &direction).unwrap(),
        &Expr::rational(n, d).unwrap(),
    );
}
