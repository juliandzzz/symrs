use std::num::NonZeroU32;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{AlgebraicNumber, AlgebraicNumberField};

use super::*;

#[test]
fn infinite_pair_distinguishes_bound_mode_threshold_and_scattering() {
    let bound = two_magnon_bound_state(&q(0), &q(1)).unwrap().unwrap();
    assert_eq!(bound.decay_ratio_squared(), &(q(1) / q(2)));
    assert_eq!(bound.energy(), &q(-1));

    let compact = two_magnon_bound_state(&q(-1), &q(-2)).unwrap().unwrap();
    assert!(compact.decay_ratio_squared().is_zero());
    assert_eq!(compact.energy(), &q(4));

    assert!(two_magnon_bound_state(&q(1), &q(1)).unwrap().is_none());
    assert!(
        two_magnon_bound_state(&q(1), &(q(1) / q(2)))
            .unwrap()
            .is_none()
    );
    assert!(two_magnon_bound_state(&q(-1), &q(0)).unwrap().is_none());
    assert!(matches!(
        two_magnon_bound_state(&q(2), &q(1)),
        Err(BetheError::InvalidMomentumCosine)
    ));
}

#[test]
fn interacting_half_filled_gap_spectra_match_independent_spin_diagonalization() {
    for delta in [
        q(0),
        q(1),
        BigRational::new(3.into(), 2.into()),
        BigRational::new((-2).into(), 3.into()),
    ] {
        let blocks = six_site_gap_matching(&delta).unwrap();
        assert_eq!(
            blocks
                .iter()
                .map(|b| b.gap_basis().len())
                .collect::<Vec<_>>(),
            [4, 3, 3, 4, 3, 3]
        );
        assert_eq!(blocks[1].energy_polynomial(), blocks[5].energy_polynomial());
        assert_eq!(blocks[2].energy_polynomial(), blocks[4].energy_polynomial());
        let combined = blocks.iter().fold(vec![q(1)], |poly, block| {
            poly_product(&poly, block.energy_polynomial())
        });
        assert_eq!(combined, exact_diagonalization(6, 3, &delta).unwrap());
    }
}

#[test]
fn gap_matching_intertwines_the_spin_hamiltonian_at_each_momentum() {
    let delta = BigRational::new(3.into(), 2.into());
    for block in six_site_gap_matching(&delta).unwrap() {
        let matrix = block.matching_matrix();
        let field = matrix[0][0].field();
        let mode = block.momentum().mode();
        let mut powers = vec![field.one()];
        for i in 0..5 {
            powers.push(powers[i].multiply(&field.generator()).unwrap());
        }
        let amplitudes: Vec<_> = (0..matrix.len())
            .map(|i| scalar(field, 3 * i as i32 + 1))
            .collect();
        let psi = |state: u32| {
            let sites: Vec<_> = (0..6).filter(|j| state & (1 << j) != 0).collect();
            for j in 0..3 {
                let x = sites[j];
                let y = sites[(j + 1) % 3];
                let z = sites[(j + 2) % 3];
                let triple = [(y + 6 - x) % 6, (z + 6 - y) % 6, (x + 6 - z) % 6];
                if let Some(column) = block.gap_basis().iter().position(|&basis| basis == triple) {
                    return powers[(mode * x) % 6]
                        .multiply(&amplitudes[column])
                        .unwrap();
                }
            }
            field.zero()
        };
        for (row, &[a, b, _]) in block.gap_basis().iter().enumerate() {
            let state = 1_u32 | (1 << a) | (1 << (a + b));
            let mut action = field.zero();
            for j in 0..6 {
                let bond = (1 << j) | (1 << ((j + 1) % 6));
                if (state & bond).count_ones() == 1 {
                    let loss = psi(state)
                        .multiply(&field.from_rational(delta.clone()))
                        .unwrap();
                    action = action
                        .add(&psi(state ^ bond))
                        .unwrap()
                        .subtract(&loss)
                        .unwrap();
                }
            }
            let matched = matrix[row]
                .iter()
                .zip(&amplitudes)
                .fold(field.zero(), |sum, (entry, v)| {
                    sum.add(&entry.multiply(v).unwrap()).unwrap()
                });
            assert_eq!(matched, action, "mode {mode}, gap row {row}");
        }
    }
}

#[test]
fn scattering_orientation_poles_and_periodic_equations() {
    let d = Expr::integer(1);
    let (a, b) = (Expr::integer(3), Expr::integer(2));
    let forward = two_body_scattering(&d, &a, &b).value().unwrap();
    let backward = two_body_scattering(&d, &b, &a).value().unwrap();
    assert_eq!(forward, Expr::integer(-3));
    assert_eq!(Expr::mul([forward, backward]), Expr::integer(1));
    let pole = two_body_scattering(&d, &b, &Expr::rational(3, 2).unwrap());
    assert_eq!(pole.numerator(), &Expr::integer(-1));
    assert!(pole.value().is_err());

    let roots = [Expr::integer(1), Expr::integer(-1)];
    let regular = periodic_equations(6, &d, &roots).unwrap();
    assert_eq!(regular.residuals(), &[Expr::integer(0), Expr::integer(0)]);
    assert!(
        regular
            .nonzero_factors()
            .iter()
            .all(|f| f.as_rational().is_some_and(|q| !q.is_zero()))
    );
    assert_eq!(regular_energy(&d, &roots).unwrap(), Expr::integer(-4));
    let singular = periodic_equations(6, &Expr::integer(0), &roots).unwrap();
    assert_eq!(singular.residuals(), regular.residuals());
    assert!(singular.nonzero_factors().contains(&Expr::integer(0)));
    assert!(
        periodic_equations(4, &d, &[])
            .unwrap()
            .residuals()
            .is_empty()
    );
    assert!(matches!(
        periodic_equations(1, &d, &roots),
        Err(BetheError::TooFewSites(1))
    ));
}

#[test]
fn string_collective_values_and_fusion_match_constituent_products() {
    let n = NonZeroU32::new(3).unwrap();
    let m = NonZeroU32::new(2).unwrap();
    let u = Expr::integer(13);
    let v = Expr::integer(3);
    let q = Expr::integer(2);
    let xxx_left = xxx_string(&u, n);
    let xxx_right = xxx_string(&v, m);
    let xxz_left = xxz_string(&u, &q, n).unwrap();
    let xxz_right = xxz_string(&v, &q, m).unwrap();
    let xxx_z = |x: &Expr| xxx_rapidity_momentum(x).value().unwrap();
    let xxz_z = |t: &Expr| xxz_rapidity_momentum(t, &q).unwrap().value().unwrap();
    let zero = Expr::integer(0);
    assert!(xxz_rapidity_momentum(&u, &zero).is_err());
    assert!(xxz_string(&u, &zero, n).is_err());
    assert!(xxz_string_scattering(&u, &v, &zero, n, m).is_err());
    let symbolic = Expr::symbol("q");
    let mapped = xxz_rapidity_momentum(&u, &symbolic).unwrap();
    assert!(
        mapped
            .numerator()
            .domain_conditions()
            .contains(&symrs_core::DomainCondition::NonZero(symbolic))
    );
    let cases = [
        (
            &xxx_left,
            &xxx_right,
            Expr::integer(1),
            xxx_left.rapidities().iter().map(xxx_z).collect::<Vec<_>>(),
            xxx_right.rapidities().iter().map(xxx_z).collect::<Vec<_>>(),
            xxx_string_scattering(&Expr::integer(10), n, m),
        ),
        (
            &xxz_left,
            &xxz_right,
            Expr::rational(5, 4).unwrap(),
            xxz_left.rapidities().iter().map(xxz_z).collect::<Vec<_>>(),
            xxz_right.rapidities().iter().map(xxz_z).collect::<Vec<_>>(),
            xxz_string_scattering(&u, &v, &q, n, m).unwrap(),
        ),
    ];
    for (left, right, delta, z, w, fused) in cases {
        assert_eq!(
            left.energy().value().unwrap(),
            regular_energy(&delta, &z).unwrap()
        );
        assert_eq!(
            right.energy().value().unwrap(),
            regular_energy(&delta, &w).unwrap()
        );
        assert_eq!(left.momentum().value().unwrap(), Expr::mul(z.clone()));
        assert_eq!(right.momentum().value().unwrap(), Expr::mul(w.clone()));
        let mut factors = Vec::new();
        for a in &z {
            for b in &w {
                factors.push(two_body_scattering(&delta, a, b).value().unwrap());
            }
        }
        assert_eq!(fused.value().unwrap(), Expr::mul(factors));
    }
    let physical = xxx_string(&Expr::integer(0), m);
    assert_eq!(
        physical.rapidities(),
        &[Expr::integer(1), Expr::integer(-1)]
    );
    assert_eq!(physical.energy().value().unwrap(), Expr::integer(-2));
    assert_eq!(physical.momentum().value().unwrap(), Expr::integer(-1));
    assert!(
        xxx_rapidity_momentum(&physical.rapidities()[0])
            .value()
            .is_err()
    );
}

#[test]
fn every_supported_family_matches_independent_full_spin_spectrum() {
    let anisotropies = [
        q(0),
        q(1),
        q(-1),
        BigRational::new(3.into(), 2.into()),
        BigRational::new((-2).into(), 3.into()),
    ];
    for sites in [4, 6] {
        for magnons in 0..=sites {
            for delta in &anisotropies {
                let diagonalized = exact_diagonalization(sites, magnons, delta).unwrap();
                if sites == 6 && magnons == 3 && !delta.is_one() && !delta.is_zero() {
                    assert!(matches!(
                        small_chain_solutions(sites, magnons, delta),
                        Err(BetheError::UnsupportedHalfFilledXxz)
                    ));
                    assert_eq!(diagonalized.len(), 21);
                    continue;
                }
                let families = small_chain_solutions(sites, magnons, delta).unwrap();
                let bethe = families.iter().fold(vec![q(1)], |poly, family| {
                    poly_product(&poly, family.energy_polynomial())
                });
                assert_eq!(bethe, diagonalized, "L={sites}, M={magnons}, Δ={delta}");
                assert!(
                    families
                        .iter()
                        .all(|f| f.is_spin_flipped() == (magnons > sites / 2))
                );
            }
        }
    }
    assert_eq!(
        exact_diagonalization(4, 2, &q(1)).unwrap(),
        [0, 192, 368, 272, 96, 16, 1].map(q)
    );
}

#[test]
fn compact_pair_survives_at_zero_anisotropy_with_correct_multiplicity() {
    for sites in [4, 6] {
        let families = small_chain_solutions(sites, 2, &q(0)).unwrap();
        let compact: Vec<_> = families
            .iter()
            .filter(|f| f.momentum().mode() == sites / 2)
            .collect();
        assert_eq!(compact.len(), 2);
        for (i, f) in compact.into_iter().enumerate() {
            assert_eq!(f.energy_polynomial(), &[q(0), q(1)]);
            assert_eq!(f.wave(), &BetheWave::CompactPair { separation: i + 1 });
        }
    }
}

#[test]
fn regular_baxter_cubics_have_correct_energy_phase_and_nonzero_wave() {
    let families = small_chain_solutions(6, 3, &q(1)).unwrap();
    assert_eq!(
        families
            .iter()
            .filter(|f| f.lowering() != 0)
            .map(|f| f.energy_polynomial().len() - 1)
            .sum::<usize>(),
        15
    );
    let mut modes = Vec::new();
    for family in &families {
        let BetheWave::BaxterCubic {
            linear: b,
            constant: c,
        } = family.wave()
        else {
            continue;
        };
        let mode = family.momentum().mode();
        modes.push(mode);
        let f = b.field();
        let d = b
            .multiply(&scalar(f, 3))
            .unwrap()
            .subtract(&scalar(f, 3))
            .unwrap();
        let e = c.multiply(&scalar(f, 2)).unwrap();
        let g = b
            .multiply(b)
            .unwrap()
            .add(&b.multiply(&f.from_rational(q(1) / q(3))).unwrap())
            .unwrap()
            .subtract(&f.one())
            .unwrap();
        let left = [c.clone(), b.clone(), f.zero(), f.one()];
        let right = [g, e, d, f.zero(), f.one()];
        let a = alg_product(&shifted(&left, -1), &shifted(&right, 1));
        let b_shifted = alg_product(&shifted(&left, 1), &shifted(&right, -1));
        for (j, (plus, minus)) in a.iter().zip(b_shifted).enumerate() {
            assert_eq!(
                plus.subtract(&minus).unwrap(),
                scalar(f, if j == 6 { 2 } else { 0 })
            );
        }
        let slope = b.add(&scalar(f, 3)).unwrap();
        let q_minus = c.subtract(&b.add(&f.one()).unwrap()).unwrap();
        let q_plus = c.add(&b.add(&f.one()).unwrap()).unwrap();
        let z = q_minus.multiply(&q_plus.inverse().unwrap()).unwrap();
        assert_eq!(
            z,
            if mode == 3 {
                scalar(f, -1)
            } else {
                f.generator()
            }
        );
        let energy = q_minus
            .inverse()
            .unwrap()
            .subtract(&q_plus.inverse().unwrap())
            .unwrap()
            .multiply(&slope)
            .unwrap()
            .multiply(&scalar(f, 2))
            .unwrap();
        assert_eq!(
            energy,
            if mode == 3 {
                f.generator()
            } else {
                scalar(f, -4)
            }
        );
        assert!(evaluate(family.energy_polynomial(), &energy).is_zero());
        let discriminant = b
            .multiply(b)
            .unwrap()
            .multiply(b)
            .unwrap()
            .multiply(&scalar(f, -4))
            .unwrap()
            .add(&c.multiply(c).unwrap().multiply(&scalar(f, -27)).unwrap())
            .unwrap();
        assert!(!discriminant.is_zero());
        assert!(!alternating_amplitude(b, c).is_zero());
        for descendant in families
            .iter()
            .filter(|s| s.momentum().mode() == mode && s.lowering() != 0)
        {
            assert!(!evaluate(descendant.energy_polynomial(), &energy).is_zero());
        }
    }
    assert_eq!(modes, vec![1, 3, 5]);
}

#[test]
fn singular_triple_is_a_nonzero_highest_weight_eigenvector() {
    let amplitude = |state: u32| -> i32 {
        (0..6)
            .map(|j| {
                let bond = (1 << j) | (1 << ((j + 1) % 6));
                if state & bond != bond {
                    return 0;
                }
                let t = (state ^ bond).trailing_zeros();
                if (j + t).is_multiple_of(2) { 1 } else { -1 }
            })
            .sum()
    };
    assert_ne!(amplitude(0b001011), 0);
    for state in 0_u32..64 {
        if state.count_ones() == 3 {
            let hpsi: i32 = (0..6)
                .map(|j| {
                    let bond = (1 << j) | (1 << ((j + 1) % 6));
                    if (state & bond).count_ones() == 1 {
                        amplitude(state ^ bond) - amplitude(state)
                    } else {
                        0
                    }
                })
                .sum();
            assert_eq!(hpsi, -6 * amplitude(state));
        } else if state.count_ones() == 2 {
            let raised: i32 = (0..6)
                .filter(|j| state & (1 << j) == 0)
                .map(|j| amplitude(state | (1 << j)))
                .sum();
            assert_eq!(raised, 0);
        }
    }
}

fn q(n: i32) -> BigRational {
    BigRational::from_integer(n.into())
}

fn poly_product(a: &[BigRational], b: &[BigRational]) -> Vec<BigRational> {
    let mut product = vec![q(0); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            product[i + j] += x * y;
        }
    }
    product
}

fn scalar(field: &AlgebraicNumberField, n: i32) -> AlgebraicNumber {
    field.from_rational(q(n))
}

fn shifted(poly: &[AlgebraicNumber], shift: i32) -> Vec<AlgebraicNumber> {
    let f = poly[0].field();
    let linear = [scalar(f, shift), f.one()];
    let mut shifted = vec![f.zero()];
    for coefficient in poly.iter().rev() {
        shifted = alg_product(&shifted, &linear);
        shifted[0] = shifted[0].add(coefficient).unwrap();
    }
    shifted
}

fn alg_product(a: &[AlgebraicNumber], b: &[AlgebraicNumber]) -> Vec<AlgebraicNumber> {
    let mut result = vec![a[0].field().zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            result[i + j] = result[i + j].add(&x.multiply(y).unwrap()).unwrap();
        }
    }
    result
}

fn evaluate(poly: &[BigRational], x: &AlgebraicNumber) -> AlgebraicNumber {
    let f = x.field();
    poly.iter().rev().fold(f.zero(), |acc, c| {
        acc.multiply(x)
            .unwrap()
            .add(&f.from_rational(c.clone()))
            .unwrap()
    })
}

fn alternating_amplitude(b: &AlgebraicNumber, c: &AlgebraicNumber) -> AlgebraicNumber {
    // For positions (0,1,2), clear ∏ᵢ(xᵢ−1)². Reduce the amplitude modulo
    // each Q(xᵢ); alternation makes it a multiple of the Vandermonde.
    let f = b.field();
    let local = |position: i32| {
        let coefficients = [
            scalar(f, if position == 1 { -1 } else { 1 }),
            scalar(f, 2 * (position - 1)),
            f.one(),
        ];
        let times_x = |a: &[AlgebraicNumber; 3]| {
            [
                scalar(f, -1).multiply(c).unwrap().multiply(&a[2]).unwrap(),
                a[0].subtract(&b.multiply(&a[2]).unwrap()).unwrap(),
                a[1].clone(),
            ]
        };
        let first = times_x(&coefficients);
        let second = times_x(&first);
        [coefficients, first, second]
    };
    let local = [local(0), local(1), local(2)];
    let factor = |i, j| [(Some(i), 1), (Some(j), -1), (None, 2)];
    let mut result = f.zero();
    for a in factor(0, 1) {
        for d in factor(0, 2) {
            for e in factor(1, 2) {
                let mut degree = [0; 3];
                let mut weight = 1;
                for (variable, coeff) in [a, d, e] {
                    weight *= coeff;
                    if let Some(i) = variable {
                        degree[i] += 1;
                    }
                }
                for (powers, sign) in [
                    ([0, 1, 2], 1),
                    ([0, 2, 1], -1),
                    ([1, 0, 2], -1),
                    ([1, 2, 0], 1),
                    ([2, 0, 1], 1),
                    ([2, 1, 0], -1),
                ] {
                    let mut term = scalar(f, weight * sign);
                    for k in 0..3 {
                        term = term.multiply(&local[k][degree[k]][powers[k]]).unwrap();
                    }
                    result = result.add(&term).unwrap();
                }
            }
        }
    }
    result
}
