use symrs::PredicateDecision;
use symrs_core::{DomainCondition, sym};

use super::*;

#[test]
fn tensor_and_kelvin_round_trips_preserve_normal_shear_couplings() {
    let voigt = symmetric_matrix(|row, column| integer((1 + 6 * row + column) as i64));
    let stiffness = Stiffness::from_voigt(voigt.clone()).unwrap();
    let tensor = stiffness.tensor();
    assert_eq!(tensor[1][2][0][0], integer(4));
    assert_eq!(tensor[2][1][0][0], integer(4));
    assert_eq!(tensor[0][0][1][2], integer(4));
    assert_eq!(Stiffness::from_tensor(&tensor).unwrap(), stiffness);

    let kelvin = stiffness.kelvin_mandel();
    assert_eq!(kelvin[0][0], integer(1));
    assert_eq!(kelvin[0][3], integer(4) * sqrt_two());
    assert_eq!(kelvin[3][5], &voigt[3][5] * integer(2));
    assert_eq!(
        Stiffness::from_kelvin_mandel(kelvin.clone()).unwrap(),
        stiffness
    );

    let strain = [
        [integer(1), integer(0), integer(0)],
        [integer(0), integer(0), integer(2)],
        [integer(0), integer(2), integer(0)],
    ];
    let stress = stiffness.stress(&strain);
    assert_eq!(stress[0][0], integer(17));
    assert_eq!(stress[1][2], integer(92));
    let energy_from_tensors = &stress[0][0] + integer(4) * &stress[1][2];
    let kelvin_shear = integer(2) * sqrt_two();
    let energy_from_kelvin = &kelvin[0][0]
        + integer(2) * &kelvin_shear * &kelvin[0][3]
        + &kelvin_shear * &kelvin_shear * &kelvin[3][3];
    assert_eq!(energy_from_tensors, energy_from_kelvin);
}

#[test]
fn rejects_non_symmetric_tensor_and_matrix_inputs() {
    let stiffness = diagonal_stiffness(1);
    for [i, j, k, l] in [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]] {
        let mut tensor = stiffness.tensor();
        tensor[i][j][k][l] = integer(42);
        assert!(matches!(
            Stiffness::from_tensor(&tensor),
            Err(ElasticityError::TensorSymmetry { .. })
        ));
    }
    let mut voigt = stiffness.voigt().clone();
    voigt[5][0] = integer(1);
    let error = ElasticityError::MatrixSymmetry { row: 0, column: 5 };
    assert_eq!(Stiffness::from_voigt(voigt.clone()), Err(error.clone()));
    assert_eq!(
        Stiffness::from_kelvin_mandel(voigt.clone()),
        Err(error.clone())
    );
    assert_eq!(Compliance::from_voigt(voigt), Err(error));
}

#[test]
fn tensor_compression_proves_equal_values_and_keeps_source_guards() {
    let x = sym("x");
    let guard = DomainCondition::NonZero(sym("a"));
    let stiffness = CubicElasticity {
        c11: integer(2),
        c12: integer(1),
        c44: Expr::pow(&x + integer(1), 2).unwrap(),
    }
    .stiffness();
    let mut cartesian = stiffness.tensor();
    cartesian[1][0][1][0] =
        (&x * &x + integer(2) * &x + integer(1)).with_domain_condition(guard.clone());
    let result = Stiffness::from_tensor(&cartesian).unwrap();
    assert!(
        result
            .voigt()
            .iter()
            .flatten()
            .all(|entry| entry.domain_conditions() == [guard.clone()])
    );
    let compliance = result.compliance().unwrap();
    assert!(
        compliance
            .voigt()
            .iter()
            .flatten()
            .all(|entry| entry.domain_conditions().contains(&guard))
    );
}

#[test]
fn inverse_handles_zero_pivot_without_excluding_a_nonsingular_fiber() {
    let a = sym("a");
    let stiffness = Stiffness::from_voigt(symmetric_matrix(|row, column| match (row, column) {
        (0, 0) => a.clone(),
        (0, 5) => integer(1),
        (5, 5) => integer(0),
        _ => integer(i64::from(row == column)),
    }))
    .unwrap();
    let compliance = stiffness.compliance().unwrap();
    assert_eq!(compliance.voigt()[0][0], integer(0));
    assert_eq!(compliance.voigt()[5][0], integer(1));
    assert_eq!(compliance.voigt()[5][5], -&a);
    assert_eq!(compliance.tensor()[0][1][0][0], ratio(1, 2));
    assert_eq!(compliance.tensor()[0][1][1][0], -&a * ratio(1, 4));
    assert_eq!(compliance.kelvin_mandel()[0][5], sqrt_two() * ratio(1, 2));
    assert_eq!(compliance.kelvin_mandel()[5][5], -&a * ratio(1, 2));
    assert_inverse_contraction(&stiffness, &compliance);
    let strain = matrix(|i, j| integer((i + j + 1) as i64));
    let recovered = compliance.strain(&stiffness.stress(&strain));
    for (actual, expected) in recovered.iter().flatten().zip(strain.iter().flatten()) {
        assert!(is_zero(&(actual - expected)));
    }
}

#[test]
fn dense_coupled_stiffness_inverts_in_both_bases() {
    let voigt = symmetric_matrix(|row, column| {
        integer(if row == column {
            32
        } else {
            (1 + row + column) as i64
        })
    });
    let stiffness = Stiffness::from_voigt(voigt).unwrap();
    let compliance = stiffness.compliance().unwrap();
    assert_inverse_contraction(&stiffness, &compliance);
    let c = stiffness.kelvin_mandel();
    let s = compliance.kelvin_mandel();
    for (i, row) in c.iter().enumerate() {
        for j in 0..6 {
            assert_eq!(
                Expr::add(row.iter().zip(&s).map(|(c, s)| c * &s[j])),
                integer(i64::from(i == j)),
            );
        }
    }
}

#[test]
fn full_anisotropic_symbolic_inverse_clears_the_common_denominator() {
    let voigt = symmetric_matrix(|row, column| sym(&format!("c_{row}_{column}")));
    let stiffness = Stiffness::from_voigt(voigt).unwrap();
    let compliance = stiffness.compliance().unwrap();
    let residual = stiffness.compliance_residual(&compliance);
    for entry in residual.iter().flatten().flatten().flatten() {
        assert!(entry.is_zero());
        assert!(matches!(
            entry.domain_conditions(),
            [DomainCondition::NonZero(_)]
        ));
    }
}

#[test]
fn symbolic_inverse_has_guard_and_exact_tensor_contraction() {
    let cubic = CubicElasticity {
        c11: sym("a"),
        c12: sym("b"),
        c44: sym("g"),
    };
    let stiffness = cubic.stiffness();
    let compliance = stiffness.compliance().unwrap();
    for entry in compliance.voigt().iter().flatten() {
        assert!(
            entry
                .domain_conditions()
                .iter()
                .any(|guard| matches!(guard, DomainCondition::NonZero(_)))
        );
    }
    assert_inverse_contraction(&stiffness, &compliance);
    let wrong = diagonal_stiffness(1).compliance().unwrap();
    assert_eq!(stiffness.compliance_residual(&wrong)[1][1][0][0], sym("b"));
}

#[test]
fn rejects_symbolically_singular_stiffness_without_dividing_by_zero() {
    let a = sym("a");
    let stiffness = CubicElasticity {
        c11: a.clone(),
        c12: a,
        c44: integer(1),
    }
    .stiffness();
    assert_eq!(
        stiffness.compliance(),
        Err(ElasticityError::SingularStiffness)
    );
}

#[test]
fn isotropic_conversions_are_exact_and_singular_values_are_rejected() {
    let lame = LameParameters {
        lambda: integer(2),
        mu: integer(3),
    };
    let engineering = lame.to_young_poisson().unwrap();
    assert_eq!(engineering.young_modulus, ratio(36, 5));
    assert_eq!(engineering.poisson_ratio, ratio(1, 5));
    assert_eq!(engineering.to_lame().unwrap(), lame);
    let symbolic = LameParameters {
        lambda: sym("lambda"),
        mu: sym("mu"),
    };
    let round_trip = symbolic.to_young_poisson().unwrap().to_lame().unwrap();
    assert!(is_zero(&(round_trip.lambda - symbolic.lambda)));
    assert!(is_zero(&(round_trip.mu - symbolic.mu)));
    for nu in [ratio(1, 2), integer(-1)] {
        let engineering = YoungPoissonParameters {
            young_modulus: integer(3),
            poisson_ratio: nu,
        };
        assert_eq!(
            engineering.to_lame(),
            Err(ElasticityError::SingularIsotropicParameters)
        );
    }
    let degenerate = LameParameters {
        lambda: integer(2),
        mu: integer(-2),
    };
    assert_eq!(
        degenerate.to_young_poisson(),
        Err(ElasticityError::SingularIsotropicParameters)
    );
}

#[test]
fn cubic_born_criteria_are_strict_and_do_not_guess_symbolic_signs() {
    let stable = CubicElasticity {
        c11: integer(4),
        c12: integer(1),
        c44: integer(2),
    };
    assert_eq!(stable.born_margins(), [integer(2), integer(3), integer(6)]);
    assert_eq!(stable.born_stability(), PredicateDecision::True);
    for (a, b, g) in [(4, 1, 0), (1, 1, 1), (2, -1, 1), (1, -2, 1)] {
        let cubic = CubicElasticity {
            c11: integer(a),
            c12: integer(b),
            c44: integer(g),
        };
        assert_eq!(cubic.born_stability(), PredicateDecision::False);
    }
    assert_eq!(
        CubicElasticity {
            c11: sym("a"),
            ..stable
        }
        .born_stability(),
        PredicateDecision::Unknown
    );
}

#[test]
fn crystal_constructors_fix_crystallographic_ordering() {
    let transverse = TransverselyIsotropicElasticity {
        c11: integer(9),
        c12: integer(3),
        c13: integer(2),
        c33: integer(8),
        c44: integer(4),
    }
    .stiffness();
    let v = transverse.voigt();
    assert_eq!(v[0][0], v[1][1]);
    assert_eq!(v[0][2], v[1][2]);
    assert_eq!(v[2][2], integer(8));
    assert_eq!(v[3][3], v[4][4]);
    assert_eq!(v[5][5], integer(3));
    let zh = transverse.christoffel(&[integer(0), integer(0), integer(1)]);
    assert_eq!(
        zh,
        matrix(|i, j| if i == j {
            integer([4, 4, 8][i])
        } else {
            integer(0)
        })
    );

    let orthotropic = OrthotropicElasticity {
        c11: integer(10),
        c22: integer(11),
        c33: integer(12),
        c12: integer(1),
        c13: integer(2),
        c23: integer(3),
        c44: integer(4),
        c55: integer(5),
        c66: integer(6),
    }
    .stiffness();
    let expected = [
        [10, 1, 2, 0, 0, 0],
        [1, 11, 3, 0, 0, 0],
        [2, 3, 12, 0, 0, 0],
        [0, 0, 0, 4, 0, 0],
        [0, 0, 0, 0, 5, 0],
        [0, 0, 0, 0, 0, 6],
    ];
    assert_eq!(*orthotropic.voigt(), expected.map(|row| row.map(integer)));
}

#[test]
fn cubic_acoustic_modes_are_symbolic_eigenpairs_in_all_three_directions() {
    let cubic = CubicElasticity {
        c11: sym("a"),
        c12: sym("b"),
        c44: sym("g"),
    };
    let stiffness = cubic.stiffness();
    for direction in [
        CubicDirection::D100,
        CubicDirection::D110,
        CubicDirection::D111,
    ] {
        let n = direction.miller_indices();
        let squared_length = n.iter().map(|component| component * component).sum::<i64>();
        let christoffel = stiffness.christoffel(&n.map(integer));
        let modes = cubic.acoustic_modes(direction);
        assert_eq!(modes[0].polarization, n);
        for (index, mode) in modes.iter().enumerate() {
            assert_ne!(mode.polarization, [0; 3]);
            for previous in &modes[..index] {
                assert_eq!(
                    mode.polarization
                        .iter()
                        .zip(previous.polarization)
                        .map(|(a, b)| a * b)
                        .sum::<i64>(),
                    0
                );
            }
            for (row, &p_i) in christoffel.iter().zip(&mode.polarization) {
                let on_mode = Expr::add(
                    row.iter()
                        .zip(mode.polarization)
                        .map(|(g, p)| g * integer(p)),
                );
                assert!(is_zero(
                    &(on_mode - &mode.eigenvalue * integer(squared_length * p_i))
                ));
            }
        }
    }
}

#[test]
fn navier_cauchy_residual_matches_cartesian_form_and_force_sign() {
    let [x, y, z, t] = ["x", "y", "z", "t"].map(sym);
    let coordinates = ["x", "y", "z"].map(Symbol::new);
    let time = Symbol::new("t");
    let rho = sym("rho");
    let displacement = [
        &x * &x + &y * &y + &z * &z + &t * &t,
        &x * &y + &t * &t,
        &x * &z,
    ];
    let body_force = [x.clone(), y.clone(), z.clone()];
    let lame = LameParameters {
        lambda: sym("lambda"),
        mu: sym("mu"),
    };
    let stiffness = lame.stiffness();
    let residual = stiffness
        .navier_cauchy_residual(&displacement, &coordinates, &time, &rho, &body_force)
        .unwrap();
    assert_eq!(
        residual,
        [
            integer(2) * &rho - integer(4) * lame.lambda - integer(10) * lame.mu - x,
            integer(2) * &rho - y,
            -z
        ]
    );
    assert_eq!(
        stiffness.navier_cauchy_residual(
            &displacement,
            &coordinates,
            &coordinates[1],
            &rho,
            &body_force
        ),
        Err(ElasticityError::RepeatedCoordinates)
    );
}

#[test]
fn navier_cauchy_differentiates_inhomogeneous_stress_flux() {
    let stiffness = LameParameters {
        lambda: sym("x"),
        mu: integer(0),
    }
    .stiffness();
    let coordinates = ["x", "y", "z"].map(Symbol::new);
    let force = array::from_fn(|_| integer(0));
    let residual = stiffness
        .navier_cauchy_residual(
            &[sym("x"), integer(0), integer(0)],
            &coordinates,
            &Symbol::new("t"),
            &integer(1),
            &force,
        )
        .unwrap();
    assert_eq!(residual, [integer(-1), integer(0), integer(0)]);
}

fn diagonal_stiffness(diagonal: i64) -> Stiffness {
    Stiffness::from_voigt(matrix(|i, j| integer(if i == j { diagonal } else { 0 }))).unwrap()
}

fn assert_inverse_contraction(stiffness: &Stiffness, compliance: &Compliance) {
    let residual = stiffness.compliance_residual(compliance);
    assert!(
        residual
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(Expr::is_zero)
    );
    let c = stiffness.tensor();
    let s = compliance.tensor();
    for (i, j) in [(0, 0), (0, 1)] {
        for (k, l) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
            let product = Expr::add((0..3).flat_map(|m| {
                let c = &c;
                let s = &s;
                (0..3).map(move |n| &s[i][j][m][n] * &c[m][n][k][l])
            }));
            let identity = ratio(i64::from(i == k && j == l) + i64::from(i == l && j == k), 2);
            assert!(is_zero(&(product - identity)));
        }
    }
}
