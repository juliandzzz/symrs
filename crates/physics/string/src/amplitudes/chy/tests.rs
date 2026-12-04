use super::*;

#[test]
fn four_points_give_the_linear_root_and_diagonal_residue() {
    let mandelstam = four_point(3, 2);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    let eliminant = chy.eliminant().unwrap();
    assert_eq!(eliminant.parameter_puncture(), 2);
    assert_eq!(eliminant.coefficients(), &[q(-2, 5), integer(1)]);
    assert_eq!(eliminant.affine_recovery(), None);
    assert_eq!(chy.scattering_equations(&[q(1, 2)]).unwrap(), [integer(-2)]);

    let root = [q(2, 5)];
    assert_eq!(chy.rational_solutions().unwrap(), [root.to_vec()]);
    assert_eq!(chy.scattering_equations(&root).unwrap(), [integer(0)]);
    assert_eq!(chy.jacobian_determinant(&root).unwrap(), q(-125, 6));
    let order = [0, 1, 2, 3];
    // For E_i = +sum s_ij/z_ij, the four-point diagonal has a minus sign.
    assert_eq!(
        chy.double_partial_residue(&root, &order, &order).unwrap(),
        -q(1, 2) - q(1, 3),
    );
    assert_eq!(
        chy.double_partial_residue(&root, &order, &[0, 1, 3, 2])
            .unwrap(),
        q(1, 3),
    );
}

#[test]
fn five_point_roots_satisfy_both_equations_and_sum_to_planar_diagrams() {
    let mandelstam = five_point([9, 2, 3, 4, -10]);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    let eliminant = chy.eliminant().unwrap();
    assert_eq!(eliminant.parameter_puncture(), 2);
    assert_eq!(eliminant.coefficients(), &[q(5, 7), q(-33, 14), integer(1)]);
    assert_eq!(eliminant.affine_recovery(), Some(&[q(5, 4), q(7, 8)]));
    assert_eq!(
        chy.scattering_equations(&[integer(2), integer(4)]).unwrap(),
        [q(3, 2), q(-11, 12)],
    );
    let solutions = chy.rational_solutions().unwrap();
    assert_eq!(
        solutions,
        [vec![q(5, 14), q(25, 16)], vec![integer(2), integer(3)]]
    );
    let order = [0, 1, 2, 3, 4];
    let mut total = integer(0);
    for solution in solutions {
        assert_eq!(
            chy.scattering_equations(&solution).unwrap(),
            [integer(0), integer(0)]
        );
        let residue = chy
            .double_partial_residue(&solution, &order, &order)
            .unwrap();
        let rotated = [2, 3, 4, 0, 1];
        let reversed = [4, 3, 2, 1, 0];
        assert_eq!(
            chy.double_partial_residue(&solution, &rotated, &order)
                .unwrap(),
            residue
        );
        assert_eq!(
            chy.double_partial_residue(&solution, &order, &reversed)
                .unwrap(),
            -&residue
        );
        total += residue;
    }
    // Five independent planar cubic diagrams: 1/(s_i,i+1 s_i+2,i+3).
    assert_eq!(total, q(1, 27) + q(1, 8) - q(1, 30) + q(1, 36) - q(1, 20));
    assert_eq!(
        chy.total_double_partial_residue(&order, &order).unwrap(),
        total
    );
}

#[test]
fn denominator_clearing_does_not_admit_a_colliding_root() {
    let mandelstam = five_point([3, 0, 2, 4, 5]);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    let eliminant = chy.eliminant().unwrap();
    assert_eq!(eliminant.coefficients(), &[integer(0), q(1, 2), integer(1)]);
    assert_eq!(chy.rational_solutions().unwrap(), [vec![q(-1, 2), q(1, 2)]]);
    assert_eq!(
        chy.scattering_equations(&[integer(0), q(5, 9)]),
        Err(ChyError::CoincidentPunctures {
            first: 1,
            second: 2
        }),
    );
    assert_eq!(
        chy.scattering_equations(&[q(1, 2), q(1, 2)]),
        Err(ChyError::CoincidentPunctures {
            first: 2,
            second: 3
        }),
    );
}

#[test]
fn a_vanishing_projection_coefficient_switches_the_parameter() {
    let mandelstam = five_point([2, 5, 3, 4, 1]);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    let eliminant = chy.eliminant().unwrap();
    assert_eq!(eliminant.parameter_puncture(), 3);
    assert_eq!(eliminant.coefficients(), &[q(-7, 15), integer(1)]);
    assert_eq!(eliminant.affine_recovery(), Some(&[q(1, 3), integer(0)]));
    assert_eq!(chy.rational_solutions().unwrap(), [vec![q(1, 3), q(7, 15)]]);
}

#[test]
fn constant_and_identically_zero_eliminants_are_not_confused() {
    for mandelstam in [four_point(-1, 1), five_point([1, 2, 3, 3, -1])] {
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        assert_eq!(chy.eliminant().unwrap().coefficients(), &[integer(1)]);
        assert!(chy.rational_solutions().unwrap().is_empty());
    }
    for mandelstam in [four_point(0, 0), five_point([0, 1, 2, 1, 0])] {
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        assert_eq!(chy.eliminant(), Err(ChyError::DegenerateElimination));
    }
}

#[test]
fn repeated_root_is_a_solution_but_not_a_simple_residue() {
    let mandelstam = five_point([4, 4, 1, 4, -4]);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    let root = [integer(2), integer(3)];
    let order = [0, 1, 2, 3, 4];
    assert_eq!(
        chy.eliminant().unwrap().coefficients(),
        &[integer(4), integer(-4), integer(1)]
    );
    assert_eq!(chy.rational_solutions().unwrap(), [root.to_vec()]);
    assert_eq!(chy.jacobian_determinant(&root).unwrap(), integer(0));
    assert_eq!(
        chy.double_partial_residue(&root, &order, &order),
        Err(ChyError::SingularJacobian)
    );
}

#[test]
fn nonsplit_quadratic_has_an_exact_global_residue_without_rational_roots() {
    let mandelstam = five_point([2, 3, 5, 7, 12]);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    // The primitive quadratic 9x² + 19x - 18 has nonsquare discriminant 1009.
    assert_eq!(
        chy.eliminant().unwrap().coefficients(),
        &[integer(-2), q(19, 9), integer(1)]
    );
    assert!(chy.rational_solutions().unwrap().is_empty());
    let order = [0, 1, 2, 3, 4];
    let other = [0, 1, 2, 4, 3];
    assert_eq!(
        chy.total_double_partial_residue(&order, &order).unwrap(),
        q(1, 10) + q(1, 21) + q(1, 60) + q(1, 14) + q(1, 36),
    );
    assert_eq!(
        chy.total_double_partial_residue(&order, &other).unwrap(),
        -q(1, 14) - q(1, 21),
    );
}

#[test]
fn public_boundaries_reject_invalid_kinematics_coordinates_and_orders() {
    let six_legs = Mandelstam::new(vec![vec![integer(0); 6]; 6]).unwrap();
    assert!(matches!(
        ChyKinematics::new(&six_legs),
        Err(ChyError::UnsupportedMultiplicity(6))
    ));

    let mandelstam = four_point(3, 2);
    let chy = ChyKinematics::new(&mandelstam).unwrap();
    assert_eq!(
        chy.scattering_equations(&[]),
        Err(ChyError::WrongPunctureCount {
            expected: 1,
            actual: 0
        })
    );
    let order = [0, 1, 2, 3];
    assert_eq!(
        chy.double_partial_residue(&[q(1, 2)], &order, &order),
        Err(ChyError::NotASolution)
    );
    for invalid in [&[0, 1, 2][..], &[0, 1, 2, 2], &[0, 1, 2, 4]] {
        assert_eq!(
            chy.double_partial_residue(&[q(2, 5)], &order, invalid),
            Err(ChyError::InvalidCyclicOrder)
        );
    }
}

#[test]
fn total_residue_rejects_degree_drops_boundary_roots_and_multiple_roots() {
    let order = [0, 1, 2, 3, 4];
    for (channels, error) in [
        (
            [2, 5, 3, 4, 1],
            ChyError::EliminantDegreeDrop {
                expected: 2,
                actual: 1,
            },
        ),
        (
            [3, 0, 2, 4, 5],
            ChyError::CoincidentPunctures {
                first: 1,
                second: 2,
            },
        ),
        ([4, 4, 1, 4, -4], ChyError::SingularJacobian),
    ] {
        let mandelstam = five_point(channels);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        assert_eq!(chy.total_double_partial_residue(&order, &order), Err(error));
    }
}

fn four_point(a: i64, b: i64) -> Mandelstam {
    let c = -a - b;
    fixture([[0, a, c, b], [a, 0, b, c], [c, b, 0, a], [b, c, a, 0]])
}

fn five_point([a, b, c, d, e]: [i64; 5]) -> Mandelstam {
    let s02 = d - a - b;
    let s13 = e - b - c;
    let s24 = a - c - d;
    let s03 = b - d - e;
    let s14 = c - e - a;
    fixture([
        [0, a, s02, s03, e],
        [a, 0, b, s13, s14],
        [s02, b, 0, c, s24],
        [s03, s13, c, 0, d],
        [e, s14, s24, d, 0],
    ])
}

fn fixture<const N: usize>(entries: [[i64; N]; N]) -> Mandelstam {
    Mandelstam::new(
        entries
            .into_iter()
            .map(|row| row.map(integer).into())
            .collect(),
    )
    .unwrap()
}

fn integer(i: i64) -> BigRational {
    BigRational::from_integer(i.into())
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
