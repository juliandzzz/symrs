use super::*;
use symrs_core::{expand, int, rat, sym};

#[test]
fn harmonic_projection_has_known_symbolic_rank_four_components() {
    let v = [sym("x"), sym("y"), sym("z")];
    let squares = v.each_ref().map(|coordinate| power(coordinate, 2));
    let norm = Expr::add(squares.iter().cloned());
    let expected = Expr::add([
        Expr::mul([squares[0].clone(), squares[1].clone()]),
        Expr::mul([
            q(-1, 7),
            norm.clone(),
            Expr::add(squares[0..2].iter().cloned()),
        ]),
        Expr::mul([q(1, 35), power(&norm, 2)]),
    ]);
    let mixed = stf_direction_component(&v, [2, 2, 0]).unwrap();
    assert_eq!(expand(&mixed).unwrap(), expand(&expected).unwrap());
    assert_eq!(stf_direction_component(&v, [0; 3]).unwrap(), int(1));
    assert_eq!(stf_direction_component(&v, [0, 0, 1]).unwrap(), v[2]);
}

#[test]
fn rank_six_is_traceless_before_imposing_any_unit_norm_relation() {
    let v = [sym("x"), sym("y"), sym("z")];
    let trace = Expr::add(
        [[4, 1, 1], [2, 3, 1], [2, 1, 3]]
            .map(|powers| stf_direction_component(&v, powers).unwrap()),
    );
    assert_eq!(expand(&trace).unwrap(), int(0));
}

#[test]
fn directional_contraction_has_legendre_kernel() {
    let u = [q(3, 5), q(4, 5), int(0)];
    let v = [q(5, 13), int(0), q(12, 13)];
    let dot = ratio(3, 13);
    let (mut previous, mut legendre) = (BigRational::zero(), BigRational::one());
    let mut normalization = BigRational::one();
    for rank in 0..=7 {
        let value = contract_symmetric(
            rank,
            |powers| stf_direction_component(&u, powers).unwrap(),
            |powers| stf_direction_component(&v, powers).unwrap(),
        );
        assert_eq!(value.as_rational(), Some(&(&normalization * &legendre)));

        let l = BigInt::from(rank);
        let next = (&dot * &legendre * (2u8 * &l + 1u8) - &previous * &l) / (&l + 1u8);
        (previous, legendre) = (legendre, next);
        normalization *= BigRational::new(&l + 1u8, 2u8 * &l + 1u8);
    }
}

#[test]
fn high_rank_projection_and_contraction_exceed_machine_integer_coefficients() {
    let direction = [int(1), int(0), int(0)];
    // For v=e_x the all-x component is P_l(1) divided by the leading
    // coefficient of P_l, namely 2^(-l) binomial(2l,l).
    let axial = stf_direction_component(&direction, [80, 0, 0]).unwrap();
    let expected = BigRational::new(
        BigInt::from(2).pow(80) * factorial(80).pow(2),
        factorial(160),
    );
    assert_eq!(axial.as_rational(), Some(&expected));

    let component = |powers| int(i64::from(powers == [30, 30, 30]));
    let contraction = contract_symmetric(90, component, component);
    let permutations = factorial(90) / factorial(30).pow(3);
    assert!(permutations > BigInt::from(u128::MAX));
    assert_eq!(contraction, Expr::integer(permutations));
}

#[test]
fn sphere_monomials_respect_reflection_and_uniform_axial_distribution() {
    assert_eq!(sphere_average_monomial([0; 3]).unwrap(), ratio(1, 1));
    assert_eq!(sphere_average_monomial([1, 2, 3]).unwrap(), ratio(0, 1));
    assert_eq!(sphere_average_monomial([0, 0, 128]).unwrap(), ratio(1, 129));
    assert_eq!(sphere_average_monomial([2, 2, 2]).unwrap(), ratio(1, 105));
}

#[test]
fn stf_angular_average_has_correct_projector_normalization() {
    // T_xx=n_x²-1/3 and T_xy=n_x n_y on the unit sphere.
    for (a, b, expected) in [
        ([2, 0, 0], [2, 0, 0], ratio(4, 45)),
        ([2, 0, 0], [0, 2, 0], ratio(-2, 45)),
        ([1, 1, 0], [1, 1, 0], ratio(1, 15)),
        ([1, 1, 0], [2, 0, 0], ratio(0, 1)),
        ([1, 0, 0], [3, 0, 0], ratio(0, 1)),
        ([0, 0, 0], [0, 0, 0], ratio(1, 1)),
        // T_xxxx=(8/35) P_4(n_x) and <P_4(n_x)^2>=1/9.
        ([4, 0, 0], [4, 0, 0], ratio(64, 11025)),
    ] {
        assert_eq!(sphere_average_stf_product(a, b).unwrap(), expected);
    }
}

#[test]
fn multipole_flux_matches_direct_transverse_traceless_angular_integration() {
    use MultipoleKind::{Current, Mass};
    // For trace-free S, the squared TT norm is S:S - 2|S n|² + (n·S n)²/2.
    // Mass quadrupole: S=diag(1,-1,0). Mass octupole: S_ij=I_ijk n_k with all
    // six xyz permutations equal to 1, so S has off-diagonal entries n_z, n_y, n_x.
    let average = |powers| sphere_average_monomial(powers).unwrap();
    let quadrupole_tt = ratio(2, 1) - average([2, 0, 0]) * BigInt::from(4) + average([4, 0, 0])
        - average([2, 2, 0]);
    let octupole_tt =
        ratio(2, 1) - average([2, 2, 0]) * BigInt::from(24) + average([2, 2, 2]) * BigInt::from(18);
    // Current quadrupole with V=diag(1,-1,0): S_ab=n_c ε_cd(a V_b)d. Its
    // off-diagonal entries are n_z, -n_y/2, -n_x/2, and n·S n=0.
    let current_tt = average([2, 0, 0]) * BigInt::from(3) - average([2, 2, 0]) * BigInt::from(3);
    for (kind, rank, tt_norm) in [
        (Mass, 2, quadrupole_tt),
        (Mass, 3, octupole_tt),
        (Current, 2, current_tt),
    ] {
        let derivative = |powers: [usize; 3]| match (rank, powers) {
            (2, [2, 0, 0]) | (3, [1, 1, 1]) => int(1),
            (2, [0, 2, 0]) => int(-1),
            _ => int(0),
        };
        let flux = multipole_energy_flux(kind, rank, derivative, &int(1), &int(1)).unwrap();
        // The metric amplitude 4/l! is multiplied by 4/3 for a current
        // quadrupole. Combine with the energy normalization 1/(32π).
        let power_weight = match kind {
            Mass => BigRational::new(2.into(), factorial(rank).pow(2)),
            Current => ratio(8, 9),
        };
        assert_eq!(flux.as_rational(), Some(&(tt_norm * power_weight)));
    }
}

#[test]
fn thorne_energy_coefficients_and_dimensional_current_flux() {
    use MultipoleKind::{Current, Mass};
    for (kind, rank, n, d) in [
        (Mass, 2, 1, 5),
        (Mass, 3, 1, 189),
        (Mass, 4, 1, 9072),
        (Current, 2, 16, 45),
        (Current, 3, 1, 84),
    ] {
        assert_eq!(
            multipole_energy_coefficient(kind, rank).unwrap(),
            ratio(n, d)
        );
    }
    let derivative = |powers| int(if powers == [1, 0, 1] { 3 } else { 0 });
    let flux = multipole_energy_flux(Current, 2, derivative, &int(5), &int(2)).unwrap();
    assert_eq!(flux, q(1, 4)); // (16/45) · 2·3² · (5/2⁷)
}

#[test]
fn peters_mathews_flux_matches_third_derivative_of_circular_quadrupole() {
    let (g, c, total_mass, mu, r) = (int(2), int(5), int(12), q(8, 3), int(6));
    let omega = q(1, 3);
    assert_eq!(
        power(&omega, 2),
        Expr::mul([g.clone(), total_mass.clone(), power(&r, -3)])
    );
    // Newtonian circular position jets at phase zero: x=r cos(Ωt), y=r sin(Ωt).
    // The quadrupole trace correction is constant. The product rule computes the
    // derivative of the Cartesian products without using the circular flux formula.
    let jets = [
        [
            r.clone(),
            int(0),
            Expr::mul([int(-1), r.clone(), power(&omega, 2)]),
            int(0),
        ],
        [
            int(0),
            Expr::mul([r.clone(), omega.clone()]),
            int(0),
            Expr::mul([int(-1), r.clone(), power(&omega, 3)]),
        ],
        std::array::from_fn(|_| int(0)),
    ];
    let derivative = |powers: [usize; 3]| {
        let indices: Vec<_> = (0..3)
            .flat_map(|axis| std::iter::repeat_n(axis, powers[axis]))
            .collect();
        let (a, b) = (&jets[indices[0]], &jets[indices[1]]);
        Expr::add([1, 3, 3, 1].into_iter().enumerate().map(|(k, binomial)| {
            Expr::mul([int(binomial), mu.clone(), a[k].clone(), b[3 - k].clone()])
        }))
    };
    let computed = multipole_energy_flux(MultipoleKind::Mass, 2, derivative, &g, &c).unwrap();
    assert_eq!(
        computed,
        peters_mathews_circular_flux(&g, &c, &total_mass, &mu, &r).unwrap()
    );
}

#[test]
fn circular_1pn_coefficient_follows_from_cartesian_orbital_kinematics() {
    use MultipoleKind::{Current, Mass};
    let phi = sym("phi");
    let x = sym("x");
    let nu = sym("nu");
    // Taylor jets about phase zero suffice for third and fourth phase derivatives.
    let cos = Expr::add([
        int(1),
        Expr::mul([q(-1, 2), power(&phi, 2)]),
        Expr::mul([q(1, 24), power(&phi, 4)]),
    ]);
    let sin = Expr::add([phi.clone(), Expr::mul([q(-1, 6), power(&phi, 3)])]);
    let n = [cos.clone(), sin.clone(), int(0)];
    let tangent = [Expr::mul([int(-1), sin]), cos, int(0)];
    let mass_octupole = multipole_energy_flux(
        Mass,
        3,
        |powers| derivative_at_zero(stf_direction_component(&n, powers).unwrap(), "phi", 4),
        &int(1),
        &int(1),
    )
    .unwrap();
    let current_quadrupole = multipole_energy_flux(
        Current,
        2,
        |powers| {
            // STF symmetrization of n_i z_j with n·z=0.
            match powers {
                [1, 0, 1] => derivative_at_zero(Expr::mul([q(1, 2), n[0].clone()]), "phi", 3),
                [0, 1, 1] => derivative_at_zero(Expr::mul([q(1, 2), n[1].clone()]), "phi", 3),
                _ => int(0),
            }
        },
        &int(1),
        &int(1),
    )
    .unwrap();

    // Work at fixed Ω. To first order, γ=x in the source moment, while the
    // harmonic radius is r=r_N(Ω)[1+x(ν−3)/3]. Insert r²/r_N² before squaring.
    let radius_scale = Expr::add([
        int(1),
        Expr::mul([q(1, 3), x.clone(), Expr::add([nu.clone(), int(-3)])]),
    ]);
    let a = Expr::add([
        int(1),
        Expr::mul([
            x.clone(),
            Expr::add([q(-1, 42), Expr::mul([q(-13, 14), nu.clone()])]),
        ]),
    ]);
    let b = Expr::mul([
        x.clone(),
        Expr::add([q(11, 21), Expr::mul([q(-11, 7), nu.clone()])]),
    ]);
    let mass_quadrupole = multipole_energy_flux(
        Mass,
        2,
        |powers| {
            let source_shape = Expr::add([
                Expr::mul([a.clone(), stf_direction_component(&n, powers).unwrap()]),
                Expr::mul([
                    b.clone(),
                    stf_direction_component(&tangent, powers).unwrap(),
                ]),
            ]);
            Expr::mul([
                power(&radius_scale, 2),
                derivative_at_zero(source_shape, "phi", 3),
            ])
        },
        &int(1),
        &int(1),
    )
    .unwrap();
    let leading = derivative_at_zero(mass_quadrupole.clone(), "x", 0);
    assert_eq!(leading, q(32, 5));
    assert_eq!(
        Expr::mul([mass_octupole.clone(), power(&leading, -1)]),
        q(1367, 1008)
    );
    assert_eq!(
        Expr::mul([current_quadrupole.clone(), power(&leading, -1)]),
        q(1, 36)
    );
    let asymmetry = Expr::add([int(1), Expr::mul([int(-4), nu.clone()])]);
    let total = Expr::mul([
        power(&leading, -1),
        Expr::add([
            derivative_at_zero(mass_quadrupole, "x", 1),
            Expr::mul([asymmetry, Expr::add([mass_octupole, current_quadrupole])]),
        ]),
    ]);
    assert_eq!(
        expand(&total).unwrap(),
        circular_relative_1pn_coefficient(&nu)
    );
}

#[test]
fn circular_1pn_luminosity_recovers_invariant_published_normalization() {
    let (g, c, x, nu) = (sym("G"), sym("c"), sym("x"), sym("nu"));
    let coefficient = Expr::add([q(-1247, 336), Expr::mul([q(-35, 12), nu.clone()])]);
    assert_eq!(circular_relative_1pn_coefficient(&nu), coefficient);
    assert_eq!(circular_relative_1pn_coefficient(&q(1, 4)), q(-373, 84));
    let expected = Expr::mul([
        q(32, 5),
        power(&g, -1),
        power(&c, 5),
        power(&nu, 2),
        power(&x, 5),
        Expr::add([int(1), Expr::mul([coefficient, x.clone()])]),
    ]);
    assert_eq!(circular_energy_flux_1pn(&g, &c, &x, &nu).unwrap(), expected);
}

#[test]
fn eccentric_peters_mathews_flux_matches_kepler_time_average() {
    let (g, c, total_mass, mu, semi_major_axis) = (int(2), int(7), int(12), q(8, 3), int(6));
    let circular =
        peters_mathews_circular_flux(&g, &c, &total_mass, &mu, &semi_major_axis).unwrap();
    let eccentric_flux = |eccentricity| {
        peters_mathews_eccentric_flux(&g, &c, &total_mass, &mu, &semi_major_axis, &eccentricity)
    };
    assert_eq!(eccentric_flux(int(0)).unwrap(), circular);
    for (eccentricity, root) in [(ratio(3, 5), ratio(4, 5)), (ratio(5, 13), ratio(12, 13))] {
        let d = &root * &root;
        // Let J_k=<D^(-k)>_E for D=1−e cos E. Integrating the derivative of
        // sin(E)/D^k gives this recurrence from J_0=1 and J_1=(1−e²)^(-1/2).
        let mut j = vec![ratio(1, 1), ratio(1, 1) / root];
        for k in 1..=4 {
            let next = (&j[k] * BigInt::from(2 * k - 1) - &j[k - 1] * BigInt::from(k - 1))
                / (&d * BigInt::from(k));
            j.push(next);
        }
        // Instantaneous quadrupole luminosity ∝ (12 v²−11 ṙ²)/r⁴,
        // with v²=GM/a (2/D−1), ṙ²=GM/a e² sin²(E)/D² and dt∝D dE.
        let enhancement =
            (&j[4] * BigInt::from(2) - &j[3] + d * &j[5] * BigInt::from(11)) / BigInt::from(12);
        let observed = eccentric_flux(Expr::from_normalized_rational(eccentricity)).unwrap();
        let expected = Expr::mul([
            circular.clone(),
            Expr::from_normalized_rational(enhancement),
        ]);
        assert_eq!(observed, expected);
    }
    assert_eq!(eccentric_flux(int(1)), Err(ExprError::UndefinedZeroPower));
    assert_eq!(
        eccentric_flux(int(2)),
        Err(ExprError::NegativeBaseEvenDenominator)
    );
}

#[test]
fn invalid_rank_and_zero_reciprocals_fail_at_the_api_boundary() {
    assert_eq!(
        multipole_energy_coefficient(MultipoleKind::Mass, 1),
        Err(RadiationError::NonRadiativeRank(1))
    );
    assert_eq!(
        sphere_average_monomial([usize::MAX, 1, 0]),
        Err(RadiationError::RankOverflow)
    );
    assert_eq!(
        sphere_average_stf_product([usize::MAX, 0, 0], [usize::MAX, 0, 0]),
        Err(RadiationError::RankOverflow)
    );
    assert_eq!(
        multipole_energy_flux(MultipoleKind::Mass, 2, |_| int(0), &int(1), &int(0)),
        Err(RadiationError::Expression(ExprError::UndefinedZeroPower))
    );
    assert_eq!(
        peters_mathews_circular_flux(&int(1), &int(1), &int(1), &int(1), &int(0)),
        Err(ExprError::UndefinedZeroPower)
    );
}

fn derivative_at_zero(mut value: Expr, variable: &str, order: usize) -> Expr {
    let symbol = symrs_core::Symbol::new(variable);
    for _ in 0..order {
        value = symrs::differentiate(&value, &symbol).unwrap();
    }
    symrs_core::substitute(&value, &[(sym(variable), int(0))].into_iter().collect()).unwrap()
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn q(numerator: i64, denominator: i64) -> Expr {
    rat(numerator, denominator).unwrap()
}

fn power(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).unwrap()
}

fn factorial(n: usize) -> BigInt {
    (1..=n).map(BigInt::from).product()
}
