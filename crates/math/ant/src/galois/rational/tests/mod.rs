use super::resolvent::PairResolvent;
use super::*;

fn poly(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&c| BigRational::from_integer(c.into())),
    )
}

#[test]
fn classifies_degrees_one_to_four() {
    use GaloisGroup::*;
    let cases: &[(&[i64], GaloisGroup)] = &[
        (&[3, 2], Trivial),
        (&[-2, 0, 1], C2),
        (&[-1, -2, 1, 1], C3),
        (&[-2, 0, 0, 1], S3),
        (&[1, 1, 1, 1, 1], C4),
        (&[1, 0, 0, 0, 1], V4),
        (&[-2, 0, 0, 0, 1], D4),
        (&[12, 8, 0, 0, 1], A4),
        (&[-1, -1, 0, 0, 1], S4),
    ];
    for &(coefficients, group) in cases {
        assert_eq!(
            galois_group(&poly(coefficients)),
            Ok(group),
            "{coefficients:?}"
        );
    }
}

#[test]
fn classifies_all_quintic_groups_without_cycle_search() {
    use GaloisGroup::*;
    let cases: &[(&[i64], GaloisGroup)] = &[
        (&[1, 3, -3, -4, 1, 1], C5),
        (&[1, 0, -1, 2, -2, 1], D5),
        (&[-2, 0, 0, 0, 0, 1], F20),
        (&[16, 20, 0, 0, 0, 1], A5),
        (&[-1, -1, 0, 0, 0, 1], S5),
    ];
    let limits = GaloisLimits::default().with_max_prime(0);
    for &(coefficients, group) in cases {
        assert_eq!(
            galois_group_with_limits(&poly(coefficients), limits),
            Ok(group),
            "{coefficients:?}"
        );
    }
}

#[test]
fn certifies_requested_quintic_examples_under_default_limits() {
    assert_eq!(
        galois_group(&poly(&[-1, -1, 0, 0, 0, 1])),
        Ok(GaloisGroup::S5)
    );
    assert_eq!(
        galois_group(&poly(&[-2, 0, 0, 0, 0, 1])),
        Ok(GaloisGroup::F20)
    );
}

#[test]
fn all_sixteen_sextic_actions_survive_changes_of_generator() {
    use GaloisGroup::*;

    // The first eight come from opposite pairs. The next four are norms of
    // cubics over quadratic fields. The projective actions come from the six
    // complementary pentagon pairs of x^5 + 20x + 16 and x^5 - x - 1.
    let limits = GaloisLimits::default().with_max_prime(0);
    for (coefficients, expected, order) in [
        ([1, 0, 6, 0, 5, 0, 1], C6, 6),
        ([3, 0, 0, 0, 0, 0, 1], S3Regular, 6),
        ([-6, 0, 0, 0, 0, 0, 1], D6, 12),
        ([-1, 0, -2, 0, 1, 0, 1], A4Sextic, 12),
        ([-1, 0, -1, 0, -1, 0, 1], S4SexticEven, 24),
        ([2, 0, 2, 0, -1, 0, 1], S4SexticOdd, 24),
        ([1, 0, -1, 0, -2, 0, 1], C2WreathC3, 24),
        ([1, 0, 0, 0, -1, 0, 1], C2WreathS3, 48),
        ([4, -36, 36, 6, -12, 0, 1], C3WreathC2, 18),
        ([-14, -12, 9, 4, -6, 0, 1], G36Odd, 36),
        ([-28, 36, -9, 4, -6, 0, 1], G36Even, 36),
        ([-31, -60, 18, 2, -12, 0, 1], S3WreathC2, 72),
        (
            [
                6_553_600_000_000,
                -557_056_000_000,
                7_168_000_000,
                -71_680_000,
                352_000,
                -800,
                1,
            ],
            A5Sextic,
            60,
        ),
        (
            [102_400, -3_091_456, 44_800, 8_960, 880, 40, 1],
            S5Sextic,
            120,
        ),
        ([-20, 24, 0, 0, 0, 0, 1], A6, 360),
        ([-1, -1, 0, 0, 0, 0, 1], S6, 720),
    ] {
        let f = poly(&coefficients);
        for presentation in [f.clone(), f.shift(-7), quadratic_generator(&f)] {
            let group = galois_group_with_limits(&presentation, limits).unwrap();
            assert_eq!(group, expected, "{presentation:?}");
            assert_eq!(group.order(), order);
            assert_eq!(
                group.is_solvable(),
                !matches!(expected, A5Sextic | S5Sextic | A6 | S6)
            );
        }
    }
}

// Reduce f(x) to p(z) + x q(z) modulo x²+x-z and take its norm.
fn quadratic_generator(f: &UniPolynomial) -> UniPolynomial {
    let z = poly(&[0, 1]);
    let (mut p, mut q) = (UniPolynomial::zero(), UniPolynomial::zero());
    for c in f.coefficients().iter().rev() {
        (p, q) = (UniPolynomial::constant(c.clone()) + &z * &q, &p - &q);
    }
    &p * (&p - &q) - &z * &q * &q
}

#[test]
fn separates_repeated_pair_and_matching_values() {
    // ±√2 plus a cube root of 3: rectangles have coincident diagonal sums.
    let rectangle = poly(&[1, -36, 12, -6, -6, 0, 1]);
    assert_eq!(galois_group(&rectangle), Ok(GaloisGroup::D6));

    // Two equilateral triples yield equal matching values both for r and
    // for 1/r. A nonzero shift before reciprocation separates the orbits.
    let triangles = poly(&[7, 0, 0, 1, 0, 0, 1]);
    assert_eq!(galois_group(&triangles), Ok(GaloisGroup::C3WreathC2));
}

#[test]
fn sextic_input_size_is_limited_only_on_request() {
    let large = poly(&[-6, 0, 0, 0, 0, 0, 1]).shift(1_i64 << 50);
    assert_eq!(galois_group(&large), Ok(GaloisGroup::D6));
    let limits = GaloisLimits::default().with_max_coefficient_bits(256);
    assert!(matches!(
        galois_group_with_limits(&large, limits),
        Err(AntError::ResourceLimit(_))
    ));
}

#[test]
fn replay_su3_ledger() {
    use GaloisGroup::*;
    for (line, expected) in [
        (
            "-107980203/625 14074566/125 9234279/625 -426748/125 -33343/75 6/5 1",
            D6,
        ),
        ("-192/625 0 1184/625 0 -196/75 0 1", D6),
        (
            "18241271/75 5183854/25 9653047/225 -4108/25 -10549/25 -26/5 1",
            D6,
        ),
        ("-64/675 0 224/225 0 -164/75 0 1", D6),
        ("-308699/49 4898/7 17505/7 12/7 -109 -2 1", C6),
        ("-1/7 0 2 0 -3 0 1", C6),
        ("-263591/49 8206/7 1215 -1020/7 -73 2 1", C6),
        ("-1/7 0 1 0 -2 0 1", C6),
        ("-1/7 0 3 0 -5 0 1", C6),
        (
            "607294 10967921/25 3138101/25 91978/5 36608/25 301/5 1",
            S4SexticEven,
        ),
        (
            "9072/125 65907/250 713493/2000 29544/125 4111/50 72/5 1",
            S4SexticEven,
        ),
        ("-130 -1142/7 599 -3160/7 990/7 -138/7 1", S6),
        ("-73535 -91530 1551 6132 975 54 1", C2WreathS3),
        ("4312 17304 14172 4592 654 42 1", C2WreathS3),
        ("-1979/36 -450 723 -432 126 -18 1", C2WreathS3),
        ("-6 0 0 0 0 0 1", D6),
        ("100636849 20164404 678831 -51120 -2385 12 1", S6),
        ("727330 602958 185355 27068 2001 72 1", S6),
    ] {
        let poly = UniPolynomial::from_coefficients(
            line.split_whitespace()
                .map(|x| x.parse::<BigRational>().unwrap()),
        );
        assert_eq!(galois_group(&poly), Ok(expected), "{line}");
    }
}

#[test]
fn certifies_cyclotomic_sextics_without_prime_search() {
    let limits = GaloisLimits::default().with_max_prime(0);
    for coefficients in [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, -1, 1, -1, 1, -1, 1],
        [1, 0, 0, -1, 0, 0, 1],
    ] {
        let group = galois_group_with_limits(&poly(&coefficients), limits).unwrap();
        assert_eq!(group, GaloisGroup::C6);
        assert_eq!(group.order(), 6);
        assert!(group.is_solvable());
    }
}

#[test]
fn certifies_primitive_sextics_without_frobenius() {
    let sextic = poly(&[-1, -1, 0, 0, 0, 0, 1]);
    assert_eq!(galois_group(&sextic), Ok(GaloisGroup::S6));
    assert_eq!(
        galois_group(&poly(&[-80, -48, 0, 0, 0, 0, 1])),
        Ok(GaloisGroup::A6),
    );
    assert_eq!(
        galois_group_with_limits(&sextic, GaloisLimits::default().with_max_prime(1)),
        Ok(GaloisGroup::S6)
    );
}

#[test]
fn certifies_centered_sextics_without_frobenius() {
    use GaloisGroup::*;

    // h(y) = y³ + ay² + by − c. Include both S4 actions and both
    // possibilities for the quadratic field of an irreducible pure sextic.
    let limits = GaloisLimits::default().with_max_prime(0);
    for (a, b, c, group, order) in [
        (5, 6, -1, C6, 6),
        (0, 0, -3, S3Regular, 6),
        (0, 0, 6, D6, 12),
        (-2, 0, -2, D6, 12),
        (1, -2, 1, A4Sextic, 12),
        (-1, -1, 1, S4SexticEven, 24),
        (-1, 2, -2, S4SexticOdd, 24),
        (-2, -1, -1, C2WreathC3, 24),
        (-1, 0, -1, C2WreathS3, 48),
    ] {
        let f = poly(&[-c, 0, b, 0, a, 0, 1]);
        assert_eq!(galois_group_with_limits(&f, limits), Ok(group), "{f:?}");
        assert_eq!(group.order(), order);
        assert!(group.is_solvable());
    }
}

#[test]
fn certifies_opposite_pairs_under_rational_affine_changes() {
    // (2x + 1)^6 − 6 has mean root −1/2.
    let f = poly(&[-5, 12, 60, 160, 240, 192, 64]);
    assert_eq!(galois_group(&f), Ok(GaloisGroup::D6));
    let q2 = poly(&[4312, 17_304, 14_172, 4592, 654, 42, 1]);
    assert_eq!(galois_group(&q2), Ok(GaloisGroup::C2WreathS3));
}

#[test]
fn centered_sextics_require_irreducibility_and_honor_cancellation() {
    for f in [poly(&[-4, 0, 0, 0, 0, 0, 1]), poly(&[-1, 0, 0, 0, 0, 0, 1])] {
        assert!(matches!(galois_group(&f), Err(AntError::InvalidInput(_))));
    }
    let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || {
        galois_group(&poly(&[-6, 0, 0, 0, 0, 0, 1]))
    });
    assert_eq!(
        cancelled,
        Err(AntError::Cancelled(symrs_core::Cancelled::timeout()))
    );
}

#[test]
fn validates_irreducibility_degree_and_coefficient_bounds() {
    for input in [poly(&[]), poly(&[1]), poly(&[-1, 0, 1]), poly(&[1, -2, 1])] {
        assert!(matches!(
            galois_group(&input),
            Err(AntError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        galois_group(&trinomial(13, -1, 1)),
        Err(AntError::Unsupported(_)),
    ));
    let limited = GaloisLimits::default().with_max_coefficient_bits(1);
    assert!(matches!(
        galois_group_with_limits(&poly(&[-2, 0, 1]), limited),
        Err(AntError::ResourceLimit(_)),
    ));
}

#[test]
fn handles_rational_coefficient_models() {
    let rational = UniPolynomial::from_coefficients([
        BigRational::new((-1).into(), 5.into()),
        BigRational::new((-1).into(), 7.into()),
        BigRational::default(),
        BigRational::default(),
        BigRational::default(),
        BigRational::new(1.into(), 7.into()),
    ]);
    assert_eq!(galois_group(&rational), Ok(GaloisGroup::S5));
}

#[test]
fn validates_raw_rational_representations() {
    let invalid = UniPolynomial::from_coefficients([
        BigRational::one(),
        BigRational::new_raw(1.into(), 0.into()),
    ]);
    assert!(matches!(
        galois_group(&invalid),
        Err(AntError::InvalidInput(_))
    ));
    let equivalent_to_x_cubed_minus_two = UniPolynomial::from_coefficients([
        BigRational::new_raw(6.into(), (-3).into()),
        BigRational::default(),
        BigRational::default(),
        BigRational::new_raw((-6).into(), (-6).into()),
    ]);
    assert_eq!(
        galois_group(&equivalent_to_x_cubed_minus_two),
        Ok(GaloisGroup::S3)
    );
}

#[test]
fn certifies_root_field_automorphisms_and_discriminant_subfield() {
    let quartic = poly(&[1, 0, 0, 0, 1]);
    let field = root_field(quartic.coefficients().to_vec()).unwrap();
    let images = root_field_automorphisms(&field).unwrap();
    assert_eq!(images.len(), 4);
    assert_eq!(images[0], field.generator());
    assert!(
        images
            .iter()
            .all(|image| image.pow(4).unwrap().add(&field.one()).unwrap().is_zero())
    );
    assert_eq!(discriminant_quadratic_subfield(&field).unwrap(), None);

    let cubic = poly(&[-2, 0, 0, 1]);
    let field = root_field(cubic.coefficients().to_vec()).unwrap();
    assert_eq!(
        root_field_automorphisms(&field).unwrap(),
        vec![field.generator()]
    );
    assert_eq!(
        discriminant_quadratic_subfield(&field).unwrap(),
        Some(poly(&[108, 0, 1]))
    );
}

#[test]
fn certifies_bethe_sextic_by_pair_matching_and_a_single_flip() {
    let f = poly(&[92_297, 54_882, 35_007, 20_348, 1_815, 66, 1]);
    let pairs = PairResolvent::factor(&integral_model(&f), Some(7)).unwrap();
    assert_eq!(pairs.matching, Some(poly(&[20_120, 1_836, 66, 1])));
    // The full group is determined even before the first sampled 2+4 at 23.
    let limits = GaloisLimits::default().with_max_prime(19);
    assert_eq!(
        galois_group_with_limits(&f, limits),
        Ok(GaloisGroup::C2WreathS3)
    );
    assert_eq!(
        galois_group_with_limits(&f, limits.with_max_prime(23)),
        Ok(GaloisGroup::C2WreathS3)
    );
    let group = galois_group(&f).unwrap();
    assert_eq!(group, GaloisGroup::C2WreathS3);
    assert_eq!(group.order(), 48);
    assert!(group.is_solvable());
    assert_eq!(galois_group(&f.shift(2)), Ok(group));
}

#[test]
fn certifies_periodic_bethe_decics_without_a_sampled_transposition() {
    let first = poly(&[
        148_356_745,
        -197_937_170,
        -185_983_475,
        -210_377_400,
        -103_630_590,
        -28_781_964,
        -3_594_830,
        -221_560,
        -6_475,
        -50,
        1,
    ]);
    let second = poly(&[
        2_270_992,
        -14_945_600,
        -19_021_560,
        -16_757_640,
        -8_108_535,
        -2_222_742,
        -330_825,
        -25_740,
        -825,
        10,
        1,
    ]);
    // The first has an 8-cycle at 7 but no 10-cycle until 191.
    let short = GaloisLimits::default().with_max_prime(181);
    assert!(matches!(
        galois_group_with_limits(&first, short),
        Err(AntError::ResourceLimit(_))
    ));
    for (input, prime, quotient) in [
        (
            first,
            191,
            [-19_078_944, -3_294_160, -221_040, -6_600, -50, 1],
        ),
        (second, 31, [-1_162_342, -283_735, -26_020, -890, 10, 1]),
    ] {
        let pairs = PairResolvent::factor(&integral_model(&input), Some(prime)).unwrap();
        assert_eq!(pairs.matching, Some(poly(&quotient)));
        let group = galois_group(&input).unwrap();
        assert_eq!(group, GaloisGroup::C2WreathF20);
        assert_eq!(group.order(), 640);
        assert!(group.is_solvable());
    }
    // The same flips do not imply the same quotient: the transformed
    // x^10 - x^2 - 2 has symmetric, not affine, action on pairs.
    let symmetric = poly(&[1, 10, 45, 120, 210, 252, 210, 120, 44, 8, -2]);
    let group = galois_group(&symmetric).unwrap();
    assert_eq!(group, GaloisGroup::C2WreathS5);
    assert_eq!(group.order(), 3_840);
    assert!(!group.is_solvable());
}

#[test]
fn distinguishes_a_cyclic_pair_action_from_coincident_sums() {
    let cyclic = poly(&[1, 6, 15, 20, 12, 0, -1]);
    assert_eq!(galois_group(&cyclic), Ok(GaloisGroup::C2WreathC3));

    // The three opposite pairs have coincident sums, so they cannot
    // furnish a simple cubic factor of the pair-sum resolvent.
    let collision = poly(&[3, 0, -1, 0, 0, 0, 1]);
    assert!(
        PairResolvent::factor(&integral_model(&collision), Some(5))
            .unwrap()
            .matching
            .is_none()
    );
    assert_eq!(galois_group(&collision), Ok(GaloisGroup::C2WreathS3));
}

#[test]
fn certifies_two_blocks_of_equal_size_across_degrees() {
    use GaloisGroup::*;
    // The roots of (x^m - x + 1)^2 - 2 split into two blocks over Q(√2).
    for (m, group) in [
        (3, S3WreathC2),
        (4, S4WreathC2),
        (5, S5WreathC2),
        (6, S6WreathC2),
    ] {
        let h = UniPolynomial::monomial(m, BigRational::one()).add(&poly(&[1, -1]));
        let f = h.mul(&h).sub(&poly(&[2]));
        assert_eq!(galois_group(&f), Ok(group), "m={m}");
        assert_eq!(group.order(), 2 * (1..=m).product::<usize>().pow(2));
        assert_eq!(group.is_solvable(), m < 5);
    }
}

#[test]
fn certifies_fano_plane_septics_across_generators() {
    let f = poly(&[3, -7, 0, 0, 0, 0, 0, 1]);
    // f(3x - 5) and a non-affine change of primitive element.
    let affine = poly(&[
        -78_087, 328_104, -590_625, 590_625, -354_375, 127_575, -25_515, 2187,
    ]);
    for presentation in [f.clone(), affine, quadratic_generator(&f)] {
        let group = galois_group(&presentation).unwrap();
        assert_eq!(group, GaloisGroup::PSL2_7);
        assert_eq!(group.order(), 168);
        assert!(!group.is_solvable());
    }
    let no_primes = GaloisLimits::unbounded().with_max_prime(0);
    assert_eq!(
        galois_group_with_limits(&f, no_primes),
        Ok(GaloisGroup::PSL2_7)
    );
    assert!(matches!(
        galois_group(&poly(&[1, -2, 0, 0, 0, 0, 0, 1])),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn separates_solvable_septic_actions_without_frobenius() {
    use crate::class_field::cyclotomic::{CyclotomicLimits, cyclotomic_subfield};
    use crate::class_field::hilbert::{HilbertClassLimits, hilbert_class_polynomial};
    use GaloisGroup::*;

    // Degree-seven subfield of Q(ζ₂₉), and the class group of Q(√−71)
    // of order seven with complex conjugation acting by inversion.
    let cyclic = cyclotomic_subfield(29, &[12], CyclotomicLimits::default()).unwrap();
    let dihedral = hilbert_class_polynomial(-71, HilbertClassLimits::default()).unwrap();
    let limits = GaloisLimits::unbounded().with_max_prime(0);
    for (f, group, order) in [
        (cyclic.defining_polynomial().clone(), C7, 7),
        (dihedral, D7, 14),
        (poly(&[-3, -14, 0, 28, 0, -14, 0, 2]), F21, 21),
        (
            quadratic_generator(&poly(&[-2, 0, 0, 0, 0, 0, 0, 1])),
            F42,
            42,
        ),
    ] {
        assert_eq!(galois_group_with_limits(&f, limits), Ok(group));
        assert_eq!(group.order(), order);
        assert!(group.is_solvable());
    }
}

fn trinomial(n: usize, a: i64, b: i64) -> UniPolynomial {
    let mut coefficients = vec![0; n + 1];
    coefficients[0] = a;
    coefficients[1] = a;
    coefficients[n] = b;
    poly(&coefficients)
}

#[test]
fn certifies_symmetric_groups_from_modular_factor_degrees() {
    use GaloisGroup::*;
    for (n, expected) in [(7, S7), (8, S8), (9, S9), (10, S10), (11, S11), (12, S12)] {
        let f = trinomial(n, -1, 1);
        let integral = integral_model(&f);
        let evidence = Frobenius::search(&integral, 17).unwrap();
        assert!(
            evidence.proves_irreducible() && evidence.forces_alternating(),
            "n={n}"
        );
        assert!(
            matches!(
                evidence.transitive_action(&integral),
                Ok(Action::ContainsAlternating { odd: true })
            ),
            "n={n}"
        );
        assert_eq!(galois_group(&f), Ok(expected));
        assert_eq!(expected.order(), (1..=n).product::<usize>());
        assert!(!expected.is_solvable());
    }
}

#[test]
fn separates_alternating_groups_with_exact_discriminants() {
    use GaloisGroup::*;
    // For x^n + a(x+1), the discriminant up to sign is
    // a^(n-1) [n^n + (-1)^(n-1) (n-1)^(n-1) a].
    for (n, a, b, expected) in [
        (7, -102_943, 5_832, A7),
        (8, 2_097_152, 102_943, A8),
        (9, -48_427_561, 2_097_152, A9),
        (10, 1_250_000_000, 48_427_561, A10),
        (11, -71_327_917_653, 2_500_000_000, A11),
        (12, 743_008_370_688, 23_775_972_551, A12),
    ] {
        assert_eq!(galois_group(&trinomial(n, a, b)), Ok(expected), "n={n}");
        assert_eq!(expected.order(), (1..=n).product::<usize>() / 2);
        assert!(!expected.is_solvable());
    }
}

#[test]
fn an_exact_pair_resolvent_can_finish_the_primitivity_proof() {
    // Eisenstein at 3. Mod 2 gives 1+3+4, which permits two blocks of four.
    let f = poly(&[3, 0, 3, 0, 0, 3, 0, 0, 1]);
    let limits = GaloisLimits::default().with_max_prime(2);
    assert_eq!(galois_group_with_limits(&f, limits), Ok(GaloisGroup::S8));
}

#[test]
fn does_not_infer_primitivity_or_irreducibility_from_a_cycle_alone() {
    let limits = GaloisLimits::default().with_max_prime(0);
    assert!(matches!(
        galois_group_with_limits(&trinomial(10, -1, 1), limits),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        galois_group(&poly(&[-2, 0, 0, 0, 0, 0, 0, 0, 1])),
        Err(AntError::ResourceLimit(_))
    ));
    let reducible = trinomial(7, -1, 1).mul(&poly(&[2, 1]));
    assert!(matches!(
        galois_group(&reducible),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn certifies_prime_degree_pure_fields_without_frobenius() {
    let limits = GaloisLimits::default().with_max_prime(0);
    for (n, group) in [(7, GaloisGroup::F42), (11, GaloisGroup::F110)] {
        let f = UniPolynomial::monomial(n, BigRational::one()).sub(&poly(&[2]));
        assert_eq!(galois_group_with_limits(&f, limits), Ok(group));
        assert!(group.is_solvable());
        assert_eq!(group.order(), n * (n - 1));
    }
}
