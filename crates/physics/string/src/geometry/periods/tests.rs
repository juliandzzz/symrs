use super::{PeriodError, PicardFuchs};
use num_bigint::BigInt;
use num_rational::BigRational;

#[test]
fn quintic_frobenius_periods_and_mirror_map() {
    let quintic = PicardFuchs::quintic();
    assert_eq!(
        quintic.alphas(),
        &[frac(1, 5), frac(2, 5), frac(3, 5), frac(4, 5)]
    );
    assert_eq!(quintic.scale(), &frac(3_125, 1));
    let periods = quintic.frobenius_periods(3).unwrap();
    assert_eq!(
        periods.fundamental(),
        rationals([1, 120, 113_400, 168_168_000])
    );
    assert_eq!(
        &periods.logarithmic_regular()[..3],
        rationals([0, 770, 810_225])
    );
    assert_eq!(
        quintic.mirror_map(4).unwrap(),
        rationals([0, 1, 770, 1_014_275, 1_703_916_750]),
    );
}

#[test]
fn quintic_yukawa_and_genus_zero_gv() {
    let quintic = PicardFuchs::quintic();
    assert_eq!(
        quintic.yukawa_coupling(4).unwrap(),
        rationals([5, 2_875, 4_876_875, 8_564_575_000, 15_517_926_796_875]),
    );
    assert_eq!(
        quintic.genus_zero_gv(4).unwrap(),
        [2_875, 609_250, 317_206_375, 242_467_530_000_i64].map(BigInt::from),
    );
}

#[test]
fn weighted_hypersurfaces_agree_with_published_instanton_counts() {
    // Klemm–Theisen, arXiv:hep-th/9205041, §5, instanton table.
    let cases = [
        (
            PicardFuchs::sextic(),
            3,
            360,
            [7_884, 6_028_452, 11_900_417_220, 34_600_752_005_688],
        ),
        (
            PicardFuchs::octic(),
            2,
            1_680,
            [
                29_504,
                128_834_912,
                1_423_720_546_880,
                23_193_056_024_793_312,
            ],
        ),
        (
            PicardFuchs::decic(),
            1,
            15_120,
            [
                231_200,
                12_215_785_600,
                1_700_894_366_474_400,
                350_154_658_851_324_656_000_i128,
            ],
        ),
    ];
    for (model, intersection, first_period_coefficient, counts) in cases {
        assert_eq!(model.classical_intersection(), &frac(intersection, 1));
        assert_eq!(
            model.frobenius_periods(1).unwrap().fundamental(),
            rationals([1, first_period_coefficient]),
        );
        assert_eq!(model.genus_zero_gv(4).unwrap(), counts.map(BigInt::from));
    }
}

#[test]
fn ordinary_projective_complete_intersection_normalizations() {
    // The period coefficients are ∏(dᵢ n)!/(n!)^(ambient dimension + 1).
    // The first GV count is the top Chern number of ⊕ Sym^(dᵢ)(S*) on the Grassmannian of lines.
    let cases = [
        (PicardFuchs::quartic_quadric(), 8, [1, 48, 15_120], 1_280),
        (PicardFuchs::bicubic(), 9, [1, 36, 8_100], 1_053),
        (PicardFuchs::cubic_two_quadrics(), 12, [1, 24, 3_240], 720),
        (PicardFuchs::four_quadrics(), 16, [1, 16, 1_296], 512),
    ];
    for (model, intersection, period, lines) in cases {
        assert_eq!(model.classical_intersection(), &frac(intersection, 1));
        assert_eq!(
            model.frobenius_periods(2).unwrap().fundamental(),
            rationals(period)
        );
        assert_eq!(model.genus_zero_gv(1).unwrap(), [BigInt::from(lines)]);
    }
}

#[test]
fn precision_is_inclusive_and_prefix_consistent() {
    let quintic = PicardFuchs::quintic();
    let constant_periods = quintic.frobenius_periods(0).unwrap();
    assert_eq!(constant_periods.fundamental(), rationals([1]));
    assert_eq!(constant_periods.logarithmic_regular(), rationals([0]));
    assert_eq!(quintic.mirror_map(0).unwrap(), rationals([0]));
    assert_eq!(quintic.yukawa_coupling(0).unwrap(), rationals([5]));
    assert!(quintic.genus_zero_gv(0).unwrap().is_empty());
    assert_eq!(quintic.mirror_map(1).unwrap(), rationals([0, 1]));
    assert_eq!(
        quintic.yukawa_coupling(2).unwrap(),
        quintic.yukawa_coupling(4).unwrap()[..3]
    );
    assert_eq!(
        quintic.genus_zero_gv(2).unwrap(),
        quintic.genus_zero_gv(4).unwrap()[..2]
    );

    for max_degree in [usize::MAX, usize::MAX - 1] {
        let error = PeriodError::PrecisionTooLarge { max_degree };
        assert_eq!(quintic.frobenius_periods(max_degree).unwrap_err(), error);
        assert_eq!(quintic.mirror_map(max_degree).unwrap_err(), error);
        assert_eq!(quintic.yukawa_coupling(max_degree).unwrap_err(), error);
        assert_eq!(quintic.genus_zero_gv(max_degree).unwrap_err(), error);
    }
}

#[test]
fn construction_normalizes_exponents_and_rejects_invalid_parameters() {
    let kappa = frac(5, 1);
    let scale = frac(3_125, 1);
    let exponents = [
        BigRational::new_raw((-4).into(), (-5).into()),
        frac(1, 5),
        frac(3, 5),
        frac(2, 5),
    ];
    assert_eq!(
        PicardFuchs::new(exponents.clone(), scale.clone(), kappa.clone()).unwrap(),
        PicardFuchs::quintic()
    );

    for invalid in [
        [frac(1, 10), frac(4, 10), frac(7, 10), frac(8, 10)],
        [frac(0, 1), frac(1, 5), frac(4, 5), frac(1, 1)],
        [
            frac(1, 5),
            frac(2, 5),
            frac(3, 5),
            BigRational::new_raw(4.into(), 0.into()),
        ],
    ] {
        assert_eq!(
            PicardFuchs::new(invalid, scale.clone(), kappa.clone()),
            Err(PeriodError::InvalidExponents)
        );
    }
    assert_eq!(
        PicardFuchs::new(exponents.clone(), frac(0, 1), kappa),
        Err(PeriodError::InvalidScale)
    );
    assert_eq!(
        PicardFuchs::new(exponents, scale, frac(-1, 1)),
        Err(PeriodError::InvalidIntersection)
    );
}

#[test]
fn nongeometric_normalization_does_not_round_nonintegral_counts() {
    let quintic = PicardFuchs::quintic();
    let custom = PicardFuchs::new(
        quintic.alphas().clone(),
        quintic.scale().clone(),
        frac(1, 2),
    )
    .unwrap();
    assert_eq!(
        custom.yukawa_coupling(1).unwrap(),
        [frac(1, 2), frac(575, 2)]
    );
    assert_eq!(
        custom.genus_zero_gv(1),
        Err(PeriodError::NonIntegralInvariant { degree: 1 })
    );
}

#[test]
fn parallel_yukawa_preserves_degree_order() {
    let model = PicardFuchs::four_quadrics();
    let n = super::PARALLEL_YUKAWA_MIN_DEGREE;
    let run = |num_threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap()
            .install(|| model.yukawa_coupling(n).unwrap())
    };
    let parallel = run(2);
    assert_eq!(parallel, run(1));
    assert_eq!(parallel[..n], model.yukawa_coupling(n - 1).unwrap());
}

fn frac(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn rationals<const N: usize>(values: [i64; N]) -> [BigRational; N] {
    values.map(|n| BigRational::from_integer(n.into()))
}
