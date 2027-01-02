use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::Signed;
use symrs_ant::elliptic::RationalPoint;
use symrs_ant::elliptic::l_function::{EllipticLFunctionExt, LFunctionLimits};
use symrs_ant::elliptic::mordell_weil::{MordellWeilExt, MordellWeilLimits};
use symrs_ant::elliptic::schoof::{SchoofCurve, SchoofLimits};
use symrs_ant::elliptic::{KodairaSymbol, PointCountLimits, TorsionLimits, WeierstrassCurve};
use symrs_ant::modular::{Gamma0, ModularLimits};

#[test]
fn modularity_of_11a1_matches_hecke_and_euler_factors() {
    let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
    let reduction = curve.tate_reduction(11).unwrap();
    assert_eq!(reduction.kodaira, KodairaSymbol::I(5));
    assert_eq!(reduction.conductor_exponent, 1);
    assert_eq!(reduction.tamagawa, 5);
    let torsion = curve.torsion_subgroup(TorsionLimits::default()).unwrap();
    assert_eq!(torsion.points().len(), 5);
    assert_eq!(torsion.invariant_factors(), &[5]);

    let limits = ModularLimits::default();
    let level = Gamma0::new(11, limits).unwrap();
    let basis = level.cusp_basis(2, 900, limits).unwrap();
    let [form] = basis.as_slice() else {
        panic!("expected a one-dimensional cusp space")
    };
    for prime in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29] {
        let trace = curve
            .frobenius_trace(prime, PointCountLimits::default())
            .unwrap();
        let eigenvalue = BigRational::from_integer(trace.into());
        if prime > 3 && prime != 11 {
            let inv = curve.invariants();
            let modulus = BigInt::from(prime);
            let a =
                u64::try_from((inv.c4.numer() * BigInt::from(-27)).mod_floor(&modulus)).unwrap();
            let b =
                u64::try_from((inv.c6.numer() * BigInt::from(-54)).mod_floor(&modulus)).unwrap();
            let schoof = SchoofCurve::new(prime, a, b).unwrap();
            assert_eq!(
                schoof.frobenius_trace(SchoofLimits::default()).unwrap(),
                trace
            );
        }
        let hecke = level.hecke(2, prime, form, limits).unwrap();
        let expected = form.truncate(hecke.precision()).unwrap().scale(&eigenvalue);
        assert_eq!(hecke, expected, "Hecke action at {prime}");
    }
}

#[test]
fn analytic_rank_and_bsd_on_reference_curves() {
    let point = |x: i64, y: i64| RationalPoint::Affine {
        x: BigRational::from_integer(x.into()),
        y: BigRational::from_integer(y.into()),
    };
    let cases = [
        (
            [0, -1, 1, -10, -20],
            11_u32,
            5,
            0,
            vec![],
            0.2538418608559107,
        ),
        (
            [0, 0, 1, -1, 0],
            37,
            1,
            1,
            vec![point(0, 0)],
            0.3059997738340523,
        ),
        (
            [0, 1, 1, -2, 0],
            389,
            1,
            2,
            vec![point(0, 0), point(-1, 1)],
            0.7593165002884268,
        ),
    ];
    for (a, n, torsion, rank, basis, leading) in cases {
        let curve = WeierstrassCurve::from_integers(a).unwrap();
        assert_eq!(
            symrs_ant::elliptic::MinimalModel::new(&curve)
                .unwrap()
                .conductor()
                .unwrap(),
            n.into()
        );
        let limits = LFunctionLimits::default()
            .with_working_bits(44)
            .with_max_derivative_order(2);
        let report = curve.bsd_invariants(Some(&basis), limits).unwrap();
        assert_eq!(report.analytic_rank.rank, Some(rank));
        assert_eq!(report.torsion_order, torsion);
        let value = report.leading_coefficient.unwrap().value.to_f64().unwrap();
        assert!((value - leading).abs() < 1e-10, "N={n}, leading={value}");
        let sha = report.predicted_sha.unwrap();
        let error = (&sha.value.to_rational() - BigInt::from(1)).abs();
        assert!(error <= sha.error_bound, "N={n}, Sha={}", sha.value);
    }
}

#[test]
fn mordell_weil_on_reference_curves() {
    let cases = [
        ([0, -1, 1, -10, -20], 0, 1, 1.),
        ([0, 0, 1, -1, 0], 1, 0, 0.0511114082399688),
        ([0, 1, 1, -2, 0], 2, 0, 0.152460177943144),
        ([0, 0, 0, -1, 0], 0, 2, 1.),
    ];
    for (a, rank, torsion, regulator) in cases {
        let curve = WeierstrassCurve::from_integers(a).unwrap();
        let report = curve
            .mordell_weil_basis(MordellWeilLimits::default())
            .unwrap();
        assert_eq!(report.rank_lower_bound, rank);
        assert_eq!(report.rank_upper_bound, Some(rank));
        assert!(report.is_rank_certified());
        assert!(report.is_saturated());
        assert_eq!(report.torsion_generators.len(), torsion);
        let actual = report.regulator.to_f64().unwrap();
        assert!((actual - regulator).abs() < 1e-10, "regulator {actual}");
    }
}

#[test]
fn exact_euler_powers_and_off_centre_functional_equation() {
    let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
    let limits = LFunctionLimits::default().with_working_bits(46);
    let a = curve.dirichlet_coefficients(121, limits).unwrap();
    assert_eq!(a[0], 1);
    assert_eq!(a[3], a[1] * a[1] - 2);
    assert_eq!(a[5], a[1] * a[2]);
    assert_eq!(a[120], a[10] * a[10]);
    let left = curve
        .l_value(&BigRational::new(1.into(), 2.into()), limits)
        .unwrap();
    let right = curve
        .l_value(&BigRational::new(3.into(), 2.into()), limits)
        .unwrap();
    let ratio = right.value.to_f64().unwrap() / left.value.to_f64().unwrap();
    assert!((ratio - 4.0 * std::f64::consts::PI / 11.0_f64.sqrt()).abs() < 1e-12);
    let zero = curve
        .l_value(&BigRational::from_integer((-2).into()), limits)
        .unwrap();
    assert_eq!(zero.value.to_f64(), Some(0.0));
    assert_eq!(zero.error_bound, BigRational::from_integer(0.into()));
    assert!(
        curve
            .l_value(
                &BigRational::from_integer(1.into()),
                limits.with_max_terms(1)
            )
            .is_err()
    );
}

#[test]
fn central_derivative_resolves_beyond_machine_precision() {
    let curve = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
    let limits = LFunctionLimits::default().with_working_bits(100);
    let derivative = curve.l_derivative_at_one(1, limits).unwrap();
    // Independent evaluation of 2 Σ a_n E₁(2πn/√37)/n.
    let decimal =
        b"3059997738340523018204836833216764744526377745907719985345418324810160504692901699";
    let scale = BigInt::from(10).pow(decimal.len() as u32);
    let expected = BigRational::new(BigInt::parse_bytes(decimal, 10).unwrap(), scale.clone());
    let delta = (derivative.value.to_rational() - expected).abs();
    assert!(delta <= &derivative.error_bound + BigRational::new(1.into(), scale));
    assert!(derivative.error_bound <= BigRational::new(1.into(), BigInt::from(1) << 100));
}
