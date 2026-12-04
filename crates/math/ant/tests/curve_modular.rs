use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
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
