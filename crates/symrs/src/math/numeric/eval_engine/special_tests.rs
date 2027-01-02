//! Cross-check all public numeric routes against independently summed series.

use super::high_prec::{HighPrecScalar, evaluate_program};
use super::ir::LoweringContext;
use super::numeric::{FloatOutcome, NoCallbacks, Num, evaluate, to_float};
use crate::math::{BinaryPrecision, HighPrecisionReal, evaluate_complex, evaluate_real};
use crate::{Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{BTreeMap, HashMap};

fn q(n: i32, d: i32) -> Expr {
    Expr::rational(n, d).unwrap()
}

fn expected(n: &str, digits: u32) -> BigRational {
    BigRational::new(n.parse().unwrap(), BigInt::from(10).pow(digits))
}

fn decimal(expr: &Expr, precision: BinaryPrecision, digits: usize) -> Num {
    let FloatOutcome::Value(value) = to_float(expr, precision, digits).unwrap() else {
        panic!("expected a constant: {expr}");
    };
    value
}

#[test]
fn special_heads_round_once_to_sixty_through_one_hundred_places() {
    // Reference numerators from power series with 145 fixed decimal places;
    // use Machin’s identity for π and integer square root for √π.
    for (expr, digits, numerator) in [
        (
            Expr::apply("PolyLog", [Expr::integer(2), q(1, 3)]),
            100,
            "3662132299770634876167462976642627638020634155896782205109153133448785067521492485652493476090744827",
        ),
        (
            Expr::apply("Gamma", [q(1, 2)]),
            80,
            "177245385090551602729816748334114518279754945612238712821380778985291128459103218",
        ),
        (
            Expr::apply("Zeta", [Expr::integer(2)]),
            80,
            "164493406684822643647241516664602518921894990120679843773555822937000747040320087",
        ),
        (
            Expr::apply("EllipticK", [q(1, 2)]),
            80,
            "185407467730137191843385034719526004621759882352176690558592804505602177683811998",
        ),
        (
            Expr::apply("EllipticE", [q(1, 2)]),
            60,
            "1350643881047675502520174735338725841349522366924354545323254",
        ),
        (
            Expr::apply("BesselJ", [Expr::integer(0), Expr::integer(1)]),
            60,
            "765197686557966551449717526102663220909274289755325241861548",
        ),
        (
            Expr::apply("BesselJ", [Expr::integer(1), q(1, 2)]),
            60,
            "242268457674873886383954576141531640800628654437959753506925",
        ),
        (
            Expr::apply("erf", [q(1, 2)]),
            60,
            "520499877813046537682746653891964528736451575757963700058806",
        ),
        (
            Expr::apply("Erfc", [q(1, 2)]),
            60,
            "479500122186953462317253346108035471263548424242036299941194",
        ),
        (
            Expr::apply("Erfi", [q(1, 2)]),
            60,
            "614952094696510980839681185623641393051345617895403572326639",
        ),
        (
            Expr::apply(
                "Hypergeometric2F1",
                [q(1, 2), q(1, 2), Expr::integer(1), q(1, 4)],
            ),
            80,
            "107318200714936437505284170797034979566952681863136862578723225713978834302862522",
        ),
    ] {
        let precision = BinaryPrecision::new(4 * digits).unwrap();
        let reference = expected(numerator, digits);
        for value in [
            decimal(&expr, precision, digits as usize),
            evaluate(
                &expr,
                &HashMap::new(),
                precision,
                Some(digits as usize),
                &NoCallbacks,
            )
            .unwrap(),
        ] {
            let Num::Decimal(actual) = value else {
                panic!("expected real decimal: {expr}")
            };
            assert_eq!(actual, reference, "{expr}");
        }
    }
}

#[test]
fn complex_polylog_refines_low_start_and_exact_bindings() {
    let p = BinaryPrecision::new(72).unwrap();
    let z = Expr::add([q(1, 2), Expr::mul([q(1, 3), Expr::apply("I", [])])]);
    let li = |x| Expr::apply("PolyLog", [Expr::integer(2), x]);
    let symbol = Expr::symbol("z");
    let re = expected("51990800361882169966380079580752007248629192655967", 50);
    let im = expected("44540599006880640954577477782292620896665997968911", 50);
    let bindings = HashMap::from([(
        symbol.clone(),
        Num::DecimalComplex(
            BigRational::new(1.into(), 2.into()),
            BigRational::new(1.into(), 3.into()),
        ),
    )]);
    let bound = evaluate(&li(symbol), &bindings, p, Some(50), &NoCallbacks).unwrap();
    for value in [bound, decimal(&li(z.clone()), p, 50)] {
        let Num::DecimalComplex(x, y) = value else {
            panic!("expected a complex decimal");
        };
        assert_eq!((x, y), (re.clone(), im.clone()));
    }
    let value =
        evaluate_complex(&li(z), &BTreeMap::new(), BinaryPrecision::new(210).unwrap()).unwrap();
    let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(50));
    assert!((value.real().to_rational() - re).abs() < tolerance);
    assert!((value.imaginary().to_rational() - im).abs() < tolerance);
}

#[test]
fn cancellation_recomputes_the_entire_special_expression() {
    let p = BinaryPrecision::new(96).unwrap();
    // Li₂(1/2) = π²/12 − ln²(2)/2. Scaling amplifies any premature rounding.
    let residual = Expr::add([
        Expr::apply("PolyLog", [Expr::integer(2), q(1, 2)]),
        Expr::mul([q(-1, 12), Expr::pow(Expr::symbol("Pi"), 2).unwrap()]),
        Expr::mul([
            q(1, 2),
            Expr::pow(Expr::apply("log", [Expr::integer(2)]), 2).unwrap(),
        ]),
    ]);
    let amplified = Expr::mul([Expr::integer(BigInt::from(10).pow(20)), residual]);
    assert!(matches!(decimal(&amplified, p, 80), Num::Decimal(x) if x.is_zero()));
    let negative = Expr::apply("erf", [q(-1, 2)]);
    assert_eq!(
        decimal(&negative, p, 60).real_part().unwrap(),
        -expected(
            "520499877813046537682746653891964528736451575757963700058806",
            60
        )
    );
}

#[test]
fn bessel_register_and_scalar_facade_preserve_binary_precision() {
    let p = BinaryPrecision::new(240).unwrap();
    let program = LoweringContext {
        variables: &[Symbol::new("x")],
        functions: &[],
        custom_names: &[],
    }
    .lower(&[Expr::apply(
        "BesselJ",
        [Expr::integer(0), Expr::symbol("x")],
    )])
    .unwrap();
    let input = HighPrecisionReal::one(p);
    let values = evaluate_program(&program, &[HighPrecScalar::Real(input)], p).unwrap();
    let HighPrecScalar::Real(result) = &values[0] else {
        panic!("expected real BesselJ");
    };
    let reference = expected(
        "76519768655796655144971752610266322090927428975532524186154754912",
        65,
    );
    let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(65));
    assert!((result.to_rational() - reference).abs() < tolerance);
    let scalar = evaluate_real(
        &Expr::apply("BesselJ", [Expr::integer(0), Expr::integer(1)]),
        &BTreeMap::new(),
        p,
    )
    .unwrap();
    assert_eq!(result, &scalar);
}

#[test]
fn binary64_fallbacks_and_cancelled_refinement() {
    let p = BinaryPrecision::new(80).unwrap();
    let fresnel = Expr::apply("FresnelS", [Expr::integer(1)]);
    let value = evaluate(&fresnel, &HashMap::new(), p, None, &NoCallbacks).unwrap();
    assert!((value.to_f64().unwrap() - 0.438_259_147_390_354_76).abs() < 1e-14);
    let expr = Expr::apply("Erf", [q(1, 2)]);
    let result = symrs_core::with_timeout(std::time::Duration::ZERO, || to_float(&expr, p, 80));
    assert!(result.is_err());
}

#[test]
fn guarded_complex_special_denominators_are_certified_not_projected() {
    let p = BinaryPrecision::new(220).unwrap();
    let z = Expr::add([Expr::integer(1), Expr::apply("I", [])]);
    let expr = Expr::pow(Expr::apply("erf", [z]), -1).unwrap();
    let Num::DecimalComplex(x, y) = decimal(&expr, p, 50) else {
        panic!("expected a complex reciprocal")
    };
    assert!(x.is_positive() && y.is_negative());
    let value = evaluate(&expr, &HashMap::new(), p, Some(50), &NoCallbacks).unwrap();
    assert_eq!(value.into_decimal_complex().unwrap(), (x, y));
    // Analytic log Γ on its negative real cut is not log |Γ|.
    let log = Expr::apply("LogGamma", [q(-1, 2)]);
    let (_, imaginary) = decimal(&log, p, 16).parts();
    assert!((imaginary + std::f64::consts::PI).abs() < 1e-14);
}
