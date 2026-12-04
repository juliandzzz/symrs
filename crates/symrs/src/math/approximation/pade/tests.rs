use super::*;
use num_bigint::BigInt;

const METHODS: [PadeMethod; 2] = [PadeMethod::LinearSystem, PadeMethod::ContinuedFraction];

#[test]
fn taylor_approximants_have_known_normalized_coefficients() {
    let v = Symbol::new("x");
    let x = Expr::symbol(v.name());
    let cases: [(_, _, _, &[_], &[_]); 4] = [
        ("exp", 2, 12, &[12, 6, 1], &[12, -6, 1]),
        ("exp", 3, 60, &[60, 36, 9, 1], &[60, -24, 3]),
        ("tan", 1, 3, &[0, 3], &[3, 0, -1]),
        ("log", 2, 6, &[0, 6, 3], &[6, 6, 1]),
    ];
    for (head, m, scale, p, q) in cases {
        let coefficients = |raw: &[i64]| {
            raw.iter()
                .map(|&c| RationalFunction::from_rational(BigRational::new(c.into(), scale.into())))
                .collect::<Vec<_>>()
        };
        let argument = if head == "log" {
            Expr::add([Expr::integer(1), x.clone()])
        } else {
            x.clone()
        };
        let f = Expr::apply(head, [argument]);
        let (p, q) = (coefficients(p), coefficients(q));
        for method in METHODS {
            let result = pade_from_expr(&f, &v, m, 2, method).unwrap();
            assert_eq!(result.numerator(), p);
            assert_eq!(result.denominator(), q);
        }
    }
}

#[test]
fn symbolic_taylor_retains_parameters_and_source_guard() {
    let v = Symbol::new("x");
    let a = Expr::symbol("a");
    let f = Expr::pow(Expr::add([a.clone(), Expr::symbol(v.name())]), -1).unwrap();
    for method in METHODS {
        let result = pade_from_expr(&f, &v, 0, 2, method).unwrap();
        let inverse =
            RationalFunction::from_expr_algebraic(&Expr::pow(a.clone(), -1).unwrap()).unwrap();
        assert_eq!(result.numerator(), std::slice::from_ref(&inverse));
        assert_eq!(result.denominator(), [RationalFunction::one(), inverse]);
        let expression = result.to_expr(&v).unwrap();
        assert_eq!(
            result.to_rational_function(&v).unwrap(),
            RationalFunction::from_expr_algebraic(&f).unwrap(),
        );
        for guard in f.domain_conditions() {
            assert!(expression.domain_conditions().contains(guard));
        }
        assert_eq!(
            result.to_expr(&Symbol::new("z")),
            Err(PadeError::VariableMismatch(v.clone()))
        );
    }
}

#[test]
fn rejects_invalid_prefix_and_distinguishes_defect_from_degree_drop() {
    let invalid = BigRational::new_raw(BigInt::from(1), BigInt::from(0));
    assert_eq!(
        pade_from_rationals(&[invalid], 0, 0),
        Err(PadeError::InvalidRational { degree: 0 })
    );
    assert!(matches!(
        pade_from_rationals(&[], 0, 0),
        Err(PadeError::IncompletePrefix { .. })
    ));
    assert!(matches!(
        pade_from_rationals(&[], usize::MAX, 1),
        Err(PadeError::OrderLimit { .. })
    ));
    let prefix = [0, 1, 0, 0, 0]
        .map(|c| RationalFunction::from_rational(BigRational::from_integer(c.into())));
    for method in METHODS {
        assert_eq!(
            pade_from_coefficients(&prefix, 0, 1, method),
            Err(PadeError::NoRegularDenominator)
        );
        let result = pade_from_coefficients(&prefix, 1, 3, method).unwrap();
        assert_eq!(result.numerator(), &prefix[..2]);
        assert_eq!(result.denominator(), [RationalFunction::one()]);
    }
}

#[test]
fn consecutive_pade_types_agree_across_small_binary_prefixes() {
    for m in 0..=3 {
        for n in 0..=3 {
            for mask in 0..(1 << (m + n + 1)) {
                let prefix: Vec<_> = (0..=m + n)
                    .map(|k| {
                        if mask & (1 << k) == 0 {
                            RationalFunction::zero()
                        } else {
                            RationalFunction::one()
                        }
                    })
                    .collect();
                assert_eq!(
                    pade_from_coefficients(&prefix, m, n, PadeMethod::LinearSystem),
                    pade_from_coefficients(&prefix, m, n, PadeMethod::ContinuedFraction),
                    "type [{m}/{n}], prefix bit pattern {mask:b}",
                );
            }
        }
    }
}

#[test]
fn symbolic_taylor_rejects_excessive_powers_before_expansion() {
    let v = Symbol::new("x");
    let sum = Expr::add([Expr::symbol(v.name()), Expr::symbol("a")]);
    let f = Expr::pow(sum, MAX_TAYLOR_SERIES_POWER_EXPONENT + 1).unwrap();
    assert!(matches!(
        pade_from_expr(&f, &v, 0, 0, PadeMethod::LinearSystem),
        Err(PadeError::Taylor(SeriesError::PowerLimitExceeded { .. }))
    ));
}
