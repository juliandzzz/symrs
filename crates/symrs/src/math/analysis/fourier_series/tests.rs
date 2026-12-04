use crate::DomainCondition;

use super::*;

fn rat(p: i64, q: i64) -> Expr {
    Expr::rational(p, q).unwrap()
}

#[test]
fn sawtooth_signed_modes_fejer_and_basel() {
    let x = Symbol::new("x");
    let f = Expr::symbol("x");
    let series = FourierSeries::new(&f, &x, -pi(), pi()).unwrap();
    assert_eq!(series.real_coefficients(0).unwrap(), (0.into(), 0.into()));
    for n in [1_u64, 2, 11, 64, u64::MAX] {
        let sign = if n % 2 == 0 { -2 } else { 2 };
        let expected = Expr::integer(sign).div(&Expr::integer(n)).unwrap();
        assert_eq!(series.real_coefficients(n).unwrap(), (0.into(), expected));
    }
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert_eq!(series.complex_coefficient(1).unwrap(), -&i);
    assert_eq!(series.complex_coefficient(-1).unwrap(), i);
    assert_eq!(series.partial_sum(1).unwrap(), 2 * sin(&f));
    assert_eq!(series.fejer_sum(1).unwrap(), sin(&f));
    let identity = series.parseval_identity().unwrap();
    assert_eq!(identity.constant_term, Expr::integer(0));
    assert_eq!(
        identity.harmonic_term(NonZeroU64::MIN).unwrap(),
        Expr::integer(2)
    );
    assert_eq!(
        half() * identity.harmonic_sum,
        rat(1, 6) * pi().pow_i64(2).unwrap()
    );
}

#[test]
fn quadratic_fourier_coefficients_and_quartic_sum() {
    let x = Symbol::new("x");
    let f = Expr::symbol("x").pow_i64(2).unwrap();
    let series = FourierSeries::new(&f, &x, -pi(), pi()).unwrap();
    let pi2 = pi().pow_i64(2).unwrap();
    let pi4 = pi().pow_i64(4).unwrap();
    assert_eq!(
        series.real_coefficients(0).unwrap(),
        (rat(2, 3) * &pi2, 0.into())
    );
    assert_eq!(
        series.real_coefficients(1).unwrap(),
        ((-4).into(), 0.into())
    );
    assert_eq!(series.real_coefficients(2).unwrap(), (1.into(), 0.into()));
    let identity = series.parseval_identity().unwrap();
    assert_eq!(identity.mean_square, rat(1, 5) * &pi4);
    assert_eq!(
        identity.harmonic_term(NonZeroU64::MIN).unwrap(),
        Expr::integer(8)
    );
    assert_eq!(rat(1, 8) * identity.harmonic_sum, rat(1, 90) * pi4);
}

#[test]
fn piecewise_square_wave_respects_order_and_point_branches() {
    let x = Symbol::new("x");
    let t = Expr::symbol("x");
    let f = Piecewise::new(
        [
            (99.into(), Predicate::equal(t.clone(), 0.into())),
            (1.into(), Predicate::positive(t.clone())),
            ((-1).into(), Predicate::nonnegative((&t + pi()) * -t)),
        ],
        None,
    )
    .unwrap();
    let series = FourierSeries::from_piecewise(&f, &x, -pi(), pi()).unwrap();
    assert_eq!(series.real_coefficients(0).unwrap(), (0.into(), 0.into()));
    assert_eq!(
        series.real_coefficients(1).unwrap(),
        (
            0.into(),
            (4 * pi().pow_i64(-1).unwrap()).without_conditions()
        )
    );
    assert_eq!(series.real_coefficients(2).unwrap(), (0.into(), 0.into()));
    assert_eq!(
        series.parseval_identity().unwrap().mean_square,
        Expr::integer(1)
    );
}

#[test]
fn formal_integer_mode_keeps_parity_symbolic() {
    let x = Symbol::new("x");
    let n = Symbol::new("n");
    let f = Expr::from(&x);
    let series = FourierSeries::new(&f, &x, -pi(), pi()).unwrap();
    let parity = Expr::apply("pow", [(-1).into(), Expr::from(&n)]);
    let (a, b) = series.symbolic_real_coefficients(&n).unwrap();
    assert!(a.is_zero());
    let expected = (-2 * parity).div(&Expr::from(&n)).unwrap();
    assert_eq!(b.without_conditions(), expected.without_conditions());
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let expected_complex = -half() * i * &expected;
    assert_eq!(
        series
            .symbolic_complex_coefficient(&n)
            .unwrap()
            .without_conditions(),
        expected_complex.without_conditions()
    );
    assert!(
        matches!(b.domain_conditions(), [DomainCondition::NonZero(mode)]
        if mode.without_conditions() == Expr::from(&n))
    );
    assert!(matches!(
        series.symbolic_real_coefficients(&x),
        Err(FourierError::InvalidSymbolicMode)
    ));
    assert!(matches!(
        series.partial_sum(u64::MAX),
        Err(FourierError::DegreeLimit(u64::MAX))
    ));
}

#[test]
fn translated_period_and_finite_periodic_convolution() {
    let x = Symbol::new("x");
    let t = Expr::symbol("x");
    let f = 2 + sin(&t);
    let g = 3 + cos(&t) + sin(&t);
    let shift = Expr::exact_constant(ExactConstant::EulerNumber);
    let series = FourierSeries::new(&f, &x, shift.clone(), &shift + 2 * pi()).unwrap();
    let other = FourierSeries::new(&g, &x, 0.into(), 2 * pi()).unwrap();
    let result = series.periodic_convolution(&other, 2).unwrap();
    assert_eq!(result, 6 + half() * sin(&t) - half() * cos(&t));
    assert_eq!(series.fejer_sum(0).unwrap(), Expr::integer(2));
    assert!(matches!(
        FourierSeries::new(&f, &x, 2.into(), 1.into()),
        Err(FourierError::InvalidInterval)
    ));
}
